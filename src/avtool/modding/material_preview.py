"""Builds the inputs of the game-accurate viewport (``gui.accurate_render``) for one material.

``build_spec`` picks the pass the game draws the character with, the matching static (non-skinned)
vertex shader and the richest pixel-shader permutation, reads the material's real constants and
textures, then lays the person's edits (parameter overrides, replacement textures) over them.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..formats import dxbc, sm5dec
from ..formats.texture import parse_texture

log = logging.getLogger("avtool.modding.material_preview")

MAX_TEX = 2048
_tex_cache: Dict[tuple, tuple] = {}            # (drm, texture id) -> (pixels, srgb)
_blob_cache: Dict[tuple, Tuple[bytes, bytes]] = {}


def _ps_vs_blobs(ws, drm: str, ps_lib: int, vs_lib: int) -> Tuple[bytes, bytes]:
    key = (drm, ps_lib, vs_lib)
    hit = _blob_cache.get(key)
    if hit:
        return hit
    _e, _m, A = ws.assets(drm)
    ps_blobs = dxbc.find_blobs(A[(9, ps_lib)].parts[0].load())
    vs_blobs = dxbc.find_blobs(A[(9, vs_lib)].parts[0].load())

    def n_tex(b):
        try:
            return sum(1 for x in dxbc.reflect(b).bindings if x.kind == "texture")
        except Exception:
            return -1

    def skinned(b):
        try:
            r = dxbc.reflect(b)
        except Exception:
            return True
        return any(("Skinning" in x.name) or x.name.startswith("g_PreTransformed") for x in r.bindings)

    def sig(b, chunk):
        try:
            c = dxbc.chunks(b)
            if chunk not in c:
                return set()
            return {(n, i) for n, i, sv, reg, m, rw in sm5dec.isgn(c[chunk]) if not n.upper().startswith("SV_")}
        except Exception:
            return set()

    ps = max(ps_blobs, key=n_tex)                              # permutation that binds the most textures
    need = sig(ps, b"ISGN")
    static = [b for b in vs_blobs if not skinned(b)]
    # the static vertex shader whose outputs cover everything the pixel shader reads (fewest extra outputs wins)
    ok = [b for b in static if need <= sig(b, b"OSGN")]
    pool = ok or static or vs_blobs
    vs = min(pool, key=lambda b: len(sig(b, b"OSGN")))
    _blob_cache[key] = (ps, vs)
    return ps, vs


def _decode_texture(ws, search: List[str], drm: str, texture_id: int):
    """-> (pixels uint8 (h,w,1|4), is_srgb) at up to MAX_TEX, or None."""
    key = (drm, texture_id)
    if key in _tex_cache:
        return _tex_cache[key]
    a, _d = ws.find([drm] + list(search), 5, texture_id)
    if a is None:
        return None
    v = parse_texture(a)[0]
    k = 0
    while max(v.mip_dims(k)) > MAX_TEX and k < v.header.mips - 1:
        k += 1
    im = v.to_image(k, normal_z=False)
    srgb = "SRGB" in v.header.format_name.upper()
    out = (_to_pixels(im), srgb)
    _tex_cache[key] = out
    return out


def _to_pixels(im) -> np.ndarray:
    if im.mode.startswith(("I;16", "I", "F")) and im.mode not in ("I;8",):
        a = np.asarray(im).astype(np.float64)               # 16-bit / 32-bit single channel (e.g. SimpleBake roughness)
        hi = 65535.0 if a.max() > 255 else 255.0
        return np.clip(a / hi * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., None]
    if im.mode == "L":
        return np.asarray(im)[..., None].copy()
    return np.asarray(im.convert("RGBA")).copy()


_override_cache: dict = {}          # (path, size, mtime) -> uint8 pixels; keeps ids stable so the GPU texture is reused


def load_override_image(path: str):
    """A replacement texture from disk, decoded once.  Big bakes (4096) are halved to MAX_TEX: the game's own
    textures are at most that size, and the preview's upload / mip time grows with the pixel count."""
    import os
    try:
        st = os.stat(path)
        key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        key = None
    if key is not None and key in _override_cache:
        return _override_cache[key]
    from PIL import Image
    im = Image.open(path)
    im.load()
    px = _to_pixels(im)
    while max(px.shape[:2]) > MAX_TEX:
        h, w = px.shape[0] // 2 * 2, px.shape[1] // 2 * 2
        c = px.shape[2]
        px = px[:h, :w].reshape(h // 2, 2, w // 2, 2, c).mean((1, 3)).astype(np.uint8)
    if key is not None:
        if len(_override_cache) >= 24:
            _override_cache.pop(next(iter(_override_cache)))
        _override_cache[key] = px
    return px


def _apply_param(cb3: np.ndarray, pass_info, pass_index: int, key: str, val) -> int:
    vals = [float(x) for x in (val if isinstance(val, (list, tuple)) else [val])]
    m = re.fullmatch(r"(?:pass(\d+)\.)?c(\d+)\.([xyzw]{1,4})", key.strip().lower())
    targets = []
    if m:
        if m.group(1) is None or int(m.group(1)) == pass_index:
            targets = [(int(m.group(2)), m.group(3))]
    elif pass_info is not None:
        targets = [(p.element, p.comps) for p in pass_info.params
                   if key in (p.name, p.raw_name, f"c{p.element}.{p.comps}")]
    n = 0
    for e, comps in targets:
        if e >= len(cb3):
            continue
        for c, v in zip(comps, vals):
            cb3[e, "xyzw".index(c)] = v
        n += 1
    return n


def build_spec(ws, search: List[str], material_id: int, params: Optional[dict] = None,
               tex_overrides: Optional[dict] = None, force_pass: Optional[int] = None):
    """Returns an ``accurate_render.MaterialSpec`` for ``material_id`` (raises on failure).

    params:        {"c5.xyz": [..], "pass4.c2.x": 0.3, "<named parameter>": [..]}
    tex_overrides: {"<slot name>": "/path/to/image.png" | <game texture id>}  (slot names from material-info)
    """
    from ..gui.accurate_render import MaterialSpec, TexData

    mat, infos, drm = ws.material(search, material_id)
    cands = [p for p in mat.passes if p.pixel_shader and p.vertex_shader]
    if not cands:
        raise ValueError(f"material {material_id} has no drawable pass")
    # the colour pass is the one that binds the most textures (shadow / depth / velocity passes bind few)
    _e, _m, _A = ws.assets(drm)

    def dyn_lit(x):
        """Forward pass that walks the scene's light lists (byte-address buffer): needs the engine's lights."""
        try:
            return any(b.kind == "byteaddress" for blob in dxbc.find_blobs(_A[(9, x.pixel_shader)].parts[0].load())
                       for b in dxbc.reflect(blob).bindings)
        except Exception:
            return False

    p = max(cands, key=lambda x: (not dyn_lit(x), len(x.textures), x.index))
    if force_pass is not None:
        p = next((x for x in cands if x.index == force_pass), p)
    pinfo = next((i for i in infos if i.index == p.index), None)

    ps, vs = _ps_vs_blobs(ws, drm, p.pixel_shader, p.vertex_shader)
    cb3 = np.zeros((max(len(p.constants), 1), 4), np.float32)
    for i, c in enumerate(p.constants):
        cb3[i, :len(c[:4])] = c[:4]

    notes = []
    for k, v in (params or {}).items():
        try:
            if _apply_param(cb3, pinfo, p.index, k, v):
                notes.append(f"param {k}={v}")
            else:
                notes.append(f"param {k} (no match in pass {p.index})")
        except Exception as e:
            log.warning("parameter %s ignored: %s", k, e)

    textures: Dict[int, TexData] = {}
    srgb_of: Dict[int, bool] = {}
    for t in p.textures:
        if not t.texture_id:
            continue
        try:
            got = _decode_texture(ws, search, drm, t.texture_id)
        except Exception as e:
            log.warning("texture %s: %s", t.texture_id, e)
            got = None
        if got:
            textures[t.shader_slot] = TexData(got[0], got[1])
            srgb_of[t.shader_slot] = got[1]

    if tex_overrides and pinfo is not None:
        for name, src in tex_overrides.items():
            for s in pinfo.slots:
                if name not in (s.name, s.shader_name, s.specific_role):
                    continue
                try:
                    if isinstance(src, int):                       # another texture of the game
                        got = _decode_texture(ws, search, drm, src)
                        if not got:
                            break
                        textures[s.slot] = TexData(got[0], srgb_of.get(s.slot, got[1]))
                        notes.append(f"override {name} -> slot {s.slot}: game texture {src}")
                        break
                    px = load_override_image(src)
                except Exception as e:
                    log.warning("texture override %s: %s", src, e)
                    break
                srgb = srgb_of.get(s.slot, px.shape[2] == 4)
                if px.shape[2] == 1 and s.slot in textures and textures[s.slot].pixels.shape[2] == 4:
                    px = np.repeat(px, 4, axis=2); px[..., 3] = 255
                textures[s.slot] = TexData(px, srgb)
                notes.append(f"override {name} -> slot {s.slot}: {src} {px.shape} srgb={srgb} range={int(px.min())}..{int(px.max())}")
                break

    # eyes (and similar): the deferred pass writes a constant colour; the real colour map is bound only in the
    # light-listed forward pass (outfit.color).  Keep it as an override texture (slot 99) for the renderer.
    if not dyn_lit(p):
        for q in cands:
            if q.index == p.index or not dyn_lit(q):
                continue
            qi = next((i for i in infos if i.index == q.index), None)
            for sl in (qi.slots if qi else []):
                if sl.name == "outfit.color":
                    qt = next((t for t in q.textures if t.shader_slot == sl.slot and t.texture_id), None)
                    got = _decode_texture(ws, search, drm, qt.texture_id) if qt else None
                    if got and max(got[0].shape[:2]) > 16:
                        textures[99] = TexData(got[0], got[1])
                        notes.append(f"albedo override from lit pass {q.index}: outfit.color {qt.texture_id}")
                        src99 = (tex_overrides or {}).get("outfit.color")      # the mod's own colour map replaces it too
                        if src99 is not None:
                            try:
                                if isinstance(src99, int):
                                    g2 = _decode_texture(ws, search, drm, src99)
                                    if g2:
                                        textures[99] = TexData(g2[0], g2[1])
                                else:
                                    textures[99] = TexData(load_override_image(src99), True)
                                notes.append(f"albedo override replaced by mod outfit.color {src99}")
                            except Exception as e:
                                log.warning("outfit.color override for the lit pass: %s", e)
            break
    log.warning("accurate preview: material %s pass %s ps %s vs-blob %dB, %d textures %s; cb3[0]=%s%s",
                material_id, p.index, p.pixel_shader, len(vs), len(textures),
                {k: tuple(v.pixels.shape[:2]) for k, v in sorted(textures.items())}, cb3[0].tolist(),
                "".join("\n    " + n for n in notes))
    st = tuple(int(x) & 0xFFFFFFFF for x in (mat.header_words[3:7] if len(mat.header_words) >= 7 else ()))
    role = "light-listed forward" if dyn_lit(p) else ("single-pass forward" if len(cands) == 1 else "multi-pass")
    log.warning("accurate preview: material %s role=%s state=%s", material_id, role, " ".join("%08x" % x for x in st))
    return MaterialSpec(ps=ps, vs=vs, cb3=cb3, textures=textures, state=st, role=role,
                        label=f"material {material_id} pass {p.index}")
