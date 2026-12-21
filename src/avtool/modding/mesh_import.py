"""glTF -> model data for an existing (vanilla) target model.

The target supplies everything the engine expects that a glTF cannot carry:
vertex formats, mesh-header flags, part records (LOD metrics, flags, texture slots),
the bone list, the LOD table and the material slots.  New geometry is encoded in the
target's own vertex formats, chosen per material slot, so every material sees the vertex
inputs it was authored for.

Rules (from in-game results recorded in MODDING_PIPELINE.md):
  * only the model DATA resource is replaced; the model header (material list) stays vanilla,
  * a part's material slot must exist in the target's material list (out-of-range slots made
    the classic Iron Man body stop drawing),
  * blend-shape meshes (the face) are carried through untouched (``keep_blend_shapes``).
"""
from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..formats.model import ATTR, Nesh, crc32_be
from . import nesh_writer as W
from .gltf_in import GltfScene, Prim, joint_map

log = logging.getLogger(__name__)

SHADOW = 0x1


# ----------------------------------------------------------------------------- encoders
def enc_dec3n(v: np.ndarray, w_bits: int = 1) -> np.ndarray:
    """10:10:10:2; vanilla always stores 1 in the top two bits (verified: re-encoding every
    normal of the Black Widow body reproduces the game's bytes exactly)."""
    q = np.clip(np.rint((np.clip(v, -1, 1) + 1) * 0.5 * 1023), 0, 1023).astype(np.uint32)
    return q[:, 0] | (q[:, 1] << 10) | (q[:, 2] << 20) | np.uint32((w_bits & 3) << 30)


def enc_uv(uv_gltf: np.ndarray) -> np.ndarray:
    """glTF UV (origin top-left) -> stored snorm16 pair (+-16 range); the game stores V the same way."""
    if len(uv_gltf) and np.abs(uv_gltf).max() >= 16:
        raise ValueError("UVs must lie inside [-16, 16)")
    return np.clip(np.rint(uv_gltf / 16 * 32768), -32768, 32767).astype("<i2")


def quantize_weights(j: np.ndarray, w: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Top-k influences as u8 weights summing to exactly 255 (largest-remainder rounding)."""
    if j.shape[1] < k:
        pad = k - j.shape[1]
        j = np.pad(j, ((0, 0), (0, pad)), mode="edge"); w = np.pad(w, ((0, 0), (0, pad)))
    order = np.argsort(-w, axis=1, kind="stable")[:, :k]
    jk = np.take_along_axis(j, order, 1)
    wk = np.take_along_axis(w, order, 1).astype(np.float64)
    s = wk.sum(1, keepdims=True)
    wk = np.where(s > 0, wk / np.where(s > 0, s, 1), np.eye(1, k)[0]) * 255
    q = np.floor(wk).astype(np.int64)
    rem = 255 - q.sum(1)
    frac = wk - q
    for _ in range(k):
        pick = rem > 0
        if not pick.any():
            break
        i = np.argmax(np.where(pick[:, None], frac, -1), 1)
        q[pick, i[pick]] += 1
        frac[pick, i[pick]] = -1
        rem = 255 - q.sum(1)
    jk = np.where(q > 0, jk, jk[:, :1])
    return jk, q.astype(np.uint8)


def tangents(p, n, uv, idx):
    """Per-vertex tangent (n,3) and handedness sign (n,) from UVs (glTF convention)."""
    t = np.zeros_like(p); b = np.zeros_like(p)
    i0, i1, i2 = idx[0::3], idx[1::3], idx[2::3]
    e1, e2 = p[i1] - p[i0], p[i2] - p[i0]
    d1, d2 = uv[i1] - uv[i0], uv[i2] - uv[i0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    sd = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    td = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    for k in (i0, i1, i2):
        np.add.at(t, k, sd); np.add.at(b, k, td)
    t = t - n * (n * t).sum(1, keepdims=True)
    ln = np.linalg.norm(t, axis=1)
    bad = ln < 1e-8
    if bad.any():
        alt = np.cross(n[bad], [0.0, 0.0, 1.0])
        alt[np.linalg.norm(alt, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
        t[bad] = alt
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    sign = np.where((np.cross(n, t) * b).sum(1) < 0, -1.0, 1.0)
    return t, sign


def smooth_normals(p, idx):
    n = np.zeros_like(p)
    f = np.cross(p[idx[1::3]] - p[idx[0::3]], p[idx[2::3]] - p[idx[0::3]])
    for k in (0, 1, 2):
        np.add.at(n, idx[k::3], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _clip(x):
    return min(x, 1e5)                      # 1 km: "forever" bands (1e9 / inf) compare sanely


def _iou(a, b):
    lo, hi = max(_clip(a[0]), _clip(b[0])), min(_clip(a[1]), _clip(b[1]))
    inter = max(0.0, hi - lo)
    union = max(_clip(a[1]), _clip(b[1])) - min(_clip(a[0]), _clip(b[0]))
    return inter / union if union > 0 else 0.0


def _span(bs):
    return (min(b[0] for b in bs), max(b[1] for b in bs)) if bs else None


def _far(x):
    return "inf" if x >= 1e8 else f"{x:.0f}"


def nearest(donor_pos: np.ndarray, query: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Index of the nearest donor point for every query point (scipy if present, else chunked)."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(donor_pos).query(query)[1]
    except ImportError:
        out = np.empty(len(query), np.int64)
        d2 = (donor_pos ** 2).sum(1)
        for a in range(0, len(query), chunk):
            q = query[a:a + chunk]
            out[a:a + chunk] = np.argmin(d2[None, :] - 2 * q @ donor_pos.T, axis=1)
        return out


# ----------------------------------------------------------------------------- target analysis
@dataclass
class Fmt:
    mesh_index: int
    raw_header: bytes
    fmt_block: bytes
    stride: int
    attrs: list                       # VertexAttr
    influences: int                   # 0 rigid, 4, 8

    @property
    def names(self):
        return {a.name for a in self.attrs}


def _fmt_of(raw: bytes, nesh: Nesh, mi: int) -> Fmt:
    mh_off = struct.unpack_from("<Q", raw, 0x100)[0]
    mh = raw[mh_off + mi * 0x78: mh_off + (mi + 1) * 0x78]
    fo = struct.unpack_from("<Q", mh, 0x50)[0]
    na = struct.unpack_from("<H", raw, fo + 8)[0]
    m = nesh.meshes[mi]
    at = {a.name: a for a in m.attrs}
    if "SkinWeights" in at:
        inf = 8 if at["SkinWeights"].type_id == 27 else 4
    else:
        inf = 0 if "SkinIndices" in at else -1
    return Fmt(mi, mh, raw[fo:fo + 16 + 8 * na], m.stride, list(m.attrs), inf)


def model_formats(raw: bytes) -> List[Fmt]:
    """Vertex formats (with their mesh headers) of every mesh of a model-data resource."""
    n = Nesh.parse(raw)
    return [_fmt_of(raw, n, mi) for mi in range(len(n.meshes))]


class Target:
    """What the import needs to know about the vanilla model it replaces."""

    def __init__(self, raw: bytes, n_material_slots: Optional[int]):
        self.raw = raw
        self.nesh = Nesh.parse(raw)
        self.n_slots = n_material_slots
        n = self.nesh
        self.blend = [mi for mi, m in enumerate(n.meshes) if m.has_blend_shapes]
        self.fmts = [_fmt_of(raw, n, mi) for mi in range(len(n.meshes))]
        self.slot_fmt: Dict[int, Fmt] = {}
        self.part_tpl: Dict[Tuple[int, int], bytes] = {}
        self.shadow_tpl: Dict[int, bytes] = {}
        self.part_fmt: Dict[Tuple[int, int], Fmt] = {}
        self.lods: List[int] = []
        for mi, m in enumerate(n.meshes):
            for p in sorted(m.parts, key=lambda p: p.lod):
                if p.is_shadow:
                    self.shadow_tpl.setdefault(p.lod, p.raw)
                    continue
                self.part_tpl.setdefault((p.material_slot, p.lod), p.raw)
                if mi not in self.blend:
                    self.part_fmt.setdefault((p.material_slot, p.lod), self.fmts[mi])
                    cur = self.slot_fmt.get(p.material_slot)
                    if cur is None:
                        self.slot_fmt[p.material_slot] = self.fmts[mi]
        self.lods = sorted({L for (_, L) in self.part_tpl})
        self.shadow_lods = sorted(self.shadow_tpl)
        self.shadow_meshes = [mi for mi, m in enumerate(n.meshes)
                              if m.parts and all(p.is_shadow for p in m.parts) and not m.has_blend_shapes]
        self.shadow_fmt = {}
        for mi in self.shadow_meshes:
            f = self.fmts[mi]
            if f.influences in (4, 8) and "Position" in f.names:
                self.shadow_fmt.setdefault(f.influences, f)
        self.bands = {L: n.lod_band(L) for L in range(1, len(n.lods) + 1) if n.lod_band(L) is not None}
        self.ladder = self._ladder()
        self.shadow_tris = {L: sum(p.num_triangles for m in n.meshes for p in m.parts if p.is_shadow and p.lod == L)
                            for L in self.shadow_lods}
        good = [f for f in self.fmts if f.mesh_index not in self.blend and f.influences >= 4
                and {"Position", "Normal", "Texcoord1"} <= f.names]
        self.general = {inf: max((f for f in good if f.influences == inf), key=lambda f: len(f.attrs), default=None)
                        for inf in (4, 8)}
        self.used_slots = sorted({s for (s, _) in self.part_tpl})
        self.max_order = max((struct.unpack_from("<I", p.raw, 0x24)[0] for m in n.meshes for p in m.parts), default=0)

    def _ladder(self) -> List[int]:
        """The main distance ladder: bands chained from 0 cm to 'forever', using levels the
        target's main parts actually draw with (e.g. Black Widow default: 1, 2, 3, 4, 5, 6)."""
        main = {L for (_, L) in self.part_tpl if L in self.bands}
        if not main:
            return []
        tris = {L: sum(p.num_triangles for m in self.nesh.meshes for p in m.parts
                       if p.lod == L and not p.is_shadow) for L in main}
        chain, near = [], 0.0
        while True:
            c = [L for L in main if abs(self.bands[L][0] - near) <= 120 and self.bands[L][1] > near and L not in chain]
            if not c:
                break
            L = max(c, key=lambda L: (tris[L], -self.bands[L][1]))     # the band holding the body
            chain.append(L)
            if self.bands[L][1] >= 1e8:
                break
            # the next band starts inside this one (fade overlap) or right at its end
            nxt = [M for M in main if M not in chain and self.bands[L][0] < self.bands[M][0] <= self.bands[L][1] + 120]
            if not nxt:
                break
            near = min(self.bands[M][0] for M in nxt)
        return chain

    def fmt_for(self, slot: int, need_inf: int, lod: Optional[int] = None) -> Fmt:
        """Vertex format of the target part with this slot at this LOD (else nearest LOD, else
        the slot's first format, else a general skinned format)."""
        f = None
        if lod is not None:
            f = self.part_fmt.get((slot, lod))
            if f is None:
                near = sorted((abs(L - lod), L) for (s, L) in self.part_fmt if s == slot)
                if near:
                    f = self.part_fmt[(slot, near[0][1])]
        if f is None:
            f = self.slot_fmt.get(slot)
        if f is None or f.influences < 4:
            f = self.general.get(8 if need_inf > 4 else 4) or self.general.get(4) or self.general.get(8)
        if f is None:
            raise ValueError("target model has no skinned vertex format with Position/Normal/UV to encode into")
        return f

    def part_for(self, slot: int, lod: int) -> bytes:
        if (slot, lod) in self.part_tpl:
            return self.part_tpl[(slot, lod)]
        same = [(abs(L - lod), L) for (s, L) in self.part_tpl if s == slot]
        if same:
            return self.part_tpl[(slot, min(same)[1])]
        # another slot's record: only a "plain" one (+0x1C == 0).  A non-zero +0x1C marks parts the
        # game draws specially (vanilla: only the eye-area material 2661025 has 1 / 9); borrowing
        # one hid/dithered whole pieces in-game
        plain = [(abs(L - lod), s, L) for (s, L), raw in self.part_tpl.items()
                 if struct.unpack_from("<I", raw, 0x1C)[0] == 0]
        any_l = plain or [(abs(L - lod), s, L) for (s, L) in self.part_tpl]
        _, s, L = min(any_l)
        return self.part_tpl[(s, L)]


# ----------------------------------------------------------------------------- encoding
def encode_vertices(fmt: Fmt, P, N, UVs, C, J_local, Wq, rigid_bone) -> bytes:
    """Encode one block of vertices in ``fmt``. J_local are palette indices."""
    n = len(P)
    out = np.zeros((n, fmt.stride), np.uint8)
    T = S = None
    for a in fmt.attrs:
        nm, o, t = a.name, a.offset, a.type_id
        if nm == "Position" and t == 2:
            col = P.astype("<f4").view(np.uint8).reshape(n, 12)
        elif nm in ("Normal", "Tangent", "Binormal") and t == 17:
            if nm == "Normal":
                v = N
            else:
                if T is None:
                    T, S = UVs["tangent"]
                v = T if nm == "Tangent" else np.cross(T, N) * S[:, None]   # vanilla convention (verified)
            col = enc_dec3n(v).astype("<u4").view(np.uint8).reshape(n, 4)
        elif nm.startswith("Texcoord") and t in (1, 20):
            k = int(nm[-1]) - 1
            uv = UVs["sets"][min(k, len(UVs["sets"]) - 1)] if UVs["sets"] else np.zeros((n, 2))
            if t == 1:
                col = uv.astype("<f4").view(np.uint8).reshape(n, 8)
            else:
                col = enc_uv(uv).view(np.uint8).reshape(n, 4)
        elif nm.startswith("Color") and t == 4:
            col = C if C is not None else np.full((n, 4), 255, np.uint8)
        elif nm == "SkinWeights" and t in (8, 27):
            k = 4 if t == 8 else 8
            col = Wq[:, :k].astype(np.uint8)
        elif nm == "SkinIndices" and t in (8, 26, 27):
            k = 8 if t == 26 else 4
            if fmt.influences == 0:              # rigid: the whole vertex follows one bone
                jj = np.zeros((n, 4), np.int64); jj[:, 0] = rigid_bone
            else:
                jj = J_local[:, :k]
            if t == 8:                           # one byte per index (small bone palettes, e.g. weapons)
                col = np.clip(jj, 0, 255).astype(np.uint8).reshape(n, k)
            else:
                col = jj.astype("<u2").view(np.uint8).reshape(n, 2 * k)
        else:
            raise NotImplementedError(f"cannot encode vertex attribute {nm} (type {t})")
        out[:, o:o + col.shape[1]] = col
    return out.tobytes()


def tris_to_quads(idx: np.ndarray) -> Optional[np.ndarray]:
    """Rebuild quads from triangle pairs (2k, 2k+1) sharing an edge -- how avtool exports a quad
    face (each quad split once).  Returns (Q, 4) or None if any pair is not a quad."""
    T = np.asarray(idx, np.int64).reshape(-1, 3)
    if len(T) % 2:
        return None
    out = np.empty((len(T) // 2, 4), np.int64)
    for k in range(len(T) // 2):
        a, b = T[2 * k], T[2 * k + 1]
        sb = set(b.tolist())
        if len(set(a.tolist()) & sb) != 2 or len(sb) != 3 or len(set(a.tolist())) != 3:
            return None
        w = next(v for v in b.tolist() if v not in a.tolist())
        for i in range(3):
            if a[i] in sb and a[(i + 1) % 3] in sb:          # shared edge a[i] -> a[i+1]
                # the second triangle must run the shared edge the other way (same winding)
                bl = b.tolist(); j = bl.index(int(a[i]))
                if bl[(j - 1) % 3] != int(a[(i + 1) % 3]):
                    return None
                out[k] = [a[(i + 1) % 3], a[(i + 2) % 3], a[i], w]
                break
        else:
            return None
    return out


@dataclass
class ImportReport:
    lines: List[str]
    meshes: int
    parts: int
    vertices: int
    triangles: int
    pinned: List[int]


def build_model_data(scene: GltfScene, target: Target, target_gid_to_index: Optional[Dict[int, int]] = None,
                     slot_map: Optional[Dict[int, int]] = None, keep_blend_shapes: bool = True,
                     shadows: bool = True, max_influences: Optional[int] = None,
                     material_ids: Optional[List[int]] = None,
                     extra_mat_slots: Optional[Dict[int, int]] = None,
                     source_fmts: Optional[Dict[str, List["Fmt"]]] = None) -> Tuple[bytes, ImportReport]:
    """``material_ids``: the target's material list (index = slot).  A glTF material named
    slot_<n>__mat_<id> whose material the target also uses goes to THAT slot (outfits share
    head/eye/lash materials under different slot numbers); others keep slot n."""
    lines: List[str] = []
    n = target.nesh
    nb = len(n.bone_ids)
    slot_map = slot_map or {}
    prims = scene.prims
    face_entry = None
    if keep_blend_shapes and target.blend:
        face = [p for p in prims if p.extras.get("blend_shapes")]
        # the kept face must take the distance band of the face it replaces: the source's
        # static face copy fades in exactly where its own face fades out (dither cross-fade);
        # any other band leaves both drawn over each other = speckled face
        src_face = [p for p in face if p.band is not None]
        face_entry = None
        if src_face:
            f0 = min(src_face, key=lambda p: p.band[0])
            face_entry = (f0.band, f0.lod_entry)
        if face:
            lines.append(f"skipped {len(face)} glTF primitive(s) exported from a blend-shape mesh "
                         f"(the target's own face mesh is kept instead)")
            prims = [p for p in prims if not p.extras.get("blend_shapes")]
    # an animated face imported from the glTF (morph targets present, the target's face not kept).
    # Shape k drives facial-animation channel k: the snow suit's 185-shape face is exactly the
    # first 185 of Dustwalker's 209 (identical deltas), both under a model declaring 209 channels
    # (Nesh header 0x6C).  So a face may stop early but must not exceed the channel count.
    channels = struct.unpack_from("<I", target.raw, 0x6C)[0]
    face_shapes_t = None
    if target.blend:
        try:
            tb = target.nesh.blend_shapes(target.blend[0])
            face_shapes_t = tb.count if tb is not None else None
        except Exception:
            face_shapes_t = None
    for p in prims:
        p.is_face = bool(p.targets) and not p.extras.get("shadow")
        if not p.is_face:
            continue
        if channels and len(p.targets) > channels:
            raise ValueError(f"face '{p.node_name}' has {len(p.targets)} shape keys but the target model declares "
                             f"{channels} facial-animation channels; shapes past {channels} would never move")
        if face_shapes_t is not None and len(p.targets) != face_shapes_t:
            lines.append(f"face '{p.node_name}': {len(p.targets)} shape keys (the target's own face had "
                         f"{face_shapes_t}; shape k = animation channel k, {channels} channels)")
    sh_prims = [p for p in prims if p.extras.get("shadow")]
    prims = [p for p in prims if not p.extras.get("shadow")]
    for p in sh_prims:
        p.slot_eff = p.slot
    if not prims:
        raise ValueError("the glTF has no triangle primitives")

    # ---- material slots -----------------------------------------------------
    mat_slot = {m: i for i, m in enumerate(material_ids or [])}
    moved = {}
    for p in prims:
        if p.slot in slot_map:
            p.slot_eff = slot_map[p.slot]
        elif p.mat_id is not None and p.mat_id in mat_slot:
            p.slot_eff = mat_slot[p.mat_id]
            if p.slot_eff != p.slot:
                moved[(p.slot, p.mat_id)] = p.slot_eff
        elif p.mat_id is not None and p.mat_id in (extra_mat_slots or {}):
            p.slot_eff = extra_mat_slots[p.mat_id]
        else:
            p.slot_eff = p.slot
    if moved:
        lines.append("material slots matched by material id: " + ", ".join(
            f"{a}->{b} (mat {m})" for (a, m), b in sorted(moved.items())))
    if extra_mat_slots:
        lines.append(f"materials brought from the source (new slots): " + ", ".join(
            f"mat {m} -> slot {k}" for m, k in sorted(extra_mat_slots.items(), key=lambda x: x[1])))
    unmatched = sorted({(p.slot, p.mat_id) for p in prims if p.mat_id is not None and p.mat_id not in mat_slot
                        and p.mat_id not in (extra_mat_slots or {}) and p.slot not in slot_map})
    if unmatched and material_ids:
        lines.append(f"materials the target does not have (kept by slot number until materials are imported): "
                     f"{', '.join(f'slot {a} (mat {m})' for a, m in unmatched)}")
    n_total = None if target.n_slots is None else target.n_slots + len(extra_mat_slots or {})
    bad = sorted({p.slot_eff for p in prims
                  if n_total is not None and not 0 <= p.slot_eff < n_total})
    if bad:
        raise ValueError(f"material slot(s) {bad} do not exist in the target (it has {target.n_slots}: "
                         f"0..{target.n_slots - 1}); rename the glTF materials or pass a slot map")

    # ---- LODs ------------------------------------------------------------------
    # A part's LOD value selects a LOD-table entry = a camera-distance band [near, far).
    # With band data in the glTF (avtool exports carry it) the new model gets the SOURCE's
    # bands in its own LOD table, so every piece appears at exactly the distances it was made
    # for; the kept face part moves to the closest new band and shadows get one 0-forever band.
    # Without band data the target's table is kept and glTF LODs follow its main ladder.
    groups_l = sorted({p.lod for p in prims}, key=lambda x: (x is None, x if x is not None else 0))
    bands, entries_src = {}, {}
    for p in prims:
        if p.band is not None:
            bands[p.lod] = p.band
            if p.lod_entry and len(p.lod_entry) == 18:
                entries_src[p.lod] = struct.pack("<18f", *[float("inf") if x >= 1e29 else (-float("inf") if x <= -1e29 else x)
                                                           for x in p.lod_entry])
    def best_target(band):
        return max(target.bands, key=lambda L: (_iou(band, target.bands[L]), -L)) if target.bands else (target.lods or [1])[0]
    main_targets: Dict = {}          # group -> [(lod value to write, target level used as template)]
    new_table: Optional[List[bytes]] = None
    shadow_level = None
    level: Dict[bytes, int] = {}
    def add_entry(e: bytes) -> int:
        if e not in level:
            new_table.append(e); level[e] = len(new_table)
        return level[e]
    def to_entry(lod_entry):
        return struct.pack("<18f", *[float("inf") if x >= 1e29 else (-float("inf") if x <= -1e29 else x) for x in lod_entry])
    if groups_l and all(g in bands for g in groups_l) and target.bands:
        new_table = []
        like = target.nesh.lods[0] if target.nesh.lods else None
        for g in groups_l:
            e = entries_src.get(g) or W.lod_entry(bands[g][0], bands[g][1], like)
            main_targets[g] = [(add_entry(e), best_target(bands[g]))]
        how = "source distance bands written into the new LOD table"
    elif groups_l != [None]:
        named = [g for g in groups_l if g is not None]
        lad = target.ladder or target.lods
        for i, g in enumerate(named):
            main_targets[g] = [(lad[min(i, len(lad) - 1)],) * 2]
        if len(named) < len(lad):
            main_targets[named[-1]] += [(L, L) for L in lad[len(named):]]   # coarsest glTF LOD covers the rest
        if None in groups_l:
            main_targets[None] = [(L, L) for L in lad]
        how = f"glTF LOD order onto the target's distance ladder {lad}"
    else:
        main_targets[None] = [(L, L) for L in (target.ladder or target.lods)]
        how = "one mesh drawn at every distance of the target's ladder"
    def band_of(level):
        if new_table is not None:
            f = struct.unpack_from("<18f", new_table[level - 1], 0)
            return f[5], f[6]
        return target.bands.get(level)
    lines.append(f"LODs ({how}): " + ", ".join(
        f"glTF {'LOD' + str(g) if g is not None else '(no LOD)'} -> " + "/".join(
            f"{w} ({band_of(w)[0]:.0f}-{_far(band_of(w)[1])}cm)" if band_of(w) else str(w) for w, _ in main_targets[g])
        for g in groups_l))
    # ---- shadows ---------------------------------------------------------------
    # 1) the glTF carries shadow-pass primitives (avtool export --shadow-parts): use them at
    #    their own distance bands, exactly like the source outfit;
    # 2) else keep the target's dedicated shadow meshes (vanilla shadow proxies leave the head
    #    out at close range: a coarse head shadowing the detailed face speckles it);
    # 3) else generate from the farthest-distance geometry.
    shadow_src: Dict[int, tuple] = {}            # lod value to write -> (groups, shadow template level)
    shadow_pin: List[int] = []
    shadow_mode = "none"
    if not shadows and target.shadow_lods:
        lines.append("shadows: none (the base outfit's shadow meshes were removed; set \"shadows\": \"generate\" "
                     "or tick 'Generate shadows' to make them from the glTF)")
    if shadows and target.shadow_lods:
        if sh_prims:
            shadow_mode = "imported"
            for p in sh_prims:
                band = p.band or (0.0, 1e9)
                if new_table is not None:
                    e = to_entry(p.lod_entry) if (p.band and p.lod_entry and len(p.lod_entry) == 18) else \
                        W.lod_entry(band[0], band[1], new_table[0])
                    p.sh_level = add_entry(e)
                else:
                    p.sh_level = best_target(band)
            lines.append(f"shadows: {len(sh_prims)} shadow-pass primitive(s) from the glTF "
                         f"({sum(len(p.idx) // 3 for p in sh_prims)} tris) at their own distance bands")
        elif target.shadow_meshes and shadows != "generate":     # "generate": the target's proxies have another shape
            shadow_mode = "target"
            shadow_pin = list(target.shadow_meshes)
            lines.append(f"shadows: kept the target's own shadow meshes {shadow_pin} "
                         f"(export the source with --shadow-parts to bring its shadows instead)")
        else:
            shadow_mode = "generated"
            eff = {g: bands.get(g) or _span([band_of(w) for w, _ in main_targets[g] if band_of(w)]) for g in groups_l}
            last = max((e for e in eff.values() if e), key=lambda e: (_clip(e[0]), -_clip(e[1])), default=None)
            D = (_clip(last[0]) + _clip(last[1])) / 2 if last else None   # middle of the farthest band
            far_groups = [g for g in groups_l if D is not None and eff[g] is not None and _clip(eff[g][0]) <= D < _clip(eff[g][1])]
            if not far_groups:
                tris = {g: sum(len(p.idx) // 3 for p in prims if p.lod == g) for g in groups_l}
                far_groups = [max(groups_l, key=lambda g: tris[g])]
            if new_table is not None:
                shadow_src[add_entry(W.lod_entry(0.0, 1e9, new_table[0]))] = (far_groups, target.shadow_lods[0])
            else:
                for Ls in target.shadow_lods:
                    shadow_src[Ls] = (far_groups, Ls)
            ft = sum(len(p.idx) // 3 for p in prims if p.lod in far_groups)
            lines.append(f"shadows: generated from glTF {['LOD' + str(g) if g is not None else '(no LOD)' for g in far_groups]} "
                         f"({ft} tris) at LOD value(s) {sorted(shadow_src)}")

    # ---- joints -------------------------------------------------------------
    jmaps = {}
    rmask = {}
    for si, joints in enumerate(scene.skins):
        jm, how = joint_map(joints, nb, target_gid_to_index)
        jmaps[si] = jm
        rmask[si] = how["resolved"]
        lines.append(f"skin {si}: {len(joints)} joints -> by global id {how['global_id']}, by bone index "
                     f"{how['bone_index']}, to nearest mapped ancestor {how['ancestor']}, to root {how['root']}")
        if how["remapped_to_ancestor_or_root"]:
            lines.append(f"  not in target: {', '.join(how['remapped_to_ancestor_or_root'][:12])}"
                         f"{' ...' if len(how['remapped_to_ancestor_or_root']) > 12 else ''}")

    # ---- weights on joints the target lacks (e.g. runtime cloth bones of a jacket) ----------
    # Vertices bound to unknown joints take the weights of the nearest vertex that is bound only
    # to known joints (the Blender "Data Transfer" fix, done automatically).
    resolved = {si: jr for si, jr in rmask.items()}
    donors_p, donors_j, donors_w = [], [], []
    for p in prims:
        if p.joints is None:
            continue
        ok = resolved[p.skin][np.clip(p.joints, 0, len(resolved[p.skin]) - 1)] | (p.weights <= 1e-6)
        good = ok.all(1)
        if good.any():
            jj = jmaps[p.skin][np.clip(p.joints[good], 0, len(jmaps[p.skin]) - 1)]
            ww = p.weights[good]
            k8 = 8
            if jj.shape[1] < k8:
                jj = np.pad(jj, ((0, 0), (0, k8 - jj.shape[1])), mode="edge"); ww = np.pad(ww, ((0, 0), (0, k8 - ww.shape[1])))
            donors_p.append(p.pos[good]); donors_j.append(jj[:, :k8]); donors_w.append(ww[:, :k8])
    if donors_p:
        donors_p = np.concatenate(donors_p); donors_j = np.concatenate(donors_j); donors_w = np.concatenate(donors_w)
        if len(donors_p) > 60000:
            pick = np.random.default_rng(0).choice(len(donors_p), 60000, replace=False)
            donors_p, donors_j, donors_w = donors_p[pick], donors_j[pick], donors_w[pick]
    transferred = 0

    # ---- group primitives by target vertex format -------------------------
    groups: Dict[tuple, list] = {}
    gfmt: Dict[tuple, Fmt] = {}
    src_fmt_used = 0
    order = target.max_order + 1
    for pi, p in enumerate(prims + (sh_prims if shadow_mode == "imported" else [])):
        is_sh = p.extras.get("shadow", False)
        if is_sh:
            used_lods, sh_lods = [], [(p.sh_level, target.shadow_lods[0])]
        else:
            used_lods = main_targets.get(p.lod, [])
            sh_lods = [(L, tl) for L, (gs, tl) in shadow_src.items() if p.lod in gs]
        if not used_lods and not sh_lods:
            continue
        if p.joints is not None:
            jc = np.clip(p.joints, 0, len(jmaps[p.skin]) - 1)
            J = jmaps[p.skin][jc]
            Wt = p.weights
            um = ~resolved[p.skin][jc] & (Wt > 1e-6)
            u = (Wt * um).sum(1)
            if (u > 0).any() and len(donors_p):
                sel = np.flatnonzero(u > 0)
                k = nearest(donors_p, p.pos[sel])
                Wn = np.where(um, 0.0, Wt).astype(np.float64)
                J = np.concatenate([J, np.zeros((len(J), donors_j.shape[1]), np.int64)], 1)
                Wt = np.concatenate([Wn, np.zeros((len(Wn), donors_w.shape[1]))], 1)
                dw = donors_w[k] / np.maximum(donors_w[k].sum(1, keepdims=True), 1e-9)
                J[sel, -donors_j.shape[1]:] = donors_j[k]
                Wt[sel, -donors_w.shape[1]:] = dw * u[sel, None]
                transferred += len(sel)
        else:
            J = np.zeros((len(p.pos), 1), np.int64); Wt = np.ones((len(p.pos), 1))
        need = int(((Wt > 1e-4).sum(1)).max()) if len(Wt) else 1
        slot = p.slot_eff
        if is_sh:
            f = target.shadow_fmt.get(8 if need > 4 else 4) or target.shadow_fmt.get(4) or target.shadow_fmt.get(8) \
                or target.fmt_for(slot, need, sh_lods[0][1])
        else:
            f = None
            if getattr(p, "is_face", False):
                # an animated face keeps a FACE vertex layout (quads + blend block): the target's face
                # mesh, else the source's -- checked first, so a face whose material is brought from the
                # source does not fall into the brought-material rule below (which avoids face layouts)
                ff = [target.fmts[mi] for mi in target.blend]
                if not ff and source_fmts and p.source_drm in source_fmts and isinstance(p.extras.get("mesh"), int):
                    sf = source_fmts[p.source_drm]
                    if p.extras["mesh"] < len(sf) and struct.unpack_from("<I", sf[p.extras["mesh"]].raw_header, 0)[0] == 3:
                        ff = [sf[p.extras["mesh"]]]
                if ff:
                    f = ff[0]
                    key = ("face", pi)
            # a material brought from the source keeps the source's vertex layout for that piece
            # (its shaders were compiled for those inputs)
            if f is None and p.mat_id in (extra_mat_slots or {}) and source_fmts and p.source_drm in source_fmts \
                    and isinstance(p.extras.get("mesh"), int) and p.extras["mesh"] < len(source_fmts[p.source_drm]):
                sf = source_fmts[p.source_drm]
                f = sf[p.extras["mesh"]]
                if struct.unpack_from("<I", f.raw_header, 0)[0] == 3 or f.influences < 4:
                    sig = f.names
                    f = next((x for x in sf if x.names == sig and struct.unpack_from("<I", x.raw_header, 0)[0] != 3
                              and x.influences >= 4), None)
                if f is not None:
                    src_fmt_used += 1
                    key = ("source", p.source_drm, f.mesh_index)
            if f is None:
                f = target.fmt_for(slot, need, (used_lods or sh_lods)[0][1])
                key = ("target", f.mesh_index)
        if is_sh:
            key = ("target", f.mesh_index)
        gfmt[key] = f
        groups.setdefault(key, []).append((pi, p, slot, J, Wt, used_lods, sh_lods, need))

    if transferred:
        lines.append(f"{transferred:,} vertices bound to joints the target lacks took the weights of the nearest "
                     f"vertex on known joints")
    new_meshes: List[W.NewMesh] = []
    tot_v = tot_t = 0
    use_prefix_order = any(getattr(p, "order", None) is not None for p in prims)
    if src_fmt_used:
        lines.append(f"{src_fmt_used} primitive(s) with brought materials keep their source vertex layout")

    # Check if 32-bit upgrade is needed for any oversized primitive (>65535 verts)
    tmpl_idx32 = bool(struct.unpack_from("<I", target.raw, 4)[0] & W.IDX32_FLAG)
    max_single_prim = max((len(p.pos) for p in prims), default=0)
    has_pinned = keep_blend_shapes or bool(shadow_pin)
    if max_single_prim > 65535 and not tmpl_idx32:
        if not has_pinned:
            raw_b = bytearray(target.raw)
            fl = struct.unpack_from("<I", raw_b, 4)[0]
            struct.pack_into("<I", raw_b, 4, fl | W.IDX32_FLAG)
            target.raw = bytes(raw_b)
            tmpl_idx32 = True
            lines.append(f"model switched to 32-bit indices for primitive with {max_single_prim:,} vertices")
        else:
            raise ValueError(f"a primitive has {max_single_prim:,} vertices, exceeding the 65,535 limit for 16-bit index models with preserved face blend shapes; split it in Blender")

    for fi, members in groups.items():
        f = gfmt[fi]
        kf = 8 if f.influences == 8 else 4                 # slots in the vertex format
        k = min(kf, max_influences) if max_influences else kf
        is_face = fi[0] == "face"

        # Partition members into chunks <= 65535 vertices for 16-bit models
        chunks: List[list] = []
        cur_chunk: list = []
        cur_v = 0
        for item in members:
            pv = len(item[1].pos)
            if cur_chunk and not tmpl_idx32 and not is_face and (cur_v + pv > 65535):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_v = 0
            cur_chunk.append(item)
            cur_v += pv
        if cur_chunk:
            chunks.append(cur_chunk)

        for chunk_idx, chunk_members in enumerate(chunks):
            blocks, parts, base, ipos = [], [], 0, 0
            all_bones = set()
            for pi, p, slot, J, Wt, used, sh, need in chunk_members:
                Jq, Wq = quantize_weights(J, Wt, k)
                if k < kf:
                    Jq = np.pad(Jq, ((0, 0), (0, kf - k)), mode="edge")
                    Wq = np.pad(Wq, ((0, 0), (0, kf - k)))
                if need > k and f.influences:
                    lines.append(f"  prim {pi} ({p.node_name}, slot {slot}): {need} influences reduced to "
                                 f"{k} (target format of slot {slot})")
                all_bones |= set(np.unique(Jq[Wq > 0]).tolist()) | set(np.unique(Jq[:, 0]).tolist())
                blocks.append((p, Jq, Wq))
            palette = sorted(int(b) for b in all_bones)
            if max(palette, default=0) >= nb:
                raise ValueError(f"bone index {max(palette)} >= target bone count {nb}")
            lut = np.zeros(max(palette, default=0) + 1, np.int64)
            for i, b in enumerate(palette):
                lut[b] = i
            face_quads, face_blend = False, None
            vbytes, idxs, posl = [], [], []
            for (pi, p, slot, J, Wt, used, sh, need), (_, Jq, Wq) in zip(chunk_members, blocks):
                p_idx = p.idx
                per = 3
                if is_face:
                    Q = tris_to_quads(p.idx)
                    if Q is not None:
                        p_idx, per, face_quads = Q.ravel(), 4, True
                    else:
                        lines.append(f"  face prim {pi}: triangles do not pair into quads (topology edited?); "
                                     f"written as a triangle face (as Kate Bishop's retro outfit)")
                    face_blend = []
                    for t in p.targets:
                        nzv = np.flatnonzero(np.abs(t).max(1) > 0.018)   # vanilla cutoff (no stored delta < 0.0186 cm)
                        face_blend.append((nzv + base, t[nzv].astype(np.float32)))
                Nn = p.nrm if p.nrm is not None else smooth_normals(p.pos, p.idx)
                sets = p.uvs
                uv0 = sets[0] if sets else np.zeros((len(p.pos), 2))
                tan = tangents(p.pos, Nn, uv0 * [1, -1], p.idx) if ({"Tangent", "Binormal"} & f.names) else None
                dom = Jq[np.arange(len(Jq)), np.argmax(Wq, 1)]
                vbytes.append(encode_vertices(f, p.pos, Nn, {"sets": sets, "tangent": tan}, p.color,
                                              lut[Jq], Wq, lut[dom] if f.influences == 0 else 0))
                if f.influences == 0 and len(np.unique(dom)) > 1:
                    lines.append(f"  prim {pi}: slot {slot} uses a RIGID format; each vertex follows its strongest bone")
                idx = p_idx + base
                idxs.append(idx)
                posl.append(p.pos)
                nt = len(p_idx) // per
                uniq = len(np.unique(p.idx))
                ctr = p.pos[np.unique(p.idx)].mean(0) if len(p.idx) else np.zeros(3)
                src_part = p.extras.get("part")
                src_rec = bytes.fromhex(src_part) if isinstance(src_part, str) and len(src_part) == 2 * 0x70 else None
                for L, tl in used:
                    # the source's own part record (flags, LOD metrics, render group) when the glTF
                    # carries it; otherwise the target's record for this slot/LOD
                    q = bytearray(src_rec if src_rec is not None else target.part_for(slot, tl))
                    struct.pack_into("<3f", q, 0x00, *ctr.astype(np.float32))
                    struct.pack_into("<III", q, 0x0C, ipos, nt, uniq)
                    struct.pack_into("<I", q, 0x28, L)
                    struct.pack_into("<Q", q, 0x40, slot)
                    if use_prefix_order:                # number prefixes on the glTF objects set the order
                        struct.pack_into("<I", q, 0x24, pi)
                    parts.append(q)
                for L, tl in sh:
                    q = bytearray(target.shadow_tpl[tl])          # keeps the shadow flags and slot
                    struct.pack_into("<3f", q, 0x00, *ctr.astype(np.float32))
                    struct.pack_into("<III", q, 0x0C, ipos, nt, uniq)
                    struct.pack_into("<I", q, 0x28, L)
                    parts.append(q)
                base += len(p.pos); ipos += len(p_idx)
                tot_v += len(p.pos); tot_t += nt
            h = bytearray(f.raw_header)
            if struct.unpack_from("<I", h, 0)[0] == 3 and not face_quads:
                struct.pack_into("<I", h, 0, 1)
            new_meshes.append(W.NewMesh(bytes(h), f.fmt_block, f.stride, b"".join(vbytes), palette,
                                        np.concatenate(idxs), parts, np.concatenate(posl),
                                        quads=face_quads, blend=face_blend))
            if is_face:
                lines.append(f"mesh {len(new_meshes) - 1}: ANIMATED FACE, {len(face_blend)} blend shapes "
                             f"({sum(len(i) for i, _ in face_blend):,} vertex moves), "
                             f"{'quads' if face_quads else 'triangles'}")
            suffix = f" (chunk {chunk_idx + 1}/{len(chunks)})" if len(chunks) > 1 else ""
            lines.append(f"mesh {len(new_meshes) - 1}: format of {fi[0]} mesh {fi[-1]}{suffix} (stride {f.stride}, "
                         f"{f.influences or 'rigid'} infl, {sorted(f.names)}) <- {len(chunk_members)} primitive(s), "
                         f"{base} verts, palette {len(palette)}, {len(parts)} parts")

    # ---- pinned blend-shape meshes, at their original mesh index -----------------
    pinned: List[W.PinnedMesh] = []
    if keep_blend_shapes:
        for mi in target.blend:
            pinned.append(W.pin_template_mesh(target.raw, n, mi))
    for mi in shadow_pin:
        pinned.append(W.pin_template_mesh(target.raw, n, mi))
    ordered: List[W.AnyMesh] = list(new_meshes)
    for pm in sorted(pinned, key=lambda x: x.index):
        ordered.insert(min(pm.index, len(ordered)), pm)
    if pinned:
        lines.append(f"kept target mesh(es) {[p.index for p in pinned]} unchanged "
                     f"(face shapes keep working)")
    if new_table is not None:
        for pm in pinned:                           # kept meshes follow the new table
            moved, newparts = [], []
            for raw_p in pm.parts:
                q = bytearray(raw_p)
                L = struct.unpack_from("<I", q, 0x28)[0]
                ob = target.bands.get(L)
                if pm.index in shadow_pin:              # target shadows: their exact bands
                    if 1 <= L <= len(target.nesh.lods):
                        struct.pack_into("<I", q, 0x28, add_entry(target.nesh.lods[L - 1]))
                    newparts.append(bytes(q))
                    continue
                if face_entry is not None:
                    fb, fe = face_entry
                    e = to_entry(fe) if fe and len(fe) == 18 else W.lod_entry(fb[0], fb[1], new_table[0])
                    nl = add_entry(e)
                    struct.pack_into("<I", q, 0x28, nl)
                    moved.append(f"{L} ({ob[0]:.0f}-{_far(ob[1])}cm) -> {nl} (the replaced face's band "
                                 f"{band_of(nl)[0]:.1f}-{_far(band_of(nl)[1])}cm)" if ob else f"{L} -> {nl}")
                elif ob is not None:
                    nl = max(range(1, len(new_table) + 1), key=lambda k: (_iou(ob, band_of(k)), -k))
                    struct.pack_into("<I", q, 0x28, nl)
                    moved.append(f"{L} ({ob[0]:.0f}-{_far(ob[1])}cm) -> {nl} ({band_of(nl)[0]:.0f}-{_far(band_of(nl)[1])}cm)")
                newparts.append(bytes(q))
            pm.parts = newparts
            if moved:
                lines.append(f"kept mesh {pm.index}: part LOD " + ", ".join(moved))
        lines.append(f"LOD table: {len(new_table)} entries (target had {len(target.nesh.lods)})")
    data = W.build(target.raw, ordered, new_table)
    rep = W.verify(data, target.raw, pinned)
    if rep["problems"]:
        raise W.NeshWriteError("; ".join(rep["problems"]))
    lines.append(f"model data: {rep['meshes']} meshes, {rep['parts']} parts, {rep['vertices']:,} vertices, "
                 f"{rep['triangles']:,} triangles, {len(data):,} bytes")
    return data, ImportReport(lines, rep["meshes"], rep["parts"], tot_v, tot_t, [p.index for p in pinned])
