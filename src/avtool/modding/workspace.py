"""Data behind the Mod Workshop GUI (no Qt here): what an outfit holds, material views, thumbnails."""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from ..archive.vfs import GameFS
from ..formats.material import parse_material
from ..formats.model import ModelHeader, Nesh, is_model_header
from ..formats.texture import TextureHeader, dds_bytes, mip_bytes
from . import api, material_info as MI


@dataclass
class PartRow:
    mesh: int
    part: int
    lod: int
    slot: int
    material: Optional[int]
    primitives: int
    shadow: bool
    face: bool


@dataclass
class Outfit:
    drm: str
    owner: str
    model_data_id: int
    header_id: Optional[int]
    materials: List[int]                       # header material list (index = slot)
    parts: List[PartRow] = field(default_factory=list)
    textures: Dict[int, dict] = field(default_factory=dict)       # id -> {format, size, drm}
    all_materials: Dict[int, str] = field(default_factory=dict)   # material id -> DRM it is in
    from_build: bool = False                   # read from the mod's built archive (model replaced)


class Workspace:
    """Caches DRM contents for the GUI; everything reads the shipped archives (mods ignored)."""

    def __init__(self, fs: GameFS):
        self.fs = fs
        self._assets: Dict[str, Tuple[object, object, Dict]] = {}

    def assets(self, drm: str):
        if drm not in self._assets:
            e = api.active_entry(self.fs, drm)
            m = self.fs.manifest(e)
            self._assets[drm] = (e, m, {(a.res_type, a.res_id): a for a in self.fs.assets(m, e.name)})
        return self._assets[drm]

    def find(self, drms: List[str], res_type: int, res_id: int):
        for d in drms:
            try:
                _e, _m, A = self.assets(d)
            except FileNotFoundError:
                continue
            if (res_type, res_id) in A:
                return A[(res_type, res_id)], d
        # not in these outfits: any outfit of the game (a material or texture borrowed from another one)
        if res_type in (5, 9, 10):
            for d in api.find_resources(self.fs, res_type, [res_id]):
                try:
                    _e, _m, A = self.assets(d)
                except FileNotFoundError:
                    continue
                if (res_type, res_id) in A:
                    return A[(res_type, res_id)], d
        return None, None

    def texture_info_of(self, drms: List[str], tex_id: int) -> dict:
        a, d = self.find(drms, 5, tex_id)
        if a is None:
            return {}
        info = self.texture_info(a)
        if d not in drms:
            info["from"] = d
        return info

    # ------------------------------------------------------------------ outfit
    def outfit(self, drm: str, search: List[str] = ()) -> Outfit:
        e, m, A = self.assets(drm)
        asset, n_slots, hid = api.find_model(self.fs, m, e.name)
        mats = list(api.find_model.material_ids or [])
        o = Outfit(drm, e.name, asset.res_id, hid, mats)
        n = Nesh.parse(asset.parts[0].load())
        for mi, me in enumerate(n.meshes):
            for pi, p in enumerate(me.parts):
                o.parts.append(PartRow(mi, pi, p.lod, p.material_slot,
                                       mats[p.material_slot] if p.material_slot < len(mats) else None,
                                       p.num_triangles, p.is_shadow, me.has_blend_shapes))
        for d in [drm] + list(search):
            try:
                _e, _m, AA = self.assets(d)
            except FileNotFoundError:
                continue
            for (t, i), a in AA.items():
                if t == 5 and i not in o.textures:
                    o.textures[i] = dict(self.texture_info(a), drm=d)
                elif t == 10 and i not in o.all_materials:
                    o.all_materials[i] = d
        return o

    def outfit_from_build(self, tiger, drm: str, search: List[str] = ()) -> Optional[Outfit]:
        """The outfit as the mod's built archive has it (model header + model data), or None if
        the build does not replace its model."""
        from pathlib import Path
        from ..archive.tiger import TigerSet
        from ..archive import cdrm
        from ..archive.drm import Manifest
        from ..archive.names import fnv1a64, tiger_path
        from ..formats.reloc import parse_refs
        tiger = Path(tiger)
        if not tiger.is_file():
            return None
        s = TigerSet(Path(str(tiger)[:-6] + ".nfo"), None)
        try:
            h = fnv1a64(tiger_path(drm))
            rows = [r for r in range(len(s.records)) if int(s.records["hash"][r]) == h]
            if not rows:
                return None
            m = Manifest.parse(cdrm.maybe_decompress(s.read_record(rows[0])))
            def read(i, l):
                if l.archive == s.dlcindex:
                    return cdrm.maybe_decompress(s.read(l.part, l.sub, l.offset, l.size))
                return cdrm.maybe_decompress(self.fs.sets[l.archive].read(l.part, l.sub, l.offset, l.size))
            data = hdr = None
            for i, l in zip(m.ids, m.locs):
                if i.res_type == 12 and l.archive == s.dlcindex:
                    d = read(i, l)
                    if d[:4] == b"Nesh":
                        data = (i.res_id, d)
                    elif i.ref_size:
                        hdr = (i.res_id, d, i.ref_size)
            if data is None:
                return None
            if hdr is None:          # header not replaced: the vanilla one
                for i, l in zip(m.ids, m.locs):
                    if i.res_type == 12 and i.ref_size and l.archive != s.dlcindex:
                        hdr = (i.res_id, read(i, l), i.ref_size)
            mats = [e.res_id for e in sorted(parse_refs(hdr[1], hdr[2]).externals_of(10), key=lambda e: e.offset)] if hdr else []
        finally:
            s.close()
        base = self.outfit(drm, search)
        o = Outfit(drm, base.owner, data[0], hdr[0] if hdr else None, mats, [], base.textures, base.all_materials)
        o.from_build = True
        n = Nesh.parse(data[1])
        for mi, me in enumerate(n.meshes):
            for pi, p in enumerate(me.parts):
                o.parts.append(PartRow(mi, pi, p.lod, p.material_slot,
                                       mats[p.material_slot] if p.material_slot < len(mats) else None,
                                       p.num_triangles, p.is_shadow, me.has_blend_shapes))
        return o

    @staticmethod
    def texture_info(a) -> dict:
        try:
            c0 = next(p for p in a.parts if p.chunk == 0).load()
            h = TextureHeader.parse(c0[:0x28])
            return {"format": h.format_name, "size": f"{h.width}x{h.height}", "width": h.width}
        except Exception:
            return {"format": "?", "size": "?", "width": 0}

    # ------------------------------------------------------------------ material
    def material(self, drms: List[str], mat_id: int):
        """(Material, [PassInfo], dict) for material ``mat_id`` found in ``drms``."""
        a, d = self.find(drms, 10, mat_id)            # (falls back to every outfit of the game)
        if a is None:
            raise KeyError(f"material {mat_id} not found in {drms} or any other outfit")
        _e, _m, A = self.assets(d)
        pt = a.parts[0]
        mat = parse_material(mat_id, pt.load(), pt.ref_size)
        sh = lambda sid: A[(9, sid)].parts[0].load() if (9, sid) in A else None
        fmt = lambda t: self.texture_info(A[(5, t)])["format"] if (5, t) in A else \
            self.texture_info_of(drms + [d], t).get("format", "")
        infos = MI.describe(mat, sh, fmt)
        return mat, infos, d

    # ------------------------------------------------------------------ thumbnails
    def thumbnail(self, drms: List[str], tex_id: int, max_px: int = 128):
        """Small PIL image from the mips stored in chunk 0 (no large chunks are read)."""
        from PIL import Image
        a, _d = self.find(drms, 5, tex_id)
        if a is None:
            return None
        c0 = next(p for p in a.parts if p.chunk == 0).load()
        h = TextureHeader.parse(c0[:0x28])
        if h.faces != 1:
            return None
        tail = c0[len(c0) - h.c0_bytes:] if h.c0_bytes else b""
        sizes = []
        try:
            for k in range(h.mips):
                w, hh = max(h.width >> k, 1), max(h.height >> k, 1)
                sizes.append((k, w, hh, mip_bytes(h.dxgi, w, hh)))
        except NotImplementedError:
            return None
        # the tail holds the smallest mips (end of the chain); find where each starts in it
        end = len(tail)
        pos = {}
        for k, w, hh, n in reversed(sizes):
            if end - n < 0:
                break
            pos[k] = (end - n, w, hh, n)
            end -= n
        cand = [k for k in pos if max(pos[k][1], pos[k][2]) <= max_px] or sorted(pos)[-1:]
        if not cand:
            return None
        k = min(cand)
        o, w, hh, n = pos[k]
        from ..formats.texture import TextureVariant, DECODE_AS, DXGI_BLOCK, DXGI_PLAIN
        data = tail[o:o + n]
        d = h.dxgi
        try:
            if d in DXGI_PLAIN:
                name = DXGI_PLAIN[d][0]
                if name == "R8":
                    return Image.frombytes("L", (w, hh), data).convert("RGB")
                if name.startswith("B8G8R8A8"):
                    return Image.frombytes("RGBA", (w, hh), data, "raw", "BGRA")
                if name.startswith("R8G8B8A8"):
                    return Image.frombytes("RGBA", (w, hh), data)
                return None
            bw, bh = max((w + 3) // 4, 1) * 4, max((hh + 3) // 4, 1) * 4
            im = Image.open(io.BytesIO(dds_bytes(bw, bh, DECODE_AS.get(d, d), data)))
            im.load()
            return im.crop((0, 0, w, hh)).convert("RGBA")
        except Exception:
            return None


def drm_names(fs: GameFS, prefix: str = "charactermesh__") -> List[str]:
    """Outfit DRM names known to the game's name list (and avtool's recovered names)."""
    out = set()
    for n in fs.names.names.values():
        n = n.strip().split("\\")[-1]
        if n.startswith(prefix or "") and n.endswith(".drm"):
            out.add(n[:-4])
    return sorted(out)
