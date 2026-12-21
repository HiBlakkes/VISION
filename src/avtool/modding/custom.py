"""New resources: textures from your own images and duplicated materials, under new ids.

* New ids sit far above every vanilla id (survey 2026-10-20, ~14,000 manifests: textures <= 177,443;
  materials/models/... share a counter <= 3,909,005).  Textures from 9,000,000, materials from
  9,500,000.
* A new texture copies the manifest entries (one per chunk) of a template texture of the same
  format and size, with our pixels (texture_import) and the new id.
* A new material is a byte copy of a template material whose reloc-table references are retargeted
  (texture ids live only in the reloc table, never in the body; verified on the Dustwalker jacket).
* ``retarget_refs`` rebuilds a reloc table with some external ids replaced; rebuilding with no
  change reproduces the payload byte for byte (checked on every call).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..formats.reloc import parse_refs
from . import modbuild, texture_import
from .materials import _pack_table

TEXTURE, MATERIAL = 5, 10
NEW_TEXTURE_BASE = 9_000_000
NEW_MATERIAL_BASE = 9_500_000


def retarget_refs(payload: bytes, ref_size: int, mapping: Dict[Tuple[int, int], int]) -> bytes:
    """Payload with external references (type, old id) -> new id."""
    r = parse_refs(payload, ref_size)
    if not r.valid:
        raise ValueError("reloc table did not validate")

    def table(mp):
        ext = [(e.offset, e.res_type, mp.get((e.res_type, e.res_id), e.res_id)) for e in r.external]
        others = dict(r.other)
        if r.idrefs:
            others[5] = list(r.idrefs)
        return _pack_table(list(r.counts), list(r.internal), ext, others)

    if table({}) + payload[ref_size:] != payload:
        raise ValueError("rebuilding the reloc table unchanged does not reproduce it; layout not understood")
    missing = [k for k in mapping if not any((e.res_type, e.res_id) == k for e in r.external)]
    if missing:
        raise ValueError(f"no references to {missing} in this resource")
    return table(mapping) + payload[ref_size:]


def retarget_at(payload: bytes, ref_size: int, at: Dict[int, int]) -> bytes:
    """Payload with the external reference AT body offset o set to id ``at[o]`` (one binding,
    where retarget_refs changes every reference to a given id)."""
    r = parse_refs(payload, ref_size)
    offs = {e.offset for e in r.external}
    missing = [o for o in at if o not in offs]
    if missing:
        raise ValueError(f"no reference at body offset(s) {[hex(o) for o in missing]}")
    ext = [(e.offset, e.res_type, at.get(e.offset, e.res_id)) for e in r.external]
    others = dict(r.other)
    if r.idrefs:
        others[5] = list(r.idrefs)
    if _pack_table(list(r.counts), list(r.internal), [(e.offset, e.res_type, e.res_id) for e in r.external],
                   others) + payload[ref_size:] != payload:
        raise ValueError("rebuilding the reloc table unchanged does not reproduce it; layout not understood")
    return _pack_table(list(r.counts), list(r.internal), ext, others) + payload[ref_size:]


def _entries(manifest, res_type: int, res_id: int):
    return [(i, l) for i, l in zip(manifest.ids, manifest.locs) if i.res_type == res_type and i.res_id == res_id]


def retag(ident, loc, res_type: int, new_id: int):
    """Make copied entries a resource of their own.  In every vanilla entry (768/768 checked)
    Location.key = chunk << 32 | type << 24 | id, so the key must follow the id.  Identification
    .name_hash is a per-(resource, chunk) 64-bit tag that is identical across DRMs, unique except
    for resources with identical bytes, and not a common hash of the bytes (fnv/xxh/city/murmur/
    md5/crc64 tried); replacing a vanilla resource's bytes under its old tag works in-game, so the
    tag is an identity, and a new resource gets a unique one (copying the template's tag gave the
    game two different resources with the same identity -> crash at load)."""
    from ..archive.names import fnv1a64
    if not 0 < new_id < (1 << 24):
        raise ValueError(f"id {new_id} does not fit the 24-bit id field of Location.key")
    chunk = loc.key >> 32
    loc.key = (chunk << 32) | (res_type << 24) | new_id
    ident.res_id = new_id
    ident.name_hash = fnv1a64(f"avtool:{res_type}:{new_id}:{chunk}:{ident.locale}")


@dataclass
class NewResources:
    """Manifest entries and payloads to add to one Override."""
    entries: list = field(default_factory=list)          # (Identification, Location) copies
    replacements: List[modbuild.Replacement] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)
    next_texture: int = NEW_TEXTURE_BASE
    next_material: int = NEW_MATERIAL_BASE

    def _check_unique(self, manifest) -> None:
        """New entries must not reuse an id, key or identity tag of the manifest they came from."""
        keys = {(i.res_type, i.res_id) for i in manifest.ids}
        tags = {i.name_hash for i in manifest.ids}
        for i, l in self.entries:
            if (i.res_type, i.res_id) in keys:
                raise ValueError(f"new {i.type_name} id {i.res_id} already exists in {getattr(manifest, 'name', 'the manifest')}")
            if i.name_hash in tags:
                raise ValueError(f"new {i.type_name} {i.res_id}: identity tag collides with an existing entry")
            if l.key & 0xFFFFFFFF != (i.res_type << 24) | i.res_id:
                raise ValueError(f"new {i.type_name} {i.res_id}: location key not retagged")

    def add_texture(self, template_asset, template_manifest, image: Path, new_id: Optional[int] = None) -> int:
        """New texture from ``image`` with the format/size/layout of ``template_asset``."""
        tid = new_id or self.next_texture
        self.next_texture = max(self.next_texture, tid + 1)
        plan = texture_import.plan_texture(template_asset, image)
        src = _entries(template_manifest, TEXTURE, template_asset.res_id)
        if sorted(l.chunk for _, l in src) != sorted(plan.chunks):
            raise ValueError(f"texture {template_asset.res_id}: manifest chunks do not match its parts")
        for i, l in src:
            i2, l2 = copy.copy(i), copy.copy(l)
            retag(i2, l2, TEXTURE, tid)
            self.entries.append((i2, l2))
            self.replacements.append(modbuild.Replacement(TEXTURE, tid, plan.chunks[l.chunk], l.chunk,
                                                          f"new texture chunk {l.chunk}"))
        self._check_unique(template_manifest)
        self.lines.append(f"new texture {tid}: {plan.info.split(': ', 1)[1]} (layout of {template_asset.res_id})")
        return tid

    def add_material(self, fs, template_manifest, owner: str, template_id: int,
                     textures: Dict, new_id: Optional[int] = None, params: Optional[Dict[str, list]] = None,
                     redirect: Optional[Dict[int, int]] = None) -> int:
        """Duplicate material ``template_id``.  ``textures``: old texture id -> new id (every binding of
        that texture), or slot name (material_info, e.g. ``layer2.base_color``) -> new id (that
        slot only).  ``params``: parameter name or ``[pass<k>.]c<e>.<xyzw>`` -> values."""
        from ..archive.vfs import ResourceRef
        mid = new_id or self.next_material
        self.next_material = max(self.next_material, mid + 1)
        ks = [k for k, i in enumerate(template_manifest.ids) if i.res_type == MATERIAL and i.res_id == template_id]
        if len(ks) != 1:
            raise ValueError(f"material {template_id}: {len(ks)} manifest entries")
        k = ks[0]
        ident, loc = template_manifest.ids[k], template_manifest.locs[k]
        payload = fs.read_resource(ResourceRef(template_manifest, k, owner))
        by_id = {int(a): b for a, b in textures.items() if isinstance(a, int) or str(a).isdigit()}
        if redirect:          # texture redirects of the mod, applied where this material uses them
            used = {e.res_id for e in parse_refs(payload, ident.ref_size).externals_of(TEXTURE)}
            for a, b in redirect.items():
                if a in used and a not in by_id:
                    by_id[a] = b
        by_name = {a: b for a, b in textures.items() if not (isinstance(a, int) or str(a).isdigit())}
        new = retarget_refs(payload, ident.ref_size, {(TEXTURE, a): b for a, b in by_id.items()}) if by_id else payload
        notes = [f"{a}->{b}" for a, b in by_id.items()]
        if by_name or params:
            from . import material_info as MI
            from ..formats.material import parse_material
            assets = {(a.res_type, a.res_id): a for a in fs.assets(template_manifest, owner)}
            sh = lambda sid: assets[(9, sid)].parts[0].load() if (9, sid) in assets else None
            mat = parse_material(template_id, payload, ident.ref_size)
            from .workspace import Workspace
            fmt = lambda t: Workspace.texture_info(assets[(TEXTURE, t)])["format"] if (TEXTURE, t) in assets else ""
            infos = MI.describe(mat, sh, fmt)        # same names as material-info and the Workshop
            at = {}
            for nm, tid in by_name.items():
                hits = MI.slot_bindings(infos, nm)
                if not hits:
                    raise ValueError(f"material {template_id} has no texture slot named '{nm}' (see avtool material-info)")
                for _p, off, _old in hits:
                    at[off] = tid
                notes.append(f"{nm}->{tid} ({len(hits)} binding(s))")
            # The same template texture is often bound again in the material's other passes (depth, shadow,
            # menu/low-detail) under other slot names ("unused.color", ...).  Those passes would otherwise keep
            # sampling the template outfit's own UV-mapped maps on the new model: give them the new texture too.
            swap: Dict[int, set] = {}
            for nm, tid in by_name.items():
                for _p, _off, old in MI.slot_bindings(infos, nm):
                    if old:
                        swap.setdefault(old, set()).add(tid)
            extra = 0
            for pi in infos:
                for sl in pi.slots:
                    if sl.binding_offset in at or not sl.texture_id or len(swap.get(sl.texture_id, ())) != 1:
                        continue
                    at[sl.binding_offset] = next(iter(swap[sl.texture_id]))
                    extra += 1
            if extra:
                notes.append(f"{extra} binding(s) in other passes follow the same textures")
            if at:
                new = retarget_at(new, ident.ref_size, at)
            if params:
                new, pl = MI.set_params(new, ident.ref_size, mat, infos, params)
                notes += [f"{k}={v}" for k, v in params.items()]
        from .materials import compress_like
        vanilla_blob = fs.sets[loc.archive].read(loc.part, loc.sub, loc.offset, loc.size)
        i2, l2 = copy.copy(ident), copy.copy(loc)
        retag(i2, l2, MATERIAL, mid)
        self.entries.append((i2, l2))
        self.replacements.append(modbuild.Replacement(MATERIAL, mid, new, loc.chunk, f"new material (copy of {template_id})",
                                                      blob=compress_like(new, ident.ref_size, vanilla_blob)))
        self._check_unique(template_manifest)
        self.lines.append(f"new material {mid}: copy of {template_id}" + (": " + ", ".join(notes) if notes else ""))
        return mid
