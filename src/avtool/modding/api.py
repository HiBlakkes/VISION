"""High-level import: glTF -> replacement model data -> mod archive overriding a vanilla DRM."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..archive.vfs import GameFS
from ..formats.model import MODEL, ModelHeader, is_model_header
from . import gltf_in, mesh_import, modbuild

log = logging.getLogger(__name__)


@dataclass
class ImportResult:
    tiger: Path
    nfo: Path
    model_data: Path
    lines: List[str]


ALIASES: Dict[str, str] = {}     # new DRM name (a new outfit's mesh) -> the shipped DRM it starts from


def _bare(drm: str) -> str:
    return drm.split("\\")[-1].lower().removesuffix(".drm")


def parse_drm_hash(drm: str) -> int:
    import re
    from ..archive.names import fnv1a64, tiger_path
    d = drm.replace("/", "\\")
    bare = d.split("\\")[-1].removesuffix(".drm")
    if re.fullmatch(r"[0-9a-fA-F]{16}", bare):
        return int(bare, 16)
    return fnv1a64(tiger_path(drm))


def vanilla_entry(fs: GameFS, drm: str):
    """The DRM as the shipped sets provide it (mods ignored), so a rebuild never stacks on itself.
    A new outfit's mesh DRM resolves to the DRM it is copied from (``ALIASES``)."""
    drm = ALIASES.get(_bare(drm), drm)
    h = parse_drm_hash(drm)
    for s in fs.search_order():
        if s.dlcindex >= modbuild.FIRST_MOD_DLCINDEX:
            continue
        for r in s.rows_for_hash(h):
            e = fs.resolve(h, only_set=s.label)
            if e is not None:
                return e
    if getattr(fs, "keys", True) is None and not any(s.dlcindex < modbuild.FIRST_MOD_DLCINDEX for s in fs.search_order()):
        from ..archive.vfs import NO_KEYS_HELP
        raise FileNotFoundError(NO_KEYS_HELP)
    raise FileNotFoundError(f"{drm} not found in the shipped archives")


# the mods VISION builds itself: a rebuild must never stack on its own previous output
MERGED_LABELS = ("avtool_outfit_info", "_mod.avtool_outfit_info", "avtool_weapons", "_mod.avtool_weapons")


def active_entry(fs: GameFS, drm: str, exclude_labels=MERGED_LABELS):
    """The winning active entry for DRM across mounted archives, skipping any specified sets
    (e.g. avtool_outfit_info itself so a rebuild never stacks on itself), or falling back to vanilla."""
    bare_name = _bare(drm)
    drm_resolved = ALIASES.get(bare_name, drm)
    h = parse_drm_hash(drm_resolved)
    for s in fs.search_order():
        if s.label in exclude_labels or s.label.removeprefix("_mod.") in exclude_labels:
            continue
        for r in s.rows_for_hash(h):
            e = fs.resolve(h, only_set=s.label)
            if e is not None:
                return e
    try:
        return vanilla_entry(fs, drm)
    except FileNotFoundError as x:
        e = mod_fallback_entry(fs, drm, exclude_labels)
        if e is None:
            raise x
        return e


def mod_fallback_entry(fs: GameFS, drm: str, exclude_labels=()):
    """A DRM that no shipped set has, from an enabled mod archive -- e.g. Spider-Man's puppets and outfit icons,
    which exist only in the ps4_spiderman mod.  Works on a GameFS opened without mods (the Mod Manager, CLI pack);
    never returns the mod being built or installed (``fs.fallback_skip``, a set of mod names) or excluded sets."""
    if not hasattr(fs, "fallback_mod_sets"):
        return None
    h = parse_drm_hash(ALIASES.get(_bare(drm), drm))
    skip = {f"_mod.{n}" for n in (getattr(fs, "fallback_skip", None) or ())} | set(exclude_labels) | \
           {f"_mod.{x}" for x in exclude_labels}
    for s in fs.fallback_mod_sets() + [s for s in fs.search_order() if s.dlcindex >= modbuild.FIRST_MOD_DLCINDEX]:
        if s.label in skip or s.label.removeprefix("_mod.") in skip:
            continue
        if s.rows_for_hash(h):
            e = fs.resolve(h, only_set=s.label)
            if e is not None:
                log.info("%s: not in the shipped archives; read from mod %s", drm, s.label)
                return e
    return None


def find_model(fs: GameFS, manifest, owner: str, model_id: Optional[int] = None):
    """(model-data asset, number of material slots, header id) of the target DRM.
    The header's material list is left on ``find_model.material_ids``."""
    assets = fs.assets(manifest, owner)
    sib = {(a.res_type, a.res_id): a for a in assets}
    data = [a for a in assets if a.res_type == MODEL and not is_model_header(a)]
    if model_id is not None:
        data = [a for a in data if a.res_id == model_id]
    if not data:
        raise ValueError(f"{owner}: no model data" + (f" with id {model_id}" if model_id else ""))
    if len(data) > 1:
        sizes = ", ".join(f"{a.res_id} ({a.parts[0].size:,} B)" for a in data)
        raise ValueError(f"{owner} holds several models ({sizes}); pick one with --model-id")
    a = data[0]
    n_slots, hid = None, None
    find_model.material_ids = None
    for (rt, rid), h in sib.items():
        if rt == MODEL and h is not a and is_model_header(h):
            mh = ModelHeader.parse(rid, h.parts[0].load(), h.parts[0].ref_size)
            if mh.model_data_id == a.res_id:
                n_slots, hid = len(mh.material_ids), rid
                find_model.material_ids = list(mh.material_ids)
    return a, n_slots, hid


_INDEX_VERSION = 1
_IDX = None            # (keys uint64 [res_type << 32 | res_id], owner uint16 [index into names], names [outfit drm])


def _index_cache_file() -> str:
    import os
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "avtool")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "resource_index.pkl")


def _index_signature(fs: GameFS):
    """Identifies the shipped archives the index was built from (mods are not part of it)."""
    sig = [_INDEX_VERSION]
    for s in fs.search_order():
        if s.dlcindex >= modbuild.FIRST_MOD_DLCINDEX:
            continue
        try:
            st = s.main_file.stat()
            sig.append((s.label, int(st.st_size), int(st.st_mtime)))
        except OSError:
            sig.append((s.label, 0, 0))
    return tuple(sig)


def resource_index(fs: GameFS):
    """Which outfit DRM holds which resource.  Building it decrypts every outfit manifest (~15 s), so it is saved
    next to the user's app data and reused until the game files change."""
    global _IDX
    if _IDX is not None:
        return _IDX
    import pickle
    import numpy as np
    from .workspace import drm_names
    sig = _index_signature(fs)
    path = _index_cache_file()
    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
        if d.get("sig") == sig:
            _IDX = (d["keys"], d["owner"], d["names"])
            return _IDX
    except Exception:
        pass
    names, keys, owner = [], [], []
    for dn in drm_names(fs):
        try:
            m = fs.manifest(vanilla_entry(fs, dn))
        except Exception:
            continue
        k = np.fromiter(((int(i.res_type) << 32) | (int(i.res_id) & 0xFFFFFFFF) for i in m.ids), np.uint64, len(m.ids))
        keys.append(k)
        owner.append(np.full(len(k), len(names), np.uint16))
        names.append(dn)
    k_all = np.concatenate(keys) if keys else np.zeros(0, np.uint64)
    o_all = np.concatenate(owner) if owner else np.zeros(0, np.uint16)
    _IDX = (k_all, o_all, names)
    try:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"sig": sig, "keys": k_all, "owner": o_all, "names": names}, f, protocol=pickle.HIGHEST_PROTOCOL)
        import os
        os.replace(tmp, path)
    except Exception as e:
        log.warning("could not save the resource index: %s", e)
    return _IDX


def find_resources(fs: GameFS, res_type: int, ids: List[int]) -> Dict[str, List[int]]:
    """{outfit drm: [ids]} for resources of one type (texture, shader library, material, ...) found in any
    outfit of the game; the outfits holding the most of the wanted ones are taken first."""
    import numpy as np
    keys, owner, names = resource_index(fs)
    want = [(int(res_type) << 32) | (int(i) & 0xFFFFFFFF) for i in ids]
    if not want or not len(keys):
        return {}
    mask = np.isin(keys, np.array(want, np.uint64))
    cand: Dict[int, set] = {}
    for kk, oo in zip(keys[mask].tolist(), owner[mask].tolist()):
        cand.setdefault(oo, set()).add(kk)
    left, out = set(want), {}
    while left:
        best = max(cand, key=lambda o: (len(cand[o] & left), -o), default=None)
        if best is None or not cand[best] & left:
            break
        got = cand[best] & left
        out[names[best]] = sorted(k & 0xFFFFFFFF for k in got)
        left -= got
    return out


def find_materials(fs: GameFS, mids: List[int]) -> Dict[str, List[int]]:
    """{outfit drm: [material ids]} for materials found in any outfit of the game."""
    return find_resources(fs, 10, mids)


def warm_resource_index(fs: GameFS) -> None:
    """Build / load the index (call from a background thread at start-up so the first lookup is instant)."""
    try:
        resource_index(fs)
    except Exception as e:
        log.warning("resource index not built: %s", e)


def plan_materials(fs: GameFS, scene, target_manifest, material_ids: List[int], sources: List[str],
                   keep_face: bool, lines: List[str], exclude_labels=MERGED_LABELS):
    """Materials the glTF uses that the target lacks: find them in the source DRMs, give them new
    slots after the target's, and collect the manifest entries (material + textures + shader
    libraries) to copy into the target.  Returns (extra_mat_slots, extra_entries, missing)."""
    import copy
    from . import materials as MT
    need = []
    for p in scene.prims:
        if p.mat_id is None or p.extras.get("shadow") or (keep_face and p.extras.get("blend_shapes")):
            continue
        if p.mat_id not in material_ids and p.mat_id not in need:
            need.append(p.mat_id)
    if not need:
        return {}, [], []
    have = {(i.res_type, i.res_id) for i in target_manifest.ids}
    extra_slots, entries, found = {}, [], set()
    for drm in dict.fromkeys(sources):
        try:
            se = active_entry(fs, drm, exclude_labels)
        except FileNotFoundError:
            lines.append(f"material source {drm}: not found"); continue
        sm = fs.manifest(se)
        want = [m for m in need if m not in found and any(i.res_type == MT.MATERIAL and i.res_id == m for i in sm.ids)]
        if not want:
            continue
        idx, counts, _miss = MT.dependency_entries(fs, sm, se.name, want, have)
        for k in idx:
            key = (sm.ids[k].res_type, sm.ids[k].res_id, sm.locs[k].key, sm.locs[k].sub_part)
            entries.append((copy.copy(sm.ids[k]), copy.copy(sm.locs[k])))
            have.add((sm.ids[k].res_type, sm.ids[k].res_id))
        found |= set(want)
        lines.append(f"materials from {se.name.split(chr(92))[-1]}: {want} (+ {len(idx)} manifest entries: "
                     f"{', '.join(f'{v} x type {t}' for t, v in sorted(counts.items()))})")
    missing = [m for m in need if m not in found]
    if missing:                                  # not in the named sources: look through every outfit
        for drm, mids in find_materials(fs, missing).items():
            se = active_entry(fs, drm, exclude_labels)
            sm = fs.manifest(se)
            idx, counts, _miss = MT.dependency_entries(fs, sm, se.name, mids, have)
            for k in idx:
                entries.append((copy.copy(sm.ids[k]), copy.copy(sm.locs[k])))
                have.add((sm.ids[k].res_type, sm.ids[k].res_id))
            found |= set(mids)
            sources = list(sources) + [drm]
            lines.append(f"materials found in {drm}: {mids} (+ {len(idx)} manifest entries)")
        missing = [m for m in need if m not in found]
    for k, m in enumerate([m for m in need if m in found]):
        extra_slots[m] = len(material_ids) + k
    if missing:
        lines.append(f"materials not found in any source DRM (kept by slot number): {missing}; "
                     f"pass --materials-from <drm>")
    return extra_slots, entries, missing


def import_model(game_dir: Path, glb, target_drm: str, mod_name: str, out_dir: Path,
                 package: Optional[int] = None, slot_map: Optional[Dict[int, int]] = None,
                 model_id: Optional[int] = None, keep_blend_shapes: bool = True, shadows: bool = True,
                 use_skeleton: bool = True, fs: Optional[GameFS] = None,
                 exclude_materials: Optional[set] = None, materials_from: Optional[List[str]] = None,
                 bring_materials: bool = True) -> ImportResult:
    fs = fs or GameFS(game_dir, include_mods=True)
    lines: List[str] = []
    e = active_entry(fs, target_drm)
    m = fs.manifest(e)
    asset, n_slots, hid = find_model(fs, m, e.name, model_id)
    material_ids = find_model.material_ids
    part = asset.parts[0]
    if part.ref_size:
        raise NotImplementedError(f"model data {asset.res_id} has a {part.ref_size}-byte reloc table; not seen before")
    raw = part.load()
    target = mesh_import.Target(raw, n_slots)
    lines.append(f"target: {e.name} ({e.set.label}); model data {asset.res_id}, header {hid}, "
                 f"{n_slots} material slots, {len(target.nesh.meshes)} meshes, {len(target.nesh.bone_ids)} bones, "
                 f"LODs {target.lods}, shadow LODs {target.shadow_lods}, blend-shape meshes {target.blend}")
    gid_map = None
    if use_skeleton:
        from ..archive.skeletons import SkeletonResolver
        try:
            skel, info = SkeletonResolver(fs).for_model(target.nesh, e.name)
        except Exception as x:          # a skeleton problem must not block the import
            skel, info = None, {"reason": str(x)}
        if skel is not None:
            gid_map = {int(g): i for i, g in enumerate(skel.global_ids) if int(g) >= 0}
            lines.append(f"target skeleton: {skel.n} bones from {skel.source} (joints are matched by global bone id)")
        else:
            lines.append(f"target skeleton: none ({info.get('reason')}); joints matched by bone index only")
    glbs = [glb] if isinstance(glb, (str, Path)) else list(glb)
    scene = gltf_in.merge([gltf_in.load(str(g)) for g in glbs])
    if exclude_materials:
        n0 = len(scene.prims)
        scene.prims = [p for p in scene.prims if p.mat_id not in exclude_materials]
        lines.append(f"excluded {n0 - len(scene.prims)} primitive(s) with material(s) {sorted(exclude_materials)}")
    lines.append(f"glTF: {len(glbs)} file(s), {len(scene.prims)} primitives, {len(scene.skins)} skin(s), materials "
                 f"{sorted({p.slot for p in scene.prims})}")
    extra_slots, extra_entries = {}, []
    if bring_materials and material_ids is not None:
        extra_slots, extra_entries, _missing = plan_materials(
            fs, scene, m, material_ids, list(scene.source_drms) + list(materials_from or []),
            keep_blend_shapes and bool(target.blend), lines)
    data, rep = mesh_import.build_model_data(scene, target, gid_map, slot_map, keep_blend_shapes, shadows,
                                             material_ids=material_ids, extra_mat_slots=extra_slots,
                                             source_fmts=source_formats(fs, scene.source_drms) if extra_slots else None)
    lines += rep.lines
    replacements = [modbuild.Replacement(MODEL, asset.res_id, data, 0, "(model data)")]
    if extra_slots:
        replacements.append(header_replacement(fs, m, e.name, hid, sorted(extra_slots, key=extra_slots.get)))
        lines.append(f"model header {hid}: material list {len(material_ids)} -> {len(material_ids) + len(extra_slots)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"{asset.res_id}.mamodeldata"
    md.write_bytes(data)
    pkg = package or modbuild.pick_package(Path(game_dir), mod_name)
    ov = modbuild.Override(target_drm, m, replacements, extra_entries)
    tiger, nfo, blines = modbuild.build([ov], mod_name, out_dir, pkg, Path(game_dir))
    lines += blines
    problems = modbuild.lint(tiger, [target_drm])
    if problems:
        raise RuntimeError("mod archive failed its self-check: " + "; ".join(problems))
    lines.append("self-check: archive re-read OK, manifest parses, replaced resource decompresses to the right size")
    (out_dir / "import_report.json").write_text(json.dumps({"target": e.name, "model_data_id": asset.res_id,
                                                            "package": pkg, "lines": lines}, indent=1))
    return ImportResult(tiger, nfo, md, lines)


def header_replacement(fs: GameFS, manifest, owner: str, header_id: int, extra_ids: List[int],
                       retarget: Optional[Dict[int, int]] = None):
    """Replacement for the target's model header with ``extra_ids`` appended to its materials and
    material ids ``retarget`` (old -> new, e.g. a duplicated material) swapped, compressed with the
    vanilla block layout (reloc table block, then body block)."""
    from ..archive.vfs import ResourceRef
    from ..formats.reloc import COUNTS, table_size
    from . import materials as MT
    k = next(k for k, i in enumerate(manifest.ids) if i.res_type == MODEL and i.res_id == header_id)
    ident, loc = manifest.ids[k], manifest.locs[k]
    payload = fs.read_resource(ResourceRef(manifest, k, owner))
    if MT.extend_header(payload, ident.ref_size, []) != payload:
        raise ValueError(f"model header {header_id}: rebuilding it unchanged does not reproduce the vanilla bytes; refusing")
    new = MT.extend_header(payload, ident.ref_size, extra_ids)
    ref_new = table_size(COUNTS.unpack_from(new, 0))
    if retarget:
        from .custom import retarget_refs
        new = retarget_refs(new, ref_new, {(MT.MATERIAL, a): b for a, b in retarget.items()})
    vanilla_blob = fs.sets[loc.archive].read(loc.part, loc.sub, loc.offset, loc.size)
    blob = MT.compress_like(new, ref_new, vanilla_blob)
    return modbuild.Replacement(MODEL, header_id, new, 0, "(model header, materials added)", ref_size=ref_new, blob=blob)


def source_formats(fs: GameFS, drms: List[str]) -> Dict[str, list]:
    """{source DRM name: [Fmt per mesh]} of the model data in each source DRM (exact names as
    recorded in the glTF)."""
    out = {}
    for drm in dict.fromkeys(drms):
        try:
            se = vanilla_entry(fs, drm)
            a, _n, _h = find_model(fs, fs.manifest(se), se.name)
            out[drm] = mesh_import.model_formats(a.parts[0].load())
        except Exception as x:
            log.warning("source formats of %s unavailable: %s", drm, x)
    return out


def material_parts(fs: GameFS, drms: List[str], exclude_labels=MERGED_LABELS) -> Dict[int, dict]:
    """material id -> {drm, mesh, part (0x70 record hex), face} from the models of ``drms``
    (first DRM wins; a non-shadow LOD-1 part preferred).  Recovers, for a glTF edited in Blender
    (which drops avtool's per-piece labels), the part record and source vertex layout of a piece
    from the game model that uses the same material."""
    from ..formats.model import Nesh
    out: Dict[int, dict] = {}
    for drm in dict.fromkeys(d for d in drms if d):
        try:
            se = active_entry(fs, drm, exclude_labels)
            a, _n, _h = find_model(fs, fs.manifest(se), se.name)
            mats = find_model.material_ids or []
            n = Nesh.parse(a.parts[0].load())
        except Exception as x:
            log.warning("material parts of %s unavailable: %s", drm, x)
            continue
        best: Dict[int, tuple] = {}
        for mi, me in enumerate(n.meshes):
            for p in me.parts:
                if p.material_slot >= len(mats):
                    continue
                mid = mats[p.material_slot]
                score = (p.is_shadow, abs(p.lod - 1))
                if mid not in best or score < best[mid][0]:
                    best[mid] = (score, mi, p, me.has_blend_shapes)
        for mid, (_s, mi, p, face) in best.items():
            out.setdefault(mid, {"drm": se.name, "mesh": mi, "part": bytes(p.raw).hex(), "face": face})
    return out
