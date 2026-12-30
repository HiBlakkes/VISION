"""Mod packager: one mod folder (``mod.json`` + your files) -> one mod archive.

    {
      "name": "my_widow_mod",                       # lower-case letters, digits, _
      "targets": {
        "<outfit DRM name>": {
          "search": ["<other DRM>", ...],           # where to look for templates (optional)
          "model": {"glb": "body.glb", "also": ["jacket.glb"], "keep_face": true,
                    "exclude_materials": [2661071], "shadows": "generate"},
          "face_edit": "face.glb"  |  "face_replace": "face.glb",
          "new_textures": [{"name": "jacket_albedo", "file": "jacket.png", "like": 94938}],
          "new_materials": [{"name": "jacket_mat", "copy_of": 2904872,
                             "textures": {"layer2.base_color": "jacket_albedo", "87002": 85135},
                             "params": {"layer2.base_color.tint": [1, 0.2, 0.2]}}],
          "materials": {"2904872": "jacket_mat"},   # model-header material swaps (old id -> new)
          "add_materials": ["jacket_mat"],          # extra model-header slots (if no model import uses them)
          "part_slots": {"3:0": "jacket_mat", "5:2": 4}, # one mesh part -> a material (slot added if needed) or slot
          "replace": [{"type": "texture", "id": 85135, "file": "leather.png"},
                      {"type": "material", "id": 2904872, "file": "2904872.mamaterial"},
                      {"type": 12, "id": 3831518, "file": "3831518.mamodel"}]
        }
      }
    }

Names of new textures/materials can be used wherever an id is expected (material texture maps,
"materials", "add_materials") and in glTF material names: ``slot_new__mat_jacket_mat``.

New ids are assigned once and kept in ``ids.lock.json`` next to mod.json (rebuilds keep them); they
start just above the vanilla ranges (textures 178000, materials 3912000 -- both proven in-game)
and skip ids used by the mod's other targets and by other installed avtool mods.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ..archive.vfs import GameFS, ResourceRef
from ..formats.model import MODEL
from . import api, custom, gltf_in, mesh_import, modbuild, texture_import
from . import weapons
from . import materials as MT

log = logging.getLogger(__name__)

TYPES = {"animation": 2, "texture": 5, "sound": 6, "dtp": 7, "script": 8, "shaderlib": 9,
         "material": 10, "object": 11, "model": 12, "collisionmesh": 13}
BASES = {5: 178000, 10: 3912000}
KIND = {5: "texture", 10: "material"}


class PackError(ValueError):
    pass


# ------------------------------------------------------------------------------------- ids
def _mod_base(mod_name: Optional[str], res_type: int) -> int:
    base = BASES.get(res_type, 100000)
    if not mod_name:
        return base
    from ..archive.names import fnv1a64
    h = fnv1a64(f"avtool-mod-id:{mod_name}") & 0xFFFFFFFF
    if res_type == 5:
        return base + (h % 1000) * 10
    elif res_type == 10:
        return base + (h % 1000) * 100
    return base


class IdLock:
    def __init__(self, path: Path, mod_name: Optional[str] = None):
        self.path = path
        self.mod_name = mod_name
        self.data = {"texture": {}, "material": {}}
        if path.is_file():
            self.data.update(json.loads(path.read_text()))
        self.dirty = False
        self.claims: Dict[Tuple[str, str], str] = {}     # this build: implicit key -> what the first user made

    def key(self, res_type: int, name: str, sig: str, target: str) -> str:
        """An implicit key (replaced_<id>, repointed_<id>, edited_<id>) is per mod, but two targets can make
        different copies under it (two packaged recolors). Targets making the same copy share
        the key and its id; a target making a different one gets its own key, <name>@<target>."""
        first = self.claims.setdefault((KIND[res_type], name), sig)
        return name if first == sig else f"{name}@{target}"

    def get(self, res_type: int, name: str, taken: Set[int], explicit: Optional[int] = None) -> int:
        kind = KIND[res_type]
        if explicit:
            self.data[kind][name] = int(explicit); self.dirty = True
            return int(explicit)
        if name in self.data[kind]:
            return int(self.data[kind][name])
        used = set(int(v) for v in self.data[kind].values()) | taken
        i = _mod_base(self.mod_name, res_type)
        while i in used:
            i += 1
        self.data[kind][name] = i
        self.dirty = True
        return i

    def save(self) -> None:
        if self.dirty:
            self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))


VISION_MODS = ("avtool_outfit_info", "avtool_weapons")     # built by Apply from the other mods


def installed_new_ids(game_dir: Path, skip_mod: str) -> Dict[Tuple[int, int], str]:
    """(type, id) of resources at or above the new-id bases that other installed mods add."""
    from ..archive.tiger import TigerSet
    from ..archive import cdrm
    from ..archive.drm import Manifest
    out = {}
    for nfo in sorted(game_dir.glob("bigfile._mod.*.000.000.nfo")):
        name = nfo.name[len("bigfile._mod."):-len(".000.000.nfo")]
        if name == skip_mod or name in VISION_MODS:
            continue
        try:
            s = TigerSet(nfo, None)
            for row in range(len(s.records)):
                data = cdrm.maybe_decompress(s.read_record(row))
                if not Manifest.looks_like(data):       # whole-file record (e.g. legacy avmod.json)
                    continue
                m = Manifest.parse(data)
                for i, l in zip(m.ids, m.locs):
                    if l.archive == s.dlcindex and i.res_type in BASES and i.res_id >= BASES[i.res_type]:
                        out[(i.res_type, i.res_id)] = name
            s.close()
        except Exception as x:                      # another mod we cannot read must not block ours
            log.warning("could not read installed mod %s: %s", nfo.name, x)
    return out


def installed_overrides(game_dir: Path, skip_mod: str) -> Dict[int, str]:
    """DRM name hash -> name of another ACTIVE installed mod that overrides it."""
    from ..archive.tiger import TigerSet
    out = {}
    for nfo in sorted(game_dir.glob("bigfile._mod.*.000.000.nfo")):
        name = nfo.name[len("bigfile._mod."):-len(".000.000.nfo")]
        if name == skip_mod or name in VISION_MODS:
            continue
        try:
            s = TigerSet(nfo, None)
            for h in s.records["hash"]:
                out[int(h)] = name
            s.close()
        except Exception as x:
            log.warning("could not read installed mod %s: %s", nfo.name, x)
    return out


# ------------------------------------------------------------------------------------- helpers
def _desc(x: dict) -> str:
    if "like" in x:
        return f"{Path(str(x.get('file', ''))).name}, format of texture {x['like']}"
    return f"copy of {x.get('copy_of')}"


def _share_materials(targets: dict) -> List[str]:
    """A model may use a new material defined under another target of the same mod (the Workshop
    lists them all): copy that definition, and the new textures it uses, into the model's target."""
    lines = []
    for drm, t in targets.items():
        for key, what in (("new_textures", "texture"), ("new_materials", "material")):
            seen, keep = {}, []
            for x in t.get(key) or []:
                n = x.get("name")
                if n in seen:
                    lines.append(f"WARNING: {short_(drm)}: two new {what}s named '{n}' -- using the first "
                                 f"({_desc(seen[n])}), ignoring {_desc(x)}; remove one in the Workshop")
                    continue
                seen[n] = x
                keep.append(x)
            if t.get(key):
                t[key] = keep
    defs = {}
    for drm, t in targets.items():
        for nm in t.get("new_materials") or []:
            defs.setdefault(nm.get("name"), (drm, nm))
    for drm, t in targets.items():
        mats = ((t.get("model") or {}).get("materials") or {}) if isinstance(t.get("model"), dict) else {}
        own = {nm.get("name") for nm in t.get("new_materials") or []}
        for v in dict.fromkeys(mats.values()):
            if not isinstance(v, str) or v in own or v not in defs or defs[v][0] == drm:
                continue
            src_drm, nm = defs[v]
            t.setdefault("new_materials", []).append(json.loads(json.dumps(nm)))
            own.add(v)
            have_tex = {x.get("name") for x in t.get("new_textures") or []}
            src_tex = {x.get("name"): x for x in targets[src_drm].get("new_textures") or []}
            for tv in (nm.get("textures") or {}).values():
                if isinstance(tv, str) and tv in src_tex and tv not in have_tex:
                    t.setdefault("new_textures", []).append(json.loads(json.dumps(src_tex[tv])))
                    have_tex.add(tv)
            lines.append(f"material '{v}' (defined under {short_(src_drm)}) copied to {short_(drm)} for its model")
    return lines


@dataclass
class Located:
    asset: object
    manifest: object
    owner: str


def _from_glb(fs: GameFS, finder, rt: int, rid: int, chunk: int, path: Path, lines: list) -> bytes:
    """A skeleton or animation resource built from a glTF and the game's resource it replaces."""
    from ..export import animation as AN
    loc = finder.find(rt, rid)
    part = next((p for p in loc.asset.parts if p.chunk == chunk), None)
    if part is None:
        raise PackError(f"{RES(rt)} {rid} has no chunk {chunk}")
    notes: list = []
    try:
        if rt == AN.ANIM_TYPE:
            def skeleton_for(gids):
                from ..archive.skeletons import SkeletonResolver
                e = _active(fs, loc.owner)
                return AN.find_skeleton(gids, fs.assets(fs.manifest(e), e.name), SkeletonResolver(fs), loc.owner)
            out = AN.encode_replacement(path, part.load(), rid, skeleton_for, notes)
        else:
            if part.sub_type != AN.SKELETON_DTP_SUBTYPE:
                raise PackError(f"DTP {rid} is not a skeleton: a glTF can only replace a skeleton or an animation")
            out = AN.skeleton_from_glb(path, part.load(), part.ref_size, rid, notes)
    except PackError:
        raise
    except Exception as x:  # noqa: BLE001
        raise PackError(f"{RES(rt)} {rid} from {path.name}: {x}") from x
    lines += [f"  {path.name}: {n}" for n in notes]
    return out


def _skip(fs: GameFS) -> tuple:
    """Sets a build never reads DRMs from: VISION's merged mods and the project's installed copy, i.e. the archive
    its last Build & Install put in the game folder (``fs.fallback_skip`` holds the project's name).  A build starts
    from the game's files plus the other enabled mods: the installed copy already has the project's changes in it
    (materials swapped, new ids) and may link into another mod that is unticked since."""
    return api.MERGED_LABELS + tuple(getattr(fs, "fallback_skip", None) or ())


def _active(fs: GameFS, drm: str):
    return api.active_entry(fs, drm, exclude_labels=_skip(fs))


def short_(drm: str) -> str:
    return drm.split(chr(92))[-1].replace(".drm", "").replace("charactermesh__", "")


class Finder:
    """Find resources (for templates and dependencies) in the target and its search DRMs."""

    def __init__(self, fs: GameFS, drms: List[str]):
        self.fs = fs
        self.sources = []
        for d in dict.fromkeys(drms):
            try:
                e = _active(fs, d)
            except FileNotFoundError:
                log.warning("search DRM %s not found", d)
                continue
            m = fs.manifest(e)
            self.sources.append((e.name, m, {(a.res_type, a.res_id): a for a in fs.assets(m, e.name)}))

    def add_source(self, d: str) -> bool:
        if any(o.lower().endswith(d.lower().split(chr(92))[-1].removesuffix(".drm") + ".drm") for o, _m, _A in self.sources):
            return False
        try:
            e = _active(self.fs, d)
        except FileNotFoundError:
            return False
        m = self.fs.manifest(e)
        self.sources.append((e.name, m, {(a.res_type, a.res_id): a for a in self.fs.assets(m, e.name)}))
        return True

    def find(self, res_type: int, res_id: int) -> Located:
        for owner, m, A in self.sources:
            a = A.get((res_type, res_id))
            if a is not None:
                return Located(a, m, owner)
        # a resource (material, texture, ...) from any outfit of the game: find its DRM and search it too
        found = api.find_materials(self.fs, [res_id]) if res_type == 10 else \
            api.find_resources(self.fs, res_type, [res_id])
        for d in found:
            if self.add_source(d):
                log.info("%s %s found in %s (added to the search)", RES(res_type), res_id, short_(d))
                return self.find(res_type, res_id)
        raise PackError(f"{RES(res_type)} {res_id} not found in the target or its search DRMs "
                        f"({', '.join(o.split(chr(92))[-1] for o, _, _ in self.sources)}); add the DRM that has it "
                        f"to \"search\"")

    def entries_for(self, keys: List[Tuple[int, int]], have: Set[Tuple[int, int]]):
        """Manifest entries (copied) for resources the target lacks, plus their dependencies."""
        out = []
        for res_type, res_id in keys:
            if (res_type, res_id) in have:
                continue
            loc = self.find(res_type, res_id)
            if res_type == MT.MATERIAL:
                idx, _c, _miss = MT.dependency_entries(self.fs, loc.manifest, loc.owner, [res_id], have)
            else:
                idx = [k for k, i in enumerate(loc.manifest.ids) if (i.res_type, i.res_id) == (res_type, res_id)]
            for k in idx:
                i = loc.manifest.ids[k]
                if (i.res_type, i.res_id) in have and (i.res_type, i.res_id) != (res_type, res_id):
                    continue
                out.append((copy.copy(i), copy.copy(loc.manifest.locs[k])))
            for k in idx:
                have.add((loc.manifest.ids[k].res_type, loc.manifest.ids[k].res_id))
        return out


def RES(t: int) -> str:
    return {2: "animation", 5: "texture", 6: "sound", 7: "dtp", 8: "script", 9: "shader library",
            10: "material", 11: "object", 12: "model", 13: "collision mesh"}.get(t, f"type {t}")


def _rtype(v) -> int:
    if isinstance(v, int):
        return v
    if str(v).isdigit():
        return int(v)
    if v not in TYPES:
        raise PackError(f"unknown resource type '{v}' (use {', '.join(TYPES)} or a number)")
    return TYPES[v]


# ------------------------------------------------------------------------------------- pack
@dataclass
class PackResult:
    tiger: Path
    nfo: Path
    lines: List[str] = field(default_factory=list)
    installed: bool = False


def pack(mod_dir: Path, game_dir: Path, out_dir: Optional[Path] = None, install: bool = False,
         fs: Optional[GameFS] = None) -> PackResult:
    mod_dir = Path(mod_dir)
    spec = json.loads((mod_dir / "mod.json").read_text())
    name = spec.get("name") or mod_dir.name
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise PackError("mod name: lower-case letters, digits and _ only")
    targets = spec.get("targets") or {}
    info_spec = spec.get("outfit_info") or {}
    outfits_spec = spec.get("new_outfits") or []
    files_spec = spec.get("files") or []
    weapons_spec = spec.get("new_weapons")
    if not targets and not info_spec and not outfits_spec and not files_spec and not weapons_spec:
        raise PackError("mod.json has no targets, outfit_info, new_outfits, new_weapons or files")
    if weapons_spec:
        bad = weapons.check_block(weapons_spec, mod_dir)
        if bad:
            raise PackError("new_weapons: " + "; ".join(bad[:6]))
    fs = fs or GameFS(game_dir, include_mods=True)
    fs.fallback_skip = {name}     # DRMs found only in mods (Spider-Man's puppets/icons): never from this mod itself
    # ---- new outfits first: their mesh DRMs can be targets like any outfit
    new_outfits = []
    if outfits_spec:
        from . import catalog as CAT, manager as MG, newoutfits as NO
        cat_ = CAT.load(fs)
        for ent in outfits_spec:
            try:
                sp = NO.resolve(fs, name, ent, cat_, MG.registry(Path(game_dir)) / "hero_puppets.json")
            except NO.OutfitError as x:
                raise PackError(str(x))
            api.ALIASES[sp.mesh] = sp.base_mesh
            new_outfits.append(sp)
    lines: List[str] = [f"mod '{name}': {len(targets)} target(s)"]
    lock = IdLock(mod_dir / "ids.lock.json", mod_name=name)
    taken_global = installed_new_ids(Path(game_dir), name)
    if taken_global:
        lines.append(f"ids used by other installed mods (skipped): {len(taken_global)}")
    taken = {5: {i for (t, i) in taken_global if t == 5}, 10: {i for (t, i) in taken_global if t == 10}}
    clash = installed_overrides(Path(game_dir), name)
    from ..archive.names import fnv1a64, tiger_path
    for drm in targets:
        other = clash.get(fnv1a64(tiger_path(drm)))
        if other:
            lines.append(f"WARNING: installed mod '{other}' also overrides {drm}; only one of them can win -- "
                         f"disable it (rename its .nfo to .nfo.disabled) while testing this one")
    F = lambda p: (mod_dir / p) if not Path(p).is_absolute() else Path(p)
    lines += _share_materials(targets)
    overrides = []
    weapon_meshes = _weapon_meshes(fs, name, spec.get("new_weapon_meshes") or [])
    for drm, t in targets.items():
        ov, tl = _pack_target(fs, Path(game_dir), drm, t, lock, taken, F)
        overrides.append(ov)
        lines += tl
    for sp in weapon_meshes:
        from . import newoutfits as NO
        own = next((o for o in overrides if o.drm.lower().split("\\")[-1].removesuffix(".drm") == sp.mesh), None)
        ov = NO.mesh_override(fs, sp, own)
        if own is None:
            overrides.append(ov)
        lines.append(f"  new weapon mesh {sp.mesh}: copy of {sp.base_mesh}, package {sp.package_id}" +
                     (" with this mod's model" if own else " (the base weapon's model until you give it one)"))
    for sp in new_outfits:
        from . import newoutfits as NO
        own = next((o for o in overrides if o.drm.lower().split("\\")[-1].removesuffix(".drm") == sp.mesh), None)
        ov = NO.mesh_override(fs, sp, own)
        if own is None:
            overrides.append(ov)
        lines.append(f"  new outfit '{sp.name}' ({sp.key}): copy of {sp.base}, mesh {sp.mesh}" +
                     (" with this mod's model" if own else " (the base outfit's model until you give it one)"))
        if sp.icon:
            tex_ids = [lock.get(5, f"icon_{sp.key}_{k}", taken[5] | {i for (t_, i) in taken_global if t_ == 5})
                       for k in range(len(sp.icons))]
            for t_ in tex_ids:
                taken[5].add(t_)
            try:
                overrides += NO.icon_overrides(fs, sp, F(sp.icon), tex_ids, mod_dir / "build" / "icons")
            except Exception as x:
                raise PackError(f"new outfit {sp.key}: icon: {x}")
            lines.append(f"  icon for '{sp.name}': {Path(sp.icon).name} -> {', '.join(p.split(chr(92))[-1] for p in sp.icons)}")
    # ---- outfit info: names/descriptions/rarities are merged by the mod manager; icons are ours
    info = {}
    if info_spec:
        info, icon_ovs, il = _outfit_info(fs, info_spec, F)
        overrides += icon_ovs
        lines += il
    # ---- whole game files (no manifest): e.g. pcx64-w\Audio\Streams\...\voice.mul
    raw_files = []
    for f in files_spec:
        p = str(f.get("path") or f.get("name") or "").strip()
        if not p:
            raise PackError("files: every entry needs \"path\" (the game file name, e.g. "
                            "pcx64-w\\Audio\\Streams\\...\\line.mul)")
        src = F(f["file"])
        if not src.is_file():
            raise PackError(f"files: {p}: {src} does not exist")
        data = src.read_bytes()
        if not data:
            raise PackError(f"files: {p}: {src.name} is empty")
        if p.lower().endswith(".drm") and not f.get("allow_drm"):
            raise PackError(f"files: {p} is a DRM (a package of resources, not a single file) -- replace what is "
                            f"inside it with \"replace\" (type/id) instead, or set \"allow_drm\": true if you "
                            f"really mean to replace the whole manifest")
        raw_files.append((p, data, bool(f.get("compress", True))))
        lines.append(f"  file {p}: {src.name} ({len(data):,} bytes" +
                     (", CDRM-compressed" if f.get("compress", True) else ", stored as-is") + ")")
    out_dir = Path(out_dir) if out_dir else mod_dir / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "outfit_info.json").write_text(json.dumps(info, indent=1))
    has_archive = bool(overrides) or bool(raw_files)
    # Share metadata is written next to the build and travels in the share zip.  Older VISION
    # builds also embedded a copy in the archive; that record is read for those legacy zips but
    # is not written any more (it is not a DRM and the game's mod loader does not need it).
    record = {"format": 2, "made_with": "avtool", "name": name,
              "record": {"name": name, "archive": has_archive, "outfit_info": info,
                         "new_outfits": [sp.record() for sp in new_outfits]}}
    if weapons_spec:
        record["format"] = 3                      # older VISION refuses it instead of dropping the weapons
        record["record"]["new_weapons"] = weapons_spec
        for rel, src_file in weapons.icon_files(weapons_spec, mod_dir):
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_file, out_dir / rel)
    meta = json.dumps(record, indent=1).encode("utf-8")
    (out_dir / "avmod.json").write_bytes(meta)
    tiger = nfo = None
    if has_archive:
        pkg = modbuild.pick_package(Path(game_dir), name)
        others = {d: st for d, st in fs.sets.items()
                  if d >= modbuild.FIRST_MOD_DLCINDEX and st.label.removeprefix("_mod.") != name}
        if hasattr(fs, "fallback_mod_sets"):
            others.update({st.dlcindex: st for st in fs.fallback_mod_sets()
                           if st.label.removeprefix("_mod.") != name})
        # Resources this mod uses from OTHER mods (Spider-Man's, only in ps4_spiderman) stay there; the mod's
        # metadata names those mods so an install on another PC (other dlcindex, maybe another build of that
        # mod) can re-point them.  "embed_other_mods": true in mod.json copies them in instead.
        used = sorted({l.archive for ov in overrides for l in list(ov.manifest.locs) + [x[1] for x in ov.extra_entries]
                       if l.archive >= modbuild.FIRST_MOD_DLCINDEX and l.archive != pkg and l.archive in others})
        if used:
            record["record"]["uses_mods"] = {str(d): others[d].label.removeprefix("_mod.") for d in used}
            (out_dir / "avmod.json").write_bytes(json.dumps(record, indent=1).encode("utf-8"))
            lines.append("uses resources of installed mod(s) " +
                         ", ".join(f"{others[d].label.removeprefix('_mod.')} (dlcindex {d})" for d in used) +
                         ("; copying them in (embed_other_mods)" if spec.get("embed_other_mods") else
                          "; they must be installed wherever this mod is installed"))
        tiger, nfo, blines = modbuild.build(overrides, name, out_dir, pkg, Path(game_dir), files=raw_files,
                                            embed_from=others if spec.get("embed_other_mods") else None)
        lines += [l for l in blines if l.startswith(("wrote", "  +", "  file ", "  copied "))]
        problems = modbuild.lint(tiger, [o.drm for o in overrides], files=[p for p, _d, _c in raw_files])
        if problems:
            raise PackError("self-check failed: " + "; ".join(problems[:5]))
        lines.append("self-check: OK (archive, manifests, sizes, location keys, whole files)")
    else:
        lines.append("no game files to replace: outfit info only")
    lock.save()
    res = PackResult(tiger, nfo, lines)
    if install:
        from . import manager
        for f in ((tiger, nfo) if tiger else ()):
            try:
                shutil.copyfile(f, Path(game_dir) / f.name)
            except PermissionError:
                raise PackError(f"cannot write {f.name} into the game folder: the game is probably running and "
                                f"holds the mod files open -- close it and run the command again (the build in "
                                f"{f.parent} is ready)")
        if tiger:
            manager.clear_disabled(Path(game_dir), name)
            lines.append(f"installed into {game_dir} (dlcindex {pkg})")
        try:
            if weapons_spec:
                for rel, src_file in weapons.icon_files(weapons_spec, mod_dir):
                    dst = weapons.store_dir(Path(game_dir), name) / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_file, dst)
            manager.register(Path(game_dir), name, info, mod_dir, archive=tiger is not None,
                             new_outfits=[sp.record() for sp in new_outfits], new_weapons=weapons_spec)
        except manager.ManagerError as x:
            raise PackError(str(x))
        try:
            lines += ["mod manager: " + l for l in manager.apply(Path(game_dir), fs)]
        except manager.ManagerError as x:
            raise PackError(str(x))
        res.installed = True
    return res


def _outfit_info(fs, info_spec: dict, F):
    """Resolve and check ``outfit_info``; returns (resolved info, icon overrides, lines)."""
    from . import catalog as CAT
    from ..formats import locstr
    cat = CAT.load(fs)
    out, ovs, lines = {}, [], []
    for key, v in info_spec.items():
        try:
            it = cat.find(key)
        except KeyError as x:
            raise PackError(f"outfit_info: {x}")
        rec = {"hash": it.hash, "was": {"name": it.name, "rarity": it.rarity_name}}
        for f in ("name", "description", "obtained"):
            if v.get(f):
                bad = locstr.supported(str(v[f]))
                if bad:
                    raise PackError(f"outfit_info {key} {f}: characters not supported yet: {' '.join(map(repr, bad))}")
                rec[f] = str(v[f])
        if v.get("rarity") not in (None, ""):
            try:
                rec["rarity"] = CAT.RARITY_NAME[CAT.rarity_value(v["rarity"])]
            except ValueError as x:
                raise PackError(f"outfit_info {key}: {x}")
        if v.get("icon"):
            ov, l = _icon_override(fs, cat, it, F(v["icon"]))
            ovs += ov
            lines += l
            rec["icon"] = str(v["icon"])
        out[it.key] = rec
        lines.append(f"  outfit info {it.key} ({it.name}): " + ", ".join(
            f"{f} -> {rec[f]!r}" for f in ("name", "description", "obtained", "rarity") if f in rec))
    return out, ovs, lines


def _icon_override(fs, cat, it, image: Path):
    """Replace the textures of every image the catalog item points at (wardrobe card + icons)."""
    t = cat.table
    paths = []
    for o in range(it.offset, it.offset + 0xC0, 8):
        s = t.cstr(t.s0.get(o)) if o in t.s0 else None
        if s and s.lower().startswith("scaleform") and s not in paths:
            paths.append(s)
    if not paths:
        raise PackError(f"outfit_info {it.key}: the catalog names no icon image")
    ovs, lines = [], []
    for p in paths:
        drm = "pcx64-w\\Design\\Image Resources\\" + p
        try:
            e = _active(fs, drm)
        except FileNotFoundError:
            lines.append(f"  icon image {p}: not in the archives (skipped)")
            continue
        m = fs.manifest(e)
        reps = []
        for a in fs.assets(m, e.name):
            if a.res_type != 5:
                continue
            plan = texture_import.plan_texture(a, image)
            for ch, pl in sorted(plan.chunks.items()):
                reps.append(modbuild.Replacement(5, a.res_id, pl, ch, f"icon {image.name}"))
            lines.append(f"  icon {p.split(chr(92))[-1]}: {plan.info.split(': ', 1)[-1]}")
        if reps:
            ovs.append(modbuild.Override(drm, m, reps))
    return ovs, lines


def _shadow_mode(v):
    """model "shadows": absent / false -> none (the base outfit's shadow proxies have another shape and blotch
    the new model in game); "generate" -> made from the glTF; true / "keep" -> the old behaviour (the glTF's own
    shadow parts, else the target's proxies)."""
    if v == "generate":
        return "generate"
    if v is True or v == "keep":
        return True
    return False


def _lock_get_clear(lock: IdLock, res_type: int, name: str, taken: Set[int], tmpl_manifest, explicit=None) -> int:
    """lock.get, but never an id that the template's own manifest already uses (the new entry is checked against
    that manifest, and a game update or another template can make a previously locked id collide)."""
    clash = {i.res_id for i in tmpl_manifest.ids if i.res_type == res_type}
    if not explicit:
        old = lock.data[KIND[res_type]].get(name)
        if old is not None and int(old) in clash:
            del lock.data[KIND[res_type]][name]
            lock.dirty = True
    return lock.get(res_type, name, taken | clash, explicit)


WEAPON_PACKAGE_BASE = 4300000          # new weapon mesh package ids (the legacy starter packs use 4.1M-4.5M)


def _weapon_meshes(fs: GameFS, mod: str, entries: list) -> list:
    """``new_weapon_meshes`` of mod.json: each makes a new charactermesh DRM, a copy of an existing weapon's
    (``base``), that a ``targets`` entry of the same name can give its own model, textures and materials.
    ``{"key": "carter", "base": "charactermesh__wp_shield_captain_america__default__shield__shield__default"}``
    gives the DRM ``charactermesh__wp_shield_captain_america__<mod>_carter__shield__shield__default``
    (or name it yourself with ``mesh``); ``package_id`` is optional.  List its name as a route of ``new_weapons``."""
    from . import newoutfits as NO
    out, seen = [], set()
    for e in entries:
        key = NO._sanitize(str(e.get("key", "")))
        base = str(e.get("base", "")).lower().removesuffix(".drm")
        if not key or not base:
            raise PackError("new_weapon_meshes: each entry needs a key and a base (an existing weapon mesh DRM)")
        mm = re.fullmatch(r"charactermesh__(.+?)__(.+?)__(.+)", base)
        if not mm:
            raise PackError(f"new_weapon_meshes {key}: base must be a charactermesh__ DRM name, got {base}")
        hero, _old, rest = mm.groups()
        token = f"{NO._sanitize(mod)}_{key}"
        mesh = str(e.get("mesh") or f"charactermesh__{hero}__{token}__{rest}").lower()
        if not re.fullmatch(r"charactermesh__[a-z0-9_]+", mesh):
            raise PackError(f"new_weapon_meshes {key}: mesh must be charactermesh__ and a-z, 0-9, _ only")
        if mesh in seen:
            raise PackError(f"new_weapon_meshes: {mesh} listed twice")
        seen.add(mesh)
        if fs.resolve(mesh) is not None and not e.get("replace_existing"):
            raise PackError(f"new_weapon_meshes {key}: {mesh} already exists in the game or an installed mod")
        if api.active_entry(fs, base) is None:
            raise PackError(f"new_weapon_meshes {key}: base {base} not found")
        pid = int(e.get("package_id") or WEAPON_PACKAGE_BASE + NO._h32(f"avtool-weapon:{mod}:{key}") % 200000)
        api.ALIASES[mesh] = base
        out.append(NO.Spec(mod=mod, key=key, base="", hero=hero, token=token, mesh=mesh, base_mesh=base,
                           package_id=pid))
    return out


def _pack_target(fs: GameFS, game_dir: Path, drm: str, t: dict, lock: IdLock, taken: Dict[int, Set[int]], F):
    lines = [f"== {drm}"]
    e = _active(fs, drm)
    m = fs.manifest(e)
    have = {(i.res_type, i.res_id) for i in m.ids}
    scenes = []
    if t.get("model"):
        md = t["model"]
        glbs = [md["glb"]] + list(md.get("also", []))
        scenes = [gltf_in.load(str(F(g)), md.get("materials")) for g in glbs]
    sources = [e.name] + list(t.get("search", []))
    for sc in scenes:
        sources += list(getattr(sc, "source_drms", []) or [])
    finder = Finder(fs, sources)
    nr = custom.NewResources()
    entries: list = []
    reps: List[modbuild.Replacement] = []
    names: Dict[str, Tuple[int, int]] = {}          # name -> (type, id)

    def ref(v, want: Optional[int] = None) -> int:
        if isinstance(v, int) or (isinstance(v, str) and v.isdigit()):
            return int(v)
        if v not in names:
            raise PackError(f"unknown name '{v}' (not a new texture/material of this target)")
        if want is not None and names[v][0] != want:
            raise PackError(f"'{v}' is a {RES(names[v][0])}, a {RES(want)} is expected here")
        return names[v][1]

    # ---- new textures ----------------------------------------------------------------
    for nt in t.get("new_textures", []):
        loc = finder.find(5, int(nt["like"]))
        tid = _lock_get_clear(lock, 5, nt["name"], taken[5] | {i for (ty, i) in have if ty == 5}, loc.manifest, nt.get("id"))
        taken[5].add(tid)
        nr.add_texture(loc.asset, loc.manifest, F(nt["file"]), new_id=tid)
        names[nt["name"]] = (5, tid)
    # ---- replaced textures: a NEW texture (own id) each; the outfit's materials using the old one
    #      are repointed below (copies with new ids), so no other outfit is affected
    redirect: Dict[int, int] = {}
    for r in t.get("replace", []):
        if _rtype(r["type"]) != 5 or Path(str(r["file"])).suffix.lower() == ".matexture":
            continue
        old_id = int(r["id"])
        loc = finder.find(5, old_id)
        key = lock.key(5, f"replaced_{old_id}", str(F(r["file"]).resolve()), drm)
        tid = lock.get(5, key, taken[5] | {i for (ty, i) in have if ty == 5})
        taken[5].add(tid)
        nr.add_texture(loc.asset, loc.manifest, F(r["file"]), new_id=tid)
        redirect[old_id] = tid
        lines.append(f"  texture {old_id} replaced by new texture {tid} (from {Path(str(r['file'])).name})")
    # ---- edited existing materials = new copies swapped in
    new_mats = list(t.get("new_materials", []))
    edit_swaps: Dict[int, str] = {}
    for ed in t.get("edit_materials", []):
        nm = f"edited_{int(ed['id'])}"
        new_mats.append({"name": nm, "copy_of": int(ed["id"]), "textures": ed.get("textures", {}),
                         "params": ed.get("params", {})})
        edit_swaps[int(ed["id"])] = nm
    # ---- new materials ---------------------------------------------------------------
    edited = set(edit_swaps.values())
    for nmat in new_mats:
        tpl = int(nmat["copy_of"])
        loc = finder.find(10, tpl)
        # keys: an old texture id (every binding of it) or a slot name from material-info (that slot)
        mapping = {(int(k) if str(k).isdigit() else k): ref(v, 5) for k, v in (nmat.get("textures") or {}).items()}
        key = nmat["name"]
        if key in edited:
            key = lock.key(10, key, json.dumps([sorted(mapping.items(), key=str), nmat.get("params"),
                                                sorted(redirect.items())], sort_keys=True, default=str), drm)
        mid = _lock_get_clear(lock, 10, key, taken[10] | {i for (ty, i) in have if ty == 10}, loc.manifest, nmat.get("id"))
        taken[10].add(mid)
        nr.add_material(fs, loc.manifest, loc.owner, tpl, mapping, new_id=mid, params=nmat.get("params"),
                        redirect=redirect)
        names[nmat["name"]] = (10, mid)
        # the copy needs the template's shader libraries and remaining textures in the target
        entries += finder.entries_for([(10, tpl)], have)
        existing_tex = [(5, v) for v in mapping.values() if v not in {i for _, i in names.values()}]
        entries += finder.entries_for(existing_tex, have)
    lines += ["  " + l for l in nr.lines]

    # ---- model -----------------------------------------------------------------------
    try:
        asset, n_slots, hid = api.find_model(fs, m, e.name)
        material_ids = api.find_model.material_ids or []
    except Exception as x:                       # a data DRM (no model): only raw replacements make sense
        if any(t.get(k) for k in ("model", "face_edit", "face_replace", "part_slots", "materials", "add_materials")):
            raise PackError(f"{drm} has no character model ({x})")
        asset, n_slots, hid, material_ids = None, None, None, []
    header_extra: List[int] = []
    model_data: Optional[bytes] = None
    if scenes:
        md = t["model"]
        scene = gltf_in.merge(scenes)
        bad = []
        for p in scene.prims:
            if getattr(p, "mat_name", None):
                if p.mat_name not in names or names[p.mat_name][0] != 10:
                    bad.append((p.node_name, p.mat_name))
                    continue
                p.mat_id = names[p.mat_name][1]
            elif p.mat_id is None and p.slot < 0:
                bad.append((p.node_name, p.material_name))
        if bad:
            mats_ = sorted({b for _a, b in bad})
            raise PackError(f"glTF material(s) {mats_} (on {', '.join(sorted({a for a, _b in bad})[:5])}) are not game "
                            f"materials: create them in the mod as new materials (copy of an existing one), or name the "
                            f"Blender material after a game material (slot_<n>__mat_<id> or just the id)")
        # submesh order: number prefixes of the object names first, then file order
        scene.prims.sort(key=lambda p: (p.order is None, p.order if p.order is not None else 0, p.seq))
        # pieces edited in Blender lost avtool's labels: recover part record / source mesh by material
        lookup = None
        for p in scene.prims:
            if p.mat_id is not None and ("part" not in p.extras or "mesh" not in p.extras):
                if lookup is None:
                    lookup = api.material_parts(fs, list(scene.source_drms) + [e.name] + list(t.get("search", [])), _skip(fs))
                src_mat = p.mat_id
                info = lookup.get(src_mat)
                if info is None:
                    tplm = next((int(x["copy_of"]) for x in t.get("new_materials", [])
                                 if names.get(x["name"], (0, 0))[1] == src_mat), None)
                    info = lookup.get(tplm) if tplm is not None else None
                if info is not None:
                    p.extras.setdefault("part", info["part"])
                    if info["drm"].split(chr(92))[-1].replace(".drm", "") in [d.split(chr(92))[-1].replace(".drm", "")
                                                                              for d in scene.source_drms]:
                        p.extras.setdefault("mesh", info["mesh"])
        if md.get("exclude_materials"):
            ex = {int(x) for x in md["exclude_materials"]}
            n0 = len(scene.prims); scene.prims = [p for p in scene.prims if p.mat_id not in ex]
            lines.append(f"  excluded {n0 - len(scene.prims)} glTF primitive(s) with materials {sorted(ex)}")
        new_ids = {i for ty, i in names.values() if ty == 10}
        keep_face = bool(md.get("keep_face", False))   # the glTF is the whole model (its face included)
        target = mesh_import.Target(asset.parts[0].load(), n_slots)
        # materials the target lacks: carried over from the source DRMs (except our new ones)
        real = [p for p in scene.prims if p.mat_id not in new_ids]
        sub = copy.copy(scene); sub.prims = real
        extra_slots, carried, missing = api.plan_materials(fs, sub, m, material_ids, sources, keep_face and bool(target.blend), lines,
                                                           _skip(fs))
        if missing:
            raise PackError(f"the glTF uses game material(s) {missing} that neither this outfit nor its source outfits have "
                            f"(looked in: {', '.join(short_(d) for d in dict.fromkeys(sources))}). Add the outfit the "
                            f"glTF was exported from to \"search\" (Workshop: Extra source outfits), or rename those "
                            f"Blender materials to one of this outfit's materials")
        entries += carried
        for k, (i, _l) in enumerate(carried):
            have.add((i.res_type, i.res_id))
        for mid in sorted({p.mat_id for p in scene.prims if p.mat_id in new_ids}):
            extra_slots[mid] = len(material_ids) + len(extra_slots)
        gid_map = None
        try:
            from ..archive.skeletons import SkeletonResolver
            skel, _info = SkeletonResolver(fs).for_model(target.nesh, e.name)
            if skel is not None:
                gid_map = {int(g): i for i, g in enumerate(skel.global_ids) if int(g) >= 0}
        except Exception as x:
            lines.append(f"  skeleton lookup failed ({x}); joints matched by index")
        model_data, rep = mesh_import.build_model_data(
            scene, target, gid_map, None, keep_face,
            _shadow_mode(md.get("shadows")),
            material_ids=material_ids, extra_mat_slots=extra_slots,
            source_fmts=api.source_formats(fs, scene.source_drms) if extra_slots else None)
        lines += ["  " + l for l in rep.lines if l.startswith(("mesh ", "materials", "shadows", "kept mesh", "skipped"))]
        header_extra = sorted(extra_slots, key=extra_slots.get)
    # ---- face ------------------------------------------------------------------------
    if t.get("face_edit") or t.get("face_replace"):
        from . import face_edit, face_replace
        raw = model_data if model_data is not None else asset.parts[0].load()
        if t.get("face_edit"):
            model_data, fr = face_edit.apply(raw, gltf_in.load(str(F(t["face_edit"]))))
        else:
            model_data, fr = face_replace.apply(raw, gltf_in.load(str(F(t["face_replace"]))))
        lines += ["  " + l for l in fr.lines if "follow the new face (" not in l]
    # ---- model header: extra slots and swaps -------------------------------------------
    for v in t.get("add_materials", []):
        mid = ref(v, 10)
        if mid not in material_ids and mid not in header_extra:
            header_extra.append(mid)
    # ---- per-part material slots ("<mesh>:<part>": slot number, or a material id/name) ----
    if t.get("part_slots"):
        raw = bytearray(model_data if model_data is not None else asset.parts[0].load())
        from ..formats.model import Nesh
        nn = Nesh.parse(bytes(raw))
        parts_off = struct.unpack_from("<Q", raw, 0xF8)[0]
        flat = [(mi, pi) for mi, me in enumerate(nn.meshes) for pi in range(len(me.parts))]
        for key, v in t["part_slots"].items():
            mi, pi = (int(x) for x in str(key).split(":"))
            if (mi, pi) not in flat:
                raise PackError(f"part_slots: mesh {mi} part {pi} does not exist")
            if isinstance(v, dict):
                v = v.get("material", v.get("slot"))
            if isinstance(v, int) or str(v).isdigit() and int(v) < 256:
                slot = int(v)
            else:
                mid = ref(v, 10)
                if (10, mid) not in have and mid not in {i for ty, i in names.values()}:
                    entries += finder.entries_for([(10, mid)], have)      # an existing material from another DRM
                slots = material_ids + header_extra
                if mid not in slots:
                    header_extra.append(mid); slots = material_ids + header_extra
                slot = slots.index(mid)
            if slot >= len(material_ids) + len(header_extra):
                raise PackError(f"part_slots: slot {slot} does not exist ({len(material_ids) + len(header_extra)} slots)")
            k = flat.index((mi, pi))
            struct.pack_into("<Q", raw, parts_off + k * 0x70 + 0x40, slot)
            lines.append(f"  mesh {mi} part {pi}: material slot -> {slot}")
        model_data = bytes(raw)
    if model_data is not None:
        reps.append(modbuild.Replacement(MODEL, asset.res_id, model_data, 0, "model data"))
    swaps = {ref(k, 10): ref(v, 10) for k, v in (t.get("materials") or {}).items()}
    for old_mid, nm in edit_swaps.items():
        swaps.setdefault(old_mid, names[nm][1])
    created: Set[int] = set()
    if redirect:
        # every material of the final model that uses a replaced texture -> a copy using the new one
        from ..formats.reloc import parse_refs as _pr
        mine = {i for ty, i in names.values() if ty == 10}
        for mid in list(dict.fromkeys(material_ids + header_extra)):
            if mid in mine or mid in swaps:
                continue
            try:
                loc = finder.find(10, mid)
            except PackError:
                continue
            pt = loc.asset.parts[0]
            used = {x.res_id for x in _pr(pt.load(), pt.ref_size).externals_of(5)}
            if not used & set(redirect):
                continue
            key = lock.key(10, f"repointed_{mid}", repr(sorted((k, v) for k, v in redirect.items() if k in used)), drm)
            cid = lock.get(10, key, taken[10] | {i for (ty, i) in have if ty == 10})
            taken[10].add(cid)
            nr.add_material(fs, loc.manifest, loc.owner, mid, {}, new_id=cid, redirect=redirect)
            entries += finder.entries_for([(10, mid)], have)
            swaps[mid] = cid
            created.add(cid)
            lines.append(f"  material {mid} uses a replaced texture: copied as {cid} and swapped in")
    for v in swaps.values():               # an existing material from another DRM swapped in
        if (10, v) not in have and v not in created and v not in {i for ty, i in names.values()}:
            entries += finder.entries_for([(10, v)], have)

    for k in swaps:
        if k not in material_ids and k not in header_extra:
            raise PackError(f"\"materials\": {k} is not a material of this outfit's model header")
    if header_extra or swaps:
        reps.append(api.header_replacement(fs, m, e.name, hid, header_extra, retarget=swaps or None))
        lines.append(f"  model header {hid}: +{len(header_extra)} material slot(s)" +
                     (f", swapped {', '.join(f'{a}->{b}' for a, b in swaps.items())}" if swaps else ""))
    # ---- replacements of existing resources --------------------------------------------
    for r in t.get("replace", []):
        rt, rid = _rtype(r["type"]), int(r["id"])
        path = F(r["file"])
        if rt == 5 and path.suffix.lower() not in (".matexture",):
            continue                       # became a new texture above
            loc = finder.find(5, rid)
            plan = texture_import.plan_texture(loc.asset, path)
            if (5, rid) not in have:
                entries += finder.entries_for([(5, rid)], have)
            for ch, pl in sorted(plan.chunks.items()):
                reps.append(modbuild.Replacement(5, rid, pl, ch, f"texture chunk {ch} ({path.name})"))
            lines.append(f"  replace {plan.info}")
            continue
        if not path.is_file():
            raise PackError(f"{RES(rt)} {rid}: {path.name} does not exist ({path})")
        chunk = int(r.get("chunk", 0))
        if rt in (2, 7) and path.suffix.lower() in (".glb", ".gltf"):
            payload = _from_glb(fs, finder, rt, rid, chunk, path, lines)
        else:
            payload = path.read_bytes()
        if not payload:
            raise PackError(f"{RES(rt)} {rid}: {path.name} is empty")
        if rt == 6:
            from ..formats import fsb5
            bad = fsb5.validate(payload)
            if bad:
                raise PackError(f"sound {rid} ({path.name}): {bad}")
        loc = finder.find(rt, rid)
        if (rt, rid) not in have:
            entries += finder.entries_for([(rt, rid)], have)
        part = next((p for p in loc.asset.parts if p.chunk == chunk), None)
        if part is None:
            raise PackError(f"{RES(rt)} {rid} has no chunk {chunk}")
        ref_size = None
        if part.ref_size:
            # the resource starts with its relocation table (model data, animations, model headers...):
            # the new file's own table sets the new ref size, and the body is the rest of the file
            from ..formats.reloc import COUNTS, table_size
            if len(payload) < COUNTS.size:
                raise PackError(f"{RES(rt)} {rid}: {path.name} is shorter than a relocation table header "
                                f"({len(payload)} < {COUNTS.size} bytes); export the resource with avtool and edit that")
            ref_size = table_size(COUNTS.unpack_from(payload, 0))
            if not ref_size or ref_size > len(payload):
                raise PackError(f"{RES(rt)} {rid}: {path.name} does not start with a readable relocation table "
                                f"(the vanilla resource has {part.ref_size} bytes of references; the file's table "
                                f"size works out to {ref_size}). Export the resource with avtool, edit it, and "
                                f"use that file")
        elif rt == 2:
            lines.append(f"  note: animation {rid} in {short_(loc.owner)} has no relocation table; \"ref\" stays 0")
        reps.append(modbuild.Replacement(rt, rid, payload, chunk, f"replaced from {path.name}", ref_size=ref_size))
        lines.append(f"  replace {RES(rt)} {rid} chunk {chunk} with {path.name} ({len(payload):,} bytes)")
    entries += nr.entries
    reps += nr.replacements
    # one manifest entry per (type, id, chunk, locale): copies may come from several places
    seen = {(i.res_type, i.res_id, l.chunk, i.locale) for i, l in zip(m.ids, m.locs)}
    uniq = []
    for i, l in entries:
        k = (i.res_type, i.res_id, l.chunk, i.locale)
        if k not in seen:
            seen.add(k); uniq.append((i, l))
    if len(uniq) != len(entries):
        lines.append(f"  {len(entries) - len(uniq)} duplicate manifest entries dropped")
    return modbuild.Override(drm, m, reps, uniq), lines


# ------------------------------------------------------------------------------------- init
TEMPLATE = {
    "name": "my_mod",
    "targets": {
        "<outfit DRM, e.g. charactermesh__black_widow__mcu_blackwidow_17__body__body__default>": {
            "search": [],
            "new_textures": [],
            "new_materials": [],
            "materials": {},
            "replace": [],
            "files": []
        }
    },
    "files": [{"path": "pcx64-w\\\\Audio\\\\Streams\\\\...\\\\.mul", "file": "my_line.mul"}]
}


def init(mod_dir: Path, name: str, target: Optional[str] = None) -> Path:
    mod_dir = Path(mod_dir)
    mod_dir.mkdir(parents=True, exist_ok=True)
    spec = copy.deepcopy(TEMPLATE)
    spec["name"] = name
    if target:
        spec["targets"] = {target: spec["targets"].popitem()[1]}
    p = mod_dir / "mod.json"
    if p.exists():
        raise PackError(f"{p} already exists")
    p.write_text(json.dumps(spec, indent=2))
    return p
