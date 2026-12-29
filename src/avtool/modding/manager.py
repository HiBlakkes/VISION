"""Mod manager: enable/disable installed mods and merge their outfit info into one archive.

Installed mods are the ``bigfile._mod.<name>.000.000.nfo`` files in the game folder (enabled) and
``... .nfo.disabled`` (disabled).  Mods built by avtool also leave a record in
``<game>/mods/_installed/<name>.json`` with their ``outfit_info`` (names, descriptions,
rarities).  Those edits all land in ONE shared game table (the item catalog in
globalreplayinfo), so no single mod may override it: ``apply()`` merges the edits of every
enabled mod, in the manager's order (later wins), into the mod ``avtool_outfit_info``.

Icons are ordinary texture replacements of each outfit's own image file and stay in the mod's
own archive.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import shutil
from dataclasses import dataclass, field, fields as dc_fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..archive.names import fnv1a64, tiger_path
from ..formats import locstr
from . import catalog as CAT
from . import weapons
from . import api, custom, modbuild

log = logging.getLogger(__name__)

MERGED = "avtool_outfit_info"
STRING_BASE = 60000            # new string ids (u16 refs; vanilla strings end at 32,541)
FIELDS = ("name", "description", "obtained", "rarity")


class ManagerError(ValueError):
    pass


def registry(game_dir: Path) -> Path:
    p = Path(game_dir) / "mods" / "_installed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _state_path(game_dir: Path) -> Path:
    return registry(game_dir) / "manager.json"


def load_state(game_dir: Path) -> dict:
    p = _state_path(game_dir)
    st = {"order": [], "disabled_info": []}
    if p.is_file():
        try:
            st.update(json.loads(p.read_text()))
        except ValueError:
            log.warning("manager.json unreadable; starting fresh")
    return st


def save_state(game_dir: Path, st: dict) -> None:
    _state_path(game_dir).write_text(json.dumps(st, indent=1))


@dataclass
class ModInfo:
    name: str
    enabled: bool
    nfo: Optional[Path]                 # None: an outfit-info-only mod (no archive)
    record: Optional[dict] = None       # avtool registry record
    overrides: List[str] = field(default_factory=list)      # DRM names (or hashes) its archive replaces
    dlcindex: Optional[int] = None

    @property
    def avtool(self) -> bool:
        return self.record is not None

    @property
    def outfit_info(self) -> dict:
        return (self.record or {}).get("outfit_info") or {}

    @property
    def new_outfits(self) -> list:
        return (self.record or {}).get("new_outfits") or []

    @property
    def new_weapons(self) -> Optional[dict]:
        return (self.record or {}).get("new_weapons")


def _nfo_name(n: Path) -> Optional[str]:
    s = n.name
    for suf in (".000.000.nfo", ".000.000.nfo.disabled"):
        if s.startswith("bigfile._mod.") and s.endswith(suf):
            return s[len("bigfile._mod."):-len(suf)]
    return None


def list_mods(game_dir: Path, names=None) -> List[ModInfo]:
    """Every installed mod (enabled first by the manager's order, then the rest by name)."""
    from ..archive.tiger import TigerSet
    import re
    G = Path(game_dir)
    st = load_state(G)
    mods: Dict[str, ModInfo] = {}
    for p in sorted(G.glob("bigfile._mod.*.000.000.nfo*")):
        nm = _nfo_name(p)
        if not nm or nm in (MERGED, weapons.weaponbuild.NAME):
            continue
        en = p.name.endswith(".nfo")
        if nm in mods and mods[nm].enabled:
            continue
        mi = ModInfo(nm, en, p)
        try:
            m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
            mi.dlcindex = int(m.group(1)) if m else None
        except OSError:
            pass
        tiger = G / f"bigfile._mod.{nm}.000.000.tiger"
        if tiger.is_file():
            try:
                s = TigerSet(p, None, main_file=tiger)
                for h in s.records["hash"]:
                    h = int(h)
                    n = names.get(h) if names is not None else None
                    mi.overrides.append(n or f"{h:016X}")
                s.close()
            except Exception as x:
                log.warning("could not read %s: %s", tiger.name, x)
        mods[nm] = mi
    for f in sorted(registry(G).glob("*.json")):
        if f.name == "manager.json":
            continue
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        nm = rec.get("name") or f.stem
        if nm in mods and rec.get("archive") is False:
            # an outfit-info-only mod: an archive of the same name is a stale build
            mods[nm] = ModInfo(nm, nm not in st.get("disabled_info", []), None, rec)
        elif nm in mods:
            mods[nm].record = rec
        elif rec.get("outfit_info") or rec.get("new_outfits") or rec.get("new_weapons"):
            mods[nm] = ModInfo(nm, nm not in st.get("disabled_info", []), None, rec)
    order = [n for n in st.get("order", []) if n in mods]
    rest = sorted(n for n in mods if n not in order)
    return [mods[n] for n in order + rest]


def set_enabled(game_dir: Path, name: str, enabled: bool) -> None:
    G = Path(game_dir)
    on = G / f"bigfile._mod.{name}.000.000.nfo"
    off = G / f"bigfile._mod.{name}.000.000.nfo.disabled"
    try:
        if on.exists() and off.exists():
            # a reinstall next to an older disabled copy: the newer file is the real one
            (off if on.stat().st_mtime >= off.stat().st_mtime else on).unlink()
        if enabled and off.exists():
            import re as _re
            mine = _re.search(r"\bdlcindex (\d+)", off.read_text(errors="replace"))
            if mine:
                my_dlc = int(mine.group(1))
                active_used = modbuild.used_dlcindices(G)
                conflicting = [nfo for other, nfo in active_used.items() if other == my_dlc and not nfo.startswith(f"bigfile._mod.{name}.")]
                if conflicting:
                    # Automatically renumber this mod to a free dlcindex
                    tiger = G / f"bigfile._mod.{name}.000.000.tiger"
                    if tiger.is_file():
                        new_pkg = modbuild.pick_package(G, name)
                        import tempfile
                        with tempfile.TemporaryDirectory() as td:
                            modbuild.renumber(tiger, Path(td), new_pkg, name, G)
                            shutil.copyfile(Path(td) / tiger.name, tiger)
                            shutil.copyfile(Path(td) / off.name, off)
                        log.info("auto-renumbered %s from conflicting dlcindex %d to %d", name, my_dlc, new_pkg)
                    else:
                        raise ManagerError(f"{name} uses archive index {my_dlc}, like the enabled {conflicting[0]}; rebuild "
                                           f"{name} (Build && Install) to give it a free index, or disable the other")
            off.rename(on)
        elif not enabled and on.exists():
            on.rename(off)
    except PermissionError:
        raise ManagerError("cannot rename the mod's .nfo: the game is probably running -- close it first")
    st = load_state(G)
    dis = set(st.get("disabled_info", []))
    (dis.discard if enabled else dis.add)(name)
    st["disabled_info"] = sorted(dis)
    save_state(G, st)


def clear_disabled(game_dir: Path, name: str) -> None:
    """After installing a fresh .nfo: drop an older .nfo.disabled of the same mod."""
    off = Path(game_dir) / f"bigfile._mod.{name}.000.000.nfo.disabled"
    if off.exists():
        try:
            off.unlink()
        except OSError:
            pass


def set_order(game_dir: Path, names: List[str]) -> None:
    st = load_state(Path(game_dir))
    st["order"] = list(names)
    save_state(Path(game_dir), st)


def delete_mod(game_dir: Path, name: str) -> List[Path]:
    """Delete an installed archive mod (its .tiger/.nfo files, registry record, and state entries)."""
    G = Path(game_dir)
    if name == MERGED:
        raise ManagerError(f"{name} is generated automatically and cannot be deleted directly")
    prefix = f"bigfile._mod.{name}.000."
    removed: List[Path] = []
    targets = [p for p in sorted(G.glob(f"{prefix}*")) if p.is_file() and p.name.startswith(prefix)]
    reg = registry(G) / f"{name}.json"
    if reg.is_file():
        targets.append(reg)
    try:
        for t in targets:
            t.unlink()
            removed.append(t)
    except PermissionError:
        raise ManagerError(f"cannot delete {name}: the game is probably running -- close it first")
    st = load_state(G)
    st["order"] = [n for n in st.get("order", []) if n != name]
    st["disabled_info"] = [n for n in st.get("disabled_info", []) if n != name]
    save_state(G, st)
    return removed


def register(game_dir: Path, name: str, outfit_info: dict, mod_dir: Optional[Path], archive: bool = True,
             new_outfits: Optional[list] = None, new_weapons: Optional[dict] = None) -> Path:
    """Record an installed avtool mod (called by ``avtool pack --install``).  A mod without an
    archive (outfit info only) disables a stale archive of the same name."""
    G = Path(game_dir)
    p = registry(G) / f"{name}.json"
    rec = {"name": name, "source": str(mod_dir) if mod_dir else None, "archive": archive,
           "outfit_info": outfit_info, "new_outfits": new_outfits or []}
    if new_weapons:
        rec["new_weapons"] = new_weapons
    if not archive:
        on = G / f"bigfile._mod.{name}.000.000.nfo"
        if on.exists():
            off = G / f"bigfile._mod.{name}.000.000.nfo.disabled"
            try:
                if off.exists():
                    off.unlink()
                on.rename(off)
            except PermissionError:
                raise ManagerError("cannot disable the old archive of this mod: the game is probably running")
        st = load_state(G)
        st["disabled_info"] = [n for n in st.get("disabled_info", []) if n != name]
        save_state(G, st)
    p.write_text(json.dumps(rec, indent=1))
    st = load_state(Path(game_dir))
    if name not in st["order"]:
        st["order"].append(name)
        save_state(Path(game_dir), st)
    return p


# ------------------------------------------------------------------------------ merging
@dataclass
class Merged:
    edits: Dict[int, dict]                   # item offset -> {field: (value, mod)}
    lines: List[str]
    conflicts: List[str]


def merge(cat: CAT.Catalog, mods: List[ModInfo]) -> Merged:
    edits: Dict[int, dict] = {}
    lines, conflicts = [], []
    for mi in mods:
        if not mi.enabled:
            continue
        for key, v in mi.outfit_info.items():
            try:
                it = cat.find(v.get("hash") and f"item_{int(v['hash']):08x}" or key)
            except KeyError as x:
                lines.append(f"{mi.name}: {x}")
                continue
            e = edits.setdefault(it.offset, {})
            for f in FIELDS:
                if v.get(f) in (None, ""):
                    continue
                if f in e and e[f][0] != v[f]:
                    conflicts.append(f"{it.key} {f}: '{mi.name}' overrides '{e[f][1]}'")
                e[f] = (v[f], mi.name)
    return Merged(edits, lines, conflicts)


def build_merged(fs, game_dir: Path, mods: List[ModInfo], out_dir: Optional[Path] = None):
    """(tiger, nfo, lines) of the merged outfit-info mod, or (None, None, lines) if nothing to merge."""
    G = Path(game_dir)
    cat = CAT.load(fs)
    mg = merge(cat, mods)
    lines = list(mg.lines)
    lines += [f"conflict: {c}" for c in mg.conflicts]
    from . import newoutfits as NO
    # Build the specs by field name and keep the known ones only: a record written by a newer
    # VISION (or by hand) must not abort the whole merge with a TypeError.
    known_fields = {f.name for f in dc_fields(NO.Spec)}
    specs = []
    for mi in mods:
        if not mi.enabled:
            continue
        for d in (mi.record or {}).get("new_outfits", []):
            extra = sorted(set(d) - known_fields)
            if extra:
                lines.append(f"{mi.name}: ignoring unknown new-outfit field(s) {', '.join(extra)} "
                             f"(made with a newer VISION?)")
            specs.append(NO.Spec(**{k: v for k, v in d.items() if k in known_fields}))
    seen_ids = {}
    for sp in specs:
        if sp.outfit_id in seen_ids:
            raise ManagerError(f"new outfits {seen_ids[sp.outfit_id]} and {sp.mod}/{sp.key} have the same id")
        seen_ids[sp.outfit_id] = f"{sp.mod}/{sp.key}"
    if not mg.edits and not specs:
        return None, None, lines + ["no outfit info or new outfits in the enabled mods"]
    by_off = {it.offset: it for it in cat.items}
    taken = set(cat.strings)
    next_id = STRING_BASE
    new_strings: List[Tuple[int, bytes, str]] = []

    def new_string(template_id: int, text: str, label: str) -> int:
        nonlocal next_id
        while next_id in taken:
            next_id += 1
        if next_id > 0xFFFF:
            raise ManagerError("out of string ids")
        sid = next_id
        taken.add(sid)
        new_strings.append((sid, locstr.with_text(cat.strings.get(template_id), text, all_locales=True), label))
        return sid

    outfit_changed = False
    for off, e in sorted(mg.edits.items()):
        it = by_off[off]
        done = []
        if "rarity" in e:
            r = CAT.rarity_value(e["rarity"][0])
            cat.table.set_byte(off + 7, r)
            done.append(f"rarity {CAT.RARITY_NAME[r]}")
        if "name" in e:
            sid = new_string(it.name_id, str(e["name"][0]), f"name of {it.key}")
            cat.table.set_u16_ref(off, sid)
            done.append(f"name '{e['name'][0]}' (string {sid})")
        if "description" in e:
            # catalog node: +2 = how it is obtained ("Acquired through the online Marketplace."),
            # +4 = the description; the colourway record (+0x14) gets it too
            tpl = cat.table.s6.get(off + 4, it.desc_id)
            sid = new_string(tpl, str(e["description"][0]), f"description of {it.key}")
            cat.table.set_u16_ref(off + 4, sid)
            if cat.outfits is not None and it.colourway is not None and it.colourway + 0x14 in cat.outfits.s6:
                cat.outfits.set_u16_ref(it.colourway + 0x14, sid)
                outfit_changed = True
            done.append(f"description (string {sid})")
        if "obtained" in e:
            sid = new_string(it.desc_id, str(e["obtained"][0]), f"obtained text of {it.key}")
            cat.table.set_u16_ref(off + 2, sid)
            done.append(f"obtained text (string {sid})")
        who = sorted({v[1] for v in e.values()})
        lines.append(f"{it.key} ({it.name or '?'}): " + ", ".join(done) + f"  [{', '.join(who)}]")
    cat_payload, cat_ref = bytes(cat.table.payload), None
    out_payload, out_ref = bytes(cat.outfits.payload) if cat.outfits is not None else None, None
    puppet_ovs = []
    if specs:
        from ..formats.dtp import DTP
        od, cd = DTP(out_payload), DTP(cat_payload)
        try:
            added = NO.add_all(fs, specs, od, cd, new_string, registry(G) / "hero_puppets.json")
        except NO.OutfitError as x:
            raise ManagerError(str(x))
        lines += added.lines
        puppet_ovs = added.overrides
        if added.bindings:
            mine = set(added.bindings)
            # the mod each merged puppet was READ from (e.g. ps4_spiderman, the only source of Spider-Man's
            # puppets): its edits are already inside the merged copy, which always loads above every other mod
            src = {}
            for d in mine:
                try:
                    src[d.lower()] = api.active_entry(fs, d).set.label.removeprefix("_mod.")
                except Exception:
                    src[d.lower()] = None
            def fights(mi):
                hit = [o.lower().split("\\")[-1].removesuffix(".drm") for o in mi.overrides]
                return any(h in mine and src.get(h) != mi.name for h in hit)
            rival = [mi.name for mi in mods if mi.enabled and mi.nfo is not None and fights(mi)]
            if rival:
                lines.append(f"WARNING: {', '.join(rival)} replace puppet DRMs themselves and will fight the "
                             f"merged native component bindings; disable them (or turn their edits into "
                             f"new_outfits native_components)")
        cat_payload, cat_ref = cd.serialize(), cd.new_ref_size
        out_payload, out_ref = od.serialize(), od.new_ref_size
        outfit_changed = True
    m = copy.deepcopy(cat.manifest)
    reps = [modbuild.Replacement(CAT.DTP, CAT.CATALOG_DTP, cat_payload, 0, "item catalog", ref_size=cat_ref)]
    extra = []
    ti, tl = cat.string_template
    for sid, payload, label in new_strings:
        i2, l2 = copy.copy(ti), copy.copy(tl)
        custom.retag(i2, l2, CAT.STRING, sid)
        extra.append((i2, l2))
        reps.append(modbuild.Replacement(CAT.STRING, sid, payload, 0, label, ref_size=0xA0))
    ovs = [modbuild.Override(CAT.CATALOG_DRM, m, reps, extra)]
    if outfit_changed:
        ovs.append(modbuild.Override(CAT.OUTFIT_DRM, copy.deepcopy(cat.outfit_manifest),
                                     [modbuild.Replacement(CAT.DTP, CAT.OUTFIT_DTP, out_payload, 0,
                                                           "outfit table", ref_size=out_ref)]))
    ovs += puppet_ovs
    out_dir = Path(out_dir) if out_dir else registry(G) / "merged_build"
    pkg = modbuild.pick_package(G, MERGED)
    tiger, nfo, blines = modbuild.build(ovs, MERGED, out_dir, pkg, G)
    problems = modbuild.lint(tiger, [o.drm for o in ovs])
    if problems:
        raise ManagerError("self-check of the merged mod failed: " + "; ".join(problems[:5]))
    lines += [l for l in blines if l.startswith("wrote")]
    if outfit_changed:
        base_origin = getattr(cat, "outfit_origin", None)
        if base_origin and not base_origin.startswith("update") and base_origin != "base":
            lines.append(f"merged outfit table built on top of '{base_origin}' (dlcindex {pkg})")
    return tiger, nfo, lines


GATE_MARK = b"DENIED:no-active-outfit"


def mesh_gate(game_dir: Path) -> Optional[str]:
    """Name of a hook DLL in the game folder that keeps mod archives from serving charactermesh DRMs.
    The ARIF framework's DRM gate only lets a mod archive answer a charactermesh__ request while one of
    ARIF's own outfits is equipped, so avtool's new and replaced meshes are not found and the game stops
    with "Error while reading game data"."""
    for n in ("version.dll", "dinput8.dll", "winmm.dll", "dxgi.dll", "d3d11.dll"):
        f = Path(game_dir) / n
        try:
            if f.is_file() and f.stat().st_size < 50_000_000 and GATE_MARK in f.read_bytes():
                return n
        except OSError:
            pass
    return None


def gate_warning(game_dir: Path) -> Optional[str]:
    n = mesh_gate(game_dir)
    if not n:
        return None
    return (f"WARNING: {n} in the game folder (ARIF framework) blocks mod archives from serving character "
            f"meshes unless one of ARIF's own outfits is equipped; avtool mods that add or replace meshes "
            f"will stop the game with 'Error while reading game data'. Rename {n} (e.g. to {n}.off) while "
            f"using them.")


def resolve_conflicts(game_dir: Path) -> List[str]:
    """Scan active/installed mods in the game directory. If any active mods share a colliding
    dlcindex (e.g. from being manually copied or installed with older tools), renumber colliding
    mods so each gets a unique dlcindex."""
    G = Path(game_dir)
    lines = []
    seen: Dict[int, Path] = {}
    for p in sorted(G.glob("bigfile._mod.*.000.000.nfo")):
        nm = _nfo_name(p)
        if not nm or nm in (MERGED, weapons.weaponbuild.NAME):
            continue
        import re as _re
        m = _re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
        if not m:
            continue
        dlc = int(m.group(1))
        if dlc not in seen:
            seen[dlc] = p
        else:
            # Collision! Renumber the subsequent mod
            tiger = G / f"bigfile._mod.{nm}.000.000.tiger"
            if tiger.is_file():
                new_pkg = modbuild.pick_package(G, nm)
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    modbuild.renumber(tiger, Path(td), new_pkg, nm, G)
                    shutil.copyfile(Path(td) / tiger.name, tiger)
                    shutil.copyfile(Path(td) / p.name, p)
                msg = f"Auto-renumbered {nm} from colliding dlcindex {dlc} (clashed with {seen[dlc].name}) to free index {new_pkg}"
                log.info(msg)
                lines.append(msg)
                seen[new_pkg] = p
            else:
                lines.append(f"Warning: {nm} has colliding dlcindex {dlc} but missing tiger archive")
    return lines


def apply(game_dir: Path, fs=None) -> List[str]:
    """Merge the outfit info of the enabled mods and install (or disable) the merged mod."""
    from ..archive.vfs import GameFS
    G = Path(game_dir)
    conflict_lines = resolve_conflicts(G)
    fs = fs or GameFS(G, include_mods=True)
    mods = list_mods(G, fs.names)
    lines = list(conflict_lines)
    gw = gate_warning(G)
    if gw and any(mi.enabled and mi.nfo is not None
                  and (mi.new_outfits or any("charactermesh__" in str(o).lower() for o in mi.overrides))
                  for mi in mods):
        lines.append(gw)
    cat_hash = fnv1a64(tiger_path(CAT.CATALOG_DRM))
    rival = [mi.name for mi in mods if mi.enabled and mi.nfo is not None
             and any(o.lower().endswith(f"{CAT.CATALOG_DRM}.drm") or o == f"{cat_hash:016X}"
                     for o in mi.overrides)]
    if rival:
        lines.append(f"WARNING: {', '.join(rival)} replace the item catalog itself and will fight the merged "
                     f"outfit info; disable them (or turn their edits into outfit_info)")
    tiger, nfo, bl = build_merged(fs, G, mods)
    lines += bl
    # the weapon catalogue is worked out before anything changes and written after the archives
    for key, st in list(getattr(fs, "sets", {}).items()):   # our old weapon archive is about to be replaced
        if st.label == f"_mod.{weapons.weaponbuild.NAME}":
            st.close()
            del fs.sets[key]
    try:
        snap = weapons.collect(G, mods, fs.names)
    except (ValueError, KeyError, OSError) as x:
        raise ManagerError(f"could not build the custom weapons: {x}")
    lines += snap.lines
    on = G / f"bigfile._mod.{MERGED}.000.000.nfo"
    off = G / f"bigfile._mod.{MERGED}.000.000.nfo.disabled"
    previous = {p: p.read_bytes() for p in (G / f"bigfile._mod.{MERGED}.000.000.tiger", on, off) if p.exists()}
    try:
        if tiger is None:
            if on.exists():
                if off.exists():
                    off.unlink()
                on.rename(off)
                lines.append("merged outfit info disabled (nothing to merge)")
            _publish_weapons(G, snap, previous, lines)
            return lines
        shutil.copyfile(tiger, G / tiger.name)
        shutil.copyfile(nfo, on)
        if off.exists():
            try:
                off.unlink()
            except OSError:
                pass
    except PermissionError:
        raise ManagerError("cannot write the merged mod into the game folder: the game is probably running -- "
                           "close it and apply again")
    lines.append(f"installed merged outfit info ({MERGED})")
    _publish_weapons(G, snap, previous, lines)
    return lines


def _publish_weapons(G: Path, snap, previous: Dict[Path, bytes], lines: List[str]) -> None:
    """Install the weapon archive and swap in the new catalogue; on failure put the previous files back."""
    name = weapons.weaponbuild.NAME
    tiger, nfo, off = (G / f"bigfile._mod.{name}.000.000{s}" for s in (".tiger", ".nfo", ".nfo.disabled"))
    kept = {p: p.with_name(p.name + ".avtool_undo") for p in (tiger, nfo, off)}
    had = []
    try:
        for p, b in kept.items():
            if p.exists():
                shutil.copyfile(p, b)
                had.append(p)
        if snap.archive:
            shutil.copyfile(snap.archive[0], tiger)
            shutil.copyfile(snap.archive[1], nfo)
            off.unlink(missing_ok=True)
        elif nfo in had:                                 # nothing to add any more: switch it off
            os.replace(nfo, off)
        weapons.publish(G, snap.rows, snap.icons)
    except OSError as x:
        for p, b in kept.items():
            try:
                if p in had:
                    shutil.copyfile(b, p)
                    b.unlink()
                else:
                    p.unlink(missing_ok=True)
            except OSError as y:
                log.warning("could not restore %s: %s", p.name, y)
        merged = [G / f"bigfile._mod.{MERGED}.000.000{s}" for s in (".tiger", ".nfo", ".nfo.disabled")]
        for p in merged:
            try:
                if p in previous:
                    p.write_bytes(previous[p])
                elif p.suffix != ".tiger":
                    p.unlink(missing_ok=True)
            except OSError as y:
                log.warning("could not restore %s: %s", p.name, y)
        raise ManagerError(f"could not write the custom weapons ({x}); the previous set was kept "
                           f"(close the game if it is running)")
    for b in kept.values():
        b.unlink(missing_ok=True)
    if snap.archive:
        lines.append(f"installed custom weapon rows ({name})")
    if snap.rows:
        lines.append(f"weapon catalogue: {len(snap.rows)} custom design(s)")
