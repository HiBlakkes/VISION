"""Weapon actor rows for custom shields and hammers (stage 2).

For every enabled design whose meshes have no row yet, Apply adds one model row and one appearance
row to each weapon actor of the hero, and copies the mesh's resources into those actors.  Everything
goes into one VISION-built mod, ``avtool_weapons``, on top of the tables the game would otherwise
load: existing rows keep their order and position, new rows are appended at the same index in every
actor of the hero.

Row layout (checked against the legacy starter packs): model row 0x18 = {group, count, name}; group
0x18 = {part, count, part name}; part 0x28 = {package id, path, variants, count, part name};
appearance row 0x38 = {symbols, count, group @0x10, ..., name @0x30}; group {.., part @8}; part 0x20 =
{part name, render object ref @8, variants, count}.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ..formats.dtp import DTP
from . import api, modbuild

NAME = "avtool_weapons"
MAX_ROWS = 32                      # the weapon selectors reject longer actor tables
# (actor, model table, appearance table); the first actor of each hero is the gameplay one
ACTORS = {
    "captain_america": (("wp_shield_captain_america", 3814359, 3814361),
                        ("ui_wp_shield_captain_america", 3814286, 3814288),
                        ("ui_wp_shield_captain_america_mainmenu", 3814291, 3814295),
                        ("emote_shield_captain_america", 3813339, 3813341)),
    "thor": (("wp_hammer_thor", 3839480, 3839484), ("emote_hammer_thor", 3839526, 3839527),
             ("ui_wp_hammer_thor", 3849514, 3849516)),
    "jane_foster": (("wp_jane_foster_mjolnir", 3895745, 3895751),
                    ("ui_wp_jane_foster_mjolnir", 3899948, 3899950),
                    ("ui_wp_hammer_jane_foster_02", 3899992, 3899994),
                    ("ui_wp_hammer_jane_foster_quinjet", 3901018, 3901020)),
}
# thrown hammer: the primary actor carries one marker row naming the hero; every variant gets the meshes
MARKERS = {"thor": ("pr_hammer", 3876359, 3876365, "HammerSelectorThor"),
           "jane_foster": ("pr_hammer_jane_foster", 3896005, 3896008, "HammerSelectorJane")}
_THOR = ("", "_charged", "_charged_maxpin1", "_charged_sequential_targeting", "_combo_1", "_combo_1_maxpin1",
         "_death_ball", "_maxpin1", "_perfect_charged", "_perfect_charged_maxpin1")
_JANE = ("", "_charged_sequential_targeting", "_charged_sequential_targeting_maxpin1", "_combo_1",
         "_combo_1_maxpin1", "_combo_ender", "_maxpin1", "_ultimate_heroic", "_ultimate_heroic_damage",
         "_ultimate_heroic_orbit", "_ultimate_heroic_shockwave")
PROJECTILES = {"thor": tuple("pr_hammer" + s for s in _THOR),
               "jane_foster": tuple("pr_hammer_jane_foster" + s for s in _JANE)}

Mesh = Tuple[int, str]             # (package id, path)


@dataclass
class Wanted:
    """The meshes one design needs rows for, for one hero."""
    who: str                       # <pack>:<design key>
    family: str
    part: str
    meshes: List[Tuple[str, Mesh]] # (role, mesh)


@dataclass
class Plan:
    overrides: List[modbuild.Override] = field(default_factory=list)
    rows: Dict[str, Dict[Mesh, Tuple[str, int]]] = field(default_factory=dict)   # hero -> mesh -> (name, index)
    dropped: Dict[Tuple[str, str], str] = field(default_factory=dict)            # (who, hero) -> reason
    lines: List[str] = field(default_factory=list)


class _Actor:
    """One actor DRM as the game would load it without VISION's own mods, edited in memory."""

    def __init__(self, fs, name: str):
        self.name = name
        self.entry = api.active_entry(fs, name, exclude_labels=api.MERGED_LABELS)
        self.manifest = copy.deepcopy(fs.manifest(self.entry))
        self.assets = {(a.res_type, a.res_id): a for a in fs.assets(self.manifest, self.entry.name)}
        self.have = {(i.res_type, i.res_id, l.chunk) for i, l in zip(self.manifest.ids, self.manifest.locs)}
        self.extra: list = []
        self.included = False
        self.tables: Dict[int, Tuple[DTP, int]] = {}
        self.changed: Set[int] = set()

    def table(self, rid: int) -> DTP:
        if rid not in self.tables:
            part = self.assets[(7, rid)].parts[0]
            self.tables[rid] = (DTP(part.load()), part.chunk)
        return self.tables[rid][0]

    def add_mesh(self, fs, path: str) -> None:
        m = fs.manifest(fs.resolve(path))
        for ident, loc in zip(m.ids, m.locs):
            key = (ident.res_type, ident.res_id, loc.chunk)
            if key not in self.have:
                self.have.add(key)
                self.extra.append((copy.copy(ident), copy.copy(loc)))

    def add_include(self, path: str) -> None:
        """List a mesh DRM among the actor's includes (as the legacy shield pack does).  Appended at
        the end: the game's own order is kept."""
        names = self.manifest.includes.split(b"\0")
        if path.encode("ascii") not in names:
            self.manifest.includes += path.encode("ascii") + b"\0"
            self.included = True

    def override(self) -> Optional[modbuild.Override]:
        if not self.changed and not self.extra and not self.included:
            return None
        manifest = self.manifest
        if manifest.main_index >= len(manifest.ids):      # "no main entry": stays so after entries are added
            manifest.main_index = 0xFFFFFFFF - len(self.extra)
        reps = []
        for rid in sorted(self.changed):
            d, chunk = self.tables[rid]
            payload = d.serialize()
            reps.append(modbuild.Replacement(7, rid, payload, chunk, f"weapon rows of {self.name}",
                                             ref_size=d.new_ref_size))
        return modbuild.Override(self.name, manifest, reps, self.extra)


# ------------------------------------------------------------------------------ table editing
def model_names(d: DTP) -> List[str]:
    P = d.ptrs
    return [d.cstr(P.get(P[0] + 24 * i + 16)) for i in range(d.u32(8))]


def model_meshes(d: DTP) -> Dict[Mesh, Tuple[str, int]]:
    """mesh -> (row name, row index) of every part in a weapon model table."""
    P, ids, out = d.ptrs, d.ids, {}
    for i in range(d.u32(8)):
        row = P[0] + 24 * i
        group = P.get(row)
        if group is None:
            continue
        for g in range(d.u32(row + 8)):
            parts = P.get(group + 24 * g)
            if parts is None:
                continue
            for k in range(d.u32(group + 24 * g + 8)):
                part = parts + 40 * k
                path = d.cstr(P.get(part + 8))
                if path and part in ids:
                    out.setdefault((ids[part], path.lower()), (d.cstr(P.get(row + 16)), i))
    return out


def _clear(d: DTP, loc: int) -> None:
    d.drop(0, loc)
    d.body[loc:loc + 8] = bytes(8)


def add_model_row(d: DTP, name: str, mesh: Mesh, part_name: str) -> None:
    row = d.grow_array(0, 8, 24, 0)
    group = d.clone(d.ptrs[row], 24)
    part = d.clone(d.ptrs[group], 40)
    d.respoint(row, group)
    d.respoint(group, part)
    d.set_u32(row + 8, 1)
    d.set_u32(group + 8, 1)
    d.set_id(part, mesh[0])
    d.respoint(part + 8, d.add_string(mesh[1]))
    _clear(d, part + 16)
    d.set_u32(part + 24, 0)
    s = d.add_string(part_name)
    d.respoint(part + 32, s)
    d.respoint(group + 16, s)
    d.respoint(row + 16, d.add_string(name))


def add_appearance_row(d: DTP, name: str, renderer: int, part_name: str) -> None:
    row = d.grow_array(16, 24, 56, 0)
    group = d.clone(d.ptrs[row + 16], 24)
    part = d.clone(d.ptrs[group + 8], 32)
    d.respoint(row + 16, group)
    d.respoint(group + 8, part)
    d.set_u32(group + 16, 1)
    _clear(d, row)
    d.set_u32(row + 8, 0)
    _clear(d, part + 16)
    d.set_u32(part + 24, 0)
    d.respoint(part, d.add_string(part_name))
    at = part + 8
    d.slots[2] = [(p, v) for p, v in d.slots[2] if (p & 0x1FFFFFF) * d.ext_scale != at]
    d.slots[2].append(((7 << 25) | (at // d.ext_scale), renderer))
    d.respoint(row + 48, d.add_string(name))


def copy_row(d: DTP, name: str, index: int) -> None:
    """Append a copy of row ``index`` (model or appearance table) under another name."""
    if len(d.ptrs) and 16 in d.ptrs:                 # appearance tables keep their array at +0x10
        row = d.grow_array(16, 24, 56, index)
        d.respoint(row + 48, d.add_string(name))
    else:
        row = d.grow_array(0, 8, 24, index)
        d.respoint(row + 16, d.add_string(name))


def renderer_of(fs, path: str) -> int:
    """The render-object reference (0x80000000 | id) named by a charactermesh DRM's root package."""
    e = fs.resolve(path)
    m = fs.manifest(e)
    root = m.ids[m.main_index]
    asset = next(a for a in fs.assets(m, e.name) if (a.res_type, a.res_id) == (root.res_type, root.res_id))
    refs = {v for t, v in DTP(asset.parts[0].load()).externals.values() if t == 7 and v & 0x80000000}
    if len(refs) != 1:
        raise ValueError(f"{len(refs)} render objects in the mesh package (need exactly 1)")
    return refs.pop()


def row_name(who: str, mesh: Mesh) -> str:
    return "VW_" + hashlib.sha1(f"{who}:{mesh[1]}".encode()).hexdigest()[:10]


# ------------------------------------------------------------------------------ planning
def plan(fs, wanted: List[Wanted]) -> Plan:
    out = Plan()
    renderers: Dict[str, int] = {}
    for family, actors in ACTORS.items():
        mine = sorted((w for w in wanted if w.family == family), key=lambda w: w.who)
        if not mine:
            continue
        loaded = [(_Actor(fs, a), mid, aid) for a, mid, aid in actors]
        main, mid, _aid = loaded[0]
        existing = model_meshes(main.table(mid))
        longest = max((model_names(a.table(m)) for a, m, _ in loaded), key=len)
        new: List[Tuple[str, Mesh, str, str]] = []           # (row name, mesh, part, design)
        for w in mine:
            add, why = [], None
            for _role, mesh in w.meshes:
                if mesh in existing or any(mesh == n[1] for n in new + add):
                    continue
                try:
                    if mesh[1] not in renderers:
                        renderers[mesh[1]] = renderer_of(fs, mesh[1])
                except Exception as x:
                    why = f"cannot use {mesh[1]}: {x}"
                    break
                add.append((row_name(w.who, mesh), mesh, w.part, w.who))
            if why is None and add and len(longest) + len(new) + len(add) > MAX_ROWS:
                why = f"{actors[0][0]} would pass {MAX_ROWS} rows, the most the selectors accept"
            if why:
                out.dropped[(w.who, family)] = why
            else:
                new += add
        rows = dict(existing)
        if new:
            for actor, m_id, a_id in loaded:
                md, ad = actor.table(m_id), actor.table(a_id)
                if md.u32(8) != ad.u32(24):
                    raise ValueError(f"{actor.name}: model and appearance tables differ in length")
                for k in range(md.u32(8), len(longest)):       # shorter tables: line the indices up
                    copy_row(md, longest[k], 0)
                    copy_row(ad, longest[k], 0)
                for name, mesh, part, _who in new:
                    add_model_row(md, name, mesh, part)
                    add_appearance_row(ad, name, renderers[mesh[1]], part)
                    actor.add_mesh(fs, mesh[1])
                    if family == "captain_america":
                        actor.add_include(mesh[1])
                actor.changed |= {m_id, a_id}
            for k, (name, mesh, _part, who) in enumerate(new):
                rows[mesh] = (name, len(longest) + k)
            out.lines.append(f"weapon rows: {len(new)} added to {len(loaded)} {family} weapon actors")
        out.rows[family] = rows
        for actor, _m, _a in loaded:
            ov = actor.override()
            if ov:
                out.overrides.append(ov)
        if family not in MARKERS:
            continue
        # thrown hammer
        primary, m_id, a_id, marker = MARKERS[family]
        for name in PROJECTILES[family]:
            actor = _Actor(fs, name)
            for _row, mesh, _part, _who in new:
                actor.add_mesh(fs, mesh[1])
            if name == primary:
                md, ad = actor.table(m_id), actor.table(a_id)
                if md.u32(8) == 3 and ad.u32(24) == 3:
                    copy_row(md, marker, 1)
                    copy_row(ad, marker, 1)
                    actor.changed |= {m_id, a_id}
                    out.lines.append(f"weapon rows: {marker} marker added to {primary}")
            ov = actor.override()
            if ov:
                out.overrides.append(ov)
    return out


def build(fs, game_dir: Path, overrides: list, out_dir: Path) -> Tuple[Path, Path, List[str]]:
    """The ``avtool_weapons`` archive.  Resources that come from packs are copied into it, so it does
    not point into another mod's archive after that mod is disabled."""
    packs = {s.dlcindex: s for s in fs.sets.values() if s.dlcindex >= modbuild.FIRST_MOD_DLCINDEX}
    pkg = modbuild.pick_package(game_dir, NAME)
    tiger, nfo, lines = modbuild.build(overrides, NAME, out_dir, pkg, game_dir, embed_from=packs)
    problems = modbuild.lint(tiger, [o.drm for o in overrides])
    if problems:
        raise ValueError("self-check of the weapon mod failed: " + "; ".join(problems[:5]))
    return tiger, nfo, lines
