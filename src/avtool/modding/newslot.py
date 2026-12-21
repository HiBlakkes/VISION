"""New outfit slots (experimental): add an outfit to a hero as a copy of an existing one.

Where a hero's outfit lives (found 2026-10-21):
* globaloutfitdata DTP 1138808 -- outfit records (0x160 B) in one array (root at body+0x13CA0:
  ptr, u32 count): +0 key, +8 outfit id (what the wardrobe/equip code uses), +0x14 hero, +0x18 name,
  +0x1C description, +0x114 u16 hero object (2279 = Black Widow), +0x118 the outfit's INDEX in the
  hero's costume tables, +0x130 ptr/count of its colourway records (0xC0 B).
* globalreplayinfo DTP 1957241 -- the item catalog: root {u32 count, ptr} -> nodes of 0x1F8 B
  (name, obtained, description, rarity, icon id).
* every puppet DRM of the hero (black_widow, av1_puppet_black_widow, av1_ui_puppet_blackwidow,
  hc_npc_black_widow, ...) holds two identical-content DTPs indexed by that outfit index:
  - costume table: root {ptr, u32 count} -> 0x18 B entries {ptr parts, count, ptr token}, part ->
    variant {icon id, ptr charactermesh DRM name}
  - appearance table: {hero id, hero id, ptr, u32 count} -> 0x38 B entries (colourway sets, token)

The new outfit = clones of the template's records appended to every array (counts + 1), with a new
outfit id, key, token and name.
"""
from __future__ import annotations

import copy
import hashlib
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..formats import locstr
from ..formats.dtp import DTP
from . import api, catalog as CAT, custom, modbuild

OUTFIT_ROOT = 0x13CA0
OUT_REC, CW_REC, CAT_NODE, COST_REC, APP_REC = 0x160, 0xC0, 0x1F8, 0x18, 0x38


@dataclass
class NewOutfit:
    template_key: str              # outfit record key, e.g. "BlackWidow_25_Hooded"
    key: str                       # new outfit key, e.g. "BlackWidow_90_AvtoolTest"
    colourway_key: str             # e.g. "bw_avtooltest_default"
    token: str                     # costume-table token, e.g. "AvtoolTest"
    outfit_id: int                 # new outfit id (u32, unused by the game)
    name: str
    rarity: Optional[int] = None
    mesh: Optional[str] = None     # NEW charactermesh DRM name for the outfit (default: share the template's)
    mesh_template: Optional[str] = None   # existing charactermesh DRM the new one is copied from
    mesh_package_id: int = 3913100        # id of the new DRM's root DTP ("mesh package")


def _find_record(d: DTP, start: int, count: int, stride: int, key: str) -> int:
    P = d.ptrs
    for i in range(count):
        o = start + stride * i
        if d.cstr(P.get(o)) == key:
            return o
    raise KeyError(key)


def outfit_table(d: DTP):
    P = d.ptrs
    return P[OUTFIT_ROOT], d.u32(OUTFIT_ROOT + 8)


def build(fs, spec: NewOutfit, hero_drms: List[str], lines: List[str], string_base: int = 61000):
    """-> list of modbuild.Override (outfit table, catalog + strings, every hero puppet DRM)."""
    ovs = []
    # ---- outfit table ------------------------------------------------------------------
    oe = api.active_entry(fs, CAT.OUTFIT_DRM)
    om = fs.manifest(oe)
    oa = next(a for a in fs.assets(om, oe.name) if (a.res_type, a.res_id) == (CAT.DTP, CAT.OUTFIT_DTP))
    od = DTP(oa.parts[0].load())
    arr, n = outfit_table(od)
    tpl = _find_record(od, arr, n, OUT_REC, spec.template_key)
    ids = {od.u32(arr + OUT_REC * i + 8) for i in range(n)}
    if spec.outfit_id in ids:
        raise ValueError(f"outfit id {spec.outfit_id:08X} already used")
    hero = od.u32(tpl + 0x14)
    index = 1 + max(od.u32(arr + OUT_REC * i + 0x118) for i in range(n) if od.u32(arr + OUT_REC * i + 0x14) == hero)
    new = od.grow_array(OUTFIT_ROOT, OUTFIT_ROOT + 8, OUT_REC, (tpl - arr) // OUT_REC)
    od.set_ptr(new + 0, od.add_string(spec.key))
    od.set_u32(new + 8, spec.outfit_id)
    od.set_u32(new + 0x118, index)
    cw_tpl = od.ptrs[new + 0x130]
    cw = od.clone(cw_tpl, CW_REC)
    od.set_ptr(cw + 0, od.add_string(spec.colourway_key))
    od.set_u32(cw + 8, (spec.outfit_id ^ 0x5A5A5A5A) & 0xFFFFFFFF)
    od.set_u32(cw + 0xC, 0xFFFFFFFF)
    od.set_ptr(new + 0x130, cw)
    od.set_u32(new + 0x138, 1)
    lines.append(f"outfit table: '{spec.key}' id {spec.outfit_id:08X} = copy of {spec.template_key} "
                 f"(hero {hero:08X}, costume index {index}); colourway '{spec.colourway_key}'")
    # ---- catalog -------------------------------------------------------------------------
    ce = api.vanilla_entry(fs, CAT.CATALOG_DRM)
    cm = fs.manifest(ce)
    A = {(a.res_type, a.res_id): a for a in fs.assets(cm, ce.name)}
    cd = DTP(A[(CAT.DTP, CAT.CATALOG_DTP)].parts[0].load())
    cnt, carr = cd.u32(0), cd.ptrs[8]
    tpl_icons = {od.ids.get(tpl + 0x60), od.ids.get(od.ptrs[tpl + 0x130] + 0x30)} - {None}
    cat_tpl = None
    for i in range(cnt):
        o = carr + CAT_NODE * i
        if cd.ids.get(o + 0x48) in tpl_icons and cd.cstr(cd.ptrs.get(o + 0x20)) == "PlayerOutfit":
            cat_tpl = o
            break
    if cat_tpl is None:
        raise KeyError(f"no catalog node for {spec.template_key}")
    max_idx = max(cd.u32(carr + CAT_NODE * i + 0xC) for i in range(cnt))
    node = cd.grow_array(8, 0, CAT_NODE, (cat_tpl - carr) // CAT_NODE)
    cd.set_u32(node + 0xC, max_idx + 1)
    cd.set_u32(node + 0x10, (spec.outfit_id * 2654435761) & 0xFFFFFFFF)
    if spec.rarity is not None:
        cd.body[node + 7] = spec.rarity
    # node +0x134 = 2 (outfit item), +0x1B4 = index of its record in the outfit table, +0x1B8 colourway
    if cd.u32(node + 0x134) != 2 or cd.u32(node + 0x1B4) != (tpl - arr) // OUT_REC:
        raise ValueError("catalog node layout not as expected (+0x134 / +0x1B4)")
    cd.set_u32(node + 0x1B4, n)                      # the new record is element n of the grown array
    # strings
    sid = string_base
    while (CAT.STRING, sid) in A:
        sid += 1
    name_payload = locstr.with_text(None, spec.name, all_locales=True)
    cd.set_u16(node + 0, sid)
    od.set_u16(new + 0x18, sid)
    od.set_u16(cw + 0x10, sid)
    lines.append(f"catalog: node #{cnt} (index {max_idx + 1}) copy of the template's, name '{spec.name}' (string {sid})")
    ti, tl = next((i, l) for i, l in zip(cm.ids, cm.locs) if i.res_type == CAT.STRING)
    i2, l2 = copy.copy(ti), copy.copy(tl)
    custom.retag(i2, l2, CAT.STRING, sid)
    cat_reps = [modbuild.Replacement(CAT.DTP, CAT.CATALOG_DTP, cd.serialize(), 0, "catalog + new outfit",
                                     ref_size=cd.new_ref_size),
                modbuild.Replacement(CAT.STRING, sid, name_payload, 0, "new outfit name", ref_size=0xA0)]
    ovs.append(modbuild.Override(CAT.CATALOG_DRM, copy.deepcopy(cm), cat_reps, [(i2, l2)]))
    ovs.append(modbuild.Override(CAT.OUTFIT_DRM, copy.deepcopy(om),
                                 [modbuild.Replacement(CAT.DTP, CAT.OUTFIT_DTP, od.serialize(), 0,
                                                       "outfit table + new outfit", ref_size=od.new_ref_size)]))
    # ---- hero puppet DRMs ------------------------------------------------------------------
    tpl_token = None
    for drm in hero_drms:
        e = api.vanilla_entry(fs, drm)
        m = fs.manifest(e)
        reps = []
        for a in fs.assets(m, e.name):
            if a.res_type != CAT.DTP:
                continue
            if not a.parts[0].ref_size:
                continue
            raw = a.parts[0].load()
            try:
                d = DTP(raw)
            except Exception:
                continue
            kind = None
            P = d.ptrs
            if 0 in P and d.u32(8) and not d.ids.get(0):                       # costume table?
                arr2, n2 = P[0], d.u32(8)
                if n2 == index and all(d.cstr(P.get(arr2 + COST_REC * i + 0x10)) for i in range(n2)):
                    kind = "costume"
            hero_obj = od.u16s.get(tpl + 0x114)
            if kind is None and 0x10 in P and hero_obj in [v for loc, (_t, v) in d.externals.items() if loc < 0x10]:
                arr2, n2 = P[0x10], d.u32(0x18)
                if n2 == index and all(d.cstr(P.get(arr2 + APP_REC * i + 0x30)) for i in range(n2)):
                    kind = "appearance"
            if kind is None:
                continue
            tidx = od.u32(tpl + 0x118)
            stride, tok_at = (COST_REC, 0x10) if kind == "costume" else (APP_REC, 0x30)
            src = arr2 + stride * tidx
            tpl_token = d.cstr(P[src + tok_at])
            ne = (d.grow_array(0, 8, stride, tidx) if kind == "costume" else d.grow_array(0x10, 0x18, stride, tidx))
            d.set_ptr(ne + tok_at, d.add_string(spec.token))
            if kind == "costume" and spec.mesh:
                # own part list -> own variant with the new mesh name
                parts = d.ptrs[ne + 0]
                np_ = d.clone(parts, 0x18)
                var = d.ptrs[np_ + 0]
                nv = d.clone(var, 0x28)
                d.set_ptr(nv + 8, d.add_string(spec.mesh))
                d.set_id(nv + 0, spec.mesh_package_id)
                d.set_ptr(np_ + 0, nv)
                d.set_ptr(ne + 0, np_)
            reps.append(modbuild.Replacement(CAT.DTP, a.res_id, d.serialize(), 0, f"{kind} table + {spec.token}",
                                             ref_size=d.new_ref_size))
        if not reps:
            lines.append(f"  {drm}: no costume tables found (skipped)")
            continue
        ovs.append(modbuild.Override(drm, m, reps))
        lines.append(f"  {drm}: {', '.join(r.label for r in reps)}")
    lines.append(f"hero tables: entry {index} '{spec.token}' = copy of '{tpl_token}'")
    if spec.mesh:
        ovs.append(new_mesh_drm(fs, spec, lines))
    return ovs


def new_mesh_drm(fs, spec: NewOutfit, lines: List[str]):
    """A charactermesh DRM that does not exist in the game: the template's manifest (every resource
    still read from the shipped archives) with its root DTP -- the "mesh package" the wardrobe uses
    to tell outfits apart -- copied under a new id, its outfit token renamed."""
    e = api.vanilla_entry(fs, spec.mesh_template)
    m = copy.deepcopy(fs.manifest(e))
    k = m.main_index
    ident, loc = m.ids[k], m.locs[k]
    a = next(a for a in fs.assets(fs.manifest(e), e.name) if (a.res_type, a.res_id) == (ident.res_type, ident.res_id))
    d = DTP(a.parts[0].load())
    old_tok = d.cstr(d.ptrs[0])
    d.set_ptr(0, d.add_string(spec.token))
    custom.retag(ident, loc, ident.res_type, spec.mesh_package_id)
    lines.append(f"new mesh DRM {spec.mesh}: copy of {spec.mesh_template}, package {spec.mesh_package_id} "
                 f"(token '{old_tok}' -> '{spec.token}')")
    return modbuild.Override(spec.mesh, m, [modbuild.Replacement(ident.res_type, spec.mesh_package_id, d.serialize(), 0,
                                                                 "mesh package", ref_size=d.new_ref_size)])
