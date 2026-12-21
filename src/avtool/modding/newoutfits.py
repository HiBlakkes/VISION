"""New outfits: extra costume slots for a hero, defined in mod.json and merged by the mod manager.

    "new_outfits": [{"key": "prime_alt", "base": "BlackWidow_13_StarkTech",
                     "name": "Prime", "description": "...", "rarity": "exotic"}]

A new outfit is a copy of a ``base`` outfit with its own outfit id, card (name, description,
rarity) and its own charactermesh DRM -- a name the game never shipped, e.g.
``charactermesh__black_widow__fortniteprime_prime_alt__body__body__default`` -- that the mod's
archive serves: a copy of the base outfit's mesh DRM (every resource still read from the game)
until the mod gives it a model of its own (a "targets" entry for that DRM name, like any outfit).

Proven in-game 2026-10-21 (see the project notes "new outfit slots"):
* outfit table (globaloutfitdata 1138808): a new 0x160-byte record (+8 outfit id, +0x118 costume
  index, +0x130 its colourway records);
* item catalog (globalreplayinfo 1957241): a new node whose +0x1B4 = the record's index;
* every puppet DRM of the hero (12 for Black Widow): costume table and appearance table, one more
  entry each (they must stay the same length), the costume entry pointing at the new mesh DRM by
  name and by its root DTP id ("mesh package", how the wardrobe tells outfits apart);
* removing the mod while the outfit is equipped falls back to the hero's default outfit.

Ids are stable (derived from mod name + key) because saves store the outfit id.
"""
from __future__ import annotations

import copy
import json
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from ..archive.names import fnv1a64
from ..formats import locstr
from ..formats.dtp import DTP
from ..formats.reloc import SLOT_ORDER
from . import api, catalog as CAT, custom, modbuild

OUTFIT_ROOT = 0x13CA0
OUT_REC, CW_REC, CAT_NODE, COST_REC, APP_REC = 0x160, 0xC0, 0x1F8, 0x18, 0x38
BIND_ROW, BIND_COMP = 0x30, 0x1C     # native component-binding rows and their component entries
OBJECT_TYPE = 14                     # object-definition resources of a ``dbi_*`` DRM
PACKAGE_BASE = 3920000          # new mesh-package DTP ids (vanilla shared counter ends ~3,909,005)


class OutfitError(ValueError):
    pass


@dataclass
class Spec:
    mod: str
    key: str
    base: str                    # outfit record key of the base outfit
    name: str = ""
    description: str = ""
    rarity: Optional[int] = None
    hero: str = ""               # hero part of the mesh names, e.g. black_widow
    token: str = ""              # costume token / mesh DRM outfit part
    mesh: str = ""               # the new charactermesh DRM
    base_mesh: str = ""          # the base outfit's charactermesh DRM
    package_id: int = 0          # root DTP id of the new mesh DRM
    outfit_id: int = 0
    icon: str = ""               # image file (mod folder) -> the outfit's own card images
    base_icons: List[str] = field(default_factory=list)      # [square, tall] image paths of the base outfit
    icons: List[str] = field(default_factory=list)           # [square, tall] image paths of the new outfit
    icon_ids: List[int] = field(default_factory=list)        # their DTP ids
    # {"include": [object DRM names or "*"], "exclude": [...]} -- the donor's native components
    # (separate objects such as Hulk's torn shirt) the new outfit inherits.  None: inherit none,
    # exactly as builds before 2026-11-06 did.
    native_components: Optional[dict] = None
    native_variant_selector: Optional[int] = None

    def record(self) -> dict:
        return asdict(self)


def _h32(s: str) -> int:
    h = fnv1a64(s)
    return (h ^ (h >> 32)) & 0xFFFFFFFF


def _sanitize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------------------ tables
def outfit_table(fs):
    e = api.active_entry(fs, CAT.OUTFIT_DRM)
    m = fs.manifest(e)
    a = next(a for a in fs.assets(m, e.name) if (a.res_type, a.res_id) == (CAT.DTP, CAT.OUTFIT_DTP))
    return DTP(a.parts[0].load()), m


def records(od: DTP) -> List[int]:
    arr, n = od.ptrs[OUTFIT_ROOT], od.u32(OUTFIT_ROOT + 8)
    return [arr + OUT_REC * i for i in range(n)]


def find_base(od: DTP, cat, what: str) -> int:
    """Outfit record offset for an outfit record key, a colourway key or an outfit's English name."""
    P = od.ptrs
    recs = records(od)
    for o in recs:
        if (od.cstr(P.get(o)) or "").lower() == what.lower():
            return o
    if cat is not None:                                   # the catalog is optional: a record key suffices
        try:
            it = cat.find(what)
            if it.outfit is not None:
                return it.outfit
        except KeyError:
            pass
    raise OutfitError(f"base outfit '{what}' not found (use a key from avtool outfits, e.g. BlackWidow_13_StarkTech)")


def hero_hints(base_key: str) -> List[str]:
    prefix = base_key.split("_")[0]                     # BlackWidow
    words = re.findall(r"[A-Z][a-z]*|[a-z]+", prefix)
    a = "_".join(w.lower() for w in words)
    # some puppets use another name (Kamala's UI puppets: msmarvel; Cap's main menu: captain)
    extra = _known_puppets().get("_aliases", {}).get(prefix, [])
    return list(dict.fromkeys([a, a.replace("_", "")] + extra))


def _costume(d: DTP, n_expect: int):
    P = d.ptrs
    if 0 in P and len(d.body) >= 12 and d.u32(8) == n_expect:
        arr = P[0]
        if arr + COST_REC * n_expect <= len(d.body) and \
                all(d.cstr(P.get(arr + COST_REC * i + 0x10)) for i in range(n_expect)) and _mesh_entry(d, arr):
            return arr
    return None


def _mesh_entry(d: DTP, arr: int) -> bool:
    """A real costume table: its first entry -> part list -> variant names a charactermesh DRM
    (Jane Foster's hair DRMs hold 7-entry tables of cutscene names that look alike otherwise)."""
    P = d.ptrs
    parts = P.get(arr)
    var = P.get(parts) if parts is not None else None
    name = d.cstr(P.get(var + 8)) if var is not None else None
    return bool(name) and name.lower().startswith("charactermesh__")


def _appearance(d: DTP, n_expect: int, hero_obj: int):
    P = d.ptrs
    # the owner (the hero's object) is an external ref in most heroes' tables, an id (slot 5) in
    # Spider-Man's (4070086 & co: +0/+8 id5 17204) -- accept both, or his appearance tables are skipped
    owners = [v for loc, (_t, v) in d.externals.items() if loc < 0x10] + [v for loc, v in d.ids.items() if loc < 0x10]
    if 0x10 in P and len(d.body) >= 0x1C and d.u32(0x18) == n_expect and hero_obj in owners:
        arr = P[0x10]
        if arr + APP_REC * n_expect <= len(d.body) and \
                all(d.cstr(P.get(arr + APP_REC * i + 0x30)) for i in range(n_expect)):
            return arr
    return None


def game_costume_count(od: DTP, hero: int) -> int:
    """Length of the hero's costume tables in the game: 1 + the highest costume index of the hero's
    own outfits (new outfits, keys "avtool_...", are left out)."""
    return 1 + max(od.u32(o + 0x118) for o in records(od) if od.u32(o + 0x14) == hero
                   and not (od.cstr(od.ptrs.get(o)) or "").startswith("avtool_"))


def _scan_puppet(fs, e, drm: str, n: int, hero_obj: int, only: set, stats: dict) -> Optional[List[int]]:
    """Resource ids of the hero's costume/appearance tables in one DRM (only the ids in ``only``
    when given: reading every DTP of a puppet DRM is the slow part of an install)."""
    try:
        m = fs.manifest(e)
    except Exception as x:
        stats["unreadable"] += 1
        stats.setdefault("first_error", f"{drm}: {x}")
        return None
    ids_ = []
    for a in fs.assets(m, e.name):
        if a.res_type != CAT.DTP or not a.parts[0].ref_size or (only and a.res_id not in only):
            continue
        try:
            raw = a.parts[0].load()
        except Exception as x:                          # reading / decrypting failed
            stats["bad_resource"] += 1
            stats.setdefault("first_error", f"{drm} resource {a.res_id}: {x}")
            continue
        try:
            d = DTP(raw)
        except Exception:                               # some other kind of resource: not a table
            continue
        try:
            if _costume(d, n) is not None or _appearance(d, n, hero_obj) is not None:
                ids_.append(a.res_id)
            elif 0 in d.ptrs and len(d.body) >= 12 and d.u32(8) and d.cstr(d.ptrs.get(d.ptrs[0] + 0x10)):
                stats["other_count"].add(d.u32(8))       # a costume-like table of another length
        except Exception as x:                          # an odd resource must not stop the scan
            stats["bad_resource"] += 1
            stats.setdefault("first_error", f"{drm} resource {a.res_id}: {x}")
    if only and set(ids_) != only:
        return None
    return ids_ or None


def find_puppets(fs, od: DTP, base: int, cache_path: Optional[Path] = None,
                 n_expect: Optional[int] = None) -> List[str]:
    """Every DRM holding the hero's costume + appearance tables (cached per hero object id)."""
    hero_obj = od.u16s.get(base + 0x114)
    why_not = _known_puppets().get("_unsupported", {}).get(str(hero_obj))
    if why_not:
        raise OutfitError(f"{od.cstr(od.ptrs[base])}: {why_not}")
    cache = {}
    if cache_path and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text())
        except ValueError:
            cache = {}
    got = cache.get(str(hero_obj))
    if isinstance(got, dict) and set(_known_puppets().get(str(hero_obj), [])) <= set(got):
        return list(got)
    if isinstance(got, dict):
        cache.pop(str(hero_obj))          # an incomplete scan (old name list): scan again
    if isinstance(got, list):
        cache.pop(str(hero_obj))          # older cache without table ids: rescan
    hero = od.u32(base + 0x14)
    # the game's own count: during a merge ``od`` already holds the new outfits (pass n_expect)
    n = n_expect or game_costume_count(od, hero)
    hints = hero_hints(od.cstr(od.ptrs[base]))
    known = _known_puppets().get(str(hero_obj), [])
    if known:
        names = sorted(known)       # the complete, checked list ships with avtool: read only those
    else:                           # a hero avtool has no list for: search by name
        names = sorted({x.split("\\")[-1][:-4] for x in fs.names.names.values()
                        if re.match(r"pcx64-w\\[^\\]*\.drm$", x) and "charactermesh" not in x
                        and any(h in x.lower() for h in hints)})
    out = {}
    stats = {"names": len(names), "missing": 0, "unreadable": 0, "bad_resource": 0, "other_count": set()}
    first_error = None
    table_ids = _known_puppets().get("_table_ids", {}).get(str(hero_obj), {})
    for drm in names:
        try:
            e = api.active_entry(fs, drm)
        except FileNotFoundError:
            stats["missing"] += 1
            continue
        found = _scan_puppet(fs, e, drm, n, hero_obj, set(table_ids.get(drm) or ()), stats)
        if found is None and table_ids.get(drm):
            found = _scan_puppet(fs, e, drm, n, hero_obj, set(), stats)      # listed ids did not fit: scan all
        if found:
            # most puppets hold both tables; some (e.g. av1_ui_puppet_ironman_spaceoms) only the
            # costume table -- every table found gets the new entries, so each stays complete
            out[drm] = found
    first_error = stats.pop("first_error", None)
    if not out:
        why = [f"{stats['names']} candidate DRM names (hints {hints})"]
        if not stats["names"]:
            why.append("the name list is missing: update avtool (it ships the game's name list)")
        if stats["missing"]:
            why.append(f"{stats['missing']} not in the game's archives")
        if stats["unreadable"] or stats["bad_resource"]:
            why.append(f"{stats['unreadable']} DRMs and {stats['bad_resource']} resources could not be read "
                       f"(first: {first_error}) -- wrong TigerDecrypt.exe version or damaged game files")
        if stats["other_count"]:
            why.append(f"costume tables with {sorted(stats['other_count'])[:5]} entries instead of {n} "
                       f"(another mod changes this hero's outfits?)")
        raise OutfitError(f"no puppet DRMs found for the hero of {od.cstr(od.ptrs[base])}: " + "; ".join(why))
    lost = [k for k in known if k not in out]
    if lost:
        # every puppet of the hero must get the new entries, or the game indexes past the end of a
        # shorter table (seen: "Out of memory, requested 20 GB" at startup)
        raise OutfitError(f"only {len(out)} of the {len(known)} puppet DRMs of the hero of {od.cstr(od.ptrs[base])} "
                          f"could be read (missing: {', '.join(lost[:6])}{' ...' if len(lost) > 6 else ''}); "
                          f"nothing was installed. Check {KEYS_HINT}")
    if cache_path:
        cache[str(hero_obj)] = out
        cache_path.write_text(json.dumps(cache, indent=1))
    return list(out)


KEYS_HINT = "that TigerDecrypt.exe is v2.8.2 and let Steam verify the game files"


_KNOWN: Optional[dict] = None


def _known_puppets() -> dict:
    global _KNOWN
    if _KNOWN is None:
        _KNOWN = _load_known()
    return _KNOWN


def _load_known() -> dict:
    from ..core.paths import data_file
    try:
        return json.loads(data_file("known_puppets.json").read_text())
    except (OSError, ValueError):
        return {}


def puppet_tables(cache_path: Optional[Path], hero_obj: int, drm: str) -> Optional[List[int]]:
    try:
        got = json.loads(cache_path.read_text()).get(str(hero_obj), {}).get(drm)
        if got:
            return got
    except Exception:
        pass
    return _known_puppets().get("_table_ids", {}).get(str(hero_obj), {}).get(drm)


# ------------------------------------------------------- native component bindings
def _binding(d: DTP, n_expect: int) -> Optional[int]:
    """Row-array offset when ``d`` is a native component-binding table, else None.

    Body layout (offsets after the reloc table has been parsed):
        +0x08 ptr -> 48-byte rows      +0x10 u32 -> row count
        row +0x00 name ptr             row +0x0C costume selector (a costume index)
        row +0x10 extra native array   row +0x18 its count (left untouched)
        row +0x20 component array ptr  row +0x28 component count
        component +0x04 resource-id relocation -> a GameObject (the separate object)

    This table is what makes a donor's separate objects (Hulk Berserker's torn shirt) spawn; a new
    outfit needs its own row or the object never appears.
    """
    if len(d.body) < 0x14:
        return None
    n = d.u32(0x10)
    if not 0 < n <= 0x400:                      # cheap rejection before building the pointer map
        return None
    P = d.ptrs
    arr = P.get(8)
    if arr is None or arr + BIND_ROW * n > len(d.body):
        return None
    with_comps = 0                               # rows that actually bind an object
    for k in range(n):
        r = arr + BIND_ROW * k
        name = d.cstr(P.get(r))
        if not name or not re.fullmatch(r"[A-Za-z0-9_]{1,64}", name):
            return None
        if d.u32(r + 0x0C) >= n_expect:              # selector: a costume index of this hero
            return None
        if d.u32(r + 0x18) > 0x1000:                 # the extra native array's count
            return None
        cn = d.u32(r + 0x28)
        if not 0 <= cn <= 0x400:
            return None
        if cn:                                   # a costume may bind nothing at all (count 0)
            ca = P.get(r + 0x20)
            if ca is None or ca + BIND_COMP * cn > len(d.body):
                return None
            if any((ca + BIND_COMP * j + 4) not in d.ids for j in range(cn)):
                return None
            with_comps += 1
    return arr if with_comps else None


def binding_rows(d: DTP, arr: int) -> List[tuple]:
    """[(row offset, name, costume selector, [component GameObject ids])] of a binding table."""
    out = []
    for k in range(d.u32(0x10)):
        r = arr + BIND_ROW * k
        ca, cn = d.ptrs.get(r + 0x20), d.u32(r + 0x28)
        ids = [] if ca is None else [d.ids.get(ca + BIND_COMP * j + 4) for j in range(cn)]
        out.append((r, d.cstr(d.ptrs.get(r)), d.u32(r + 0x0C), ids))
    return out


def object_id(fs, name: str) -> int:
    """GameObject id of an object definition (``dbi_*`` DRM) by its stable name."""
    e = fs.resolve(name)
    if e is None:
        raise OutfitError(f"native component '{name}': the game has no object definition of that name")
    ids = [a.res_id for a in fs.assets(fs.manifest(e), e.name) if a.res_type == OBJECT_TYPE]
    if len(ids) != 1:
        raise OutfitError(f"native component '{name}': {len(ids)} object definitions ({ids}), expected one")
    return ids[0]


def native_selection(fs, sp: Spec, donor_ids: List[int], objects: Dict[str, int]) -> List[int]:
    """The donor component ids a new outfit keeps, in donor order, per ``native_components``.

    Absent/empty ``include`` or ``"*"`` inherits every component; names are stable object DRM
    names, resolved to GameObject ids here (never stored as ids or list positions).
    """
    rule = sp.native_components or {}
    if not isinstance(rule, dict):
        raise OutfitError(f"new outfit {sp.mod}/{sp.key}: native_components must be an object")
    inc, exc = rule.get("include") or [], rule.get("exclude") or []
    inc = [inc] if isinstance(inc, str) else list(inc)
    exc = [exc] if isinstance(exc, str) else list(exc)
    def one(n):
        if isinstance(n, int):                    # an id works too: the Workshop stores one when the
            return n                              # game's name list has no name for a component
        if n not in objects:
            objects[n] = object_id(fs, str(n))
        return objects[n]
    every = not inc or "*" in inc
    want = None if every else {one(n) for n in inc}
    drop = {one(n) for n in exc}
    sel = [i for i in donor_ids if (want is None or i in want) and i not in drop]
    return sel


def _set_components(d: DTP, row: int, donor_ids: List[int], want: List[int]) -> None:
    """Point a cloned binding row at the selected components: the donor's own entries (with their
    resource-id relocations) copied into a new array, or the donor's array when nothing was dropped."""
    ca = d.ptrs[row + 0x20]
    keep = [j for j, i in enumerate(donor_ids) if i in want]
    if len(keep) == len(donor_ids):
        return                                            # every component kept: share the array
    data = b"".join(bytes(d.body[ca + BIND_COMP * j:ca + BIND_COMP * (j + 1)]) for j in keep)
    dst = d.append(data, 16)
    for j, src in enumerate(keep):
        d.copy_relocs(ca + BIND_COMP * src, BIND_COMP, dst + BIND_COMP * j)
    d.respoint(row + 0x20, dst)
    d.set_u32(row + 0x28, len(keep))


def _add_binding_rows(fs, d: DTP, stock: List[tuple], od: DTP, bound: list,
                      objects: Dict[str, int], lines: List[str], drm: str):
    """Clone every donor binding row once per new outfit.  Returns ([(index, ids)], rows added)."""
    expect, added = [], 0
    for (sp, _new, _cw, _mi, index, _nt, base) in bound:
        donor = od.u32(base + 0x118)                      # the donor's costume index, from the table
        at = [k for k, row in enumerate(stock) if row[2] == donor]
        if not at:
            continue
        for k in at:
            ids = native_selection(fs, sp, stock[k][3], objects)
            new = d.grow_array(8, 0x10, BIND_ROW, k)
            d.set_u32(new + 0x0C, index)
            _set_components(d, new, stock[k][3], ids)
            expect.append((stock[k][1], index, tuple(ids)))
            added += 1
        lines.append(f"  {drm}: native components for costume #{index} ({sp.key}): {added} row(s) cloned "
                     f"(donor costume #{donor})")
    return expect, added


def _check_bindings(payload: bytes, stock: List[tuple], expect: List[tuple], drm: str) -> None:
    """Re-parse an emitted table: stock rows unchanged, each new row present as expected."""
    from collections import Counter
    rr = DTP(payload)
    arr = rr.ptrs.get(8)
    got = binding_rows(rr, arr) if arr is not None else []
    key = lambda row: (row[1], row[2], tuple(row[3]))
    missing = Counter(map(key, stock)) - Counter(map(key, got))
    if missing:
        raise OutfitError(f"{drm}: the rebuilt binding table lost or changed stock rows: "
                          f"{list(missing)[:3]}")
    exp_counts = Counter(expect)
    exp_indices = {index for _, index, _ in expect}
    got_counts = Counter(key(r) for r in got if r[2] in exp_indices)
    if got_counts != exp_counts:
        missing_new = exp_counts - got_counts
        extra_new = got_counts - exp_counts
        if missing_new:
            raise OutfitError(f"{drm}: missing expected binding rows for new outfits: {list(missing_new)[:3]}")
        if extra_new:
            raise OutfitError(f"{drm}: unexpected binding rows for new outfits: {list(extra_new)[:3]}")


def _binding_reps(fs, assets, od: DTP, bound: list, n_before: int, objects: Dict[str, int],
                  lines: List[str], drm: str, shaped: Dict[str, List[int]]) -> list:
    """One replacement per native component-binding table among ``assets`` (nothing if unused)."""
    made = []
    for a in assets:
        try:
            d = DTP(a.parts[0].load())
        except Exception:
            continue
        arr = _binding(d, n_before)
        if arr is None:
            continue
        shaped.setdefault(drm, []).append(a.res_id)
        stock = binding_rows(d, arr)
        expect, added = _add_binding_rows(fs, d, stock, od, bound, objects, lines, drm)
        if not added:                                     # no row for these donors: leave it alone
            continue
        payload = d.serialize()
        _check_bindings(payload, stock, expect, drm)
        made.append(modbuild.Replacement(CAT.DTP, a.res_id, payload, 0,
                                         "native component bindings", ref_size=d.new_ref_size))
    return made


def _as_ids(v) -> Optional[List[int]]:
    """A binding-id entry as a list (a single id is accepted too: a DRM may hold several tables)."""
    if v is None:
        return None
    if isinstance(v, int):
        return [v]
    return list(v)


def puppet_bindings(cache_path: Optional[Path], hero_obj: int, drm: str) -> Optional[List[int]]:
    """Cached binding-table ids of one puppet DRM ([] = known to have none, None = not known yet)."""
    try:
        got = json.loads(cache_path.read_text()).get(f"bindings:{hero_obj}", {}).get(drm)
        if got is not None:
            return _as_ids(got)
    except Exception:
        pass
    return _as_ids(_known_puppets().get("_binding_ids", {}).get(str(hero_obj), {}).get(drm))


def _save_bindings(cache_path: Optional[Path], hero_obj: int, found: Dict[str, List[int]]) -> None:
    if not cache_path or not found:
        return
    try:
        cache = json.loads(cache_path.read_text()) if Path(cache_path).is_file() else {}
    except Exception:
        cache = {}
    cache.setdefault(f"bindings:{hero_obj}", {}).update(found)
    Path(cache_path).write_text(json.dumps(cache, indent=1))


def component_names(fs) -> Dict[int, str]:
    """GameObject id -> the ``dbi_*`` DRM it is defined in: the stable name ``native_components`` uses.

    Built from the game's name list (a few hundred ``dbi_*`` names, ~0.3 s) and kept on the GameFS;
    it is only needed to label the donor's objects in the Workshop and in error messages.
    """
    got = getattr(fs, "_avtool_object_names", None)
    if got is not None:
        return got
    out: Dict[int, str] = {}
    names = sorted({n.split("\\")[-1][:-4] for n in fs.names.names.values()
                    if n.split("\\")[-1].lower().startswith("dbi_") and n.lower().endswith(".drm")})
    for nm in names:
        e = fs.resolve(nm)
        if e is None:
            continue
        try:
            for a in fs.assets(fs.manifest(e), e.name):
                if a.res_type == OBJECT_TYPE:
                    out.setdefault(a.res_id, nm)
        except Exception:
            continue
    try:
        fs._avtool_object_names = out
    except Exception:
        pass
    return out


def donor_components(fs, sp: Spec, cache_path: Optional[Path] = None) -> Tuple[List[Tuple[str, int]], Optional[int]]:
    """The donor costume's native components as ``[(label, GameObject id)]``, and the donor index.

    ``label`` is the component's ``dbi_*`` name when the name list knows it, else ``object <id>``
    (which ``native_components`` accepts as an id).  Empty when the hero has no binding row for the
    donor: then there is nothing to inherit.
    """
    od, _m = outfit_table(fs)
    base = find_base(od, None, sp.base)
    donor = od.u32(base + 0x118)
    hero_obj = od.u16s.get(base + 0x114)
    n = game_costume_count(od, od.u32(base + 0x14))
    names: Optional[Dict[int, str]] = None
    for drm in find_puppets(fs, od, base, cache_path):
        e = api.active_entry(fs, drm)
        cand = [a for a in fs.assets(fs.manifest(e), e.name)
                if a.res_type == CAT.DTP and a.parts[0].ref_size]
        cached = puppet_bindings(cache_path, hero_obj, drm)
        by_id = {a.res_id: a for a in cand}
        tries = [[by_id[i] for i in cached if i in by_id]] if cached else []
        tries.append(cand)
        for assets in tries:
            for a in assets:
                try:
                    d = DTP(a.parts[0].load())
                except Exception:
                    continue
                arr = _binding(d, n)
                if arr is None:
                    continue
                at = [row for row in binding_rows(d, arr) if row[2] == donor]
                if at:
                    costume_rows = [r for r in at if not (r[1] or "").lower().startswith(("artifact_", "emote_", "prop_", "cin_"))]
                    pick = costume_rows if costume_rows else at
                    ids = []
                    for r in pick:
                        for obj_id in r[3]:
                            if obj_id not in ids:
                                ids.append(obj_id)
                    names = names if names is not None else component_names(fs)
                    return [(names.get(i, f"object {i}"), i) for i in ids], donor
            if not cached:
                break
    return [], donor


def base_mesh(fs, puppet: str, od: DTP, base: int, cache_path: Optional[Path] = None) -> Tuple[str, int]:
    """(charactermesh DRM, mesh package id) the base outfit uses, from a puppet's costume table."""
    known = set(puppet_tables(cache_path, od.u16s.get(base + 0x114), puppet) or [])
    e = api.active_entry(fs, puppet)
    m = fs.manifest(e)
    hero = od.u32(base + 0x14)
    n = game_costume_count(od, hero)
    for a in fs.assets(m, e.name):
        if a.res_type != CAT.DTP or not a.parts[0].ref_size or (known and a.res_id not in known):
            continue
        try:
            d = DTP(a.parts[0].load())
        except Exception:
            continue
        arr = _costume(d, n)
        if arr is None:
            continue
        P = d.ptrs
        ent = arr + COST_REC * od.u32(base + 0x118)
        var = P[P[ent]]
        return d.cstr(P[var + 8]), d.ids.get(var)
    raise OutfitError(f"{puppet}: costume table not found")


# ------------------------------------------------------------------------------ resolving
def resolve(fs, mod: str, entry: dict, cat, cache_path: Optional[Path] = None) -> Spec:
    key = _sanitize(str(entry.get("key", "")))
    if not key:
        raise OutfitError("new outfit without a key")
    od, _m = outfit_table(fs)
    base = find_base(od, cat, str(entry.get("base", "")))
    puppets = find_puppets(fs, od, base, cache_path)
    bmesh, _pkg = base_mesh(fs, puppets[0], od, base, cache_path)
    mm = re.match(r"charactermesh__(.+?)__(.+?)__(.+)$", bmesh)
    if not mm:
        raise OutfitError(f"base mesh name not understood: {bmesh}")
    hero, _outfit_tok, rest = mm.groups()
    token = f"{_sanitize(mod)}_{key}"
    sp = Spec(mod, key, od.cstr(od.ptrs[base]), str(entry.get("name") or key), str(entry.get("description") or ""),
              None, hero, token, f"charactermesh__{hero}__{token}__{rest}", bmesh,
              PACKAGE_BASE + _h32(f"avtool-package:{mod}:{key}") % 60000,
              _h32(f"avtool-outfit:{mod}:{key}") | 0x80000000)
    if entry.get("rarity") not in (None, ""):
        sp.rarity = CAT.rarity_value(entry["rarity"])
    nc = entry.get("native_components")
    if nc is not None and not isinstance(nc, dict):
        raise OutfitError(f"new outfit {key}: native_components must be an object with include/exclude lists")
    sp.native_components = nc
    nvs = entry.get("native_variant_selector")
    if nvs is not None:
        try:
            nvs = int(nvs)
            if nvs < 0 or nvs > 0xFFFFFFFE:
                raise ValueError()
        except (ValueError, TypeError):
            raise OutfitError(f"new outfit {key}: native_variant_selector must be an integer >= 0, got {entry.get('native_variant_selector')!r}")
    sp.native_variant_selector = nvs
    from . import icons as IC
    it = next((i for i in cat.items if i.outfit == base), None)
    paths = [p for _o, p in IC.image_slots(od, base, OUT_REC)]
    if it is not None:
        paths += [p for _o, p in IC.image_slots(cat.table, it.offset, CAT_NODE)]
    sq, tall = IC.square_and_tall(paths)
    sp.base_icons = [x for x in (sq, tall) if x]
    if entry.get("icon"):
        sp.icon = str(entry["icon"])
        folder = "\\".join(sq.split("\\")[:-1]) if sq else "scaleform\\sharedtextures\\Appearance"
        sp.icons = [f"{folder}\\avtool_{token}"] + ([f"{folder}\\256x512\\MP_avtool_{token}"] if tall else [])
        sp.icon_ids = [IC.DTP_BASE + _h32(f"avtool-icon:{mod}:{key}:{k}") % 19000 for k in range(len(sp.icons))]
    for t in (sp.name, sp.description):
        bad = locstr.supported(t)
        if bad:
            raise OutfitError(f"new outfit {key}: characters not supported in game text yet: {' '.join(map(repr, bad))}")
    return sp


def mesh_override(fs, sp: Spec, ov: Optional[modbuild.Override] = None) -> modbuild.Override:
    """The new mesh DRM: ``ov`` (the mod's own target on it, built from the base mesh's manifest)
    or a plain copy of the base mesh DRM; its root DTP gets the new package id and token."""
    e = api.active_entry(fs, sp.base_mesh)
    if ov is None:
        ov = modbuild.Override(sp.mesh, copy.deepcopy(fs.manifest(e)), [])
    m = ov.manifest
    k = m.main_index
    ident, loc = m.ids[k], m.locs[k]
    if ident.res_id != sp.package_id:
        old = ident.res_id
        a = next(a for a in fs.assets(fs.manifest(e), e.name) if (a.res_type, a.res_id) == (ident.res_type, old))
        d = DTP(a.parts[0].load())
        d.set_ptr(0, d.add_string(sp.token))
        custom.retag(ident, loc, ident.res_type, sp.package_id)
        ov.replacements.append(modbuild.Replacement(ident.res_type, sp.package_id, d.serialize(), 0,
                                                    "mesh package (new outfit)", ref_size=d.new_ref_size))
    isolate_model(fs, sp, ov, e)
    return ov


MODEL_TYPE = 12
MODEL_BASE, OBJ_BASE = 3960000, 4000000     # new model (header, data) and render-object DTP ids


def model_ids(sp: Spec) -> Tuple[int, int, int]:
    """(model header, model data, render-object DTP) ids of a new outfit's own model."""
    h = _h32(f"avtool-model:{sp.mod}:{sp.key}")
    m = MODEL_BASE + (h % 19000) * 2
    return m, m + 1, OBJ_BASE + h % 60000


def _retarget(payload: bytes, mapping: Dict[int, int]) -> Tuple[bytes, int]:
    """Rewrite the ids in a resource's reloc table (slot 2 external refs, slot 5 id values);
    returns (payload, number of entries changed).  The ids live only in the table."""
    counts = struct.unpack_from("<7I", payload, 0)
    out = bytearray(payload)
    at, n = 28, 0
    for slot in SLOT_ORDER:
        c = counts[slot]
        for k in range(c):
            if slot in (2, 5):
                v = struct.unpack_from("<I", out, at + 8 * k + 4)[0]
                # ids are 24-bit; the top byte can carry flags (the mesh package refers to its render
                # object as 0x80000000 | id), which are kept
                if (v & 0xFFFFFF) in mapping:
                    struct.pack_into("<I", out, at + 8 * k + 4, (v & ~0xFFFFFF) | mapping[v & 0xFFFFFF]); n += 1
        at += 8 * c
    return bytes(out), n


def isolate_model(fs, sp: Spec, ov: modbuild.Override, base_entry) -> None:
    """Give the new mesh DRM's model its own ids.

    The copied manifest still lists the base outfit's model header + data and its render-object
    DTP (sub type 110, which points at the header and at itself) under the base outfit's ids and
    identity tags.  When this outfit carries a different model, the game then holds two different
    resources with one identity: switching from the new outfit back to its base crashed.  The header
    (pointing at the data), the data and the DTP are re-tagged and rewritten here, so the two
    outfits share nothing that differs."""
    m = ov.manifest
    hdr = [k for k, i in enumerate(m.ids) if i.res_type == MODEL_TYPE and i.sub_type == 26]
    dat = [k for k, i in enumerate(m.ids) if i.res_type == MODEL_TYPE and i.sub_type != 26]
    if len(hdr) != 1 or len(dat) != 1:
        return                                   # not the usual one-model mesh: leave it alone
    old_h, old_d = m.ids[hdr[0]].res_id, m.ids[dat[0]].res_id
    new_h, new_d, new_o = model_ids(sp)
    if old_h == new_h:
        return
    vanilla = {(a.res_type, a.res_id): a for a in fs.assets(fs.manifest(base_entry), base_entry.name)}

    def payload(res_type, res_id):
        r = next((r for r in ov.replacements if (r.res_type, r.res_id, r.chunk) == (res_type, res_id, 0)), None)
        if r is not None:
            return r, r.payload
        a = vanilla.get((res_type, res_id))
        return None, (a.parts[0].load() if a is not None else None)

    objs = []
    for k, i in enumerate(m.ids):
        if i.res_type == CAT.DTP and i.sub_type == 110:
            _r, p = payload(CAT.DTP, i.res_id)
            if p is not None:
                dtp_obj = DTP(p)
                refs = [v for _o, v in dtp_obj.slots[2]] + [v for _o, v in dtp_obj.slots[5]]
                if old_h in refs:
                    objs.append(k)
    mapping = {old_h: new_h, old_d: new_d}
    if len(objs) == 1:
        mapping[m.ids[objs[0]].res_id] = new_o
    for k, new in ((hdr[0], new_h), (dat[0], new_d)) + (((objs[0], new_o),) if len(objs) == 1 else ()):
        i, l = m.ids[k], m.locs[k]
        old = i.res_id
        r, p = payload(i.res_type, old)
        if p is None:
            raise OutfitError(f"{sp.mesh}: cannot read {i.res_type}:{old} to give it a new id")
        if i.ref_size:
            p, _n = _retarget(p, mapping)
        custom.retag(i, l, i.res_type, new)
        if r is not None:
            r.res_id, r.payload = new, p
            if r.blob is not None:
                r.blob = None                     # recompress the rewritten payload
        else:
            ov.replacements.append(modbuild.Replacement(i.res_type, new, p, 0, f"own copy ({old} -> {new})"))
    # every other resource of ours that points at them (the mesh package -> render object link)
    done = {new_h, new_d, new_o}
    for r in ov.replacements:
        if r.res_id in done or r.chunk != 0 or r.res_type not in (CAT.DTP, MODEL_TYPE, 10):
            continue
        k = next((k for k, i in enumerate(m.ids) if (i.res_type, i.res_id) == (r.res_type, r.res_id)), None)
        if k is None or not m.ids[k].ref_size and not r.ref_size:
            continue
        p, n = _retarget(r.payload, mapping)
        if n:
            r.payload = p
            r.blob = None


def _set_icons(d: DTP, rec: int, size: int, sp: Spec) -> None:
    """Point a new record's image slots (path + the DTP id 8 bytes before it) at the outfit's own icons."""
    if not sp.icons:
        return
    from . import icons as IC
    for loc, path in IC.image_slots(d, rec, size):
        for k, b in enumerate(sp.base_icons):
            if path == b and k < len(sp.icons):
                d.set_ptr(loc, d.add_string(sp.icons[k]))
                d.set_id(loc - 8, sp.icon_ids[k])


def icon_overrides(fs, sp: Spec, image: Path, tex_ids: List[int], work: Path) -> List[modbuild.Override]:
    from . import icons as IC
    return [IC.new_image_drm(fs, b, n, image, t, d, work, f"{sp.key}_{k}")
            for k, (b, n, t, d) in enumerate(zip(sp.base_icons, sp.icons, tex_ids, sp.icon_ids))]


# ------------------------------------------------------------------------------ merging
@dataclass
class Added:
    overrides: List[modbuild.Override] = field(default_factory=list)
    lines: List[str] = field(default_factory=list)
    bindings: Dict[str, List[int]] = field(default_factory=dict)   # puppet DRM -> binding table ids


def add_all(fs, specs: List[Spec], od: DTP, cd: DTP, new_string: Callable[[Optional[int], str, str], int],
            cache_path: Optional[Path] = None) -> Added:
    """Add every new outfit to the outfit table ``od`` and catalog ``cd`` (edited in place) and
    return the puppet-DRM overrides.  ``new_string(template_id, text, label)`` -> string id."""
    res = Added()
    if not specs:
        return res
    recs = records(od)
    ids = {od.u32(o + 8) for o in recs}
    cnt, carr = cd.u32(0), cd.ptrs[8]
    cat_by_master = {}
    for i in range(cnt):
        o = carr + CAT_NODE * i
        if cd.u32(o + 0x134) == 2:
            cat_by_master.setdefault(cd.u32(o + 0x1B4), o)
    max_idx = max(cd.u32(carr + CAT_NODE * i + 0xC) for i in range(cnt))
    # ---- outfit records (one grow of the array per spec: small table)
    hero_next: Dict[int, int] = {}
    puppets_of: Dict[str, List[str]] = {}
    placed = []
    for sp in specs:
        if sp.outfit_id in ids:
            raise OutfitError(f"new outfit {sp.mod}/{sp.key}: outfit id {sp.outfit_id:08X} already in use")
        base = next(o for o in records(od) if od.cstr(od.ptrs.get(o)) == sp.base)
        bidx = (base - od.ptrs[OUTFIT_ROOT]) // OUT_REC
        hero = od.u32(base + 0x14)
        if hero not in hero_next:
            hero_next[hero] = 1 + max(od.u32(o + 0x118) for o in records(od) if od.u32(o + 0x14) == hero)
        index = hero_next[hero]; hero_next[hero] += 1
        n = od.u32(OUTFIT_ROOT + 8)
        new = od.grow_array(OUTFIT_ROOT, OUTFIT_ROOT + 8, OUT_REC, bidx)
        od.set_ptr(new + 0, od.add_string(f"avtool_{sp.token}"))
        od.set_u32(new + 8, sp.outfit_id)
        od.set_u32(new + 0x118, index)
        cw = od.clone(od.ptrs[new + 0x130], CW_REC)
        od.set_ptr(cw + 0, od.add_string(f"avtool_{sp.token}_default"))
        od.set_u32(cw + 8, _h32(f"avtool-colourway:{sp.mod}:{sp.key}"))
        selector = sp.native_variant_selector
        od.set_u32(cw + 0xC, 0xFFFFFFFF if selector is None else int(selector))
        od.set_ptr(new + 0x130, cw)
        od.set_u32(new + 0x138, 1)
        ids.add(sp.outfit_id)
        _set_icons(od, new, OUT_REC, sp); _set_icons(od, cw, CW_REC, sp)
        node_tpl = cat_by_master.get(bidx)
        if node_tpl is None:
            raise OutfitError(f"no catalog entry for the base outfit {sp.base}")
        # names now: the record must be finished before the next grow copies the array again
        sid = new_string(od.u16s.get(new + 0x18), sp.name, f"name of new outfit {sp.key}")
        od.set_u16(new + 0x18, sid); od.set_u16(cw + 0x10, sid)
        did = None
        if sp.description:
            did = new_string(od.u16s.get(new + 0x1C), sp.description, f"description of new outfit {sp.key}")
            od.set_u16(new + 0x1C, did); od.set_u16(cw + 0x14, did)
        placed.append((sp, (sid, did), cw, n, index, node_tpl, base))
    # ---- catalog: one grow for all new nodes
    templates = [(nt - carr) // CAT_NODE for (_sp, _n, _c, _i, _x, nt, _b) in placed]
    arr = cd.ptrs[8]
    data = bytes(cd.body[arr:arr + CAT_NODE * cnt]) + b"".join(
        bytes(cd.body[arr + CAT_NODE * t:arr + CAT_NODE * (t + 1)]) for t in templates)
    dst = cd.append(data, 16)
    cd.copy_relocs(arr, CAT_NODE * cnt, dst)
    for k, t in enumerate(templates):
        cd.copy_relocs(arr + CAT_NODE * t, CAT_NODE, dst + CAT_NODE * (cnt + k))
    cd.set_ptr(8, dst)
    cd.set_u32(0, cnt + len(templates))
    for k, (sp, (sid, did), cw, master_index, index, _nt, base) in enumerate(placed):
        node = dst + CAT_NODE * (cnt + k)
        cd.set_u32(node + 0xC, max_idx + 1 + k)
        cd.set_u32(node + 0x10, _h32(f"avtool-item:{sp.mod}:{sp.key}"))
        cd.set_u32(node + 0x1B4, master_index)
        cd.set_u32(node + 0x1B8, 0)
        if sp.rarity is not None:
            cd.body[node + 7] = sp.rarity
        _set_icons(cd, node, CAT_NODE, sp)
        cd.set_u16(node + 0, sid)
        if did is not None:
            cd.set_u16(node + 4, did)
        res.lines.append(f"new outfit '{sp.name}' ({sp.mod}/{sp.key}): id {sp.outfit_id:08X}, base {sp.base}, "
                         f"costume #{index}, mesh {sp.mesh}")
    # ---- hero puppets
    by_hero: Dict[int, List[tuple]] = {}
    for row in placed:
        by_hero.setdefault(od.u32(row[6] + 0x14), []).append(row)
    for hero, rows in by_hero.items():
        base0 = rows[0][6]
        puppets = find_puppets(fs, od, base0, cache_path, n_expect=rows[0][4])
        n_before = rows[0][4]
        hero_obj = od.u16s.get(base0 + 0x114)
        # only outfits with an explicit rules object inherit donor components; an absent field means none
        # (matches the Workshop UI and preview_components) -- else legacy Hulk slots get Dark Hulk's shirt 3659
        explicit_bound = [r for r in rows if isinstance(r[0].native_components, dict)]
        bound = explicit_bound
        objects: Dict[str, int] = {}                     # object DRM name -> GameObject id
        shaped: Dict[str, List[int]] = {}                # puppet DRM -> its binding table ids
        hits = 0
        for drm in puppets:
            e = api.active_entry(fs, drm)
            m = fs.manifest(e)
            cand = [a for a in fs.assets(m, e.name) if a.res_type == CAT.DTP and a.parts[0].ref_size]
            reps = []
            table = False
            known = set(puppet_tables(cache_path, hero_obj, drm) or [])
            for a in cand:
                if known and a.res_id not in known:
                    continue
                try:
                    d = DTP(a.parts[0].load())
                except Exception:
                    continue
                ca = _costume(d, n_before)
                aa = None if ca is not None else _appearance(d, n_before, hero_obj)
                if ca is None and aa is None:
                    continue
                table = True
                for (sp, _new, _cw, _mi, index, _nt, base) in rows:
                    tidx = od.u32(base + 0x118)
                    if ca is not None:
                        ne = d.grow_array(0, 8, COST_REC, tidx)
                        d.set_ptr(ne + 0x10, d.add_string(sp.token))
                        parts = d.ptrs[ne + 0]
                        np_ = d.clone(parts, 0x18)
                        nv = d.clone(d.ptrs[np_ + 0], 0x28)
                        d.set_ptr(nv + 8, d.add_string(sp.mesh))
                        d.set_id(nv + 0, sp.package_id)
                        d.set_ptr(np_ + 0, nv)
                        d.set_ptr(ne + 0, np_)
                    else:
                        ne = d.grow_array(0x10, 0x18, APP_REC, tidx)
                        d.set_ptr(ne + 0x30, d.add_string(sp.token))
                reps.append(modbuild.Replacement(CAT.DTP, a.res_id, d.serialize(), 0,
                                                 ("costume" if ca is not None else "appearance") + " table",
                                                 ref_size=d.new_ref_size))
            if not table:
                raise OutfitError(f"{drm}: the hero's costume tables are gone (cache {cache_path} out of date?)")
            if bound:                    # ---- native component bindings (the donor's own objects)
                by_id = {a.res_id: a for a in cand}
                cached = puppet_bindings(cache_path, hero_obj, drm)
                tries = [[by_id[i] for i in cached if i in by_id]] if cached else []
                tries.append(cand)       # no cache, or the cached ids did not check out: scan it all
                for assets in tries:
                    made = _binding_reps(fs, assets, od, bound, n_before, objects, res.lines, drm, shaped)
                    if made:
                        reps += made
                        hits += len(made)
                        res.bindings[drm] = [r.res_id for r in made]
                        break
                    if not cached:
                        break
            res.overrides.append(modbuild.Override(drm, copy.deepcopy(m), reps))
        if bound:
            if explicit_bound and not any(shaped.values()):
                raise OutfitError(
                    f"the puppets of the hero of {od.cstr(od.ptrs[base0])} hold no native component-binding "
                    f"tables, so the native_components of '{bound[0][0].mod}/{bound[0][0].key}' cannot be "
                    f"inherited in this game build")
            if explicit_bound and not hits:
                raise OutfitError(
                    f"none of the hero's binding tables has a row for the donor costume "
                    f"(#{od.u32(bound[0][6] + 0x118)}) of '{bound[0][0].mod}/{bound[0][0].key}'; "
                    f"nothing was installed")
            if shaped:
                _save_bindings(cache_path, hero_obj, shaped)
        res.lines.append(f"  {len(puppets)} puppet DRM(s) of the hero updated")
    return res


# ------------------------------------------------------------------------------ preview helpers
def outfit_key_for_mesh(fs, mesh: str, cache_path: Optional[Path] = None) -> Optional[str]:
    """The outfit record key whose costume uses the charactermesh DRM ``mesh`` (None when none does).

    Records whose key matches the mesh's outfit token are tried first (KateBishop_05_Bodysuit for
    charactermesh__kate_bishop__bodysuit__...), then the rest of that hero's records.  Results are cached in
    ``cache_path`` (the hero_puppets.json registry file) under ``mesh_outfit``.
    """
    cache_path = Path(cache_path) if cache_path else None
    cache = {}
    if cache_path and cache_path.is_file():
        try:
            cache = json.loads(Path(cache_path).read_text())
        except Exception:
            cache = {}
    hit = (cache.get("mesh_outfit") or {}).get(mesh)
    if hit is not None:
        return hit or None
    parts = mesh.split("__")
    hero, token = (parts[1], parts[2]) if len(parts) > 2 else ("", "")
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    od, _m = outfit_table(fs)
    P = od.ptrs
    keys = [(o, od.cstr(P.get(o)) or "") for o in records(od)]
    mine = [(o, k) for o, k in keys if k and norm(hero) in [norm(h) for h in hero_hints(k)]]
    first = [(o, k) for o, k in mine if token and norm(k.split("_")[-1]) and norm(k.split("_")[-1]) in norm(token)]
    found = ""
    for o, k in first + [x for x in mine if x not in first]:
        try:
            pups = find_puppets(fs, od, o, cache_path)
            if pups and base_mesh(fs, pups[0], od, o, cache_path)[0].lower() == mesh.lower():
                found = k
                break
        except Exception:
            continue
    if cache_path:
        try:
            cache = json.loads(Path(cache_path).read_text()) if Path(cache_path).is_file() else {}
            cache.setdefault("mesh_outfit", {})[mesh] = found
            Path(cache_path).write_text(json.dumps(cache, indent=1))
        except Exception:
            pass
    return found or None


def preview_components(fs, mesh: str, new_outfit: Optional[dict] = None,
                       cache_path: Optional[Path] = None) -> List[str]:
    """The ``dbi_*`` object DRMs shown with ``mesh`` in game: the outfit's native components (hair, capes ...).

    For a new outfit of the mod (``new_outfit`` = its mod.json entry) the donor's components filtered by its
    ``native_components`` rule (none when absent, as built); otherwise those of the vanilla outfit using ``mesh``.
    """
    cache_path = Path(cache_path) if cache_path else None
    if new_outfit is not None:
        rule = new_outfit.get("native_components")
        if not rule:
            return []
        sp = Spec(mod="preview", key=str(new_outfit.get("key", "")), base=str(new_outfit.get("base", "")),
                  native_components=rule)
    else:
        key = outfit_key_for_mesh(fs, mesh, cache_path)
        if not key:
            return []
        sp = Spec(mod="preview", key=key, base=key, native_components={"include": ["*"]})
    comps, _donor = donor_components(fs, sp, cache_path)
    keep = set(native_selection(fs, sp, [cid for _n, cid in comps], {}))
    return [n for n, cid in comps if cid in keep and not str(n).startswith("object ")]
