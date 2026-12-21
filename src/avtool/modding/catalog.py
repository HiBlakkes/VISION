"""The item catalog the wardrobe reads: names, descriptions and rarities of outfits (and other items).

Found 2026-10-21 by disassembling the wardrobe card code (FormatWardrobeCard, RVA 0x218C3B0):
outfit id -> catalog lookup (0x1F428A0) -> GetCatalogItemNode (0x1F41630) -> node; the card shows
the localized string ``u16 [node+0]`` and the rarity ``byte [node+7]`` (GetRarityConfig, 0..5).

The catalog is DTP 1957241 in ``pcx64-w\\globalreplayinfo.drm`` (the name is misleading; the
outfit table in globaloutfitdata is NOT what the cards show).  Node layout (body offsets):

    +0x00 u16 name string id      (reloc slot 6 -> type-17 resource)
    +0x02 u16 "obtained" string id ("Acquired through the online Marketplace.")
    +0x04 u16 description string id ("A cosmetic appearance item that ...")
    +0x06 u8  flag
    +0x07 u8  RARITY  2 rare, 3 epic, 4 legendary, 5 exotic (0/1: common/uncommon)
    +0x0C u32 index, +0x10 u32 hash
    +0x20 ptr item class string ("PlayerOutfit", "Player", ...)
    +0x48 icon image DTP id (reloc slot 5) -- the same id the outfit table's colourway uses

Rarities match all seven outfits checked in-game; edits of name and rarity show in the wardrobe.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..formats import locstr

CATALOG_DRM = "globalreplayinfo"
CATALOG_DTP = 1957241
OUTFIT_DRM = "globaloutfitdata"
OUTFIT_DTP = 1138808
STRING = 17
DTP = 7
RARITY = {"common": 0, "uncommon": 1, "rare": 2, "epic": 3, "legendary": 4, "exotic": 5}
RARITY_NAME = {v: k for k, v in RARITY.items()}


@dataclass
class Item:
    offset: int                       # node offset in the catalog body
    kind: str                         # "PlayerOutfit", "Player", ...
    name_id: int
    desc_id: int
    rarity: int
    hash: int
    icon_id: Optional[int]
    key: str = ""                     # colourway key from the outfit table ("bw_hooded_default"), else item_<hash>
    colourway: Optional[int] = None   # offset of its colourway record in the outfit table
    outfit: Optional[int] = None      # offset of the outfit record owning that colourway
    hero: str = ""                    # folder of the icon path ("Widow"), outfits only
    name: str = ""                    # English
    description: str = ""             # node +4
    obtained: str = ""                # node +2 ("Acquired through the online Marketplace.")

    @property
    def rarity_name(self) -> str:
        return RARITY_NAME.get(self.rarity, str(self.rarity))


class Table:
    """A DTP with its reloc table split out (slot 0 internal pointers, 5 id refs, 6 u16 fixups)."""

    def __init__(self, payload: bytes):
        self.payload = bytearray(payload)
        c = struct.unpack_from("<7I", payload, 0)
        self.counts = c
        self.ref_size = (28 + 8 * sum(c) + 15) // 16 * 16
        self.body_at = self.ref_size
        n0, n5 = c[0], c[5]
        self.s0 = {}
        for k in range(n0):
            o, t = struct.unpack_from("<II", payload, 28 + 8 * k)
            self.s0[o] = t
        self.s5 = {}
        for k in range(n0, n0 + n5):
            o, v = struct.unpack_from("<II", payload, 28 + 8 * k)
            self.s5[o] = v
        self.s6_entry: Dict[int, int] = {}            # body offset -> payload offset of the entry
        self.s6 = {}
        for k in range(n0 + n5, sum(c)):
            at = 28 + 8 * k
            o, v = struct.unpack_from("<II", payload, at)
            self.s6[o] = v
            self.s6_entry[o] = at

    def body(self, off: int, n: int) -> bytes:
        return bytes(self.payload[self.body_at + off:self.body_at + off + n])

    def cstr(self, off: Optional[int]) -> Optional[str]:
        if off is None:
            return None
        m = re.match(rb"[\x20-\x7e]{1,200}?\x00", self.body(off, 201))
        return m.group()[:-1].decode() if m else None

    def set_u16_ref(self, off: int, value: int) -> None:
        if off not in self.s6_entry:
            raise KeyError(f"no string reference at body +0x{off:X}")
        struct.pack_into("<I", self.payload, self.s6_entry[off] + 4, value)
        self.s6[off] = value

    def set_byte(self, off: int, value: int) -> None:
        self.payload[self.body_at + off] = value


def items(cat: Table) -> List[Item]:
    out = []
    for o, t in cat.s0.items():
        n = o - 0x20
        if n not in cat.s6 or n + 2 not in cat.s6:
            continue
        kind = cat.cstr(t)
        if not kind or not re.fullmatch(r"[A-Za-z_]+", kind):
            continue
        b = cat.body(n, 0x14)
        out.append(Item(n, kind, cat.s6[n], cat.s6[n + 2], b[7], struct.unpack_from("<I", b, 0x10)[0],
                        cat.s5.get(n + 0x48)))
    out.sort(key=lambda i: i.offset)
    return out


def outfit_of(outfits: Table) -> Dict[int, int]:
    """colourway record offset -> outfit record offset.  An outfit record (0x160 bytes) points at
    its colourway array at +0x130 (count at +0x138, 0xC0 bytes each)."""
    out = {}
    for o, t in outfits.s0.items():
        rec = o - 0x130
        if rec in outfits.s0 and rec + 0x18 in outfits.s6 and rec + 0x1C in outfits.s6:
            n = struct.unpack_from("<I", outfits.body(o + 8, 4))[0]
            if 0 < n < 64:
                for k in range(n):
                    out[t + 0xC0 * k] = rec
    return out


def colourways(outfits: Table) -> Dict[int, Tuple[str, str, int]]:
    """icon DTP id -> (colourway key, hero folder, record offset) from the outfit table (0xC0-byte records)."""
    out = {}
    for o, t in outfits.s0.items():
        key = outfits.cstr(t)
        if not key or not re.fullmatch(r"[A-Za-z0-9_]+", key) or key[0].isupper():
            continue
        icon_id = outfits.s5.get(o + 0x30)
        path = outfits.cstr(outfits.s0.get(o + 0x38))
        if icon_id is None or not path or not path.lower().startswith("scaleform"):
            continue
        parts = path.split("\\")
        out.setdefault(icon_id, (key, parts[-2] if len(parts) >= 2 else "", o))
    return out


@dataclass
class Catalog:
    fs: object
    table: Table
    manifest: object
    entry: object
    items: List[Item]
    strings: Dict[int, bytes] = field(default_factory=dict)      # type-17 id -> payload
    string_template: Optional[Tuple[object, object]] = None     # (Identification, Location) to copy
    outfits: Optional[Table] = None                              # the outfit table (descriptions on the cards)
    outfit_manifest: object = None
    outfit_origin: Optional[str] = None

    def find(self, what) -> Item:
        """An item by colourway key, item_<hash>, hash, or exact English name (unique)."""
        s = str(what).strip()
        for it in self.items:
            if it.key.lower() == s.lower():
                return it
        m = re.fullmatch(r"(?:item_)?(?:0x)?([0-9a-fA-F]{8})", s)
        if m:
            h = int(m.group(1), 16)
            for it in self.items:
                if it.hash == h:
                    return it
        hits = [it for it in self.items if it.name.lower() == s.lower()]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise KeyError(f"'{what}' names {len(hits)} items ({', '.join(h.key for h in hits[:6])}); use the key")
        raise KeyError(f"no catalog item '{what}' (see avtool outfits)")


def load(fs) -> Catalog:
    from . import api
    # Start from the winning catalog of the other active mods (never VISION's own merge), like the
    # outfit table, so mods that add catalog nodes themselves (e.g. hulkbuster_roster) are kept.
    e = api.active_entry(fs, CATALOG_DRM)
    m = fs.manifest(e)
    A = {(a.res_type, a.res_id): a for a in fs.assets(m, e.name)}
    cat = Table(A[(DTP, CATALOG_DTP)].parts[0].load())
    its = items(cat)
    strings = {i: a.parts[0].load() for (t, i), a in A.items() if t == STRING}
    tpl = next(((i, l) for i, l in zip(m.ids, m.locs) if i.res_type == STRING), None)
    ot = om = None
    oe = None
    try:
        oe = api.active_entry(fs, OUTFIT_DRM)
        om = fs.manifest(oe)
        oa = next(a for a in fs.assets(om, oe.name) if (a.res_type, a.res_id) == (DTP, OUTFIT_DTP))
        ot = Table(oa.parts[0].load())
        cw, owner = colourways(ot), outfit_of(ot)
    except Exception:
        cw, owner = {}, {}
    for it in its:
        k = cw.get(it.icon_id)
        if k:
            it.key, it.hero, it.colourway = k
            it.outfit = owner.get(it.colourway)
        else:
            it.key, it.hero = f"item_{it.hash:08x}", ""
        if it.name_id in strings:
            it.name = locstr.texts(strings[it.name_id])[0]
        if it.desc_id in strings:
            it.description = locstr.texts(strings[it.desc_id])[0]
    for it in its:                      # node +4 = description, +2 = how it is obtained
        d = cat.s6.get(it.offset + 4)
        it.obtained = it.description
        it.description = locstr.texts(strings[d])[0] if d in strings else ""
    return Catalog(fs, cat, m, e, its, strings, tpl, ot, om, oe.set.label if oe is not None else None)


def rarity_value(v) -> int:
    if isinstance(v, int) or str(v).isdigit():
        r = int(v)
    else:
        r = RARITY.get(str(v).strip().lower(), -1)
    if not 0 <= r <= 5:
        raise ValueError(f"rarity '{v}': use {', '.join(RARITY)} or 0..5")
    return r
