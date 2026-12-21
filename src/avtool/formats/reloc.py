"""Relocation / reference table at the start of every resource payload.

    payload = ref table (Identification.ref_size bytes) + body (body_size bytes)

    ref table:
      0x00 u32 counts[7]
      then count[k] x 8-byte entries per slot, in the order SLOT_ORDER, padded to 16

    slot 0  internal pointer:  u32 offset_in_body, u32 target_offset_in_body
    slot 2  external resource: u32 packed (type << 25 | offset_in_body / 4), u32 resource id
    slot 5  id value:          u32 offset_in_body, u32 resource id (stored as a plain value)
    slot 6  (offset, value) pairs, meaning unknown
    slot 1  only in some DTPs (sub 32/106), meaning unknown

Verified on ~110,000 resources: 28 + 8 * sum(counts), aligned to 16 == ref_size.
Order: 0 first and 2 last are certain (DTP 3463273, DTP sub 34 samples); the
relative order of 1/5/6 is a best guess, so external entries are validated.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Tuple

from ..archive.drm import RES_TYPES

COUNTS = struct.Struct("<7I")
SLOT_ORDER = (0, 1, 5, 6, 2, 3, 4)
INTERNAL, EXTERNAL, IDREF = 0, 2, 5


@dataclass
class ExternalRef:
    res_type: int
    res_id: int
    offset: int                 # byte offset in the body where the pointer lives

    @property
    def type_name(self) -> str:
        return RES_TYPES.get(self.res_type, f"type{self.res_type}")


@dataclass
class RefTable:
    counts: Tuple[int, ...]
    internal: List[Tuple[int, int]] = field(default_factory=list)
    external: List[ExternalRef] = field(default_factory=list)
    idrefs: List[Tuple[int, int]] = field(default_factory=list)
    other: dict = field(default_factory=dict)
    size: int = 0
    valid: bool = True

    def externals_of(self, res_type: int) -> List[ExternalRef]:
        return [e for e in self.external if e.res_type == res_type]


def table_size(counts) -> int:
    return (COUNTS.size + 8 * sum(counts) + 15) & ~15


def parse_refs(payload: bytes, ref_size: int | None = None) -> RefTable:
    if len(payload) < COUNTS.size:
        return RefTable((0,) * 7, size=0, valid=False)
    counts = COUNTS.unpack_from(payload, 0)
    size = table_size(counts)
    t = RefTable(counts, size=size)
    if ref_size is not None and ref_size != size:
        t.valid = False
        return t
    p = COUNTS.size
    for slot in SLOT_ORDER:
        n = counts[slot]
        entries = [struct.unpack_from("<II", payload, p + 8 * j) for j in range(n)]
        p += 8 * n
        if slot == INTERNAL:
            t.internal = entries
        elif slot == EXTERNAL:
            for packed, rid in entries:
                rt = packed >> 25
                if rt not in RES_TYPES and not (1 <= rt <= 20):
                    t.valid = False
                t.external.append(ExternalRef(rt, rid, (packed & 0x1FFFFFF) * 4))
        elif slot == IDREF:
            t.idrefs = entries
        elif n:
            t.other[slot] = entries
    return t


def split(payload: bytes, ref_size: int) -> Tuple[RefTable, bytes]:
    """(ref table, body).  ``ref_size`` comes from the manifest Identification."""
    t = parse_refs(payload, ref_size if ref_size else None) if ref_size else RefTable((0,) * 7)
    return t, payload[ref_size:]
