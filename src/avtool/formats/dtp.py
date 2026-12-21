"""Editable DTP (and any resource with a reloc table): insert / append / copy bytes and keep every
pointer, id reference and u16 fixup right.

Reloc table: u32 counts[7], then 8-byte entries slot by slot, padded to 16 = ref_size.
  slot 0  (location, target)          internal pointer: the u64 at location points at target
  slot 2  (type << 25 | location/4, id) external resource reference
  slot 5  (location, id)              id value written at location
  slot 6  (location, u16 value)       u16 fixup (string ids, hero object ids, bone ids)
  slots 1, 3, 4: not seen in the tables avtool edits; kept verbatim and refused when shifting.
All locations/targets are body offsets (after the table).
"""
from __future__ import annotations

import struct
from typing import Dict, List, Optional, Tuple


SLOT_ORDER = (0, 1, 5, 6, 3, 4, 2)   # on-disk order of the reloc lists (= exe 0x15A9240's apply order)
ENTRY_FMT = {1: "<IIII"}            # slot 1: 16-byte (location, type, id, offset) entries; others (u32, u32)


class DTP:
    def __init__(self, payload: bytes):
        counts = struct.unpack_from("<7I", payload, 0)
        tl = 28 + 8 * sum(counts) + 8 * counts[1]          # slot-1 entries are 16 bytes
        self.ref_size = (tl + 15) // 16 * 16
        self.pad = payload[tl:self.ref_size][:1] or b"\0"
        # The lists are stored in the order 0, 5, 6, 2, 1, 3, 4 (not in count order).  Verified 2026-11-15 on the
        # stock hero table: read this way every slot-5/6/2 entry lands on its placeholder (0xd00f...) and every
        # slot-0 field is 0; read in count order, 0 of the 138 external refs do.  The engine's reloc applier
        # (exe 0x15A9240) walks them in this order too.
        at = 28
        self.slots = [[] for _ in range(7)]
        for k in SLOT_ORDER:
            c = counts[k]
            fmt = ENTRY_FMT.get(k, "<II"); sz = struct.calcsize(fmt)
            self.slots[k] = [struct.unpack_from(fmt, payload, at + sz * j) for j in range(c)]
            at += sz * c
        self.body = bytearray(payload[self.ref_size:])
        # slot-2 locations: offset/4 in materials and models; plain byte offsets in some DTPs
        # (Black Widow's appearance table: entries up to 3000 in a 5248-byte body, step 2)
        locs = [p & 0x1FFFFFF for p, _i in self.slots[2]]
        self.ext_scale = 4 if all(x * 4 + 4 <= len(self.body) for x in locs) else 1
        if any(x * self.ext_scale + 2 > len(self.body) for x in locs):
            raise ValueError("slot-2 locations do not fit the body")

    # ------------------------------------------------------------------ views
    @property
    def ptrs(self) -> Dict[int, int]:
        return dict(self.slots[0])

    @property
    def ids(self) -> Dict[int, int]:
        return dict(self.slots[5])

    @property
    def u16s(self) -> Dict[int, int]:
        return dict(self.slots[6])

    @property
    def externals(self) -> Dict[int, Tuple[int, int]]:
        return {(p & 0x1FFFFFF) * self.ext_scale: (p >> 25, i) for p, i in self.slots[2]}

    def u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.body, off)[0]

    def set_u32(self, off: int, v: int) -> None:
        struct.pack_into("<I", self.body, off, v & 0xFFFFFFFF)

    def cstr(self, off: Optional[int]) -> Optional[str]:
        if off is None or off >= len(self.body):
            return None
        end = self.body.find(b"\0", off)
        s = bytes(self.body[off:end if end >= 0 else len(self.body)])
        try:
            return s.decode("ascii")
        except UnicodeDecodeError:
            return None

    # ------------------------------------------------------------------ edits
    def _set(self, slot: int, loc: int, value: int) -> None:
        s = self.slots[slot]
        for k, (o, _v) in enumerate(s):
            if o == loc:
                s[k] = (loc, value)
                return
        s.append((loc, value))

    def set_ptr(self, loc: int, target: int) -> None:
        self._set(0, loc, target)
        struct.pack_into("<Q", self.body, loc, 0)

    def respoint(self, loc: int, target: int) -> None:
        """``set_ptr`` that wins: duplicate entries for ``loc`` are dropped first.  ``grow_array``
        leaves a copy of the template element's relocations at two places, so after changing one of
        them a stale entry with the old target would otherwise survive."""
        self.slots[0] = [(o, v) for o, v in self.slots[0] if o != loc]
        self.slots[0].append((loc, target))
        struct.pack_into("<Q", self.body, loc, 0)

    def set_id(self, loc: int, value: int) -> None:
        self._set(5, loc, value)

    def set_u16(self, loc: int, value: int) -> None:
        self._set(6, loc, value)

    def drop(self, slot: int, loc: int) -> None:
        self.slots[slot] = [(o, v) for o, v in self.slots[slot] if o != loc]

    def insert(self, at: int, data: bytes) -> None:
        """Insert bytes at body offset ``at``; everything at or after it moves (pointers too).
        ``at`` should be 8-aligned and ``len(data)`` a multiple of 8 (alignment of the rest is kept
        only if it is a multiple of 16)."""
        n = len(data)
        if any(self.slots[k] for k in (1, 3, 4)):
            raise ValueError("table has reloc slots 1/3/4; shifting not supported")
        self.body[at:at] = data
        mv = lambda x: x + n if x >= at else x
        self.slots[0] = [(mv(o), mv(t)) for o, t in self.slots[0]]
        self.slots[5] = [(mv(o), v) for o, v in self.slots[5]]
        self.slots[6] = [(mv(o), v) for o, v in self.slots[6]]
        if self.ext_scale == 4 and n % 4:
            raise ValueError("inserting a size that is not a multiple of 4 into a table with scaled refs")
        sc = self.ext_scale
        out = []
        for p, i in self.slots[2]:
            loc = (p & 0x1FFFFFF) * sc
            out.append(((p & ~0x1FFFFFF) | (mv(loc) // sc), i))
        self.slots[2] = out

    def append(self, data: bytes, align: int = 16) -> int:
        while len(self.body) % align:
            self.body.append(0)
        off = len(self.body)
        self.body += data
        return off

    def copy_relocs(self, src: int, size: int, dst: int, ptr_targets: bool = False) -> None:
        """Duplicate the reloc entries of [src, src+size) for a copy of those bytes at dst (a region
        that has no entries yet).  Pointers keep their targets (shared data) unless ``ptr_targets``
        and the target lies in the copied range (then it follows the copy)."""
        d = dst - src
        inside = lambda x: src <= x < src + size
        self.slots[0].extend([(o + d, t + d if (ptr_targets and inside(t)) else t)
                              for o, t in self.slots[0] if inside(o)])
        for k in (5, 6):
            self.slots[k].extend([(o + d, v) for o, v in self.slots[k] if inside(o)])
        sc = self.ext_scale
        self.slots[2].extend([((p & ~0x1FFFFFF) | (((p & 0x1FFFFFF) * sc + d) // sc), i)
                              for p, i in self.slots[2] if inside((p & 0x1FFFFFF) * sc)])

    def clone(self, src: int, size: int, at: Optional[int] = None) -> int:
        """Copy a record (bytes + relocs) to ``at`` (inserted there) or to the end; returns its offset."""
        data = bytes(self.body[src:src + size])
        if at is None:
            dst = self.append(data, 8)
        else:
            self.insert(at, data)
            if src >= at:
                src += size
            dst = at
        self.copy_relocs(src, size, dst)
        return dst

    def grow_array(self, ptr_loc: int, count_loc: int, stride: int, template: int) -> int:
        """Append one element (a copy of element ``template``) to the array the pointer at
        ``ptr_loc`` points at: the whole array is copied to the end of the body with its relocs
        and the pointer moved there, so nothing already in the table moves.  Returns the new
        element's offset."""
        arr = self.ptrs[ptr_loc]
        n = self.u32(count_loc)
        data = bytes(self.body[arr:arr + stride * n]) + bytes(self.body[arr + stride * template:arr + stride * (template + 1)])
        dst = self.append(data, 16)
        self.copy_relocs(arr, stride * n, dst)
        self.copy_relocs(arr + stride * template, stride, dst + stride * n)
        self.set_ptr(ptr_loc, dst)
        self.set_u32(count_loc, n + 1)
        return dst + stride * n

    def add_string(self, s: str) -> int:
        return self.append(s.encode("ascii") + b"\0", 1)

    # ------------------------------------------------------------------ output
    def serialize(self, sort: bool = False) -> bytes:
        slots = [sorted(s) if sort and k in (0, 5, 6) else list(s) for k, s in enumerate(self.slots)]
        if sort:
            slots[2] = sorted(slots[2], key=lambda e: (e[0] & 0x1FFFFFF, e[1]))
        for p, _i in slots[2]:
            if (p & 0x1FFFFFF) * self.ext_scale + 2 > len(self.body):
                raise ValueError("slot-2 location past the body")
        tbl = bytearray(struct.pack("<7I", *[len(s) for s in slots]))
        for k in SLOT_ORDER:
            for e in slots[k]:
                tbl += struct.pack(ENTRY_FMT.get(k, "<II"), *e)
        while len(tbl) % 16:
            tbl += self.pad
        body = bytes(self.body) + b"\0" * (-len(self.body) % 16)
        return bytes(tbl) + body

    @property
    def new_ref_size(self) -> int:
        return (28 + 8 * sum(len(s) for s in self.slots) + 8 * len(self.slots[1]) + 15) // 16 * 16
