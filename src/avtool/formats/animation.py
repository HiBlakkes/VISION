"""Animation resources (type 2, `.maanim`): container reader.

The container is decoded here — id, AABB, header counts and the track blocks — because those are
verified against the game data (see `tools/vision_fix/ANIM_FORMAT_NOTES.md`).  The *track encodings*
(quantisation, channel semantics, bone mapping) are not decoded yet, so `blocks` exposes every track
payload raw and `Animation.decoded` is False.  Nothing here invents frames it cannot prove.

Layout, all measured across the 73 clips of one cinematic DRM:

    payload = relocation table (ref_size bytes) + body
    body +0x00  6 x f32   AABB in cm (min xyz, max xyz)
    body +0x30  u32       the animation's own resource id (reloc slot 5 points here)
    body +0x34  u16       frame count
    body +0x36  u16       100 in every clip seen (unknown flag)
    body +0x38  u16       animated bone count  (length of the first sentinel block)
    body +0x3A  u16       rig bone count       (length of the second sentinel block)
    body +0x3C  u16       auxiliary count      (length of the third sentinel block)

Track blocks are reached through relocation slot 0 (internal pointers): each pointer is stored in the
body at `pointer_cell` and targets `offset` inside the body.  A block's extent runs to the next block
start, so `size` is exact for all but the last block, which runs to the end of the body.

The `0xD00F`-filled blocks are **not** animation data: `0xD00F` is the on-disk placeholder for a u16
cell that the loader patches, exactly as in skeletons (`formats/skeleton.py`).  Relocation slot 6
carries those patches as `(cell, value)` pairs, and they fill three consecutive arrays:

    animated bone ids  (animated_bones entries)   e.g. 10027: 0xF8 .. 0x182   69 x u16
    rig bone ids       (rig_bones entries)        e.g. 10027: 0x182 .. 0x50C 453 x u16
    aux ids            (aux entries)              e.g. 10027: 0x50C .. 0x544  28 x u16

Verified across all 73 clips of the cinematic DRM: `len(slot6) == animated + rig + aux` in 73/73,
cells strictly ascending with 2-byte stride in 73/73, every cell currently holding `0xD00F`, and the
array extents land exactly on the next block start (10027: 69*2, 453*2, 28*2 bytes).

What the values *mean* is not settled.  In the 453-bone clips the first array holds ids 2..337 and the
second holds 597..1366 — disjoint ranges, so the first array is **not** a subset of the rig list, and
`bone_index()` will only map ids a skeleton actually knows.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

from . import reloc

SENTINEL_U16 = 0xD00F        # u16 repeated through blocks that animate nothing ("identity")
HEADER_OFFSETS = {"frames": 0x34, "flag": 0x36, "animated_bones": 0x38,
                  "rig_bones": 0x3A, "aux": 0x3C}

SENTINEL, FLOAT, PACKED, EMPTY = "sentinel", "float", "packed", "empty"


class AnimError(ValueError):
    """The payload is not a readable animation container."""


@dataclass
class Block:
    """One track payload: where it lives, how big it is, and what it looks like."""

    pointer_cell: int
    offset: int
    size: int
    kind: str

    def __str__(self) -> str:
        return f"cell {self.pointer_cell:#05x} -> {self.offset:#07x}  {self.size:>6,} B  {self.kind}"


@dataclass
class Animation:
    res_id: int
    frame_count: int
    flag: int
    animated_bones: int
    rig_bones: int
    aux: int
    aabb: tuple
    blocks: list = field(default_factory=list)
    payload_size: int = 0
    ref_size: int = 0
    bone_ids: list = field(default_factory=list)
    rig_ids: list = field(default_factory=list)
    aux_ids: list = field(default_factory=list)
    index_arrays_ok: bool = False

    # ---- decoding is not implemented; be explicit rather than return fake poses ------------------
    decoded = False

    @property
    def body_size(self) -> int:
        return self.payload_size - self.ref_size

    @property
    def sentinel_blocks(self):
        return [b for b in self.blocks if b.kind == SENTINEL]

    def bone_index(self, skeleton) -> dict:
        """Map the animated bone ids onto `skeleton` bone indices (needs global ids on the skeleton)."""
        table = {int(g): k for k, g in enumerate(getattr(skeleton, "global_ids", [])) if g >= 0}
        return {g: table[g] for g in self.bone_ids if g in table}

    def summary(self) -> str:
        lo, hi = self.aabb[0], self.aabb[1]
        size = tuple(round(h - l, 1) for l, h in zip(lo, hi))
        lines = [f"animation {self.res_id}: {self.frame_count} frames, "
                 f"{self.animated_bones} animated of {self.rig_bones} rig bones, "
                 f"{len(self.blocks)} track blocks, {len(self.sentinel_blocks)} untouched",
                 f"  body {self.body_size:,} B  aabb {size} cm  flag {self.flag}  aux {self.aux}"]
        for b in self.blocks:
            lines.append("  " + str(b))
        if self.index_arrays_ok:
            head = " ".join(str(v) for v in self.bone_ids[:8]) + ("..." if len(self.bone_ids) > 8 else "")
            lines.append(f"  bone ids: {len(self.bone_ids)} animated ({head}), "
                         f"{len(self.rig_ids)} rig, {len(self.aux_ids)} aux")
        else:
            lines.append("  bone ids: index arrays do not match the header counts")
        lines.append("  track encoding: not decoded (container + bone map only)")
        return "\n".join(lines)

    # ---- parsing -------------------------------------------------------------------------------
    @staticmethod
    def parse(payload: bytes, ref_size: int, res_id: int = 0) -> "Animation":
        if ref_size <= 0 or ref_size > len(payload):
            raise AnimError(f"ref table size {ref_size} outside a {len(payload)}-byte payload")
        body = payload[ref_size:]
        if len(body) < 0x40:
            raise AnimError(f"body is only {len(body)} bytes")
        try:
            refs = reloc.parse_refs(payload, ref_size)
        except Exception as ex:                                  # noqa: BLE001
            raise AnimError(f"relocation table unreadable: {ex}") from ex

        aabb = struct.unpack_from("<6f", body, 0)
        if not all(v == v and abs(v) < 1e7 for v in aabb):
            raise AnimError(f"implausible bounds {aabb}")
        lo, hi = aabb[:3], aabb[3:]
        if any(h - l < 0 for l, h in zip(lo, hi)):
            raise AnimError(f"inverted bounds {aabb}")

        hdr = {name: int.from_bytes(body[o:o + 2], "little") for name, o in HEADER_OFFSETS.items()}
        targets = {}
        for cell, target in refs.internal:
            if target < 0x40 or target > len(body):
                raise AnimError(f"track pointer {cell:#x} leaves the body ({target:#x})")
            targets.setdefault(cell, target)
        order = sorted(targets.items(), key=lambda kv: kv[1])
        anim = Animation(res_id=res_id, frame_count=hdr["frames"], flag=hdr["flag"],
                         animated_bones=hdr["animated_bones"], rig_bones=hdr["rig_bones"],
                         aux=hdr["aux"], aabb=(lo, hi), payload_size=len(payload),
                         ref_size=ref_size)
        for k, (cell, target) in enumerate(order):
            end = order[k + 1][1] if k + 1 < len(order) else len(body)
            if end <= target:                    # cells aimed at the body end carry no payload
                continue
            anim.blocks.append(Block(cell, target, end - target, _kind(body[target:end])))
        anim._parse_index_arrays(refs)
        return anim

    def _parse_index_arrays(self, refs) -> None:
        """Split slot 6 into the animated / rig / aux id arrays, but only if the shape proves it."""
        pairs = refs.other.get(6, [])
        want = self.animated_bones + self.rig_bones + self.aux
        self.index_arrays_ok = bool(pairs) and len(pairs) == want and all(
            (cell & 1) == 0 for cell, _ in pairs) and all(
            pairs[k][0] + 2 == pairs[k + 1][0] for k in range(len(pairs) - 1))
        if not self.index_arrays_ok:
            return
        ids = [int(v) for _, v in pairs]
        a, r = self.animated_bones, self.rig_bones
        self.bone_ids, self.rig_ids, self.aux_ids = ids[:a], ids[a:a + r], ids[a + r:]

    @staticmethod
    def from_payload(payload: bytes, res) -> "Animation":
        """`res` is a manifest entry (needs `.ref_size` and `.res_id`)."""
        return Animation.parse(payload, res.ref_size, res.res_id)


def _kind(seg: bytes) -> str:
    """Classify a track payload by shape only — never by guessing semantics."""
    if len(seg) < 2:
        return EMPTY
    if all(int.from_bytes(seg[o:o + 2], "little") == SENTINEL_U16 for o in range(0, len(seg) - 1, 2)):
        return SENTINEL
    if len(seg) % 4 == 0:
        vals = struct.unpack("<%df" % (len(seg) // 4), seg)
        if all(v == v and abs(v) < 1e6 for v in vals):
            return FLOAT
    return PACKED
