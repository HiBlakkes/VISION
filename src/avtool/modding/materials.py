"""Bring materials (with their textures and shader libraries) from other DRMs into a target.

Model header (resource type 12, sub 26), verified on Black Widow bodies:

    body 0x00 ptr -> model data (external, type 12)
         0x08 ptr -> 0x20, 0x10 ptr -> 0x28, 0x18 ptr -> trailing block (internal)
         0x28 u32 material count N
         0x30 N x 8-byte material pointers (external, type 10; index = material slot)
         0x30 + 8N: trailing block (u32 count + u16 global ids, fixed up through reloc slot 6)
    reloc counts (3, 0, 1 + N, 0, 0, 0, k)

Adding materials = inserting pointers after the existing ones and shifting everything behind
them (internal targets, slot-6 offsets).  ``extend_header(payload, ref_size, [])`` reproduces
the vanilla payload byte for byte (checked by the caller).

Resources are stored as CDRM with the reloc table as its own first block (stored) and the body
in the following block(s); ``compress_like`` keeps that split and the body block type/flags of
the vanilla resource it replaces.
"""
from __future__ import annotations

import struct
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..archive import cdrm
from ..formats.reloc import COUNTS, SLOT_ORDER, parse_refs, table_size

MATERIAL, MODEL, TEXTURE, SHADERLIB = 10, 12, 5, 9
PLACEHOLDER = b"\x0f\xd0\x0f\xd0\x0f\xd0\x0f\xd0"


def _pack_table(counts, internal, external, others: Dict[int, list]) -> bytes:
    out = bytearray(COUNTS.pack(*counts))
    for slot in SLOT_ORDER:
        if slot == 0:
            ents = internal
        elif slot == 2:
            ents = [((t << 25) | (off // 4), rid) for (off, t, rid) in external]
        else:
            ents = others.get(slot, [])
        for a, b in ents:
            out += struct.pack("<II", a, b)
    out += b"\xcc" * (table_size(counts) - len(out))     # vanilla pads the table with 0xCC
    return bytes(out)


def header_materials(payload: bytes, ref_size: int) -> List[int]:
    r = parse_refs(payload, ref_size)
    return [e.res_id for e in sorted(r.externals_of(MATERIAL), key=lambda e: e.offset)]


def extend_header(payload: bytes, ref_size: int, extra_ids: List[int]) -> bytes:
    """Model header payload with ``extra_ids`` appended to its material list."""
    r = parse_refs(payload, ref_size)
    if not r.valid:
        raise ValueError("model header reloc table did not validate")
    body = bytearray(payload[ref_size:])
    n = struct.unpack_from("<I", body, 0x28)[0]
    mats = sorted(r.externals_of(MATERIAL), key=lambda e: e.offset)
    if [e.offset for e in mats] != [0x30 + 8 * k for k in range(n)]:
        raise ValueError("model header material pointers are not the expected array at 0x30; layout not understood")
    split = 0x30 + 8 * n
    add = 8 * len(extra_ids)
    shift = lambda o: o + add if o >= split else o
    internal = [(shift(a), shift(b)) for a, b in r.internal]
    external = sorted([(shift(e.offset), e.res_type, e.res_id) for e in r.external] +
                      [(split + 8 * k, MATERIAL, mid) for k, mid in enumerate(extra_ids)])
    others = {s: [(shift(a), b) for a, b in ents] for s, ents in r.other.items()}
    if r.idrefs:
        others[5] = [(shift(a), b) for a, b in r.idrefs]
    counts = list(r.counts)
    counts[2] = len(external)
    new_body = body[:split] + PLACEHOLDER * len(extra_ids) + body[split:]
    struct.pack_into("<I", new_body, 0x28, n + len(extra_ids))
    return _pack_table(counts, internal, external, others) + bytes(new_body)


def cdrm_blocks(blob: bytes) -> List[Tuple[int, int, int]]:
    blocks, _ = cdrm.parse_blocks(blob)
    return blocks                                   # (type, usize, csize)


def compress_like(payload: bytes, ref_size: int, vanilla_blob: Optional[bytes]) -> bytes:
    """CDRM with the reloc table as its own stored first block and the body after it, using the
    vanilla resource's block types/flags (e.g. model header: 0x01 then 0x71)."""
    types = [b[0] for b in cdrm_blocks(vanilla_blob)] if vanilla_blob and vanilla_blob[:4] == b"CDRM" else []
    chunks: List[Tuple[int, bytes]] = []
    if ref_size:
        chunks.append((types[0] if types else 0x01, payload[:ref_size]))
    body = payload[ref_size:]
    btype = types[1] if len(types) > 1 else 0x02
    for i in range(0, max(len(body), 1), cdrm.MAX_BLOCK):
        chunks.append((btype, body[i:i + cdrm.MAX_BLOCK]))
    packed = []
    for t, c in chunks:
        if t & 0x0F == cdrm.TYPE_ZLIB:
            import zlib
            z = zlib.compress(c, 6)
            packed.append((t, c, z) if len(z) < len(c) else ((t & 0xF0) | cdrm.TYPE_STORED, c, c))
        else:
            packed.append((t, c, c))
    out = bytearray(cdrm.HEADER.pack(cdrm.MAGIC, 2, len(packed), 0))
    for t, c, z in packed:
        out += cdrm.BLOCK.pack((len(c) << 8) | t, len(z))
    out += cdrm._pattern_pad(cdrm._pad16(len(out)) - len(out))
    for k, (_t, _c, z) in enumerate(packed):
        out += z
        if k < len(packed) - 1:
            out += cdrm._pattern_pad(cdrm._pad16(len(out)) - len(out))
    return bytes(out)


def dependency_entries(fs, manifest, owner: str, material_ids: Iterable[int],
                       have: Set[Tuple[int, int]]) -> Tuple[List[int], Dict[str, int], List[int]]:
    """Manifest entry indices (in ``manifest``) for the materials and everything they reference
    (textures, shader libraries, further materials), skipping (type, id) already in ``have``.
    Returns (indices, counts by type, ids that could not be found)."""
    from ..archive.vfs import ResourceRef
    by_key: Dict[Tuple[int, int], List[int]] = {}
    for k, i in enumerate(manifest.ids):
        by_key.setdefault((i.res_type, i.res_id), []).append(k)
    todo = [(MATERIAL, m) for m in material_ids]
    seen: Set[Tuple[int, int]] = set()
    out: List[int] = []
    missing: List[int] = []
    counts: Dict[str, int] = {}
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        ks = by_key.get(key)
        if not ks:
            if key[0] == MATERIAL:
                missing.append(key[1])
            continue
        if key not in have:
            out += ks
            counts[str(key[0])] = counts.get(str(key[0]), 0) + 1
        if key[0] in (MATERIAL, SHADERLIB):
            i = manifest.ids[ks[0]]
            if i.ref_size:
                payload = fs.read_resource(ResourceRef(manifest, ks[0], owner))
                for e in parse_refs(payload, i.ref_size).external:
                    if e.res_type in (MATERIAL, TEXTURE, SHADERLIB):
                        todo.append((e.res_type, e.res_id))
    return sorted(set(out)), counts, missing
