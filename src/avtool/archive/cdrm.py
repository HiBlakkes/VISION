"""CDRM block container: the compression wrapper around tiger payloads.

    0x00 char[4] 'CDRM'
    0x04 u32     version (0 in base bigfile, 2 in updates; same layout)
    0x08 u32     block count
    0x0C u32     0
    0x10 count x { u32 (uncompressed_size << 8) | type ; u32 compressed_size }
         padded to 16; then block data, each block padded to 16

    type (low nibble): 1 = stored, 2 = zlib.  High nibble = flags (e.g. 0xC1).
"""
from __future__ import annotations

import struct
import zlib
from typing import List, Tuple

MAGIC = b"CDRM"
HEADER = struct.Struct("<4sIII")
BLOCK = struct.Struct("<II")
TYPE_STORED = 1
TYPE_ZLIB = 2


class CdrmError(ValueError):
    pass


def _pad16(n: int) -> int:
    return (n + 15) & ~15


def is_cdrm(buf: bytes) -> bool:
    return buf[:4] == MAGIC


def parse_blocks(buf: bytes) -> Tuple[List[Tuple[int, int, int]], int]:
    """Return ([(type, uncompressed, compressed)], data_start)."""
    magic, ver, count, _ = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise CdrmError("missing CDRM magic")
    if ver not in (0, 2):
        raise CdrmError(f"unsupported CDRM version {ver}")
    blocks = []
    p = HEADER.size
    for _ in range(count):
        a, cs = BLOCK.unpack_from(buf, p)
        blocks.append((a & 0xFF, a >> 8, cs))
        p += BLOCK.size
    return blocks, _pad16(p)


def decompress(buf: bytes) -> bytes:
    blocks, p = parse_blocks(buf)
    out = bytearray()
    for btype, usize, csize in blocks:
        chunk = buf[p:p + csize]
        kind = btype & 0x0F
        if kind == TYPE_ZLIB:
            data = zlib.decompress(chunk)
        elif kind == TYPE_STORED:
            data = chunk[:usize]
        else:
            raise CdrmError(f"unknown CDRM block type 0x{btype:X}")
        if len(data) != usize:
            raise CdrmError(f"block size mismatch: got {len(data)}, header says {usize}")
        out += data
        p = _pad16(p + csize)
    return bytes(out)


def maybe_decompress(buf: bytes) -> bytes:
    return decompress(buf) if is_cdrm(buf) else buf


# -- writing ------------------------------------------------------------------
MAX_BLOCK = 0x40000   # 256 KiB per block (vanilla splits large payloads too)


def _pattern_pad(n: int) -> bytes:
    """Vanilla fills alignment gaps with 01 02 03 ... (never zeros)."""
    return bytes(range(1, n + 1))


def compress(data: bytes, level: int = 6, block_size: int = MAX_BLOCK) -> bytes:
    """CDRM v2 with vanilla byte layout (port of avengers_mod_packager.cdrm.compress, which
    matched 580 vanilla resources): header pad and inter-block gaps are 01 02 03 ..., and the
    container ends at the last block's final byte (the tiger location size equals that end)."""
    chunks = [data[i:i + block_size] for i in range(0, len(data), block_size)] or [b""]
    packed = []
    for c in chunks:
        z = zlib.compress(c, level)
        packed.append((TYPE_ZLIB, z) if len(z) < len(c) else (TYPE_STORED, c))
    out = bytearray(HEADER.pack(MAGIC, 2, len(chunks), 0))
    for c, (t, z) in zip(chunks, packed):
        if len(c) >= 1 << 24:
            raise CdrmError("block too large for the 24-bit size field")
        out += BLOCK.pack((len(c) << 8) | t, len(z))
    out += _pattern_pad(_pad16(len(out)) - len(out))
    for k, (_t, z) in enumerate(packed):
        out += z
        if k < len(packed) - 1:
            out += _pattern_pad(_pad16(len(out)) - len(out))
    return bytes(out)
