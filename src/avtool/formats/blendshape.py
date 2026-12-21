"""Facial blend shapes of a blend-shape mesh (mesh type 3), decoded 2026-10-20 on Kate Bishop.

The block sits right after the mesh's vertices (mesh header +0x58 = its absolute offset):

    +0x00 u32 shape count S in the low 24 bits; top bits 0xC0 = "extended" variant (below)
    +0x04 u32 vertex-byte count   +0x08 u32 position pair count N   +0x0C u32 second-stream count
          (plain variant: +0x04 = +0x08 = N, +0x0C = 0)
    +0x10 u32 ptr -> N x float3 position deltas (cm, model space; may start at an odd offset)
    +0x14 u32 ptr                 (0xFFFFFFFF in every face seen)
    +0x18 u32 ptr -> extended only: M x 4 bytes [a, b, 0, 0x81] (two per-vertex values per shape;
                      not positions -- wrinkle/normal data, carried verbatim)
    +0x1C u32 ptr -> table, BLOCK-major (entry[block * S + shape]), ceil(V / 64) x S entries:
                      plain:    u32 = start << 8 | count  (count <= 64) into the position stream
                      extended: u64 = low u32 as above, high u32 the same for the second stream
    +0x20 u32 ptr -> u8 vertex index inside the 64-vertex block (rising within a group):
                      N for the position stream, then (extended) M for the second stream
    +0x28 u32 ptr -> shape bitmask (S bits set)
    mesh header +0x70: u32 ptr, +0x74 u32 count -> vertex->quad-corner adjacency (``adjacency``):
                      V heads  count << 24 | offset, then  corner << 28 | quad  for every quad corner
                      at the vertex's position (UV-seam twins included), sorted ascending
    Extended variant (BW): the second stream = 24 trailing channels holding a value for EVERY vertex
                      (10:10:10:2, top bits 2; x 0..0.25, y 0, z constant): per-vertex masks, likely
                      wrinkle-map weights.  Vanilla faces without them exist (snow suit: 185 plain).

Shape s moves vertex  block * 64 + byte[start + i]  by  delta[start + i]  for every block.
Plain variant: Kate Bishop bodysuit, Thor default (187 shapes).  Extended: Black Widow faces
(209 shapes, N 157,217, M 273,984), Kate retro (211).  Checked on all: the table's counts sum to N, every group's vertex bytes rise, the deltas fill the space
up to the trailing array exactly, and block-major order puts every vertex inside the mesh
(shape-major does not) with neighbouring vertices moving alike.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

BLOCK = 64
NONE = 0xFFFFFFFF


class BlendShapeError(ValueError):
    pass


@dataclass
class BlendShapes:
    count: int
    pairs: int
    num_vertices: int
    table: np.ndarray                 # (blocks, count) u32 (position stream)
    vbyte: np.ndarray                 # (pairs,) u8
    deltas: np.ndarray                # (pairs, 3) f32
    ptrs: dict = field(default_factory=dict)
    extended: bool = False
    second: int = 0                   # second-stream pair count (extended only)

    def shape(self, s: int) -> Tuple[np.ndarray, np.ndarray]:
        """(vertex indices, deltas) of shape ``s``."""
        col = self.table[:, s]
        start, cnt = (col >> 8).astype(np.int64), (col & 0xFF).astype(np.int64)
        idx, dl = [], []
        for b in np.nonzero(cnt)[0]:
            a, k = start[b], cnt[b]
            idx.append(b * BLOCK + self.vbyte[a:a + k].astype(np.int64))
            dl.append(self.deltas[a:a + k])
        if not idx:
            return np.zeros(0, np.int64), np.zeros((0, 3), np.float32)
        return np.concatenate(idx), np.concatenate(dl)

    def dense(self, s: int) -> np.ndarray:
        """(V, 3) deltas of shape ``s`` (zeros where it does not move a vertex)."""
        out = np.zeros((self.num_vertices, 3), np.float32)
        i, d = self.shape(s)
        out[i] = d
        return out


def parse(data: bytes, mesh_header: bytes, num_vertices: int) -> Optional[BlendShapes]:
    """Blend shapes of one mesh, or None if it has none.  ``data`` = the whole model data."""
    b = struct.unpack_from("<Q", mesh_header, 0x58)[0]
    if not b:
        return None
    w0, NV, N, M = struct.unpack_from("<IIII", data, b)
    S, flags = w0 & 0xFFFFFF, w0 >> 24
    p_delta, p14, p18, p_table, p_vbyte = struct.unpack_from("<5I", data, b + 0x10)
    p_mask = struct.unpack_from("<I", data, b + 0x28)[0]
    p_tail, n_tail = struct.unpack_from("<II", mesh_header, 0x70)
    blocks = (num_vertices + BLOCK - 1) // BLOCK
    extended = flags != 0
    if flags not in (0, 0xC0):
        raise BlendShapeError(f"unknown blend block flags 0x{flags:02X}")
    if NONE in (p_delta, p_table, p_vbyte):
        raise BlendShapeError("a required pointer is empty")
    if NV != N + M or (not extended and M):
        raise BlendShapeError(f"counts {NV} != {N} + {M}")
    esz = 8 if extended else 4
    if p_vbyte - p_table != blocks * S * esz:
        raise BlendShapeError(f"table is {p_vbyte - p_table} B, expected {blocks} x {S} x {esz}")
    if p_delta - p_vbyte != NV:
        raise BlendShapeError(f"vertex bytes are {p_delta - p_vbyte} B, expected {NV}")
    end = p18 if extended else p_tail
    if end and end != NONE and end - p_delta != 12 * N:
        raise BlendShapeError(f"deltas are {end - p_delta} B, expected {12 * N}")
    if extended and p_tail and p_tail - p18 != 4 * M:
        raise BlendShapeError(f"second stream is {p_tail - p18} B, expected {4 * M}")
    raw = np.frombuffer(data, "<u8" if extended else "<u4", blocks * S, p_table).reshape(blocks, S)
    table = (raw & 0xFFFFFFFF).astype(np.uint32) if extended else raw
    if int((table & 0xFF).sum()) != N:
        raise BlendShapeError("table counts do not sum to the pair count")
    vbyte = np.frombuffer(data, np.uint8, NV, p_vbyte)
    deltas = np.frombuffer(data[p_delta:p_delta + 12 * N], "<f4").reshape(N, 3)
    bs = BlendShapes(S, N, num_vertices, table, vbyte[:N], deltas,
                     {"block": b, "deltas": p_delta, "table": p_table, "vbytes": p_vbyte, "mask": p_mask,
                      "p14": p14, "second": p18, "tail": p_tail, "tail_count": n_tail}, extended, M)
    if blocks * BLOCK < num_vertices or int(vbyte.max(initial=0)) >= BLOCK:
        raise BlendShapeError("vertex bytes out of range")
    return bs


# --------------------------------------------------------------------------- writing
HEAD = 0x38          # header words before the shape mask (plain variant, as Kate / Thor faces)


def adjacency(prims: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """The u32 array behind mesh header +0x70: for every vertex  count << 24 | offset  (offset into
    this same array), then the entries  corner << 28 | primitive  of every primitive corner that
    uses the vertex or another vertex at exactly the same position (UV-seam twins).  ``prims`` =
    (P, 4) quads or (P, 3) triangles.  Each list is sorted ascending, i.e. by (corner, quad): identical to the vanilla
    lists of Kate Bishop's face for all 11,416 vertices."""
    V = len(positions)
    k = prims.shape[1]
    owner = prims.ravel().astype(np.int64)
    corner_entry = (np.tile(np.arange(k, dtype=np.int64), len(prims)) << 28) | np.repeat(np.arange(len(prims), dtype=np.int64), k)
    order = np.argsort(owner, kind="stable")
    own_start = np.searchsorted(owner[order], np.arange(V + 1))
    # position groups (exact equality, as vanilla)
    _, grp = np.unique(np.ascontiguousarray(positions, np.float32).view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    members = {}
    for v, g in enumerate(grp.ravel()):
        members.setdefault(int(g), []).append(v)
    heads = np.zeros(V, np.int64)
    body = []
    off = V
    for v in range(V):
        ents = []
        for t in members[int(grp.ravel()[v])]:
            ents.append(corner_entry[order[own_start[t]:own_start[t + 1]]])
        e = np.sort(np.concatenate(ents)) if ents else np.zeros(0, np.int64)   # vanilla: ascending = (corner, quad)
        if len(e) > 0xFF:
            raise BlendShapeError(f"vertex {v} is used by {len(e)} primitive corners (max 255)")
        heads[v] = (len(e) << 24) | off
        off += len(e)
        body.append(e)
    if off >= 1 << 24:
        raise BlendShapeError("adjacency array too large for 24-bit offsets")
    return np.concatenate([heads] + body).astype("<u4")


def encode(base: int, shapes, num_vertices: int, adj: np.ndarray) -> Tuple[bytes, int, int]:
    """Plain-variant blend block at absolute file offset ``base`` for ``shapes`` = list of
    (vertex indices, (k, 3) deltas in cm).  Returns (block bytes incl. the adjacency array,
    absolute offset of the adjacency array, its u32 count) -- the last two go to mesh header +0x70."""
    S = len(shapes)
    if not 0 < S < (1 << 24):
        raise BlendShapeError(f"{S} shapes")
    blocks = (num_vertices + BLOCK - 1) // BLOCK
    table = np.zeros((blocks, S), np.uint64)
    vb, dl = [], []
    pos = 0
    for s, (idx, d) in enumerate(shapes):
        idx = np.asarray(idx, np.int64); d = np.asarray(d, np.float32).reshape(-1, 3)
        if len(idx) != len(d):
            raise BlendShapeError(f"shape {s}: {len(idx)} indices but {len(d)} deltas")
        if len(idx) and (idx.min() < 0 or idx.max() >= num_vertices):
            raise BlendShapeError(f"shape {s}: vertex index out of range")
        o = np.argsort(idx, kind="stable"); idx, d = idx[o], d[o]
        if len(idx) > 1 and (np.diff(idx) == 0).any():
            raise BlendShapeError(f"shape {s}: a vertex is listed twice")
        blk = idx // BLOCK
        counts = np.bincount(blk, minlength=blocks)
        starts = pos + np.concatenate([[0], np.cumsum(counts)[:-1]])
        table[:, s] = (starts.astype(np.uint64) << np.uint64(8)) | counts.astype(np.uint64)
        vb.append((idx % BLOCK).astype(np.uint8)); dl.append(d)
        pos += len(idx)
    N = pos
    if N >= 1 << 24:
        raise BlendShapeError("too many shape entries for 24-bit starts")
    mask_words = (S + 31) // 32
    mask = np.zeros(mask_words, np.uint32)
    for s in range(S):
        mask[s // 32] |= np.uint32(1 << (s % 32))
    p_mask = base + HEAD
    p_table = p_mask + 4 * mask_words
    p_vbyte = p_table + 4 * blocks * S
    p_delta = p_vbyte + N
    p_adj = p_delta + 12 * N
    head = struct.pack("<14I", S, N, N, 0, p_delta, NONE, NONE, p_table, p_vbyte, 0, p_mask, 0, 0, 0)
    out = (head + mask.astype("<u4").tobytes() + table.astype("<u4").tobytes() +
           (np.concatenate(vb) if vb else np.zeros(0, np.uint8)).tobytes() +
           (np.concatenate(dl) if dl else np.zeros((0, 3), np.float32)).astype("<f4").tobytes() +
           np.asarray(adj, "<u4").tobytes())
    if any(p >= 1 << 32 for p in (p_delta, p_adj)):
        raise BlendShapeError("blend block beyond 4 GB")
    return out, p_adj, len(adj)
