"""Model data ('Nesh') writer.

Builds a new model-data resource from a vanilla template plus a list of meshes:

* ``NewMesh``: fully described here (vertex format block, vertices, palette, indices, parts).
* ``PinnedMesh`` (a "kept" mesh): a template mesh carried over unchanged but RELOCATED.
  Blend-shape meshes (mesh type 3, the face of every hero body) carry a blend block right
  after their vertices (mesh header +0x58) that holds exactly five absolute file offsets
  (block u32 at +0x10, +0x18, +0x1C, +0x20, +0x28), plus the mesh header's +0x58 and the
  low half of +0x70 (verified by diffing the same face in six Black Widow bodies at six file
  positions: only those values differ, each by the position difference).  They are shifted
  by the move distance; the extra index run after the face's triangles moves with them.

Layout = the strict vanilla order (all 250 vanilla models checked follow it, and the engine
raised "error while reading game data" for a model that did not):

    header 0x130 | LOD table (at 0x130) | bone ids | mesh headers | palettes (mesh order) |
    per mesh: vertex format block, vertices[, blend block] | index buffer | parts (end of file)
    no gaps, no padding; parts_off == index_off + num_indexes * index_size

Header fields recomputed (verified on Black Widow default body 2259540):
    0x0C vec3 center = bounding-box center      0x18 vec3 min   0x24 vec3 max
    0x40 f32  radius = farthest vertex from center
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Union

import numpy as np

from ..formats.model import HDR, IDX32_FLAG, MESH_HDR, PART, Nesh

ALIGN = 16


@dataclass
class NewMesh:
    raw_header: bytes                 # 0x78, cloned from the template mesh whose format we use
    fmt_block: bytes                  # vertex format block (16 + 8 * nattr), cloned likewise
    stride: int
    vertices: bytes
    palette: List[int]
    indices: np.ndarray               # mesh-relative
    parts: List[bytearray] = field(default_factory=list)   # 0x70 records, +0x0C mesh-relative
    positions: Optional[np.ndarray] = None                 # cm, for bounds (decoded if None)
    quads: bool = False               # indices are quads (4 per primitive; mesh type 3 faces)
    blend: Optional[list] = None      # facial blend shapes: [(vertex indices, (k, 3) deltas cm)] per shape


@dataclass
class PinnedMesh:
    index: int                        # mesh index in the template
    raw_header: bytes
    pal_off: int
    pal_len: int
    block_off: int                    # vertex format start
    block_end: int                    # end of vertices (+ blend block)
    first_index: int                  # template index position
    index_count: int                  # raw index run (quad meshes: 4 per quad)
    parts: List[bytes] = field(default_factory=list)       # raw, +0x0C already absolute
    positions: Optional[np.ndarray] = None


AnyMesh = Union[NewMesh, PinnedMesh]


def _u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def pin_template_mesh(raw: bytes, nesh: Nesh, mi: int) -> PinnedMesh:
    """Describe template mesh ``mi`` for verbatim carry-over."""
    hdr = raw[:HDR]
    mh_off = _u64(hdr, 0x100)
    mh = raw[mh_off + mi * MESH_HDR: mh_off + (mi + 1) * MESH_HDR]
    m = nesh.meshes[mi]
    pal_off = _u64(mh, 0x28); fmt_off = _u64(mh, 0x50); vb_off = _u64(mh, 0x30)
    end = vb_off + m.num_vertices * m.stride
    blend = _u64(mh, 0x58)
    # every other section start in the file bounds the block that follows this mesh's vertices
    starts = sorted({_u64(hdr, o) for o in (0xF8, 0x100, 0x108, 0x110, 0x118)} |
                    {_u64(raw[mh_off + k * MESH_HDR:], o) for k in range(len(nesh.meshes)) for o in (0x28, 0x50)})
    if blend:
        nxt = [s for s in starts if s > end]
        end = min(nxt) if nxt else len(raw)
    first = struct.unpack_from("<I", mh, 0x14)[0]
    firsts = sorted(struct.unpack_from("<I", raw, mh_off + k * MESH_HDR + 0x14)[0] for k in range(len(nesh.meshes)))
    nidx = struct.unpack_from("<I", hdr, 0x08)[0]
    later = [f for f in firsts if f > first]
    count = (later[0] if later else nidx) - first
    parts_off = _u64(hdr, 0xF8)
    k0 = sum(len(nesh.meshes[k].parts) for k in range(mi))
    parts = [raw[parts_off + (k0 + j) * PART: parts_off + (k0 + j + 1) * PART] for j in range(len(m.parts))]
    pos = nesh.decode(mi).get("Position")
    return PinnedMesh(mi, mh, pal_off, 4 * len(m.bone_palette), fmt_off, end, first, count, parts,
                      None if pos is None else pos.astype(np.float64))


class NeshWriteError(ValueError):
    pass


def lod_entry(near: float, far: float, like: Optional[bytes] = None) -> bytes:
    """A LOD-table entry (0x48 = 18 floats) for the band [near, far) cm.  Layout from vanilla:
    f5/f6 = near/far, f7/f8 = the same band with fade margins, f9/f10 = fade widths
    (inf when the band starts at 0 / never ends), f12/f14 = 1e9, f15/f16 = inf."""
    f = list(struct.unpack("<18f", like)) if like else [0.0] * 18
    inf = float("inf")
    if not like:
        f[12] = f[14] = 1e9; f[15] = f[16] = inf; f[9] = f[10] = inf
    f[5], f[6], f[7], f[8] = near, far, near, far
    if near == 0:
        f[9] = inf
    if far >= 1e8:
        f[10] = inf
    return struct.pack("<18f", *f)


BLEND_PTRS = (0x10, 0x18, 0x1C, 0x20, 0x28)       # absolute u32 offsets inside a blend block


def build(template_raw: bytes, meshes: List[AnyMesh], lods: Optional[List[bytes]] = None) -> bytes:
    """``lods``: replacement LOD table (raw 0x48 entries); default = the template's."""
    th = template_raw[:HDR]
    tmpl = Nesh.parse(template_raw)
    idx32 = bool(struct.unpack_from("<I", th, 4)[0] & IDX32_FLAG)
    isz = 4 if idx32 else 2
    idt = "<u4" if idx32 else "<u2"
    parts_off_t, mh_off_t, bones_off_t, lod_off_t, idx_off_t = struct.unpack_from("<5Q", th, 0xF8)
    lods = lods if lods is not None else list(tmpl.lods)
    nbones = len(tmpl.bone_ids)

    out = bytearray(template_raw[:HDR])
    lod_off = len(out); out += b"".join(lods)
    bones_off = len(out); out += template_raw[bones_off_t:bones_off_t + nbones * 4]
    mh_off = len(out); out += bytes(MESH_HDR * len(meshes))
    headers: List[bytearray] = []
    pal_ptr = []
    for m in meshes:
        pal_ptr.append(len(out))
        if isinstance(m, PinnedMesh):
            out += template_raw[m.pal_off:m.pal_off + m.pal_len]
        else:
            out += struct.pack(f"<{len(m.palette)}I", *m.palette)
    # vertex formats + vertices (+ blend blocks), in mesh order
    vinfo = []
    for k, m in enumerate(meshes):
        if isinstance(m, PinnedMesh):
            new_off = len(out)
            delta = new_off - m.block_off
            blk = bytearray(template_raw[m.block_off:m.block_end])
            h = bytearray(m.raw_header)
            vb = _u64(h, 0x30); bl = _u64(h, 0x58)
            if bl:
                rel = bl - m.block_off
                for o in BLEND_PTRS:
                    v = struct.unpack_from("<I", blk, rel + o)[0]
                    if v in (0, 0xFFFFFFFF):          # empty slot (seen in Iron Man faces)
                        continue
                    if not (bl <= v < m.block_end):
                        raise NeshWriteError(f"kept mesh {m.index}: blend pointer at +0x{o:X} = 0x{v:X} is outside its "
                                             f"block (0x{bl:X}-0x{m.block_end:X}); layout not understood, refusing")
                    struct.pack_into("<I", blk, rel + o, v + delta)
                lo70 = struct.unpack_from("<I", h, 0x70)[0]
                if not (bl <= lo70 < m.block_end):
                    raise NeshWriteError(f"kept mesh {m.index}: mesh header +0x70 = 0x{lo70:X} outside its blend block")
                struct.pack_into("<I", h, 0x70, lo70 + delta)
                struct.pack_into("<Q", h, 0x58, bl + delta)
            struct.pack_into("<Q", h, 0x50, new_off)
            struct.pack_into("<Q", h, 0x30, vb + delta)
            out += blk
            m.new_block_off = new_off
            vinfo.append(h)
        else:
            if len(m.vertices) % m.stride:
                raise NeshWriteError(f"mesh {k}: vertex bytes not a multiple of stride {m.stride}")
            h = bytearray(m.raw_header)
            fmt = len(out); out += m.fmt_block
            vb = len(out); out += m.vertices
            struct.pack_into("<Q", h, 0x50, fmt)
            struct.pack_into("<Q", h, 0x30, vb)
            h[0x58:0x78] = bytes(0x20)                         # no blend shapes / extra streams
            if m.blend:
                from ..formats import blendshape as BS
                nv = len(m.vertices) // m.stride
                per = 4 if m.quads else 3
                prims = np.asarray(m.indices, np.int64).reshape(-1, per)
                pos = m.positions if m.positions is not None else np.zeros((nv, 3))
                adj = BS.adjacency(prims, pos)
                blk_off = len(out)
                blk, p_adj, n_adj = BS.encode(blk_off, m.blend, nv, adj)
                out += blk
                struct.pack_into("<Q", h, 0x58, blk_off)
                struct.pack_into("<II", h, 0x70, p_adj, n_adj)
                m.blend_off = blk_off
            vinfo.append(h)
    # index buffer, mesh order
    idx_off = len(out)
    first = 0
    parts_all = []
    for k, m in enumerate(meshes):
        h = vinfo[k]
        if isinstance(m, PinnedMesh):
            arr = np.frombuffer(template_raw, idt, m.index_count, idx_off_t + m.first_index * isz)
            for praw in m.parts:
                q = bytearray(praw)
                q_first = struct.unpack_from("<I", q, 0x0C)[0]
                struct.pack_into("<I", q, 0x0C, q_first - m.first_index + first)
                parts_all.append(bytes(q))
            m.new_first_index = first
        else:
            if not idx32 and len(m.indices) and int(m.indices.max()) > 0xFFFF:
                raise NeshWriteError(f"mesh {k}: index > 65535 in a 16-bit index model")
            arr = np.asarray(m.indices, idt)
            per = 4 if m.quads else 3
            for p in m.parts:
                q = bytearray(p)
                rel, nt = struct.unpack_from("<II", q, 0x0C)
                if rel + nt * per > len(m.indices):
                    raise NeshWriteError(f"mesh {k}: part index range past the end of its indices")
                struct.pack_into("<I", q, 0x0C, first + rel)
                parts_all.append(bytes(q))
            struct.pack_into("<I", h, 0x04, len(m.parts))
            struct.pack_into("<I", h, 0x0C, len(m.vertices) // m.stride)
            struct.pack_into("<I", h, 0x18, len(m.indices) // per)
            struct.pack_into("<I", h, 0x00, (3 if m.quads else (1 if struct.unpack_from("<I", h, 0)[0] == 3 else
                                                               struct.unpack_from("<I", h, 0)[0])))
            struct.pack_into("<H", h, 0x20, len(m.palette))
            # +0x22 u16 = indices per primitive: 4 on every quad face, 3 on triangle meshes (incl. Kate
            # Bishop's retro triangle face).  A triangle face left at 4 is drawn as garbage.
            struct.pack_into("<H", h, 0x22, per)
        struct.pack_into("<I", h, 0x14, first)
        struct.pack_into("<Q", h, 0x28, pal_ptr[k])
        out += arr.tobytes()
        first += len(arr)
        out[mh_off + k * MESH_HDR: mh_off + (k + 1) * MESH_HDR] = h
    total_idx = first
    # part +0x24 "order": in vanilla every value is < nparts (493 models; usually a permutation,
    # duplicates occur); values past the part count were in the build that failed in-game
    orders = [struct.unpack_from("<I", q, 0x24)[0] for q in parts_all]
    if orders and max(orders) >= len(parts_all):     # vanilla: values < nparts (duplicates occur)
        parts_all = [bytes(q[:0x24]) + struct.pack("<I", i) + bytes(q[0x28:]) for i, q in enumerate(parts_all)]
    parts_off = len(out)
    out += b"".join(parts_all)

    hdr = bytearray(out[:HDR])
    struct.pack_into("<I", hdr, 0x08, total_idx)
    struct.pack_into("<4H", hdr, 0x60, len(parts_all), len(meshes), nbones, len(lods))
    struct.pack_into("<5Q", hdr, 0xF8, parts_off, mh_off, bones_off, lod_off, idx_off)
    new_faces = [len(m.blend) for m in meshes if isinstance(m, NewMesh) and m.blend]
    if not any(isinstance(m, PinnedMesh) for m in meshes) and not new_faces:
        struct.pack_into("<I", hdr, 0x6C, 0)                   # blend-shape count: no face kept
    elif new_faces and struct.unpack_from("<I", hdr, 0x6C)[0] < max(new_faces):
        struct.pack_into("<I", hdr, 0x6C, max(new_faces))     # never below a face's own count
    P = [m.positions for m in meshes if m.positions is not None and len(m.positions)]
    if P:
        P = np.concatenate(P)
        lo, hi = P.min(0), P.max(0)
        c = (lo + hi) / 2
        r = float(np.sqrt(((P.astype(np.float32) - c.astype(np.float32)) ** 2).sum(1, dtype=np.float32)).max())
        struct.pack_into("<3f", hdr, 0x0C, *c)
        struct.pack_into("<3f", hdr, 0x18, *lo)
        struct.pack_into("<3f", hdr, 0x24, *hi)
        struct.pack_into("<f", hdr, 0x40, r)
    out[:HDR] = hdr
    return bytes(out)


def verify(new_raw: bytes, template_raw: bytes, pinned: List[PinnedMesh]) -> dict:
    """Re-parse the result and check it against the vanilla rules and the kept meshes."""
    n = Nesh.parse(new_raw)
    h = new_raw[:HDR]
    problems = []
    idx32 = bool(struct.unpack_from("<I", h, 4)[0] & IDX32_FLAG)
    isz = 4 if idx32 else 2
    nidx = struct.unpack_from("<I", h, 8)[0]
    nparts, nmesh, nb, nlod = struct.unpack_from("<4H", h, 0x60)
    po, mo, bo, lo, io = struct.unpack_from("<5Q", h, 0xF8)
    mh = lambda k, o: _u64(new_raw, mo + k * MESH_HDR + o)
    rules = {
        "LOD table at 0x130": lo == 0x130,
        "bones right after the LOD table": bo == lo + nlod * 0x48,
        "mesh headers right after the bones": mo == bo + nb * 4,
        "vertex data before the index buffer": all(mh(k, 0x30) < io for k in range(nmesh)),
        "vertex buffers in mesh order": [mh(k, 0x30) for k in range(nmesh)] == sorted(mh(k, 0x30) for k in range(nmesh)),
        "parts right after the indices": po == io + nidx * isz,
        "parts end the file": po + nparts * PART == len(new_raw),
    }
    problems += [f"layout rule broken: {k}" for k, ok in rules.items() if not ok]
    t = Nesh.parse(template_raw)
    for p in pinned:
        k = next((i for i in range(nmesh) if mh(i, 0x50) == getattr(p, "new_block_off", -1)), None)
        if k is None:
            problems.append(f"kept mesh {p.index}: not found in the output"); continue
        if n.meshes[k].vertices != t.meshes[p.index].vertices:
            problems.append(f"kept mesh {p.index}: vertices changed")
        if not np.array_equal(n.meshes[k].indices, t.meshes[p.index].indices):
            problems.append(f"kept mesh {p.index}: indices changed")
        d = p.new_block_off - p.block_off
        a = bytearray(template_raw[p.block_off:p.block_end]); b = new_raw[p.new_block_off:p.new_block_off + len(a)]
        bl = _u64(p.raw_header, 0x58)
        if bl:
            for o in BLEND_PTRS:
                r = bl - p.block_off + o
                v = struct.unpack_from("<I", a, r)[0]
                if v not in (0, 0xFFFFFFFF):
                    struct.pack_into("<I", a, r, v + d)
        if bytes(a) != b:
            problems.append(f"kept mesh {p.index}: blend/vertex block differs beyond the relocated pointers")
    allp = [q for m in n.meshes for q in m.parts]
    if allp and max(struct.unpack_from("<I", q.raw, 0x24)[0] for q in allp) >= len(allp):
        problems.append("part order value >= number of parts")
    from ..formats import blendshape as BS
    for mi, m in enumerate(n.meshes):
        if m.has_blend_shapes:
            try:
                BS.parse(new_raw, m.raw, m.num_vertices)
            except BS.BlendShapeError as e:
                problems.append(f"mesh {mi}: blend block does not decode ({e})")
    for mi in range(len(n.meshes)):
        D = n.decode(mi)
        if "Position" in D and not np.isfinite(D["Position"]).all():
            problems.append(f"mesh {mi}: non-finite positions")
        m = n.meshes[mi]
        if len(m.indices) and int(m.indices.max()) >= m.num_vertices:
            problems.append(f"mesh {mi}: index {int(m.indices.max())} >= vertex count {m.num_vertices}")
    s = n.summary()
    s["problems"] = problems
    return s
