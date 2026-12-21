"""Face replace: put a NEW face mesh (any topology) into an outfit, keeping everything else.

Every other mesh of the model is carried over byte for byte (nesh_writer PinnedMesh); the face
mesh (type 3) is rebuilt from one glTF primitive:

* geometry, normals and UVs from the glTF; quads when its triangles pair up the way avtool and
  Blender export a quad mesh (else a triangle face, as Kate Bishop's retro outfit ships);
* skin weights, vertex colour (Color1) and -- for channels the glTF does not provide -- facial
  shapes are TRANSFERRED from the game's face: every new vertex samples the old face at its
  closest surface point (barycentric).  Blender's glTF export keeps 4 bone influences by
  default; sampling the original 8-influence weights avoids depending on that;
* shape keys named ``shape_NNN`` (as avtool exports them) drive facial channel NNN; other names
  are taken in order;
* far-LOD face copies and brow/lash/eye shells (vertices of other meshes within SURFACE_CM of the
  old face) are moved onto the new surface, keeping their height above it, so distant views and
  overlays follow the new face.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ..formats.model import Nesh
from . import mesh_import as MI
from . import nesh_writer as W

SURFACE_CM = 0.35
MAX_FOLLOW_CM = 2.0      # sanity limit on how far anything is dragged
PART_ON_FACE = 0.25      # a part follows the face when at least this share of its vertices lies on it
RIGID_BELOW = 0.9        # a connected piece with less of itself on the face moves rigidly
INSIDE_TOL_CM = 0.02    # vertices further than this BEHIND the old skin (eyeballs, teeth) stay
SHAPE_EPS_CM = 0.018    # vanilla faces never store a delta below 0.0186 cm (BW and Kate): same cutoff
BORDER_CM = 0.3          # a point projecting onto the new face's open border further than this is not covered


@dataclass
class FaceReplaceReport:
    lines: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- geometry helpers
def _closest_on_triangles(X: np.ndarray, V: np.ndarray, T: np.ndarray, k: int = 24):
    """Closest point on mesh (V, T) for every point of X: (points, triangle index, barycentric)."""
    from scipy.spatial import cKDTree
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    tree = cKDTree((A + B + C) / 3)
    k = min(k, len(T))
    _, cand = tree.query(X, k=k)
    cand = cand.reshape(len(X), k)
    best_d = np.full(len(X), np.inf); best_p = np.zeros_like(X); best_t = np.zeros(len(X), np.int64)
    best_b = np.zeros((len(X), 3))
    for j in range(k):
        t = cand[:, j]
        p, bc = _closest_point_triangle(X, A[t], B[t], C[t])
        d = np.linalg.norm(p - X, axis=1)
        sel = d < best_d
        best_d[sel], best_p[sel], best_t[sel], best_b[sel] = d[sel], p[sel], t[sel], bc[sel]
    return best_p, best_t, best_b, best_d


def _closest_point_triangle(P, A, B, C):
    """Vectorised Ericson closest point; returns (points, barycentric (u, v, w) for A, B, C)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = P - B; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = P - C; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    n = len(P)
    bary = np.zeros((n, 3))
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(denom != 0, vb / denom, 0); w = np.where(denom != 0, vc / denom, 0)
    bary[:] = np.stack([1 - v - w, v, w], 1)
    # regions (later assignments take priority, so go from interior outwards)
    def setb(mask, b):
        bary[mask] = b[mask] if b.ndim == 2 else b
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)               # edge BC
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); setb(m, np.stack([np.zeros(n), 1 - t, t], 1))
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                             # edge AC
        t = d2 / (d2 - d6); setb(m, np.stack([1 - t, np.zeros(n), t], 1))
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                             # edge AB
        t = d1 / (d1 - d3); setb(m, np.stack([1 - t, t, np.zeros(n)], 1))
    setb((d6 >= 0) & (d5 <= d6), np.array([0.0, 0.0, 1.0]))                # vertex C
    setb((d3 >= 0) & (d4 <= d3), np.array([0.0, 1.0, 0.0]))                # vertex B
    setb((d1 <= 0) & (d2 <= 0), np.array([1.0, 0.0, 0.0]))                 # vertex A
    bary = np.nan_to_num(bary)
    pts = A * bary[:, :1] + B * bary[:, 1:2] + C * bary[:, 2:3]
    return pts, bary


def _sample(values: np.ndarray, T: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
    v = values[T[tri]]                                      # (n, 3, ...)
    return (v * bary.reshape(bary.shape + (1,) * (v.ndim - 2))).sum(1)


def _sample_weights(J: np.ndarray, Wt: np.ndarray, T: np.ndarray, tri: np.ndarray, bary: np.ndarray, k: int = 8):
    """Blend per-vertex (joint, weight) sets of the 3 triangle corners -> top-k per new vertex."""
    n = len(tri)
    corners = T[tri]                                        # (n, 3)
    jj = J[corners].reshape(n, -1)                          # (n, 3*k0)
    ww = (Wt[corners] * bary[:, :, None]).reshape(n, -1)
    out_j = np.zeros((n, k), np.int64); out_w = np.zeros((n, k))
    for i in range(n):
        acc = {}
        for a, b in zip(jj[i], ww[i]):
            if b > 0:
                acc[int(a)] = acc.get(int(a), 0.0) + float(b)
        top = sorted(acc.items(), key=lambda x: -x[1])[:k]
        for c, (a, b) in enumerate(top):
            out_j[i, c], out_w[i, c] = a, b
        if not top:
            out_j[i, 0], out_w[i, 0] = int(jj[i, 0]), 1.0
    return out_j, out_w


def _tris(nesh: Nesh, mi: int, P) -> np.ndarray:
    m = nesh.meshes[mi]
    return np.concatenate([nesh.triangles(mi, p, P) for p in m.parts]) if m.parts else np.zeros((0, 3), np.int64)


# ---------------------------------------------------------------- main
def apply(model_raw: bytes, scene, face_mesh: Optional[int] = None, prim_index: Optional[int] = None):
    rep = FaceReplaceReport()
    n = Nesh.parse(model_raw)
    faces = [i for i, m in enumerate(n.meshes) if m.mesh_type == 3]
    if face_mesh is None:
        if not faces:
            raise ValueError("the model has no face (type 3) mesh to replace")
        face_mesh = faces[0]
    fm = n.meshes[face_mesh]
    D = n.decode(face_mesh)
    P0 = D["Position"][:, :3].astype(np.float64)
    T0 = _tris(n, face_mesh, P0)
    bs = n.blend_shapes(face_mesh)
    channels = max(bs.count if bs else 0, struct.unpack_from("<I", model_raw, 0x6C)[0])
    J0, W0 = n.skin(face_mesh, D)
    C0 = D.get("Color1")

    # the new face primitive
    if prim_index is not None:
        p = scene.prims[prim_index]
    else:
        cand = [q for q in scene.prims if q.targets] or scene.prims
        p = max(cand, key=lambda q: len(q.pos))
    P1 = np.asarray(p.pos, np.float64)
    idx = np.asarray(p.idx, np.int64)
    rep.lines.append(f"new face: '{p.node_name}' {len(P1)} vertices, {len(idx) // 3} triangles, "
                     f"{len(p.targets or [])} shape keys (game face: {fm.num_vertices} vertices, {channels} channels)")
    Q = MI.tris_to_quads(idx)
    quads = Q is not None
    prims = Q if quads else idx.reshape(-1, 3)
    rep.lines.append(f"  topology: {'quads' if quads else 'triangles (triangle pairs do not form quads)'} "
                     f"({len(prims)} primitives)")
    if len(P1) >= 1 << 24:
        raise ValueError("face too large")

    # sample the old face at every new vertex
    cp, tri, bary, dist = _closest_on_triangles(P1, P0, T0)
    rep.lines.append(f"  distance new -> old face surface: median {np.median(dist):.3f} cm, max {dist.max():.3f} cm")
    if np.median(dist) > 2.0:
        rep.lines.append("  WARNING: the new face is far from the game's face; transferred weights/shapes may be poor")
    Jn, Wn = _sample_weights(J0, W0, T0, tri, bary, 8)
    k = 8 if any(a.name == "SkinWeights" and a.type_id == 27 for a in fm.attrs) else 4
    Jq, Wq = MI.quantize_weights(Jn, Wn, k)
    palette = sorted(int(b) for b in np.unique(Jq[Wq > 0]).tolist() + np.unique(Jq[:, 0]).tolist())
    palette = sorted(set(palette))
    lut = np.zeros(max(palette) + 1, np.int64)
    for i, b in enumerate(palette):
        lut[b] = i
    # Color1's meaning on faces is not known yet, and Blender may write a placeholder colour layer,
    # so the game face's colours are sampled whenever it has them
    if C0 is not None:
        Cn = np.clip(np.rint(_sample(C0.astype(np.float64), T0, tri, bary)), 0, 255).astype(np.uint8)
    elif p.color is not None:
        Cn = np.asarray(p.color, np.uint8)
    else:
        Cn = None
    Nn = p.nrm if p.nrm is not None else MI.smooth_normals(P1, idx)
    if not p.uvs:
        raise ValueError("the new face has no UVs (the face texture needs them)")

    # shapes: glTF shape keys by name, missing channels transferred
    shapes: List[Tuple[np.ndarray, np.ndarray]] = [(np.zeros(0, np.int64), np.zeros((0, 3), np.float32))] * channels
    given = set()
    for j, t in enumerate(p.targets or []):
        name = (p.target_names or [None] * len(p.targets))[j]
        mm = re.fullmatch(r"shape_(\d+)", name or "")
        ch = int(mm.group(1)) if mm else j
        if ch >= channels:
            raise ValueError(f"shape key '{name}' -> channel {ch}, but the model has {channels} channels")
        t = np.asarray(t, np.float64)
        nz = np.flatnonzero(np.abs(t).max(1) > SHAPE_EPS_CM)
        shapes[ch] = (nz, t[nz].astype(np.float32)); given.add(ch)
    transferred = 0
    if bs is not None:
        for ch in range(min(bs.count, channels)):
            if ch in given:
                continue
            dense = bs.dense(ch).astype(np.float64)
            if not np.abs(dense).max() > 0:
                continue
            t = _sample(dense, T0, tri, bary)
            nz = np.flatnonzero(np.abs(t).max(1) > SHAPE_EPS_CM)
            shapes[ch] = (nz, t[nz].astype(np.float32)); transferred += 1
    rep.lines.append(f"  shapes: {len(given)} from the glTF shape keys, {transferred} transferred from the game's face")

    # the new face mesh (format and part record of the game's face)
    f = MI.model_formats(model_raw)[face_mesh]
    vbytes = MI.encode_vertices(f, P1, Nn, {"sets": p.uvs, "tangent": None}, Cn, lut[Jq], Wq, 0)
    flat = prims.ravel()
    per = 4 if quads else 3
    parts = []
    for part in fm.parts:
        q = bytearray(part.raw)
        struct.pack_into("<3f", q, 0x00, *P1.mean(0).astype(np.float32))
        struct.pack_into("<III", q, 0x0C, 0, len(prims), len(P1))
        parts.append(q)
        break                                   # one record per face (vanilla faces have one)
    h = bytearray(f.raw_header)
    if not quads:
        struct.pack_into("<I", h, 0, 1)         # a triangle face is a normal mesh with a blend block
    face = W.NewMesh(bytes(h), f.fmt_block, f.stride, vbytes, palette, flat, parts, P1, quads=quads, blend=shapes)
    meshes = [face if i == face_mesh else W.pin_template_mesh(model_raw, n, i) for i in range(len(n.meshes))]
    new = bytearray(W.build(model_raw, meshes))
    struct.pack_into("<I", new, 0x6C, struct.unpack_from("<I", model_raw, 0x6C)[0])   # channels declared stay
    rep.lines.append(f"  face mesh {face_mesh} rebuilt: {len(P1)} vertices, palette {len(palette)}, "
                     f"{sum(len(i) for i, _ in shapes):,} shape entries; other {len(meshes) - 1} meshes kept byte for byte")

    # far-LOD copies and shells follow the new surface
    n2 = Nesh.parse(bytes(new))
    T1 = prims if not quads else np.concatenate([prims[:, [0, 1, 2]], prims[:, [0, 2, 3]]])
    from scipy.spatial import cKDTree
    tree0 = cKDTree(P0)
    N0 = D["Normal"].astype(np.float64) if "Normal" in D else MI.smooth_normals(P0, T0.ravel())
    # open border of the new face, welded by position (UV seams are not borders)
    _, wid = np.unique(np.round(P1, 5), axis=0, return_inverse=True)
    wid = wid.ravel()
    ecount = {}
    for t in T1:
        for c in range(3):
            a_, b_ = int(t[c]), int(t[(c + 1) % 3])
            key = (min(wid[a_], wid[b_]), max(wid[a_], wid[b_]))
            ecount.setdefault(key, []).append((min(a_, b_), max(a_, b_)))
    border = {e for k_, es in ecount.items() if len(es) == 1 for e in es}
    moved_total = 0
    for mi, om in enumerate(n2.meshes):
        if mi == face_mesh or "Position" not in [a.name for a in om.attrs]:
            continue
        X = n2.decode(mi)["Position"][:, :3].astype(np.float64)
        dnear, _ = tree0.query(X)
        # only parts that mostly lie on the face (far-LOD face copies, brow/lash shells) follow it;
        # a body part touching the face at its edge does not
        eligible = np.zeros(len(X), bool)
        for part in om.parts:
            pv = np.unique(n2.triangles(mi, part, X))
            if len(pv) and (dnear[pv] < SURFACE_CM).mean() >= PART_ON_FACE:
                eligible[pv] = True
        sel = np.flatnonzero(eligible & (dnear < SURFACE_CM * 3))
        if not len(sel):
            continue
        y0, tri0, b0, d0 = _closest_on_triangles(X[sel], P0, T0)
        # ... and only what sits ON or ABOVE the skin: eyeballs and teeth lie behind it and stay
        nrm0 = _sample(N0, T0, tri0, b0)
        side = ((X[sel] - y0) * nrm0).sum(1) / np.maximum(np.linalg.norm(nrm0, axis=1), 1e-9)
        on = (d0 < SURFACE_CM) & (side >= -INSIDE_TOL_CM)
        sel, y0 = sel[on], y0[on]
        if not len(sel):
            continue
        y1, t1, b1, _ = _closest_on_triangles(y0, P1, T1)
        shift = np.linalg.norm(y1 - y0, axis=1)
        # not covered by the new face: its closest point lies on the new mesh's open border
        on_border = np.zeros(len(sel), bool)
        for c in range(3):
            a_, b_ = T1[t1, (c + 1) % 3], T1[t1, (c + 2) % 3]
            lo_, hi_ = np.minimum(a_, b_), np.maximum(a_, b_)
            on_border |= (b1[:, c] < 1e-6) & np.fromiter(((int(x), int(y)) in border for x, y in zip(lo_, hi_)),
                                                         bool, len(sel))
        uncovered = on_border & (shift > BORDER_CM)
        keep = (shift > 1e-4) & ~uncovered & (shift <= MAX_FOLLOW_CM)
        if uncovered.any() or (shift > MAX_FOLLOW_CM).any():
            rep.lines.append(f"  mesh {mi}: {int(uncovered.sum())} vertices beyond the new face's border and "
                             f"{int((shift > MAX_FOLLOW_CM).sum())} with a shift over {MAX_FOLLOW_CM} cm left in place")
        sel, y0, y1, shift = sel[keep], y0[keep], y1[keep], shift[keep]
        if not len(sel):
            continue
        dvec = np.zeros_like(X); dvec[sel] = y1 - y0
        movable = np.zeros(len(X), bool); movable[sel] = True
        # connected pieces: one that lies (almost) entirely on the face bends with it; one only
        # partly on it (an eyeball under the lids) moves RIGIDLY by its median shift, keeping its shape
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tris_all = np.concatenate([n2.triangles(mi, part, X) for part in om.parts]) if om.parts else np.zeros((0, 3), np.int64)
        e = np.concatenate([tris_all[:, [0, 1]], tris_all[:, [1, 2]], tris_all[:, [2, 0]]])
        ncomp, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X), len(X))),
                                          directed=False)
        final = np.zeros(len(X), bool); rigid = 0
        for c in np.unique(lab[sel]):
            cv = np.flatnonzero(lab == c)
            on_c = movable[cv]
            if on_c.mean() >= RIGID_BELOW:
                final[cv[on_c]] = True
            else:
                dvec[cv] = np.median(dvec[cv[on_c]], axis=0); final[cv] = True; rigid += 1
        sel = np.flatnonzero(final)
        shift = np.linalg.norm(dvec[sel], axis=1)
        Xn = X[sel] + dvec[sel]
        vb = struct.unpack_from("<Q", om.raw, 0x30)[0]
        a = next(x for x in om.attrs if x.name == "Position")
        if rigid:
            rep.lines.append(f"  mesh {mi}: {rigid} piece(s) only partly on the face moved rigidly (shape kept)")
        for v, pnt in zip(sel, Xn.astype("<f4")):
            o = vb + int(v) * om.stride + a.offset
            new[o:o + 12] = pnt.tobytes()
        moved_total += len(sel)
        rep.lines.append(f"  mesh {mi} (LOD {sorted({pp.lod for pp in om.parts})}, slots "
                         f"{sorted({pp.material_slot for pp in om.parts})}): {len(sel)} vertices follow the new face "
                         f"(shift median {np.median(shift):.3f}, max {shift.max():.3f} cm)")
    rep.lines.append(f"  {moved_total} vertices of other meshes follow the new face")
    return bytes(new), rep
