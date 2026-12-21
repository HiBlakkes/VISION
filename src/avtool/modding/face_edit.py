"""Face edit: patch an outfit's face from a glTF edited in Blender, keeping everything else.

A full re-import needs avtool's glTF labels (part records, LOD bands, mesh ids), which Blender's
glTF exporter drops (it never writes primitive extras), and Blender re-splits the vertices of most
pieces and keeps only 4 bone influences unless told otherwise.  It does keep the face's vertex and
triangle order (checked 2026-10-20 on Black Widow MCU 17: 11,416 vertices, 21,968 triangles in the
exported order).  So a face edit only patches the model data in place:

* the face mesh (type 3) gets the edited positions, and normals where the glTF's differ;
  skin weights, UVs, colours, quads and the blend block stay as stored (same byte layout);
* every other vertex lying on or just above the face surface (static far-LOD face copies,
  brow/lash/eye shells) moves with the face: displacement of the nearest face vertices
  (inverse-distance over 4), so far LODs and overlays follow the edit;
* the model header's bounding box/radius grow if the edit pushes past them.

Requirements: the glTF face has the same vertex count as the game's face and the same UVs at the
same indices (that is how the mapping is checked).  Edited SHAPE KEYS are reported but not written
yet (a changed blend block changes the file layout); the stored shapes keep working on the new
base positions since they are deltas.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..formats.model import Nesh
from .mesh_import import enc_dec3n

SURFACE_CM = 0.35        # vertices of other meshes this close to the original face move with it
UV_TOL = 2e-3


@dataclass
class FaceEditReport:
    lines: List[str] = field(default_factory=list)
    moved: int = 0
    shapes_changed: int = 0


def _attr(m, name):
    return next((a for a in m.attrs if a.name == name), None)


def _write_positions(buf: bytearray, m, vb_off: int, idx: np.ndarray, pos: np.ndarray) -> None:
    a = _attr(m, "Position")
    if a is None or a.type_id not in (2, 3):
        raise ValueError(f"position attribute type {None if a is None else a.type_id} not supported")
    for v, p in zip(idx, pos.astype("<f4")):
        o = vb_off + int(v) * m.stride + a.offset
        buf[o:o + 12] = p.tobytes()


def _write_normals(buf: bytearray, m, vb_off: int, idx: np.ndarray, nrm: np.ndarray) -> int:
    a = _attr(m, "Normal")
    if a is None or a.type_id != 17:
        return 0
    enc = enc_dec3n(nrm).astype("<u4")
    for v, e in zip(idx, enc):
        o = vb_off + int(v) * m.stride + a.offset
        buf[o:o + 4] = e.tobytes()
    return len(idx)


def apply(model_raw: bytes, scene, face_mesh: Optional[int] = None) -> (bytes, FaceEditReport):
    """New model data with the edited face of ``scene`` (gltf_in.load result) applied."""
    from scipy.spatial import cKDTree
    rep = FaceEditReport()
    n = Nesh.parse(model_raw)
    faces = [i for i, m in enumerate(n.meshes) if m.mesh_type == 3]
    if face_mesh is None:
        if not faces:
            raise ValueError("the model has no face (type 3) mesh")
        face_mesh = faces[0]
    m = n.meshes[face_mesh]
    nv = m.num_vertices
    cand = [p for p in scene.prims if len(p.pos) == nv and p.targets]
    if not cand:
        cand = [p for p in scene.prims if len(p.pos) == nv]
    if not cand:
        raise ValueError(f"no glTF primitive with the face's {nv} vertices (topology changed? that needs a full "
                         f"re-import); counts present: {sorted({len(p.pos) for p in scene.prims})}")
    D = n.decode(face_mesh)
    P0 = D["Position"][:, :3].astype(np.float64)
    uv0 = D["Texcoord1"].astype(np.float64) if "Texcoord1" in D else None
    best = None
    for p in cand:
        if uv0 is None or not p.uvs:
            score = 0.0
        else:
            u = np.asarray(p.uvs[0], np.float64)
            score = min(np.abs(u - uv0).max(), np.abs(np.stack([u[:, 0], 1 - u[:, 1]], 1) - uv0).max())
        if best is None or score < best[0]:
            best = (score, p)
    score, p = best
    if uv0 is not None and score > UV_TOL:
        raise ValueError(f"the glTF face's UVs do not match the game's face at the same vertex indices (max diff "
                         f"{score:.4f}); was the vertex order changed?")
    P1 = np.asarray(p.pos, np.float64)
    disp = P1 - P0
    moved = np.flatnonzero(np.linalg.norm(disp, axis=1) > 1e-4)
    rep.moved = len(moved)
    rep.lines.append(f"face mesh {face_mesh}: {nv} vertices matched by index (UVs agree to {score:.5f}); "
                     f"{len(moved)} moved, max {np.linalg.norm(disp, axis=1).max():.3f} cm")
    buf = bytearray(model_raw)
    vb = struct.unpack_from("<Q", m.raw, 0x30)[0]
    if len(moved):
        _write_positions(buf, m, vb, moved, P1[moved])
    # normals: take the glTF's where they differ (moved area and its neighbours)
    if p.nrm is not None and "Normal" in D:
        n0 = D["Normal"].astype(np.float64); n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-9)
        n1 = np.asarray(p.nrm, np.float64); n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-9)
        ch = np.flatnonzero((n0 * n1).sum(1) < 0.9995)
        k = _write_normals(buf, m, vb, ch, n1[ch])
        rep.lines.append(f"face normals updated on {k} vertices")
    # shapes: report edits (kept as stored for now)
    try:
        bs = n.blend_shapes(face_mesh)
    except Exception:
        bs = None
    if bs is not None and p.targets:
        changed = 0
        for s in range(min(bs.count, len(p.targets))):
            if np.abs(np.asarray(p.targets[s]) - bs.dense(s)).max() > 1e-3:
                changed += 1
        rep.shapes_changed = changed
        rep.lines.append(f"shape keys: {changed} of {min(bs.count, len(p.targets))} edited" +
                         (" -- NOT written yet (stored shapes kept)" if changed else " (stored shapes kept)"))
    # everything else on the face surface follows
    if len(moved):
        tree = cKDTree(P0)
        follow = 0
        for mi, om in enumerate(n.meshes):
            if mi == face_mesh or "Position" not in [a.name for a in om.attrs]:
                continue
            Q = n.decode(mi)["Position"][:, :3].astype(np.float64)
            dist, nb = tree.query(Q, k=4)
            near = dist[:, 0] < SURFACE_CM
            if not near.any():
                continue
            w = 1.0 / np.maximum(dist[near], 1e-4)
            w /= w.sum(1, keepdims=True)
            dq = (disp[nb[near]] * w[..., None]).sum(1)
            sel = np.flatnonzero(near)[np.linalg.norm(dq, axis=1) > 1e-4]
            if not len(sel):
                continue
            dq = dq[np.linalg.norm(dq, axis=1) > 1e-4]
            _write_positions(buf, om, struct.unpack_from("<Q", om.raw, 0x30)[0], sel, Q[sel] + dq)
            lods = sorted({pp.lod for pp in om.parts}); slots = sorted({pp.material_slot for pp in om.parts})
            rep.lines.append(f"  mesh {mi} (LOD {lods}, slots {slots}): {len(sel)} vertices on the face follow the edit")
            follow += len(sel)
        rep.lines.append(f"{follow} vertices of other meshes follow the face")
    # bounds
    allP = np.concatenate([Nesh.parse(bytes(buf)).decode(i)["Position"][:, :3] for i in range(len(n.meshes))
                           if "Position" in [a.name for a in n.meshes[i].attrs]]).astype(np.float32)
    lo, hi = np.array(struct.unpack_from("<3f", buf, 0x18)), np.array(struct.unpack_from("<3f", buf, 0x24))
    if (allP.min(0) < lo - 1e-4).any() or (allP.max(0) > hi + 1e-4).any():
        lo2, hi2 = np.minimum(lo, allP.min(0)), np.maximum(hi, allP.max(0))
        c = ((lo2 + hi2) / 2).astype(np.float32)
        r = float(np.sqrt(((allP - c) ** 2).sum(1)).max())
        struct.pack_into("<3f", buf, 0x0C, *c); struct.pack_into("<3f", buf, 0x18, *lo2)
        struct.pack_into("<3f", buf, 0x24, *hi2); struct.pack_into("<f", buf, 0x40, max(r, struct.unpack_from("<f", buf, 0x40)[0]))
        rep.lines.append("model bounds grown to include the edit")
    return bytes(buf), rep
