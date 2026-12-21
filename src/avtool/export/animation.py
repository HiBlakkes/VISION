"""Animation clips and skeletons <-> GLB.

The exported rig has identity rest rotations and the bones' local offsets as translations (the
space clip tracks are stored in), with the same joint names as the mesh export, so an action
imported into Blender can be put on an exported mesh's armature.

Import is convention independent: it compares every joint's world transform in each frame with
its rest pose, so a rig whose bone axes were changed on the way through Blender still reads
correctly.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..formats import animclip
from ..formats.animclip import POS, ROT, SCL, ClipData, ClipError
from ..formats.reloc import parse_refs
from ..formats.skeleton import BONE, SKELETON_DTP_SUBTYPE, Skeleton, parse_skeleton
from .models import _Glb, joint_name

log = logging.getLogger(__name__)

FPS = 30
DTP_TYPE, ANIM_TYPE = 7, 2
_S = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)     # game Z-up -> glTF Y-up
_SCALE_LIMIT = 10.0          # larger "scale" values are not scales (one Hulk bone stores 37.8)


# ---------------------------------------------------------------- choosing the skeleton
def _coverage(skel: Skeleton, gids) -> int:
    have = set(int(x) for x in skel.global_ids)
    return sum(1 for g in gids if g in have)


def sibling_skeletons(assets) -> List[Skeleton]:
    out = []
    for a in assets:
        if a.res_type != DTP_TYPE or not a.parts or a.parts[0].sub_type != SKELETON_DTP_SUBTYPE:
            continue
        try:
            p = a.parts[0]
            out.append(parse_skeleton(a.res_id, p.load(), p.ref_size, a.owner))
        except Exception as e:  # noqa: BLE001
            log.debug("skeleton %s: %s", a.res_id, e)
    return out


def find_skeleton(gids, assets=(), resolver=None, drm_name: str = "", cache: Optional[list] = None) -> Optional[Skeleton]:
    """The skeleton that knows most of a clip's bones: one in the same DRM, else a catalogued one."""
    if cache is None:
        local = sibling_skeletons(assets)
    else:                                   # parsed once per export run
        if not cache:
            cache.append(sibling_skeletons(assets))
        local = cache[0]
    best, score = None, 0
    for sk in local:
        c = _coverage(sk, gids)
        if c > score or (c == score and best is not None and sk.n < best.n):
            best, score = sk, c
    if score == len(set(gids)) or resolver is None:
        return best
    hero = re.split(r"[\\/_.]", drm_name.lower().split("\\")[-1])
    entries = [e for e in resolver.entries if e.get("bones", 0) >= min(len(gids), 100)]
    entries.sort(key=lambda e: (not any(h and len(h) > 2 and h in e["sources"][0]["drm"].lower() for h in hero),
                                -e.get("copies", 0)))
    for e in entries[:40]:
        sk = resolver.load(e)
        if sk is None:
            continue
        c = _coverage(sk, gids)
        if c > score:
            best, score = sk, c
        if score == len(set(gids)):
            break
    return best


# ---------------------------------------------------------------- export
def _quats(v: np.ndarray) -> np.ndarray:
    """(n, 3) rotation vectors -> (n, 4) xyzw quaternions with a continuous sign."""
    a = np.linalg.norm(v, axis=1, keepdims=True)
    q = np.concatenate([v * np.where(a > 1e-12, np.sin(a / 2) / np.maximum(a, 1e-12), 0.5), np.cos(a / 2)], 1)
    if len(q) > 1:
        flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))
        q[1:] *= flip[:, None]
    return q


def _filled(v: Optional[np.ndarray], rest: np.ndarray, nf: int) -> Optional[np.ndarray]:
    if v is None:
        return None
    return np.where(np.isfinite(v), v, rest[None, :].repeat(nf, 0))


def _rest(skel: Skeleton, j: int, attr: int) -> np.ndarray:
    return np.zeros(3) if attr == ROT else skel.local_t[j] if attr == POS else np.ones(3)


def write_clip_glb(clip: ClipData, skel: Skeleton, path: Path, res_id: int = 0, fps: int = FPS) -> dict:
    g = _Glb()
    n, nf = skel.n, clip.nframes
    nodes, children = [], [[] for _ in range(n)]
    for j in range(n):
        if skel.parents[j] >= 0:
            children[skel.parents[j]].append(j)
    pw = np.zeros((n, 3))
    for j in range(n):
        gid = int(skel.global_ids[j])
        t = _S @ skel.local_t[j] / 100.0
        p = skel.parents[j]
        pw[j] = t if p < 0 else pw[p] + t
        nd = {"name": joint_name(j, gid), "translation": t.tolist(), "extras": {"bone_index": j, "global_id": gid}}
        if children[j]:
            nd["children"] = children[j]
        nodes.append(nd)
    arm = len(nodes)
    nodes.append({"name": "armature", "children": [j for j in range(n) if skel.parents[j] < 0]})
    ibm = np.tile(np.eye(4, dtype="<f4").reshape(1, 16), (n, 1))
    ibm[:, 12:15] = -pw                                       # column-major translation
    skins = [{"joints": list(range(n)), "inverseBindMatrices": g.add(ibm, 5126, "MAT4"), "skeleton": arm}]

    times = (np.arange(nf, dtype="<f4") / fps)
    tacc = g.add(times, 5126, "SCALAR")
    g.acc[tacc]["min"], g.acc[tacc]["max"] = [float(times[0])], [float(times[-1])]
    samplers, channels, skipped_scale = [], [], 0

    def channel(node, kind, arr, typ):
        samplers.append({"input": tacc, "output": g.add(np.ascontiguousarray(arr, "<f4"), 5126, typ),
                         "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": kind}})

    index = {int(x): k for k, x in enumerate(skel.global_ids) if x >= 0}
    missing = []
    for gid in clip.bones:
        j = index.get(gid)
        if j is None:
            missing.append(gid)
            continue
        tr = clip.tracks.get(gid, {})
        r = _filled(tr.get(ROT), _rest(skel, j, ROT), nf)
        if r is not None:
            channel(j, "rotation", _quats(r @ _S.T), "VEC4")
        p = _filled(tr.get(POS), _rest(skel, j, POS), nf)
        if p is not None:
            channel(j, "translation", p @ _S.T / 100.0, "VEC3")
        s = _filled(tr.get(SCL), _rest(skel, j, SCL), nf)
        if s is not None:
            if np.abs(s).max() > _SCALE_LIMIT:
                skipped_scale += 1
            else:
                channel(j, "scale", s[:, [0, 2, 1]], "VEC3")
    if not channels:
        raise ClipError("none of the clip's bones are in the skeleton")
    gl = {"asset": {"version": "2.0", "generator": "avtool animation",
                    "extras": {"avtool_clip": {"res_id": res_id, "frames": nf, "fps": fps,
                                               "ms_per_frame_field": clip.ms_per_frame,
                                               "skeleton_res_id": skel.res_id, "layout": clip.layout}}},
          "scene": 0, "scenes": [{"nodes": [arm]}], "nodes": nodes, "skins": skins,
          "animations": [{"name": f"anim_{res_id}", "samplers": samplers, "channels": channels}]}
    g.write(gl, Path(path))
    return {"frames": nf, "bones": len(clip.bones) - len(missing), "not_in_skeleton": missing,
            "scale_tracks_skipped": skipped_scale}


# ---------------------------------------------------------------- reading glTF
class _Gltf:
    _CT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    _NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def __init__(self, path: Path):
        path = Path(path)
        raw = path.read_bytes()
        blob = None
        if raw[:4] == b"glTF":
            o, js = 12, None
            while o < len(raw):
                ln, ty = struct.unpack_from("<II", raw, o)
                if ty == 0x4E4F534A:
                    js = json.loads(raw[o + 8:o + 8 + ln])
                elif ty == 0x004E4942:
                    blob = raw[o + 8:o + 8 + ln]
                o += 8 + ln
        else:
            js = json.loads(raw)
        self.js = js
        self.buffers = []
        for i, buf in enumerate(js.get("buffers", [])):
            uri = buf.get("uri")
            if uri is None:
                self.buffers.append(blob)
            elif uri.startswith("data:"):
                self.buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                self.buffers.append((path.parent / uri).read_bytes())
        self.nodes = js.get("nodes", [])
        self.parent = {c: i for i, nd in enumerate(self.nodes) for c in nd.get("children", [])}

    def accessor(self, i: int) -> np.ndarray:
        a = self.js["accessors"][i]
        v = self.js["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(self._CT[a["componentType"]]), self._NC[a["type"]]
        size = nc * dt.itemsize
        stride = v.get("byteStride") or size
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        data = np.frombuffer(self.buffers[v.get("buffer", 0)], np.uint8, stride * (a["count"] - 1) + size, off)
        rows = np.lib.stride_tricks.as_strided(data, (a["count"], size), (stride, 1))
        out = np.frombuffer(rows.tobytes(), dt).reshape(a["count"], nc).astype(np.float64)
        if a.get("normalized"):
            out /= np.iinfo(dt).max
        return out

    def joints(self, skel: Skeleton) -> Dict[int, int]:
        """skeleton bone index -> node.  Names g<global id> / bone_<index> (Blender's .001 ignored)
        or the exporter's extras."""
        by_gid = {int(x): k for k, x in enumerate(skel.global_ids) if x >= 0}
        out: Dict[int, int] = {}
        for i, nd in enumerate(self.nodes):
            if "mesh" in nd:
                continue
            name = re.sub(r"\.\d{3}$", "", nd.get("name", "")).strip()
            extras = nd.get("extras") if isinstance(nd.get("extras"), dict) else {}
            j = None
            m = re.match(r"g(\d+)$", name)
            gid = extras.get("global_id")
            if gid is None and m:
                gid = int(m.group(1))
            if gid is not None and gid >= 0:
                j = by_gid.get(int(gid))
            else:
                b = re.match(r"bone_(\d+)$", name)
                bi = int(b.group(1)) if b else extras.get("bone_index")
                if bi is not None and 0 <= int(bi) < skel.n:
                    j = int(bi)
            if j is not None:
                out.setdefault(j, i)
        return out

    def trs(self, i: int):
        nd = self.nodes[i]
        if "matrix" in nd:
            M = np.array(nd["matrix"], np.float64).reshape(4, 4).T
            s = np.linalg.norm(M[:3, :3], axis=0)
            return M[:3, 3].copy(), _mat_to_quat((M[:3, :3] / np.maximum(s, 1e-12))[None])[0], s
        return (np.array(nd.get("translation", (0, 0, 0)), np.float64),
                np.array(nd.get("rotation", (0, 0, 0, 1)), np.float64),
                np.array(nd.get("scale", (1, 1, 1)), np.float64))


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    m = R.reshape(-1, 9).T
    t = np.stack([1 + m[0] - m[4] - m[8], 1 - m[0] + m[4] - m[8],
                  1 - m[0] - m[4] + m[8], 1 + m[0] + m[4] + m[8]])
    k = t.argmax(0)
    cands = np.stack([
        np.stack([t[0], m[1] + m[3], m[2] + m[6], m[7] - m[5]]),
        np.stack([m[1] + m[3], t[1], m[5] + m[7], m[2] - m[6]]),
        np.stack([m[2] + m[6], m[5] + m[7], t[2], m[3] - m[1]]),
        np.stack([m[7] - m[5], m[2] - m[6], m[3] - m[1], t[3]])])       # (case, xyzw, n)
    q = cands[k, :, np.arange(len(k))]
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def _mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """(n, 3, 3) -> rotation vectors, kept continuous from frame to frame."""
    q = _mat_to_quat(R)
    q = np.where(q[:, 3:] < 0, -q, q)
    s = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
    v = q[:, :3] * np.where(s > 1e-9, 2 * np.arctan2(s, q[:, 3:]) / np.maximum(s, 1e-12), 2.0)
    for f in range(1, len(v)):
        a = np.linalg.norm(v[f])
        if a > 1e-6:
            other = v[f] * (1 - 2 * np.pi / a)
            if np.linalg.norm(other - v[f - 1]) < np.linalg.norm(v[f] - v[f - 1]):
                v[f] = other
    return v


def _sample(t: np.ndarray, v: np.ndarray, step: bool, quat: bool, times: np.ndarray) -> np.ndarray:
    if len(t) == 1:
        return np.repeat(v[:1], len(times), 0)
    k = np.clip(np.searchsorted(t, times + 1e-5, "right") - 1, 0, len(t) - 2)
    u = np.clip((times - t[k]) / np.maximum(t[k + 1] - t[k], 1e-9), 0, 1)[:, None]
    if step:
        u = (u >= 1 - 1e-4).astype(np.float64)
    a, b = v[k], v[k + 1]
    if quat:
        b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
    out = a + (b - a) * u
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12) if quat else out


# ---------------------------------------------------------------- animation import
def read_motion(path: Path, skel: Skeleton, fps: int = FPS, notes: Optional[list] = None):
    """A glTF animation -> (frame count, {bone index: {attr: (nf, 3)}}) in clip units
    (rotation vector in radians, local position in cm, scale)."""
    g = _Gltf(path)
    anims = g.js.get("animations") or []
    if not anims:
        raise ClipError(f"{Path(path).name} holds no animation")
    joints = g.joints(skel)
    if not joints:
        raise ClipError(f"{Path(path).name}: no joint is named like this skeleton's bones (g0148, bone_001)")
    anim = anims[0]
    if len(anims) > 1 and notes is not None:
        notes.append(f"the file has {len(anims)} animations; only '{anim.get('name', '0')}' is used")
    tracks, t0, t1 = {}, None, 0.0
    for c in anim["channels"]:
        node = c["target"].get("node")
        s = anim["samplers"][c["sampler"]]
        t = g.accessor(s["input"])[:, 0]
        v = g.accessor(s["output"])
        interp = s.get("interpolation", "LINEAR")
        if interp == "CUBICSPLINE":
            v = v[1::3]
        if c["target"]["path"] not in ("translation", "rotation", "scale"):
            continue
        tracks[(node, c["target"]["path"])] = (t, v, interp == "STEP")
        t0 = float(t[0]) if t0 is None else min(t0, float(t[0]))
        t1 = max(t1, float(t[-1]))
    if t0 is None:
        raise ClipError(f"{Path(path).name}: the animation moves no bone")
    nf = int(round((t1 - t0) * fps)) + 1
    if nf > animclip.MAX_FRAMES:
        raise ClipError(f"{nf} frames at {fps} fps; a clip holds at most {animclip.MAX_FRAMES}")
    times = t0 + np.arange(nf) / fps

    cache: Dict[tuple, np.ndarray] = {}

    def world(i: int, moving: bool) -> np.ndarray:
        """(frames, 4, 4) animated, or (1, 4, 4) rest world matrix of node i."""
        key = (i, moving)
        if key not in cache:
            tr = list(g.trs(i))
            count = nf if moving else 1
            vals = [np.repeat(x[None], count, 0) for x in tr]
            if moving:
                for k, kind in enumerate(("translation", "rotation", "scale")):
                    if (i, kind) in tracks:
                        t, v, step = tracks[(i, kind)]
                        vals[k] = _sample(t, v, step, k == 1, times)
            M = np.zeros((count, 4, 4))
            M[:, :3, :3] = _quat_to_mat(vals[1]) * vals[2][:, None, :]
            M[:, :3, 3] = vals[0]
            M[:, 3, 3] = 1
            p = g.parent.get(i)
            cache[key] = M if p is None else world(p, moving) @ M
        return cache[key]

    D, P, scale = {}, {}, {}
    for j, node in joints.items():
        W, R0 = world(node, True), world(node, False)[0]
        s = np.maximum(np.linalg.norm(W[:, :3, :3], axis=1), 1e-12)
        s0 = np.maximum(np.linalg.norm(R0[:3, :3], axis=0), 1e-12)
        D[j] = (W[:, :3, :3] / s[:, None, :]) @ (R0[:3, :3] / s0).T
        P[j], scale[j] = W[:, :3, 3], s / s0
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for j in sorted(joints):
        p = int(skel.parents[j])
        while p >= 0 and p not in joints:
            p = int(skel.parents[p])
        if p >= 0:
            Dp_t = np.transpose(D[p], (0, 2, 1))
            local = Dp_t @ D[j]
            pos = (Dp_t @ (P[j] - P[p])[:, :, None])[:, :, 0] / scale[p]
            sc = scale[j] / scale[p]
        else:
            local, pos, sc = D[j], P[j], scale[j]
        out[j] = {ROT: _mat_to_rotvec(_S.T @ local @ _S), POS: pos @ _S * 100.0, SCL: sc[:, [0, 2, 1]]}
    return nf, out


_TOLERANCE = {ROT: 2e-4, POS: 0.02, SCL: 2e-4}


def _resample(v: np.ndarray, nf: int) -> np.ndarray:
    if len(v) == nf:
        return v
    x = np.linspace(0, len(v) - 1, nf)
    return np.stack([np.interp(x, np.arange(len(v)), v[:, c]) for c in range(3)], 1)


def clip_from_glb(path: Path, skel: Skeleton, base: ClipData, fps: int = FPS,
                  notes: Optional[list] = None) -> ClipData:
    """``base`` (the clip being replaced) with its motion taken from the glTF.  Bones the glTF
    does not have keep the base clip's tracks."""
    nf, motion = read_motion(path, skel, fps, notes)
    bones = list(base.bones)
    tracks = {}
    for gid in bones:
        tracks[gid] = {a: _resample(v, nf) for a, v in base.tracks.get(gid, {}).items()}
    for j, tr in motion.items():
        gid = int(skel.global_ids[j])
        if gid < 0:
            continue
        old = base.tracks.get(gid, {})
        for a, v in tr.items():
            if a == SCL and a in old and np.nanmax(np.abs(old[a])) > _SCALE_LIMIT:
                continue
            at_rest = np.abs(v - _rest(skel, j, a)).max() <= _TOLERANCE[a]
            if a not in old and at_rest:
                continue
            if gid not in tracks:
                bones.append(gid)
                tracks[gid] = {}
            tracks[gid][a] = v
    # a re-encoded track has all three components
    index = {int(x): k for k, x in enumerate(skel.global_ids) if x >= 0}
    for gid, tr in tracks.items():
        for a in list(tr):
            rest = _rest(skel, index[gid], a) if gid in index else np.ones(3) if a == SCL else np.zeros(3)
            tr[a] = _filled(tr[a], rest, nf)
    if notes is not None:
        notes.append(f"{len(motion)} bones read from the glTF, {nf} frames at {fps} fps "
                     f"(the replaced clip had {base.nframes})")
        if base.extra_tables:
            notes.append("the replaced clip has extra tables (kind unknown) that a glTF cannot hold: dropped")
    return ClipData(nf, base.ms_per_frame, bones, tracks, "batch", False)


def encode_replacement(path: Path, original: bytes, res_id: int, skel_for, notes: Optional[list] = None) -> bytes:
    """The resource replacing animation ``res_id`` (``original`` bytes) with the glTF's motion.
    ``skel_for(bone ids)`` returns the skeleton to read the glTF with."""
    base = animclip.decode(original)
    g = _Gltf(path)
    names = set(base.bones)
    skel = skel_for(sorted(names))
    if skel is None:
        raise ClipError("no skeleton found for this clip")
    if len(g.joints(skel)) == 0:
        raise ClipError(f"{Path(path).name}: its joints do not match the clip's skeleton")
    return animclip.encode(original, clip_from_glb(path, skel, base, notes=notes), res_id)


# ---------------------------------------------------------------- skeleton import
def skeleton_from_glb(path: Path, original: bytes, ref_size: int, res_id: int,
                      notes: Optional[list] = None) -> bytes:
    """The skeleton resource with its bind pose moved to the glTF's rest-pose joint positions.
    The bone list and hierarchy stay the game's."""
    skel = parse_skeleton(res_id, original, ref_size)
    g = _Gltf(path)
    joints = g.joints(skel)
    if not joints:
        raise ValueError(f"{Path(path).name}: no joint is named like this skeleton's bones")
    cache: Dict[int, np.ndarray] = {}

    def world(i):
        if i not in cache:
            t, q, s = g.trs(i)
            M = np.eye(4)
            M[:3, :3] = _quat_to_mat(q[None])[0] * s
            M[:3, 3] = t
            p = g.parent.get(i)
            cache[i] = M if p is None else world(p) @ M
        return cache[i]

    pos = skel.positions.copy()
    for j in range(skel.n):                      # parents come first
        p = int(skel.parents[j])
        if j in joints:
            pos[j] = world(joints[j])[:3, 3] @ _S * 100.0
        elif p >= 0:                             # not in the file: follows its parent
            pos[j] = pos[p] + skel.local_t[j]
    changed = np.abs(pos - skel.positions).max(1) > 0.01
    if not changed.any():
        if notes is not None:
            notes.append("every bone is where the game has it: the skeleton is unchanged")
        return original
    if np.median(np.abs(pos - skel.positions).max(1)) > 50:
        raise ValueError(f"{Path(path).name}: most bones are over 50 cm from the game's -- wrong skeleton or "
                         f"scale (an armature imported at another unit scale?)")

    t = parse_refs(original, ref_size if ref_size >= 0 else None)
    start = ref_size if ref_size >= 0 else t.size
    ptr = dict(t.internal)
    base = start + ptr[ptr[0]]
    out = bytearray(original)
    for j in range(skel.n):
        p = int(skel.parents[j])
        local = pos[j] - (pos[p] if p >= 0 else 0)
        moved = np.abs(local - skel.local_t[j]).max() > 0.01
        if moved:
            struct.pack_into("<3f", out, base + j * BONE, *local)
        if changed[j]:
            struct.pack_into("<3f", out, base + j * BONE + 0x40, *pos[j])
    if notes is not None:
        notes.append(f"{int(changed.sum())} of {skel.n} bones moved")
    return bytes(out)
