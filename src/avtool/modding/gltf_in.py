"""glTF 2.0 (.glb / .gltf) reader for model import.

Returns primitives in GAME space (Z-up centimetres) with node transforms applied, joints
resolved to glTF joint-node indices, and enough joint metadata (names, extras, parents) for
the caller to map joints onto the target model's bones.

Conventions (match avtool's exporter and avengers_mod_packager):
  * glTF Y-up metres -> game (x, -z, y) * 100
  * materials: ``slot_<n>__mat_<id>`` (avtool export), a bare id, or any other name = one of the
    mod's own materials (Blender's .001 suffixes are ignored)
  * objects: one per submesh; a number prefix ("03_jacket") sets the order; "shadow" in the name
    marks a shadow-pass piece; a parent group named LOD<n> sets the level (none = all distances)
  * a root empty "src:<outfit>" names the outfit the file was exported from
  * joints: ``extras.global_id`` (avtool export) or names ``g<global id>`` / ``bone_<index>``
  * LOD: a mesh node named ``LOD<n>`` (avtool export) marks its primitives' level
UVs are returned exactly as stored in glTF (origin top-left), which is also how the game
stores them (avtool decodes them V-up for display only).
"""
from __future__ import annotations

import base64
import json
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

_CT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


@dataclass
class Joint:
    node: int
    name: str
    extras: dict
    parent_joint: Optional[int]       # index into the skin's joint list


@dataclass
class Prim:
    node_name: str
    lod: Optional[int]
    slot: int
    material_name: str
    pos: np.ndarray                    # (n, 3) cm, game space
    idx: np.ndarray                    # (t*3,)
    nrm: Optional[np.ndarray] = None   # (n, 3) unit, game space
    uvs: List[np.ndarray] = field(default_factory=list)      # glTF convention
    color: Optional[np.ndarray] = None # (n, 4) u8
    joints: Optional[np.ndarray] = None   # (n, k) skin joint-list indices
    weights: Optional[np.ndarray] = None  # (n, k) float
    skin: Optional[int] = None
    targets: Optional[List[np.ndarray]] = None   # morph targets: (n, 3) position deltas, cm, game space
    target_names: Optional[List[str]] = None
    extras: dict = field(default_factory=dict)
    mat_id: Optional[int] = None        # from a material name slot_<n>__mat_<id> (avtool export)
    mat_name: Optional[str] = None      # slot_<n|new>__mat_<name>: a new material of a mod package
    source_drm: Optional[str] = None    # the DRM the glTF was exported from (asset extras)
    band: Optional[tuple] = None        # (near, far) cm from the LOD node's extras
    lod_entry: Optional[list] = None    # 18 floats: the source LOD-table entry
    order: Optional[int] = None         # number prefix of the object name ("03_jacket" -> 3)
    seq: int = 0                        # position in the file


@dataclass
class GltfScene:
    prims: List[Prim]
    skins: List[List[Joint]]
    path: str
    source_drms: List[str] = field(default_factory=list)   # asset.extras.source_drm (avtool export)


def _read(path: str):
    raw = open(path, "rb").read()
    if raw[:4] == b"glTF":
        jl = struct.unpack_from("<I", raw, 12)[0]
        gl = json.loads(raw[20:20 + jl])
        p = 20 + jl
        bins = [raw[p + 8: p + 8 + struct.unpack_from("<I", raw, p)[0]]] if p + 8 <= len(raw) else []
    else:
        gl = json.loads(raw)
        bins = []
        for b in gl.get("buffers", []):
            u = b["uri"]
            bins.append(base64.b64decode(u.split(",", 1)[1]) if u.startswith("data:")
                        else open(os.path.join(os.path.dirname(path), u), "rb").read())

    def acc(i: int) -> np.ndarray:
        a = gl["accessors"][i]
        dt = np.dtype(_CT[a["componentType"]]); nc = _NC[a["type"]]; n = a["count"]
        if "bufferView" not in a:
            out = np.zeros((n, nc), dt)
        else:
            v = gl["bufferViews"][a["bufferView"]]
            off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
            st = v.get("byteStride", 0)
            buf = bins[v["buffer"]]
            if st and st != dt.itemsize * nc:
                rows = np.frombuffer(buf, np.uint8, (n - 1) * st + dt.itemsize * nc, off)
                out = np.lib.stride_tricks.as_strided(rows, (n, dt.itemsize * nc), (st, 1)).copy().view(dt).reshape(n, nc)
            else:
                out = np.frombuffer(buf, dt, n * nc, off).reshape(n, nc).copy()
        if "sparse" in a:                       # morph targets (avtool writes them sparse)
            sp = a["sparse"]
            def view(x, dtype, count):
                vv = gl["bufferViews"][x["bufferView"]]
                o = vv.get("byteOffset", 0) + x.get("byteOffset", 0)
                return np.frombuffer(bins[vv["buffer"]], dtype, count, o)
            ii = view(sp["indices"], np.dtype(_CT[sp["indices"]["componentType"]]), sp["count"]).astype(np.int64)
            vals = view(sp["values"], dt, sp["count"] * nc).reshape(-1, nc)
            out = np.array(out, copy=True)
            out[ii] = vals
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float64) / np.iinfo(dt).max
        return out
    return gl, acc


def _local(nd: dict) -> np.ndarray:
    if "matrix" in nd:
        return np.array(nd["matrix"], np.float64).reshape(4, 4).T
    t = np.eye(4); t[:3, 3] = nd.get("translation", [0, 0, 0])
    x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
    r = np.eye(4)
    r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    s = np.diag(list(nd.get("scale", [1, 1, 1])) + [1])
    return t @ r @ s


def to_game(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) * 100.0



def _drm_from_path(path) -> Optional[str]:
    """avtool exports live in <out>/<outfit>.drm/Model/: the folder names the source outfit."""
    from pathlib import Path as _P
    for a in _P(path).resolve().parents:
        if a.name.lower().endswith(".drm"):
            return a.name[:-4]
    return None

def assigned(materials: Optional[Dict[str, str]], obj: str, k: int) -> Optional[str]:
    """Material chosen in mod.json for primitive ``k`` of object ``obj`` ("obj#k" beats "obj")."""
    if not materials:
        return None
    for key in (f"{obj}#{k}", obj):
        v = materials.get(key)
        if v not in (None, ""):
            return str(v)
    return None


def load(path: str, materials: Optional[Dict[str, str]] = None) -> GltfScene:
    """``materials``: {object name or "object#k": game material id or a mod material name} --
    overrides (or supplies) the glTF material of those submeshes."""
    gl, acc = _read(path)
    nodes = gl.get("nodes", [])
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}

    def world(i):
        m = np.eye(4)
        while i is not None:
            m = _local(nodes[i]) @ m
            i = parent.get(i)
        return m

    skins = []
    for sk in gl.get("skins", []):
        js = sk["joints"]
        pos = {n: k for k, n in enumerate(js)}
        out = []
        for k, n in enumerate(js):
            p = parent.get(n)
            while p is not None and p not in pos:
                p = parent.get(p)
            out.append(Joint(n, nodes[n].get("name", f"node{n}"), nodes[n].get("extras", {}) or {},
                             pos.get(p) if p is not None else None))
        skins.append(out)

    prims: List[Prim] = []
    mats = gl.get("materials", [])

    def lod_of(i):
        """LOD<n> on the node itself (older exports) or on an ancestor group (avtool export / Blender)."""
        j = i
        while j is not None:
            nm = nodes[j].get("name", "")
            ml = re.match(r"LOD(\d+)(?:\.\d{3})?$", nm, re.I)
            if ml:
                return int(ml.group(1)), nodes[j].get("extras", {}) or {}
            j = parent.get(j)
        return None, {}

    src = (gl.get("asset", {}).get("extras") or {}).get("source_drm")
    for i, nd in enumerate(nodes):                   # a root empty "src:<outfit>" (survives Blender)
        nm = nd.get("name", "")
        if nm.startswith("src:") and not src:
            src = (nd.get("extras") or {}).get("source_drm") or nm[4:].split(".")[0]
    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        name = nd.get("name", "") or gl["meshes"][nd["mesh"]].get("name", "")
        lod, ne = lod_of(ni)
        if lod is None:
            ml = re.match(r"LOD(\d+)", gl["meshes"][nd["mesh"]].get("name", ""), re.I)
            lod = int(ml.group(1)) if ml else None
        ne = {**(ne or {}), **(nd.get("extras", {}) or {})}
        band = (float(ne["near_cm"]), float(ne["far_cm"])) if "near_cm" in ne and "far_cm" in ne else None
        if lod is None and isinstance(ne.get("lod"), int):
            lod = ne["lod"]
        mo = re.match(r"(\d+)[_\-. ]", name)
        order = int(mo.group(1)) if mo else None
        shadow_name = bool(re.search(r"shadow", name, re.I))
        # skinned meshes ignore the node transform (glTF spec); rigid ones use it
        W = np.eye(4) if "skin" in nd else world(ni)
        for pk, pr in enumerate(gl["meshes"][nd["mesh"]]["primitives"]):
            if pr.get("mode", 4) != 4:
                raise ValueError(f"object '{name}': only triangle primitives are supported")
            a = pr["attributes"]
            pos = acc(a["POSITION"]).astype(np.float64)
            pos = (np.c_[pos, np.ones(len(pos))] @ W.T)[:, :3]
            idx = acc(pr["indices"]).reshape(-1).astype(np.int64) if "indices" in pr else np.arange(len(pos))
            mname = assigned(materials, name, pk) or (mats[pr["material"]].get("name", "") if "material" in pr else "")
            if not mname:
                raise ValueError(f"submesh '{name}' (part {pk + 1}) has no material: choose one for it in the Mod "
                                 f"Workshop's model panel (mod.json \"model\": {{\"materials\": {{\"{name}\": "
                                 f"<game material id or new material name>}}}}), or give it a Blender material named "
                                 f"after a game material id or one of the mod's materials")
            clean = re.sub(r"\.\d{3}$", "", mname)                  # Blender's .001 suffixes
            ms = re.match(r"slot_(\d+|new)", clean)
            p = Prim(name, lod, int(ms.group(1)) if ms and ms.group(1) != "new" else -1, mname, to_game(pos), idx)
            # material: slot_<n>__mat_<id> (avtool export), a bare id, or a name (one of the mod's materials)
            mm = re.search(r"__mat_([A-Za-z0-9_\-]+)$", clean)
            tag = mm.group(1) if mm else (clean if not ms else None)
            p.mat_id = int(tag) if tag and tag.isdigit() else None
            p.mat_name = tag if tag and not tag.isdigit() else None
            p.extras = dict(pr.get("extras", {}) or {})
            p.band = band
            p.lod_entry = ne.get("lod_entry_f32")
            p.order, p.seq = order, len(prims)
            if shadow_name and "shadow" not in p.extras:
                p.extras["shadow"] = True
            if "NORMAL" in a:
                n3 = to_game(acc(a["NORMAL"]).astype(np.float64) @ np.linalg.inv(W[:3, :3]).T) / 100.0
                p.nrm = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-12)
            k = 0
            while f"TEXCOORD_{k}" in a:
                p.uvs.append(acc(a[f"TEXCOORD_{k}"]).astype(np.float64)); k += 1
            if "COLOR_0" in a:
                c = acc(a["COLOR_0"])
                c = c if c.dtype == np.uint8 else np.clip(np.rint(c.astype(np.float64) * 255), 0, 255).astype(np.uint8)
                if c.shape[1] == 3:
                    c = np.c_[c, np.full(len(c), 255, np.uint8)]
                p.color = c.astype(np.uint8)
            if pr.get("targets"):
                R = W[:3, :3]
                p.targets = [to_game(acc(t["POSITION"]).astype(np.float64) @ R.T) if "POSITION" in t
                             else np.zeros((len(pos), 3)) for t in pr["targets"]]
                names = (gl["meshes"][nd["mesh"]].get("extras") or {}).get("targetNames")
                p.target_names = list(names) if isinstance(names, list) and len(names) == len(p.targets) else None
                p.extras.setdefault("blend_shapes", True)
            if "JOINTS_0" in a and "skin" in nd:
                J = [acc(a["JOINTS_0"]).astype(np.int64)]; Wt = [acc(a["WEIGHTS_0"]).astype(np.float64)]
                s = 1
                while f"JOINTS_{s}" in a:
                    J.append(acc(a[f"JOINTS_{s}"]).astype(np.int64)); Wt.append(acc(a[f"WEIGHTS_{s}"]).astype(np.float64)); s += 1
                p.joints, p.weights, p.skin = np.concatenate(J, 1), np.concatenate(Wt, 1), nd["skin"]
            prims.append(p)
    if not src:
        src = _drm_from_path(path)
    if src and "\\" not in src and not src.endswith(".drm"):
        src = src if src.startswith("charactermesh__") else "charactermesh__" + src
    for p in prims:
        p.source_drm = src
    return GltfScene(prims, skins, path, [src] if src else [])


def joint_map(joints: List[Joint], target_nb: int, target_gid_to_index: Optional[Dict[int, int]] = None) -> tuple:
    """glTF joint-list index -> target bone index.

    Priority: extras.global_id (or a g<id> name) through the target skeleton's global ids;
    then the joint's bone index (extras.bone_index or a bone_<n> name); a joint that maps to
    nothing inherits its nearest mapped ancestor.  Returns (array, report)."""
    out = np.full(len(joints), -1, np.int64)
    how = {"global_id": 0, "bone_index": 0, "ancestor": 0, "root": 0}
    for k, j in enumerate(joints):
        gid = j.extras.get("global_id")
        name = re.sub(r"\.\d{3}$", "", j.name)             # Blender's duplicate suffix
        if gid is None:
            m = re.match(r"g(\d+)$", name)
            gid = int(m.group(1)) if m else None
        if target_gid_to_index and gid is not None and gid >= 0 and gid in target_gid_to_index \
                and target_gid_to_index[gid] < target_nb:
            out[k] = target_gid_to_index[gid]; how["global_id"] += 1
            continue
        bi = j.extras.get("bone_index")
        if bi is None:
            m = re.match(r"bone_(\d+)$", name)
            bi = int(m.group(1)) if m else None
        if bi is not None and 0 <= bi < target_nb and not (target_gid_to_index and gid is not None and gid >= 0):
            out[k] = bi; how["bone_index"] += 1
    if not target_gid_to_index and not (out >= 0).any() and any(re.match(r"g\d+", j.name) for j in joints):
        raise ValueError("the joints are named by global bone id (g0148) but the target's skeleton could not be "
                         "found: import with its skeleton, or export again with joint names 'local'")
    unresolved = []
    resolved = out >= 0
    for k in range(len(joints)):
        if out[k] >= 0:
            continue
        p = joints[k].parent_joint
        while p is not None and out[p] < 0:
            p = joints[p].parent_joint
        if p is not None:
            out[k] = out[p]; how["ancestor"] += 1
        else:
            out[k] = 0; how["root"] += 1
        unresolved.append(joints[k].name)
    how["remapped_to_ancestor_or_root"] = unresolved[:40]
    how["resolved"] = resolved
    return out, how


def merge(scenes: List[GltfScene]) -> GltfScene:
    """Several glTFs as one scene (e.g. an outfit body plus its separate jacket piece).
    Skins are concatenated; LOD labels of later files are offset by 1000*k so each file keeps
    its own LOD groups (their distance bands travel in the node extras)."""
    if len(scenes) == 1:
        return scenes[0]
    prims, skins = [], []
    for k, sc in enumerate(scenes):
        for p in sc.prims:
            if p.skin is not None:
                p.skin += len(skins)
            if p.lod is not None and k:
                p.lod += 1000 * k
            p.node_name = f"{os.path.basename(sc.path)}:{p.node_name}"
            prims.append(p)
        skins += sc.skins
    return GltfScene(prims, skins, "+".join(sc.path for sc in scenes), [d for sc in scenes for d in sc.source_drms])


def source_drms(path) -> List[str]:
    """The outfit a glTF was exported from (asset extras or the root "src:<outfit>" empty), read
    from the JSON only -- cheap enough for a GUI."""
    import json as _json
    import struct as _struct
    from pathlib import Path as _P
    p = _P(path)
    try:
        raw = p.read_bytes()[:64 << 20] if p.suffix.lower() == ".glb" else p.read_bytes()
        if raw[:4] == b"glTF":
            n = _struct.unpack_from("<I", raw, 12)[0]
            gl = _json.loads(raw[20:20 + n])
        else:
            gl = _json.loads(raw)
    except Exception:
        return []
    src = (gl.get("asset", {}).get("extras") or {}).get("source_drm")
    for nd in gl.get("nodes", []):
        nm = nd.get("name", "")
        if nm.startswith("src:") and not src:
            src = (nd.get("extras") or {}).get("source_drm") or nm[4:].split(".")[0]
    src = src or _drm_from_path(p)
    if not src:
        return []
    src = src.split("\\")[-1]
    src = src[:-4] if src.endswith(".drm") else src
    return [src if src.startswith("charactermesh__") else "charactermesh__" + src]


def describe(path) -> List[dict]:
    """The glTF's submeshes for the GUI (JSON only, no vertex data): one row per primitive with
    object name, primitive number, LOD group, vertex/triangle counts, material name, shape keys."""
    import json as _json
    from pathlib import Path as _P
    p = _P(path)
    raw = p.read_bytes()
    if raw[:4] == b"glTF":
        n = struct.unpack_from("<I", raw, 12)[0]
        gl = _json.loads(raw[20:20 + n])
    else:
        gl = _json.loads(raw)
    nodes = gl.get("nodes", [])
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    acc = gl.get("accessors", [])
    mats = gl.get("materials", [])
    rows = []
    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        name = nd.get("name", "") or gl["meshes"][nd["mesh"]].get("name", "")
        lod, j = None, ni
        while j is not None:
            ml = re.match(r"LOD(\d+)(?:\.\d{3})?$", nodes[j].get("name", ""), re.I)
            if ml:
                lod = int(ml.group(1)); break
            j = parent.get(j)
        for pk, pr in enumerate(gl["meshes"][nd["mesh"]].get("primitives", [])):
            a = pr.get("attributes", {})
            nv = acc[a["POSITION"]]["count"] if "POSITION" in a else 0
            nt = (acc[pr["indices"]]["count"] // 3) if "indices" in pr else nv // 3
            rows.append({"object": name, "prim": pk, "lod": lod, "verts": nv, "tris": nt,
                         "material": mats[pr["material"]].get("name", "") if "material" in pr else "",
                         "shape_keys": len(pr.get("targets", []) or []), "skinned": "skin" in nd,
                         "prims_in_object": len(gl["meshes"][nd["mesh"]].get("primitives", []))})
    return rows
