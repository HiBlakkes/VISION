"""Model export: glTF binary (.glb), OBJ (+.mtl), FBX via Noesis, JSON summary.

Conventions match avengers_mod_packager.meshio so its import-model path keeps working:
  * game Z-up centimetres -> glTF Y-up metres: (x, z, -y) / 100
  * one skin; joints named g<global bone id> (bone_<index> without a skeleton, or with
    joint_names="local") carrying the real skeleton (hierarchy, bind positions, identity rest
    rotations) when a SkeletonResolver supplies one.
  * materials named slot_<n>__mat_<material id>
New here: every LOD level (one mesh/node per LOD), all UV sets, vertex colours,
shadow-pass parts optional, JSON sidecar with the model summary.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..archive.assets import LogicalAsset
from ..formats.model import MODEL, ModelBundle, is_model_header, load_model

log = logging.getLogger(__name__)

NOESIS_CANDIDATES = [
    os.environ.get("AVTOOL_NOESIS", ""),
    str(Path.home() / "Downloads" / "noesisv4474" / "Noesis64.exe"),
    r"C:\Noesis\Noesis64.exe",
]


def to_gltf_space(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1) / 100.0


class _Glb:
    """Minimal glTF 2.0 binary builder."""

    def __init__(self) -> None:
        self.bin = bytearray()
        self.views: List[dict] = []
        self.acc: List[dict] = []

    def add(self, arr: np.ndarray, comp: int, typ: str, target: Optional[int] = None,
            minmax: bool = False, normalized: bool = False) -> int:
        arr = np.ascontiguousarray(arr)
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += arr.tobytes()
        v = {"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes}
        if target:
            v["target"] = target
        self.views.append(v)
        a = {"bufferView": len(self.views) - 1, "componentType": comp,
             "count": int(arr.shape[0]), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        self.acc.append(a)
        return len(self.acc) - 1

    def _view(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        while len(self.bin) % 4:
            self.bin.append(0)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": arr.nbytes})
        self.bin += arr.tobytes()
        return len(self.views) - 1

    def add_sparse_vec3(self, count: int, idx: np.ndarray, vals: np.ndarray) -> int:
        """Float VEC3 accessor of ``count`` zeros except ``vals`` at ``idx`` (morph targets)."""
        if not len(idx):                                   # sparse.count must be >= 1
            idx, vals = np.zeros(1, np.int64), np.zeros((1, 3), np.float32)
        o = np.argsort(idx)
        idx, vals = idx[o], vals[o]
        lo = np.minimum(vals.min(0), 0).tolist(); hi = np.maximum(vals.max(0), 0).tolist()
        a = {"componentType": 5126, "count": int(count), "type": "VEC3", "min": lo, "max": hi,
             "sparse": {"count": int(len(idx)),
                        "indices": {"bufferView": self._view(idx.astype("<u4")), "componentType": 5125},
                        "values": {"bufferView": self._view(vals.astype("<f4"))}}}
        self.acc.append(a)
        return len(self.acc) - 1

    def write(self, gl: dict, path: Path) -> None:
        gl["accessors"], gl["bufferViews"] = self.acc, self.views
        gl["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps(gl, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        while len(self.bin) % 4:
            self.bin.append(0)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin)))
            f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942)); f.write(self.bin)


def _slot_name(b: ModelBundle, slot: int) -> str:
    mid = b.material_for_slot(slot)
    return f"slot_{slot}" + (f"__mat_{mid}" if mid is not None else "")


_S = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)   # game Z-up -> glTF Y-up


def gltf_world(world_rowmajor: np.ndarray) -> np.ndarray:
    """Game row-major bind matrices (cm) -> glTF column-vector matrices (m), shape (n, 4, 4)."""
    W = np.transpose(world_rowmajor, (0, 2, 1))               # column-vector convention
    out = np.zeros_like(W)
    out[:, :3, :3] = _S @ W[:, :3, :3] @ _S.T
    out[:, :3, 3] = (W[:, :3, 3] @ _S.T) / 100.0
    out[:, 3, 3] = 1.0
    return out


def _colmajor(m: np.ndarray) -> list:
    return [float(x) for x in m.flatten(order="F")]


def joint_name(index: int, gid: int, style: str = "global") -> str:
    """g<global id> (the id every character shares, and it survives Blender) or bone_<index>."""
    return f"g{gid:04d}" if (style == "global" and gid >= 0) else f"bone_{index:03d}"


def _add_joints(g: "_Glb", nodes: list, nb: int, skeleton=None, joint_names: str = "global"):
    """Append joint nodes (+ armature) to ``nodes``; returns (armature index, skins, stats)."""
    stats = {}
    if not nb:
        arm = len(nodes); nodes.append({"name": "armature"})
        return arm, [], stats
    base = len(nodes)
    if skeleton is None:                       # no skeleton: joints at origin (weights still exact)
        nodes += [{"name": f"bone_{i:03d}"} for i in range(nb)]
        arm = len(nodes); nodes.append({"name": "armature", "children": list(range(base, base + nb))})
        ibm = g.add(np.tile(np.eye(4, dtype="<f4").reshape(1, 16), (nb, 1)), 5126, "MAT4")
        stats["skeleton"] = "none (joints at origin)"
        return arm, [{"joints": list(range(base, base + nb)), "inverseBindMatrices": ibm, "skeleton": arm}], stats
    ns = skeleton.n
    Wg = np.tile(np.eye(4), (nb, 1, 1))
    bind = gltf_world(skeleton.world[:min(nb, ns)])
    # Rest rotations are left at identity: local_t is a parent-to-child offset in game axes, which is the
    # space animation tracks are stored in.  The bind matrices' own axes are kept in the joint extras.
    Wg[:min(nb, ns), :3, 3] = bind[:, :3, 3]
    parents = np.full(nb, -1, np.int64)
    parents[:min(nb, ns)] = skeleton.parents[:min(nb, ns)]
    placeholders = list(range(ns, nb))
    if placeholders:
        parents[ns:] = 0 if ns else -1         # extra mesh bones the skeleton lacks: hang off the root
    children = [[] for _ in range(nb)]
    for i in range(nb):
        if parents[i] >= 0:
            children[parents[i]].append(base + i)
    for i in range(nb):
        L = Wg[i] if parents[i] < 0 else np.linalg.inv(Wg[parents[i]]) @ Wg[i]
        gid = int(skeleton.global_ids[i]) if i < ns else -1
        nd = {"name": joint_name(i, gid, joint_names), "translation": [float(x) for x in L[:3, 3]],
              "extras": {"bone_index": i, "global_id": gid}}
        if i < ns:
            nd["extras"]["bind_rotation"] = [round(float(x), 6) for x in bind[i, :3, :3].ravel()]
        if i >= ns:
            nd["extras"]["placeholder"] = True
        if children[i]:
            nd["children"] = children[i]
        nodes.append(nd)
    roots = [base + i for i in range(nb) if parents[i] < 0]
    arm = len(nodes); nodes.append({"name": "armature", "children": roots,
                                    "extras": {"skeleton": skeleton.source, "skeleton_res_id": skeleton.res_id}})
    ibm = np.stack([np.linalg.inv(m) for m in Wg])
    acc = g.add(np.stack([np.array(_colmajor(m), "<f4") for m in ibm]), 5126, "MAT4")
    stats.update(skeleton=skeleton.source, skeleton_bones=ns, placeholder_bones=len(placeholders))
    return arm, [{"joints": list(range(base, base + nb)), "inverseBindMatrices": acc, "skeleton": arm}], stats


def write_glb(b: ModelBundle, path: Path, lods: Iterable[int], include_shadow: bool = False,
              material_extras: Optional[Dict[int, dict]] = None, skeleton=None,
              joint_names: str = "global", source_drm: Optional[str] = None) -> dict:
    n = b.nesh
    g = _Glb()
    mats: Dict[int, int] = {}
    meshes_out, nodes, lod_nodes = [], [], []
    decoded = {mi: n.decode(mi) for mi in range(len(n.meshes))}
    nb = len(n.bone_ids)
    stats = {"primitives": 0, "skipped_shadow": 0, "blend_shapes": {}}
    blend = {}
    for mi, m in enumerate(n.meshes):
        if m.has_blend_shapes:
            try:
                blend[mi] = n.blend_shapes(mi)
            except Exception as e:      # an unreadable block costs only the shape keys
                log.warning("mesh %d: blend shapes not exported (%s)", mi, e)
    # one glTF mesh + node per game part, so every part is its own object in Blender; the node
    # name carries what an import needs (Blender keeps names, drops extras):
    #   <seq>_m<mesh>p<part>[_face|_shadow]   under an empty  LOD<n>   under an empty  src:<outfit>
    parts_out = []                      # (lod, mesh dict, node name)
    seq = 0
    for lod in lods:
        for mi, m in enumerate(n.meshes):
            D = decoded[mi]
            if "Position" not in D:
                continue
            for pi, part in enumerate(m.parts):
                if part.lod != lod or part.num_triangles == 0:
                    continue
                if part.is_shadow and not include_shadow:
                    stats["skipped_shadow"] += 1
                    continue
                idx = n.triangles(mi, part, D["Position"]).ravel()
                used, inv = np.unique(idx, return_inverse=True)
                if not len(used):
                    continue
                at = {"POSITION": g.add(to_gltf_space(D["Position"][used]).astype("<f4"), 5126, "VEC3", 34962, True)}
                if "Normal" in D:
                    nn = to_gltf_space(D["Normal"][used].astype(np.float64)) * 100
                    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
                    at["NORMAL"] = g.add(nn.astype("<f4"), 5126, "VEC3", 34962)
                uv_k = 0
                for name in ("Texcoord1", "Texcoord2", "Texcoord3", "Texcoord4", "Texcoord5", "Texcoord6"):
                    if name in D:
                        uv = D[name][used].astype(np.float32).copy()
                        uv[:, 1] = 1 - uv[:, 1]                 # glTF origin is top-left
                        at[f"TEXCOORD_{uv_k}"] = g.add(uv.astype("<f4"), 5126, "VEC2", 34962)
                        uv_k += 1
                for ci, name in enumerate(("Color1", "Color2")):
                    if name in D and D[name].shape[1] == 4:
                        at[f"COLOR_{ci}"] = g.add(D[name][used].astype("u1"), 5121, "VEC4", 34962, normalized=True)
                if "SkinIndices" in D and nb:
                    try:
                        j, w = n.skin(mi, {k: v[used] for k, v in D.items() if k in ("SkinIndices", "SkinWeights")})
                    except ValueError as e:
                        log.warning("%s; skinning dropped", e)
                        j = None
                    if j is not None:
                        if j.max() >= nb:
                            log.warning("mesh %d: palette entry >= bone count; clamped", mi)
                            j = np.minimum(j, nb - 1)
                        if j.shape[1] < 4:
                            pad = 4 - j.shape[1]
                            j = np.pad(j, ((0, 0), (0, pad)), mode="edge"); w = np.pad(w, ((0, 0), (0, pad)))
                        at["JOINTS_0"] = g.add(j[:, :4].astype("<u2"), 5123, "VEC4", 34962)
                        at["WEIGHTS_0"] = g.add(w[:, :4].astype("<f4"), 5126, "VEC4", 34962)
                        if j.shape[1] > 4:                      # 8-influence meshes
                            at["JOINTS_1"] = g.add(j[:, 4:8].astype("<u2"), 5123, "VEC4", 34962)
                            at["WEIGHTS_1"] = g.add(w[:, 4:8].astype("<f4"), 5126, "VEC4", 34962)
                slot = part.material_slot
                if slot not in mats:
                    mats[slot] = len(mats)
                prim = {"attributes": at, "indices": g.add(inv.astype("<u4"), 5125, "SCALAR", 34963),
                        "material": mats[slot], "mode": 4,
                        "extras": {"mesh": mi, "blend_shapes": bool(m.has_blend_shapes),
                                   "shadow": bool(part.is_shadow),
                                   "part": bytes(part.raw).hex()}}   # the original 0x70 part record
                seq += 1
                kind = "_face" if (m.has_blend_shapes and not part.is_shadow) else ("_shadow" if part.is_shadow else "")
                obj = f"{seq:03d}_m{mi}p{pi}{kind}"
                mesh = {"name": obj, "primitives": [prim]}
                bs = blend.get(mi)
                if bs is not None and not part.is_shadow:
                    targets = []
                    for sh in range(bs.count):
                        vi, dl = bs.shape(sh)
                        loc = np.searchsorted(used, vi)
                        ok = (loc < len(used)) & (used[np.minimum(loc, len(used) - 1)] == vi)
                        targets.append({"POSITION": g.add_sparse_vec3(len(used), loc[ok],
                                                                      to_gltf_space(dl[ok].astype(np.float64)))})
                    prim["targets"] = targets
                    prim["extras"]["blend_shape_count"] = bs.count
                    prim["extras"]["blend_variant"] = "extended" if bs.extended else "plain"
                    mesh["weights"] = [0.0] * bs.count
                    mesh["extras"] = {"targetNames": [f"shape_{k:03d}" for k in range(bs.count)]}
                    stats["blend_shapes"][mi] = bs.count
                parts_out.append((lod, mesh, obj))
                stats["primitives"] += 1
    arm, skins, jstats = _add_joints(g, nodes, nb, skeleton, joint_names)
    stats.update(jstats)
    lod_groups = []
    for lvl in lods:
        kids = []
        for L, mesh, obj in parts_out:
            if L != lvl:
                continue
            meshes_out.append(mesh)
            nd = {"name": obj, "mesh": len(meshes_out) - 1}
            if skins:
                nd["skin"] = 0
            kids.append(len(nodes)); nodes.append(nd)
        if not kids:
            continue
        ex = {"lod": lvl}
        band = n.lod_band(lvl)
        if band:
            ex.update(near_cm=band[0], far_cm=band[1])
        if lvl == 0:
            ex["all_distances"] = True               # shown together with every other LOD
        if 1 <= lvl <= len(n.lods):     # the raw LOD-table entry, so an import can recreate the band exactly
            ex["lod_entry_f32"] = [float(x) if np.isfinite(x) else (1e30 if x > 0 else -1e30)
                                   for x in np.frombuffer(n.lods[lvl - 1], "<f4")]
        lod_groups.append(len(nodes)); nodes.append({"name": f"LOD{lvl}", "children": kids, "extras": ex})
    short = (source_drm or "").split("\\")[-1]
    short = short[:-4] if short.endswith(".drm") else short
    short = short[len("charactermesh__"):] if short.startswith("charactermesh__") else short
    root = len(nodes); nodes.append({"name": f"src:{short}"[:63], "children": [arm] + lod_groups,
                                     "extras": {"source_drm": source_drm}})
    mesh_nodes = [root]
    materials, images, textures = [], [], []

    def tex_index(uri: str, tex_coord: int = 0) -> dict:
        images.append({"uri": uri})
        textures.append({"source": len(images) - 1})
        return {"index": len(textures) - 1, "texCoord": tex_coord}

    for slot in sorted(mats, key=mats.get):
        mat = {"name": _slot_name(b, slot)}
        roles = (material_extras or {}).get(slot) or {}
        pbr = {"metallicFactor": 0.0, "roughnessFactor": 0.7}
        if "albedo" in roles:
            pbr["baseColorTexture"] = tex_index(roles["albedo"])
        mat["pbrMetallicRoughness"] = pbr
        if "normal" in roles:
            mat["normalTexture"] = tex_index(roles["normal"])
        materials.append(mat)
    gl = {"asset": {"version": "2.0", "generator": "avtool",
                    "extras": {"source_drm": source_drm, "model_data_id": b.data_id}},
          "scene": 0, "scenes": [{"nodes": mesh_nodes}], "nodes": nodes, "meshes": meshes_out,
          "materials": materials}
    if images:
        gl["images"], gl["textures"] = images, textures
    if skins:
        gl["skins"] = skins
    g.write(gl, path)
    return stats


def write_obj(b: ModelBundle, path: Path, lod: int, include_shadow: bool = False) -> None:
    n = b.nesh
    mtl = path.with_suffix(".mtl")
    lines = [f"# avtool export: model data {b.data_id}, LOD{lod}", f"mtllib {mtl.name}"]
    base = 1
    slots = set()
    for mi, m in enumerate(n.meshes):
        D = n.decode(mi)
        if "Position" not in D:
            continue
        for pi, part in enumerate(m.parts):
            if part.lod not in (lod, 0) or part.num_triangles == 0 or (part.is_shadow and not include_shadow):
                continue
            idx = n.triangles(mi, part, D["Position"]).ravel()
            used, inv = np.unique(idx, return_inverse=True)
            p = to_gltf_space(D["Position"][used])
            lines.append(f"g mesh{mi}_part{pi}")
            lines.append(f"usemtl {_slot_name(b, part.material_slot)}")
            slots.add(part.material_slot)
            lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in p]
            has_uv = "Texcoord1" in D
            has_n = "Normal" in D
            if has_uv:
                lines += [f"vt {u:.6f} {v:.6f}" for u, v in D["Texcoord1"][used]]
            if has_n:
                nn = to_gltf_space(D["Normal"][used].astype(np.float64)) * 100
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
                lines += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in nn]
            tri = inv.reshape(-1, 3) + base
            for a, c, d in tri:
                if has_uv and has_n:
                    lines.append(f"f {a}/{a}/{a} {c}/{c}/{c} {d}/{d}/{d}")
                elif has_uv:
                    lines.append(f"f {a}/{a} {c}/{c} {d}/{d}")
                elif has_n:
                    lines.append(f"f {a}//{a} {c}//{c} {d}//{d}")
                else:
                    lines.append(f"f {a} {c} {d}")
            base += len(used)
    path.write_text("\n".join(lines) + "\n")
    mtl.write_text("".join(f"newmtl {_slot_name(b, s)}\nKd 0.8 0.8 0.8\n\n" for s in sorted(slots)))


def find_noesis(explicit: Optional[str] = None) -> Optional[str]:
    for c in [explicit or ""] + NOESIS_CANDIDATES:
        if c and Path(c).is_file():
            return c
    return shutil.which("Noesis64.exe")


def glb_to_fbx(glb: Path, fbx: Path, noesis: Optional[str] = None) -> Optional[Path]:
    exe = find_noesis(noesis)
    if not exe:
        log.warning("FBX skipped: Noesis64.exe not found (set AVTOOL_NOESIS or --noesis)")
        return None
    if sys.platform != "win32":
        log.warning("FBX skipped: Noesis conversion needs Windows")
        return None
    r = subprocess.run([exe, "?cmode", str(glb), str(fbx)], capture_output=True, text=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0 or not fbx.is_file():
        log.error("Noesis FBX conversion failed (%s): %s", r.returncode, (r.stdout + r.stderr)[-400:])
        return None
    return fbx


def _material_textures(b: ModelBundle, siblings) -> Dict[int, Dict[str, str]]:
    """slot -> {role: relative PNG path}; textures are expected in ../Texture (export layout)."""
    from .materials import load_material, material_texture_roles
    out: Dict[int, Dict[str, str]] = {}
    for slot, mid in enumerate(b.header.material_ids):
        a = siblings.get((10, mid))
        if a is None:
            continue
        try:
            roles = material_texture_roles(load_material(a), siblings)
        except Exception as e:  # material layout surprises must not block geometry
            log.debug("material %d: %s", mid, e)
            continue
        out[slot] = {r: f"../Texture/{tid}.png" for r, tid in roles.items()}
    return out


def export_model(asset: LogicalAsset, out_dir: Path, formats: Iterable[str], siblings=None,
                 lods: str = "all", include_shadow: bool = False, noesis: Optional[str] = None,
                 material_extras=None, skeleton_for=None, joint_names: str = "global",
                 **_ignored) -> List[Path]:
    """``skeleton_for(nesh, drm_name) -> (Skeleton | None, info)`` supplies the armature."""
    formats = {f.lower() for f in formats}
    siblings = siblings or {}
    b = load_model(asset, siblings)
    if not b.nesh.meshes:
        log.info("model %d in %s is an empty stub; skipped", b.data_id, asset.owner)
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{b.data_id}"
    levels = b.nesh.lod_levels if lods == "all" else [int(x) for x in str(lods).split(",")]
    if 0 in b.nesh.lod_levels and 0 not in levels:
        levels = [0] + levels      # level 0 = parts drawn at every distance (eyes, teeth, ...)
    written: List[Path] = []
    stats = {}
    if formats & {"glb", "gltf", "fbx"}:
        glb = out_dir / f"{stem}.glb"
        extras = material_extras(b) if callable(material_extras) else material_extras
        if extras is None and b.header:
            extras = _material_textures(b, siblings)
        skel, skel_info = (None, {"reason": "no skeleton resolver (folder mode or disabled)"})
        if skeleton_for is not None and b.nesh.bone_ids:
            try:
                skel, skel_info = skeleton_for(b.nesh, asset.owner)
            except Exception as e:  # a skeleton problem must not cost the mesh
                log.warning("skeleton lookup for %s failed: %s", asset.owner, e)
                skel_info = {"reason": f"lookup failed: {e}"}
        stats = write_glb(b, glb, levels, include_shadow, extras, skel, joint_names, source_drm=asset.owner)
        stats["skeleton_choice"] = skel_info
        if skel is not None:
            (out_dir / f"{stem}.skeleton.json").write_text(json.dumps(skel.to_dict(), indent=0))
            written.append(out_dir / f"{stem}.skeleton.json")
        written.append(glb)
        if "fbx" in formats:
            f = glb_to_fbx(glb, out_dir / f"{stem}.fbx", noesis)
            if f:
                written.append(f)
    if "obj" in formats:
        lod0 = min([L for L in b.nesh.lod_levels if L >= 1] or b.nesh.lod_levels or [1])
        obj = out_dir / f"{stem}_lod{lod0}.obj"
        write_obj(b, obj, lod0, include_shadow)
        written += [obj, obj.with_suffix(".mtl")]
    side = out_dir / f"{stem}.model.json"
    side.write_text(json.dumps({
        "model_data_id": b.data_id, "model_header_id": b.header.res_id if b.header else None,
        "owner": asset.owner, "material_slots": b.header.material_ids if b.header else [],
        "bone_ids": b.nesh.bone_ids, **b.nesh.summary(), "export": stats,
        "unknown_attributes": b.nesh.unknown_attributes(),
        "skeleton": stats.get("skeleton_choice") if stats else None,
    }, indent=1))
    written.append(side)
    return written


def write_skeleton_glb(skel, path: Path, joint_names: str = "global") -> None:
    """Skeleton-only glTF (joints + armature, no mesh): e.g. the global skeleton."""
    g = _Glb()
    nodes: list = []
    arm, skins, _ = _add_joints(g, nodes, skel.n, skel, joint_names)
    gl = {"asset": {"version": "2.0", "generator": "avtool"}, "scene": 0,
          "scenes": [{"nodes": [arm]}], "nodes": nodes}
    g.write(gl, path)
