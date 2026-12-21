"""Models (resource type 12): model header (sub 26, '.mamodel') + model data ('Nesh').

Model data layout is the user's verified ``nesh.py`` (116/116 byte-identical
round-trips), ported read-only here:

  0x000 header (0x130)
        0x00 'Nesh'  0x04 flags (0x80 = u32 indices)  0x08 num_indexes
        0x60 u16 num_mesh_parts, num_meshes, num_bones, num_lod_levels
        0xF8 u64 mesh_parts_off, mesh_headers_off, bone_ids_off, lod_levels_off, index_data_off
  lod table      num_lod_levels x 0x48
  bone ids       num_bones x u32          (global bone index of the character skeleton)
  mesh headers   num_meshes x 0x78        0x04 num_parts 0x0C num_vertices 0x14 first_index
                                          0x18 num_primitives 0x20 u16 palette size
                                          0x22 u16 indices per primitive (3; 4 on quad faces)
                                          0x28 palette_ptr 0x30 vb_ptr 0x50 vertex_format_ptr
  vertex format  {u64 hash, u16 nattr, u8 stride, u8 stride2, u32 0, nattr x {u32 crc32(name),
                 u16 offset, u8 type, u8 buffer}}
  mesh parts     num_mesh_parts x 0x70    0x0C first_index 0x10 num_triangles 0x18 flags (1 = shadow)
                                          0x28 lod level (1-based) 0x40 u64 material slot

Model header: its reloc table's external Model ref names the model data id;
external Material refs, ordered by body offset, are the material slots.
"""
from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..archive.assets import LogicalAsset
from .reloc import parse_refs

log = logging.getLogger(__name__)

NESH = b"Nesh"
HDR = 0x130
IDX32_FLAG = 0x80
MESH_HDR = 0x78
PART = 0x70
LOD = 0x48
SHADOW_FLAG = 0x1
MODEL_HEADER_SUBTYPE = 26
MATERIAL = 10
MODEL = 12


def crc32_be(name: bytes) -> int:
    h = 0xFFFFFFFF
    for b in name:
        h ^= b << 24
        for _ in range(8):
            h = ((h << 1) ^ 0x04C11DB7) if h & 0x80000000 else (h << 1)
            h &= 0xFFFFFFFF
    return h ^ 0xFFFFFFFF


ATTR_NAMES = ["Position", "Normal", "TessellationNormal", "Tangent", "Binormal", "SkinWeights",
              "SkinIndices", "SkinWeights2", "SkinIndices2", "Color1", "Color2", "Color3",
              "Texcoord1", "Texcoord2", "Texcoord3", "Texcoord4", "Texcoord5", "Texcoord6",
              "BlendShapeIndex", "PackedNTB", "Color", "Texcoord0", "Color0"]
ATTR = {crc32_be(n.encode()): n for n in ATTR_NAMES}
# type id -> byte size (verified ids: 2 4 8 17 20 27; others from the Tomb Raider lineage)
TYPE_SIZE = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 17: 4, 19: 4,
             20: 4, 21: 8, 22: 4, 26: 16, 27: 8}
# Skinning (verified 2026-10-20 on Black Widow bodies, every vertex):
#   4 influences: SkinWeights t8 = 4 x u8 (sum 255), SkinIndices t27 = 4 x u16 (palette index)
#   8 influences: SkinWeights t27 = 8 x u8 (sum 255), SkinIndices t26 = 8 x u16
#   rigid (mesh type 2): SkinIndices t27 only, all weight on the first index
MAX_INFLUENCES = 8


@dataclass
class VertexAttr:
    name_hash: int
    offset: int
    type_id: int
    buffer: int

    @property
    def name(self) -> str:
        return ATTR.get(self.name_hash, f"0x{self.name_hash:08X}")


@dataclass
class Mesh:
    raw: bytes
    bone_palette: List[int]
    attrs: List[VertexAttr]
    stride: int
    vertices: bytes
    indices: np.ndarray        # raw index run: 3 per primitive, or 4 for quad meshes
    parts: List["MeshPart"] = field(default_factory=list)

    @property
    def mesh_type(self) -> int:
        return self.u32(0x00)

    @property
    def quads(self) -> bool:
        """Mesh type 3 (blend-shape faces) stores quads: 0x18 and the parts' counts are quads,
        4 indices each (verified 2026-10-20 on Kate Bishop's face: 10984 quads over all 11416
        vertices; split along the shorter diagonal they reproduce 99.6% of the triangles of the
        same face's static LOD copy, same winding).  The primitive size itself is +0x22."""
        return self.per_prim == 4

    @property
    def per_prim(self) -> int:
        """Mesh header +0x22 (3 or 4); verified: 4 on every quad face, 3 on triangle meshes and on
        Kate Bishop's retro triangle face (type 1 with blend shapes)."""
        v = struct.unpack_from("<H", self.raw, 0x22)[0]
        return v if v in (3, 4) else (4 if self.mesh_type == 3 else 3)

    def u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.raw, off)[0]

    @property
    def num_vertices(self) -> int:
        return self.u32(0x0C)

    @property
    def has_blend_shapes(self) -> bool:
        return struct.unpack_from("<Q", self.raw, 0x58)[0] != 0 or self.u32(0) == 3


@dataclass
class MeshPart:
    raw: bytes
    first: int          # mesh-relative first index
    num_triangles: int

    @property
    def flags(self) -> int:
        return struct.unpack_from("<I", self.raw, 0x18)[0]

    @property
    def lod(self) -> int:
        return struct.unpack_from("<I", self.raw, 0x28)[0]

    @property
    def material_slot(self) -> int:
        return struct.unpack_from("<Q", self.raw, 0x40)[0]

    @property
    def is_shadow(self) -> bool:
        return bool(self.flags & SHADOW_FLAG)


@dataclass
class Nesh:
    header: bytes
    lods: List[bytes]
    bone_ids: List[int]
    meshes: List[Mesh]

    @property
    def idx32(self) -> bool:
        return bool(struct.unpack_from("<I", self.header, 4)[0] & IDX32_FLAG)

    @property
    def lod_levels(self) -> List[int]:
        return sorted({p.lod for m in self.meshes for p in m.parts})

    @classmethod
    def parse(cls, d: bytes) -> "Nesh":
        if d[:4] != NESH:
            raise ValueError("not Nesh model data")
        hdr = d[:HDR]
        if struct.unpack_from("<H", hdr, 0x62)[0] == 0:   # stub model (counts 0, offsets -1)
            return cls(hdr, [], [], [])
        nidx = struct.unpack_from("<I", hdr, 0x08)[0]
        nparts, nmesh, nbones, nlod = struct.unpack_from("<4H", hdr, 0x60)
        parts_off, mh_off, bones_off, lod_off, idx_off = struct.unpack_from("<5Q", hdr, 0xF8)
        lods = [d[lod_off + i * LOD: lod_off + (i + 1) * LOD] for i in range(nlod)]
        bone_ids = list(struct.unpack_from(f"<{nbones}I", d, bones_off))
        idx_dt = "<u4" if struct.unpack_from("<I", hdr, 4)[0] & IDX32_FLAG else "<u2"
        all_idx = np.frombuffer(d, idx_dt, nidx, idx_off)
        meshes = []
        for m in range(nmesh):
            mh = d[mh_off + m * MESH_HDR: mh_off + (m + 1) * MESH_HDR]
            nb = struct.unpack_from("<H", mh, 0x20)[0]
            pal_ptr, vb_ptr = struct.unpack_from("<QQ", mh, 0x28)
            fmt_ptr = struct.unpack_from("<Q", mh, 0x50)[0]
            _fh, na, s0, s1, _ = struct.unpack_from("<QHBBI", d, fmt_ptr)
            attrs = [VertexAttr(*struct.unpack_from("<IHBB", d, fmt_ptr + 16 + 8 * i)) for i in range(na)]
            if s1:
                log.warning("mesh %d: second vertex stream (stride %d) ignored", m, s1)
            nv = struct.unpack_from("<I", mh, 0x0C)[0]
            first, ntri = struct.unpack_from("<II", mh, 0x14)
            per = struct.unpack_from("<H", mh, 0x22)[0]
            if per not in (3, 4):
                per = 4 if struct.unpack_from("<I", mh, 0)[0] == 3 else 3
            meshes.append(Mesh(mh, list(struct.unpack_from(f"<{nb}I", d, pal_ptr)), attrs, s0,
                               d[vb_ptr:vb_ptr + nv * s0], all_idx[first:first + ntri * per]))
        k = 0
        for m in meshes:
            first = struct.unpack_from("<I", m.raw, 0x14)[0]
            for _ in range(m.u32(0x04)):
                p = d[parts_off + k * PART: parts_off + (k + 1) * PART]
                fi, nt = struct.unpack_from("<II", p, 0x0C)
                m.parts.append(MeshPart(p, fi - first, nt))
                k += 1
        out = cls(hdr, lods, bone_ids, meshes)
        out.data = d          # the raw model data (blend-shape blocks are read from it)
        return out

    def blend_shapes(self, mi: int):
        """Decoded facial blend shapes of mesh ``mi`` (formats.blendshape), or None."""
        from . import blendshape
        m = self.meshes[mi]
        data = getattr(self, "data", None)
        if data is None or not m.has_blend_shapes:
            return None
        return blendshape.parse(data, m.raw, m.num_vertices)

    def triangles(self, mi: int, part: "MeshPart", positions: Optional[np.ndarray] = None) -> np.ndarray:
        """(k, 3) int64 triangles of one part; quad meshes are split along the shorter diagonal."""
        m = self.meshes[mi]
        per = m.per_prim
        raw = m.indices[part.first:part.first + part.num_triangles * per].astype(np.int64)
        if per == 3:
            return raw.reshape(-1, 3)
        q = raw.reshape(-1, 4)
        if positions is None:
            positions = self.decode(mi)["Position"]
        P = np.asarray(positions, np.float64)[:, :3]
        d02 = np.linalg.norm(P[q[:, 0]] - P[q[:, 2]], axis=1)
        d13 = np.linalg.norm(P[q[:, 1]] - P[q[:, 3]], axis=1)
        a = d02 <= d13
        t1 = np.where(a[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]])
        t2 = np.where(a[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])
        return np.stack([t1, t2], 1).reshape(-1, 3)

    # -- decoding ------------------------------------------------------------
    def decode(self, mi: int) -> Dict[str, np.ndarray]:
        """Float arrays per attribute: positions in game units (cm, Z-up), UVs with V up."""
        m = self.meshes[mi]
        a = np.frombuffer(m.vertices, np.uint8).reshape(-1, m.stride)
        out: Dict[str, np.ndarray] = {}
        for at in m.attrs:
            size = TYPE_SIZE.get(at.type_id, 4)
            col = np.ascontiguousarray(a[:, at.offset:at.offset + size])
            t = at.type_id
            if t in (0, 1, 2, 3):
                v = col.view("<f4")
            elif t == 17:                     # dec3n 10:10:10:2
                u = col.view("<u4")[:, 0]
                v = np.stack([(u & 1023), (u >> 10) & 1023, (u >> 20) & 1023], 1) / 1023.0 * 2 - 1
            elif t == 20:                     # 2 x snorm16, range +-16, V flipped
                v = col.view("<i2") / 32768.0 * 16
                v = np.stack([v[:, 0], 1 - v[:, 1]], 1)
            elif t == 21:                     # 4 x snorm16 (+-16); first two = UV (unverified)
                v = col.view("<i2") / 32768.0 * 16
                v = np.stack([v[:, 0], 1 - v[:, 1]], 1)
            elif t == 27 and at.name == "SkinWeights":   # 8 x u8 weights (8-influence layout)
                v = col
            elif t in (26, 27):               # 8 / 4 x u16 palette indices
                v = col.view("<u2")
            elif t in (4, 8):                 # RGBA8 / ubyte4 weights
                v = col
            else:
                v = col
            out[at.name] = v
        return out

    @staticmethod
    def weights(D: Dict[str, np.ndarray], n: int) -> np.ndarray:
        """Normalised (n, k) float weights (k = 4 or 8, from u8 data); rigid if absent."""
        if "SkinWeights" not in D:
            k = D["SkinIndices"].shape[1] if "SkinIndices" in D else 4
            w = np.zeros((n, k), np.float32); w[:, 0] = 1
            return w
        w = D["SkinWeights"].astype(np.float32)
        s = w.sum(1, keepdims=True)
        first = np.zeros(w.shape[1], np.float32); first[0] = 1
        return np.where(s > 0, w / np.maximum(s, 1e-9), first)

    def skin(self, mi: int, D: Optional[Dict[str, np.ndarray]] = None):
        """(joints, weights) for mesh mi: joints are bone indices (palette resolved), (n, k)."""
        m = self.meshes[mi]
        D = D if D is not None else self.decode(mi)
        if "SkinIndices" not in D or not m.bone_palette:
            return None, None
        si = D["SkinIndices"].astype(np.int64)
        pal = np.asarray(m.bone_palette, np.int64)
        w = self.weights(D, len(si))
        k = min(si.shape[1], w.shape[1])
        si, w = si[:, :k], w[:, :k]
        si = np.where(w > 0, si, si[:, :1])            # unused slots may hold any index
        if si.max() >= len(pal):
            raise ValueError(f"mesh {mi}: skin index {si.max()} outside palette of {len(pal)}")
        return pal[si], w

    def lod_band(self, level: int):
        """(near, far) camera distance in cm for part LOD value ``level`` (= LOD table entry
        level-1: floats 5 and 6; 7/8 are the same band with fade margins).  Verified on Black
        Widow bodies: the main ladder is 0-258, 208-..., and single pieces carry their own bands
        (e.g. 1400 cm - forever).  Level 0 or out of range = None."""
        if not 1 <= level <= len(self.lods):
            return None
        f = struct.unpack_from("<18f", self.lods[level - 1], 0)
        return float(f[5]), float(f[6])

    def unknown_attributes(self) -> List[str]:
        return sorted({a.name for m in self.meshes for a in m.attrs if a.name.startswith("0x")}
                      | {f"type{a.type_id}" for m in self.meshes for a in m.attrs if a.type_id not in TYPE_SIZE})

    def summary(self) -> dict:
        return {
            "meshes": len(self.meshes),
            "parts": sum(len(m.parts) for m in self.meshes),
            "vertices": sum(m.num_vertices for m in self.meshes),
            "triangles": sum(len(m.indices) // m.per_prim * (2 if m.quads else 1) for m in self.meshes),
            "bones": len(self.bone_ids),
            "lod_levels": self.lod_levels,
            "index_bits": 32 if self.idx32 else 16,
            "attributes": sorted({f"{a.name}:t{a.type_id}" for m in self.meshes for a in m.attrs}),
            "blend_shape_meshes": [i for i, m in enumerate(self.meshes) if m.has_blend_shapes],
        }


@dataclass
class ModelHeader:
    res_id: int
    model_data_id: Optional[int]
    material_ids: List[int]            # index = material slot

    @classmethod
    def parse(cls, res_id: int, payload: bytes, ref_size: int) -> "ModelHeader":
        refs = parse_refs(payload, ref_size if ref_size >= 0 else None)
        data = [e.res_id for e in refs.externals_of(MODEL)]
        mats = [e.res_id for e in sorted(refs.externals_of(MATERIAL), key=lambda e: e.offset)]
        if not refs.valid:
            log.warning("model header %d: reference table did not validate", res_id)
        return cls(res_id, data[0] if data else None, mats)


@dataclass
class ModelBundle:
    nesh: Nesh
    data_id: int
    header: Optional[ModelHeader] = None

    def material_for_slot(self, slot: int) -> Optional[int]:
        if self.header and 0 <= slot < len(self.header.material_ids):
            return self.header.material_ids[slot]
        return None


def is_model_header(asset: LogicalAsset) -> bool:
    p = asset.parts[0]
    return p.sub_type == MODEL_HEADER_SUBTYPE or (p.sub_type < 0 and p.load()[:4] != NESH)


def load_model(asset: LogicalAsset, siblings: Optional[Dict[tuple, LogicalAsset]] = None) -> ModelBundle:
    """Model header or model data asset -> bundle (header resolved through ``siblings``)."""
    p = asset.parts[0]
    data = p.load()
    if data[:4] == NESH:
        header = None
        if siblings:
            for (rt, rid), a in siblings.items():
                if rt != MODEL or a is asset:
                    continue
                try:   # a header we cannot read only costs us the material names
                    if not is_model_header(a):
                        continue
                    h = ModelHeader.parse(rid, a.parts[0].load(), a.parts[0].ref_size)
                except Exception as e:
                    log.warning("model header %d unreadable (%s); exporting without material names", rid, e)
                    continue
                if h.model_data_id == asset.res_id:
                    header = h
                    break
        return ModelBundle(Nesh.parse(data), asset.res_id, header)
    h = ModelHeader.parse(asset.res_id, data, p.ref_size)
    if h.model_data_id is None:
        raise ValueError(f"model header {asset.res_id} has no model-data reference")
    target = (siblings or {}).get((MODEL, h.model_data_id))
    if target is None:
        raise FileNotFoundError(f"model data {h.model_data_id} (from header {asset.res_id}) not in this DRM")
    return ModelBundle(Nesh.parse(target.parts[0].load()), h.model_data_id, h)
