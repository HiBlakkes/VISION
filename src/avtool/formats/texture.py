"""Texture resources (type 5).

Layout (verified on 10,000+ textures across base/update1/update2, 2026-10-19):

  chunk 0   0x28-byte header (HEADER below)
            u32[mips] mip offsets into the full chain -- only when total != chunk0_bytes
            optional extra block, 28 + 16*N bytes (N = its first u32), on ~5% of textures
            the small mips (tail of the chain) = the LAST c0_bytes of chunk 0
  chunk k>0 one large mip each; the highest chunk holds mip 0.  The top chunk is
            often in the ``ultra`` sub-archive (sub 0x10).

  full chain = chunks k>0 in descending k (main AND ultra) + chunk-0 tail
             (holds for 100 % of sampled multi-chunk textures)

  Some ids instead carry two complete single-chunk textures: one in the main
  set and a larger one in the ultra sub-archive.  Both are exposed as variants.

Header (0x28):
  0x00 u16 0xC1CD magic  0x02 u8 kind (0/3/7)  0x03 u8 flags   0x04 u32 engine format
  0x08 u32 total chain bytes               0x0C u32 chain bytes held in chunk 0
  0x10 u16 ?                               0x12 u16 ?
  0x14 u8  mip count                       0x15 u8 dimension: 1/4 = 2D, 3 = cube
  0x16 u16 ?                               0x18 u16 width  0x1A u16 height  0x1C u16 depth
  0x1E u16 ? (non-zero only on some cubemaps)

Engine format -> DXGI: DXGI = engine + 3.  Holds for every block format, 84
(BGRA8) and 91 (BC6H, confirmed by exact cubemap size).  61/49 are written as
R8/R8G8 UNORM (bit-identical to +3's SINT variants).  26/35/87 (4 B/px,
< 0.5 % of textures) follow +3 but are not visually verified.
"""
from __future__ import annotations

import io
import logging
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..archive.assets import LogicalAsset
from ..archive.drm import SUB_MAIN

log = logging.getLogger(__name__)

MAGIC = 0xC1CD
HEADER = struct.Struct("<HBBIIIHHBBHHHHH")   # first 0x20 bytes of the 0x28 header
HEADER_SIZE = 0x28
SUB_ULTRA = 0x10

DIM_CUBE = 3

# DXGI -> (name, bytes per 4x4 block) / (name, bytes per pixel)
DXGI_BLOCK = {71: ("BC1", 8), 72: ("BC1_SRGB", 8), 74: ("BC2", 16), 75: ("BC2_SRGB", 16),
              77: ("BC3", 16), 78: ("BC3_SRGB", 16), 80: ("BC4", 8), 81: ("BC4_SNORM", 8),
              83: ("BC5", 16), 84: ("BC5_SNORM", 16), 95: ("BC6H_UF16", 16), 96: ("BC6H_SF16", 16),
              97: ("BC7", 16), 98: ("BC7", 16), 99: ("BC7_SRGB", 16)}
DXGI_PLAIN = {61: ("R8", 1), 49: ("R8G8", 2), 87: ("B8G8R8A8", 4), 90: ("B8G8R8A8", 4),
              28: ("R8G8B8A8", 4), 29: ("R8G8B8A8_SRGB", 4), 38: ("R16G16", 4), 41: ("R32F", 4)}
# typeless / odd values the engine uses -> a concrete DXGI for DDS writers & decoders
DXGI_CONCRETE = {70: 71, 73: 74, 76: 77, 79: 80, 82: 83, 94: 95, 97: 98, 90: 87,
                 64: 61, 52: 49}   # 64/52 = R8/R8G8 SINT -> UNORM
UNVERIFIED_ENGINE_FORMATS = {26, 35, 87}
# Pillow's DDS reader has no sRGB block variants; the bits are identical to UNORM.
DECODE_AS = {72: 71, 75: 74, 78: 77, 99: 98}


def engine_to_dxgi(fmt: int) -> int:
    return DXGI_CONCRETE.get(fmt + 3, fmt + 3)


@dataclass
class TextureHeader:
    kind: int
    flags: int
    fmt: int
    total: int
    c0_bytes: int
    u10: int
    u12: int
    mips: int
    dimension: int
    u16: int
    width: int
    height: int
    depth: int
    u1e: int

    @classmethod
    def parse(cls, b: bytes) -> "TextureHeader":
        v = HEADER.unpack_from(b, 0)
        if v[0] != MAGIC:
            raise ValueError(f"not a texture resource (magic 0x{v[0]:04X})")
        return cls(*v[1:])

    @property
    def dxgi(self) -> int:
        return engine_to_dxgi(self.fmt)

    @property
    def faces(self) -> int:
        return 6 if self.dimension == DIM_CUBE else 1

    @property
    def format_name(self) -> str:
        d = self.dxgi
        return (DXGI_BLOCK.get(d) or DXGI_PLAIN.get(d) or (f"DXGI{d}",))[0]

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d.update(dxgi=self.dxgi, format=self.format_name, faces=self.faces,
                 format_verified=self.fmt not in UNVERIFIED_ENGINE_FORMATS)
        return d


def mip_bytes(dxgi: int, w: int, h: int) -> int:
    if dxgi in DXGI_BLOCK:
        return max((w + 3) // 4, 1) * max((h + 3) // 4, 1) * DXGI_BLOCK[dxgi][1]
    if dxgi in DXGI_PLAIN:
        return w * h * DXGI_PLAIN[dxgi][1]
    raise NotImplementedError(f"DXGI format {dxgi}")


@dataclass
class TextureVariant:
    """One complete texture: header + full mip chain (engine storage order)."""
    asset_id: int
    label: str                  # 'full', 'main', 'ultra'
    header: TextureHeader
    chain: bytes
    offsets: List[int]          # per-mip offsets as stored (mip0 first)
    chunk_sizes: Dict[int, int] = field(default_factory=dict)

    @property
    def size(self):
        return self.header.width, self.header.height

    def mip_dims(self, k: int):
        return max(self.header.width >> k, 1), max(self.header.height >> k, 1)

    # -- layout --------------------------------------------------------------
    def _mip_len(self, k: int) -> int:
        w, h = self.mip_dims(k)
        return mip_bytes(self.header.dxgi, w, h)

    def face_mip(self, face: int, k: int) -> bytes:
        """Bytes of (face, mip).  Cubes are stored mip-major (each mip = 6 faces),
        matching the one-mip-per-chunk streaming split."""
        h = self.header
        if h.faces == 1:
            start = self.offsets[k] if k < len(self.offsets) else sum(self._mip_len(i) for i in range(k))
            return self.chain[start:start + self._mip_len(k)]
        start = sum(self._mip_len(i) * h.faces for i in range(k)) + face * self._mip_len(k)
        return self.chain[start:start + self._mip_len(k)]

    def dds_payload(self) -> bytes:
        """Chain reordered to DDS order (face-major for cubes)."""
        h = self.header
        if h.faces == 1:
            return self.chain
        return b"".join(self.face_mip(f, k) for f in range(h.faces) for k in range(h.mips))

    # -- outputs ---------------------------------------------------------------
    def to_dds(self) -> bytes:
        h = self.header
        return dds_bytes(h.width, h.height, h.dxgi, self.dds_payload(), h.mips, cube=h.faces == 6)

    def to_image(self, k: int = 0, face: int = 0, normal_z: bool = True):
        """Decode one mip/face to a PIL image (Pillow decodes BC1-7 and plain formats)."""
        from PIL import Image
        h = self.header
        w, hh = self.mip_dims(k)
        data = self.face_mip(face, k)
        d = h.dxgi
        if d in DXGI_PLAIN:
            name = DXGI_PLAIN[d][0]
            if name == "R8":
                return Image.frombytes("L", (w, hh), data)
            if name == "R8G8":
                return _rg_to_image(data, w, hh, normal_z)
            if name.startswith("B8G8R8A8"):
                return Image.frombytes("RGBA", (w, hh), data, "raw", "BGRA")
            if name.startswith("R8G8B8A8"):
                return Image.frombytes("RGBA", (w, hh), data)
            raise NotImplementedError(f"no preview decoder for {name}")
        bw, bh = max((w + 3) // 4, 1) * 4, max((hh + 3) // 4, 1) * 4
        im = Image.open(io.BytesIO(dds_bytes(bw, bh, DECODE_AS.get(d, d), data)))
        im.load()
        if (bw, bh) != (w, hh):
            im = im.crop((0, 0, w, hh))
        if normal_z and DXGI_BLOCK[d][0].startswith("BC5"):
            im = _reconstruct_z(im)
        return im

    def to_strip(self, k: int = 0):
        """Cube faces side by side (+X -X +Y -Y +Z -Z)."""
        from PIL import Image
        faces = [self.to_image(k, f) for f in range(self.header.faces)]
        w, h = faces[0].size
        out = Image.new(faces[0].mode, (w * len(faces), h))
        for i, f in enumerate(faces):
            out.paste(f, (i * w, 0))
        return out

    def info(self) -> dict:
        extra = getattr(self, "extra", b"")
        return {"id": self.asset_id, "variant": self.label, **self.header.to_dict(),
                "chunk0_extra_block_bytes": len(extra),
                "chunks": {str(k): v for k, v in sorted(self.chunk_sizes.items())}}


def _rg_to_image(data: bytes, w: int, h: int, normal_z: bool):
    import numpy as np
    from PIL import Image
    a = np.frombuffer(data, np.uint8).reshape(h, w, 2)
    b = _z_from_xy(a[..., 0], a[..., 1]) if normal_z else np.zeros((h, w), np.uint8)
    return Image.fromarray(np.dstack([a[..., 0], a[..., 1], b]), "RGB")


def _z_from_xy(r, g):
    import numpy as np
    x = r.astype(np.float32) / 127.5 - 1
    y = g.astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    return np.clip((z + 1) * 127.5, 0, 255).astype(np.uint8)


def _reconstruct_z(im):
    import numpy as np
    from PIL import Image
    a = np.asarray(im.convert("RGB")).copy()
    a[..., 2] = _z_from_xy(a[..., 0], a[..., 1])
    return Image.fromarray(a, "RGB")


# ---------------------------------------------------------------------------
def parse_texture(asset: LogicalAsset) -> List[TextureVariant]:
    """All complete variants of a texture asset (best/largest first)."""
    c0_parts = [p for p in asset.parts if p.chunk == 0]
    if not c0_parts:
        raise ValueError(f"{asset.key}: no chunk 0 (header)")
    if len(c0_parts) > 1:                      # dual single-chunk variants (main + ultra)
        out = []
        for p in c0_parts:
            label = "ultra" if p.sub == SUB_ULTRA else ("main" if p.sub == SUB_MAIN else f"sub{p.sub:02X}")
            out.append(_assemble(asset.res_id, label, p.load(), {}))
        return sorted(out, key=lambda v: -v.header.width * v.header.height)
    big = {p.chunk: p.load() for p in asset.parts if p.chunk > 0}
    has_ultra = any(p.sub == SUB_ULTRA for p in asset.parts)
    return [_assemble(asset.res_id, "full" if has_ultra or big else "main", c0_parts[0].load(), big)]


def _assemble(rid: int, label: str, c0: bytes, big: Dict[int, bytes]) -> TextureVariant:
    """chunk 0 = header | [u32 offsets[mips] if multi-chunk] | [extra block] | small-mip chain.

    The small mips are always the LAST ``c0_bytes`` of chunk 0.  Some textures carry an extra
    block of 28 + 16*N bytes (N = its first u32) between the offset table and the chain."""
    hdr = TextureHeader.parse(c0)
    small = c0[len(c0) - hdr.c0_bytes:] if hdr.c0_bytes else b""
    if hdr.total == hdr.c0_bytes:
        offs, p = [], 0
        try:
            for k in range(hdr.mips):
                offs.append(p)
                p += mip_bytes(hdr.dxgi, max(hdr.width >> k, 1), max(hdr.height >> k, 1)) * hdr.faces
        except NotImplementedError:
            offs = [0]
        table_end = HEADER_SIZE
    else:
        offs = list(struct.unpack_from(f"<{hdr.mips}I", c0, HEADER_SIZE))
        table_end = HEADER_SIZE + 4 * hdr.mips
    extra = c0[table_end:len(c0) - hdr.c0_bytes]
    chain = b"".join(big[k] for k in sorted(big, reverse=True)) + small
    if len(chain) != hdr.total:
        raise ValueError(f"texture {rid}: chain {len(chain)} B != header total {hdr.total} B "
                         f"(missing chunks? have {sorted(big)})")
    sizes = {k: len(v) for k, v in big.items()}
    sizes[0] = len(c0)
    v = TextureVariant(rid, label, hdr, chain, offs, sizes)
    v.extra = extra
    return v


def is_texture(data: bytes) -> bool:
    return len(data) >= HEADER_SIZE and struct.unpack_from("<H", data)[0] == MAGIC


# ---------------------------------------------------------------------------
def dds_bytes(w: int, h: int, dxgi: int, data: bytes, mips: int = 1, cube: bool = False) -> bytes:
    """DDS with a DX10 header (exact DXGI format preserved)."""
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if mips > 1 else 0)
    caps = 0x1000 | (0x400008 if mips > 1 else 0) | (0x8 if cube else 0)
    caps2 = 0xFE00 if cube else 0
    linear = mip_bytes(dxgi, w, h) if (dxgi in DXGI_BLOCK or dxgi in DXGI_PLAIN) else len(data)
    hdr = b"DDS " + struct.pack("<7I", 124, DDSD, h, w, linear, 0, mips) + b"\0" * 44
    hdr += struct.pack("<2I4s5I", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr += struct.pack("<5I", caps, caps2, 0, 0, 0)
    hdr += struct.pack("<5I", dxgi, 3, 0x4 if cube else 0, 1, 0)   # TEXTURE2D, misc, arraySize
    return hdr + data
