"""Texture import: an image (PNG/TGA/...) or DDS -> replacement chunks for a vanilla texture.

The replacement keeps the vanilla texture's format, size, mip count, header, mip-offset table,
optional extra block and chunk split (formats/texture.py):

    full chain = chunks k>0 in descending k + chunk-0 tail (the last c0_bytes of chunk 0)

so only pixel bytes change.  ``split_chain(vanilla, vanilla.chain)`` reproduces every vanilla
chunk byte for byte (checked before every build).

Encoding: etcpak (BC1/BC3/BC4/BC5/BC7; RGBA input, BC4 reads R, BC5 reads RG), plain formats
directly.  BC6H (HDR) is not supported.  sRGB variants hold the same bits as UNORM; the image is
treated as already being in the texture's colour space (an exported PNG re-imports unchanged).
"""
from __future__ import annotations

import os
import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..formats.texture import (DXGI_BLOCK, DXGI_PLAIN, HEADER, TextureVariant, mip_bytes, parse_texture)

log = logging.getLogger(__name__)

BC1, BC3, BC4, BC5, BC7 = "BC1", "BC3", "BC4", "BC5", "BC7"


class TextureImportError(ValueError):
    pass


def _family(dxgi: int) -> str:
    if dxgi in DXGI_BLOCK:
        return DXGI_BLOCK[dxgi][0].split("_")[0]
    if dxgi in DXGI_PLAIN:
        return DXGI_PLAIN[dxgi][0]
    raise TextureImportError(f"DXGI format {dxgi} not supported")


_ETCPAK = None


def _etcpak():
    """The block-compression encoder; installed on first use if missing (pip, same Python)."""
    global _ETCPAK
    if _ETCPAK is not None:
        return _ETCPAK
    try:
        import etcpak
    except ImportError:
        import subprocess, sys, logging
        if getattr(sys, "frozen", False):
            raise TextureImportError("this avtool build is missing its texture encoder (etcpak); "
                                     "download the build again")
        logging.getLogger(__name__).warning("installing the texture encoder (pip install etcpak)...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "etcpak"], capture_output=True, text=True)
        try:
            import importlib
            importlib.invalidate_caches()
            import etcpak
        except ImportError:
            raise TextureImportError(
                "the texture encoder 'etcpak' is not installed and installing it failed. Run this once in a "
                f"command prompt, then build again:\n    \"{sys.executable}\" -m pip install etcpak\n"
                + (r.stderr or r.stdout)[-400:])
    _ETCPAK = etcpak
    return etcpak


def encode_mip(rgba: np.ndarray, dxgi: int) -> bytes:
    """One mip (h, w, 4) uint8 -> bytes in ``dxgi``."""
    h, w = rgba.shape[:2]
    fam = _family(dxgi)
    if dxgi in DXGI_PLAIN:
        if fam == "R8":
            return rgba[..., 0].tobytes()
        if fam == "R8G8":
            return rgba[..., :2].tobytes()
        if fam.startswith("B8G8R8A8"):
            return rgba[..., [2, 1, 0, 3]].tobytes()
        if fam.startswith("R8G8B8A8"):
            return rgba.tobytes()
        raise TextureImportError(f"no encoder for {fam}")
    etcpak = _etcpak()
    bw, bh = max((w + 3) // 4, 1) * 4, max((h + 3) // 4, 1) * 4
    if (bw, bh) != (w, h):                       # tiny mips: pad by edge repeat to whole blocks
        rgba = np.pad(rgba, ((0, bh - h), (0, bw - w), (0, 0)), mode="edge")
    data = np.ascontiguousarray(rgba).tobytes()
    fn = {BC1: etcpak.compress_bc1, BC3: etcpak.compress_bc3, BC4: etcpak.compress_bc4,
          BC5: etcpak.compress_bc5, BC7: etcpak.compress_bc7}.get(fam)
    if fn is None:
        raise TextureImportError(f"no encoder for {fam} (BC2/BC6H are not supported)")
    out = fn(data, bw, bh)
    if len(out) != mip_bytes(dxgi, w, h):
        raise TextureImportError(f"encoder returned {len(out)} B for {w}x{h} {fam}, expected {mip_bytes(dxgi, w, h)}")
    return out


def mip_chain(img, mips: int, size: Tuple[int, int]) -> List[np.ndarray]:
    """RGBA arrays for every mip (Lanczos downsampling from the full-size image)."""
    from PIL import Image
    w, h = size
    base = img.convert("RGBA")
    if base.size != (w, h):
        log.warning("image is %dx%d, the texture is %dx%d: resized", *base.size, w, h)
        base = base.resize((w, h), Image.LANCZOS)
    out = []
    for k in range(mips):
        mw, mh = max(w >> k, 1), max(h >> k, 1)
        im = base if k == 0 else base.resize((mw, mh), Image.LANCZOS)
        out.append(np.asarray(im, np.uint8))
    return out


def encode_chain(img, v: TextureVariant) -> bytes:
    h = v.header
    if h.faces != 1:
        raise TextureImportError("cube maps are not supported yet")
    return b"".join(encode_mip(a, h.dxgi) for a in mip_chain(img, h.mips, (h.width, h.height)))


def chain_from_dds(data: bytes, v: TextureVariant) -> bytes:
    """Mip chain of a DDS whose format, size and mip count match the vanilla texture."""
    if data[:4] != b"DDS ":
        raise TextureImportError("not a DDS file")
    hh, ww, mips = struct.unpack_from("<I I", data, 12) + (struct.unpack_from("<I", data, 28)[0],)
    fourcc = data[84:88]
    h = v.header
    if fourcc == b"DX10":
        dxgi = struct.unpack_from("<I", data, 128)[0]
        start = 148
    else:
        dxgi = {b"DXT1": 71, b"DXT5": 77, b"ATI1": 80, b"BC4U": 80, b"ATI2": 83, b"BC5U": 83}.get(fourcc)
        start = 128
    same = lambda a, b: _family(a) == _family(b) if a in DXGI_BLOCK or a in DXGI_PLAIN else False
    if dxgi is None or not same(dxgi, h.dxgi):
        raise TextureImportError(f"DDS format {dxgi} does not match the texture ({h.format_name}); "
                                 f"pass a PNG to re-encode, or save the DDS as {h.format_name}")
    if (ww, hh) != (h.width, h.height) or max(mips, 1) != h.mips:
        raise TextureImportError(f"DDS is {ww}x{hh} with {mips} mips; the texture is {h.width}x{h.height} "
                                 f"with {h.mips} mips")
    chain = data[start:start + h.total]
    if len(chain) != h.total:
        raise TextureImportError("DDS is shorter than its mip chain")
    return chain


def split_chain(v: TextureVariant, chain: bytes, vanilla_chunks: Dict[int, bytes]) -> Dict[int, bytes]:
    """New chunk payloads: same split as vanilla; chunk 0 keeps its header/offsets/extra."""
    if len(chain) != v.header.total:
        raise TextureImportError(f"chain {len(chain)} B != texture total {v.header.total} B")
    out: Dict[int, bytes] = {}
    pos = 0
    for k in sorted((k for k in vanilla_chunks if k > 0), reverse=True):
        n = len(vanilla_chunks[k])
        out[k] = chain[pos:pos + n]
        pos += n
    c0 = vanilla_chunks[0]
    tail = v.header.c0_bytes
    if pos + tail != len(chain):
        raise TextureImportError("chunk split does not cover the chain")
    out[0] = c0[:len(c0) - tail] + chain[pos:] if tail else c0
    return out


@dataclass
class TexturePlan:
    res_id: int
    chunks: Dict[int, bytes]           # chunk -> payload
    info: str


def plan_texture(asset, image_path: Path) -> TexturePlan:
    """Replacement chunks for texture ``asset`` from an image or DDS file.
    Supports native custom/upgraded resolutions (e.g. 4096x4096 on a 2048x2048 slot)
    by rebuilding Chunk 0 header, mip offset table, and streaming chunks.
    """
    variants = parse_texture(asset)
    if len(variants) != 1:
        raise TextureImportError(f"texture {asset.res_id} has {len(variants)} separate variants (main + ultra "
                                 f"copies); not supported yet")
    v = variants[0]
    vanilla = {p.chunk: p.load() for p in asset.parts}
    if split_chain(v, v.chain, vanilla) != vanilla:
        raise TextureImportError(f"texture {asset.res_id}: re-splitting the vanilla chain does not reproduce its "
                                 f"chunks; layout not understood, refusing")
    p = Path(image_path)
    raw = p.read_bytes()
    h = v.header
    
    # Check if custom resolution is requested (e.g. 4K image on a 2K template)
    if raw[:4] != b"DDS ":
        from PIL import Image
        im = Image.open(p)
        iw, ih = im.size
        # A different size than the template rebuilds the streaming chunks; that path is not verified in game and a
        # build using it froze Spider-Man's outfit at load (2026-11-21).  Fit the image to the template's size
        # instead, unless AVTOOL_NATIVE_TEXTURE_SIZE=1 asks for the experimental native-size path.
        if (iw, ih) != (h.width, h.height) and os.environ.get("AVTOOL_NATIVE_TEXTURE_SIZE") != "1":
            import tempfile
            log.warning("texture %d: %s is %dx%d; resized to the template's %dx%d (a different size can freeze the "
                        "game while loading). Pick a 'like' texture of the size you want for full detail.",
                        asset.res_id, p.name, iw, ih, h.width, h.height)
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            im.convert("RGBA").resize((h.width, h.height), Image.LANCZOS).save(tmp)
            p = Path(tmp)
            raw = p.read_bytes()
            im = Image.open(p)
            iw, ih = im.size
        # If user provides a different resolution (e.g. 4096x4096), encode at native resolution
        if (iw, ih) != (h.width, h.height):
            # Snap to power of 2 if needed
            is_pow2 = (iw & (iw - 1) == 0) and (ih & (ih - 1) == 0)
            if not is_pow2:
                tw = 2 ** int(round(np.log2(iw)))
                th = 2 ** int(round(np.log2(ih)))
                log.info("resizing %dx%d image to nearest power of 2: %dx%d", iw, ih, tw, th)
                iw, ih = tw, th
                im = im.resize((iw, ih), Image.LANCZOS)
            
            mips = int(np.floor(np.log2(max(iw, ih)))) + 1
            log.info("encoding texture %d at native resolution %dx%d (%d mips) from %s",
                     asset.res_id, iw, ih, mips, p.name)
            
            base = im.convert("RGBA")
            chain_parts = []
            mip_lens = []
            for k in range(mips):
                mw, mh = max(iw >> k, 1), max(ih >> k, 1)
                m_img = base if k == 0 else base.resize((mw, mh), Image.LANCZOS)
                encoded = encode_mip(np.asarray(m_img, np.uint8), h.dxgi)
                chain_parts.append(encoded)
                mip_lens.append(len(encoded))
            
            total = sum(mip_lens)
            k_chunks = sorted([k for k in vanilla if k > 0], reverse=True)
            num_k = len(k_chunks)
            
            chunks = {}
            if num_k > 0:
                for idx, chunk_id in enumerate(k_chunks):
                    chunks[chunk_id] = chain_parts[idx]
                c0_mips_data = b"".join(chain_parts[num_k:])
            else:
                c0_mips_data = b"".join(chain_parts)
            
            c0_bytes = len(c0_mips_data)
            offsets = [0]
            for i in range(mips - 1):
                offsets.append(offsets[-1] + mip_lens[i])
            
            hdr_bytes = HEADER.pack(0xC1CD, h.kind, h.flags, h.fmt, total, c0_bytes,
                                    h.u10, h.u12, mips, h.dimension, h.u16,
                                    iw, ih, h.depth, h.u1e)
            extra = getattr(v, "extra", b"")
            chunks[0] = hdr_bytes + struct.pack(f"<{mips}I", *offsets) + extra + c0_mips_data
            
            return TexturePlan(asset.res_id, chunks,
                               f"texture {asset.res_id}: {iw}x{ih} {h.format_name}, {mips} mips, "
                               f"{len(chunks)} chunks (native {iw}x{ih} encoded from {p.name})")

    if raw[:4] == b"DDS ":
        chain = chain_from_dds(raw, v)
        how = "DDS copied"
    else:
        from PIL import Image
        chain = encode_chain(Image.open(p), v)
        how = "encoded"
    return TexturePlan(asset.res_id, split_chain(v, chain, vanilla),
                       f"texture {asset.res_id}: {h.width}x{h.height} {h.format_name}, {h.mips} mips, "
                       f"{len(vanilla)} chunks ({how} from {p.name})")
