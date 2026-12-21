"""Outfit icons: the images on wardrobe cards.

Every outfit points at two UI images (outfit record +0x68/+0x90, colourway +0x38/+0x60, catalog
node +0x50/+0x78 and +0xE0/+0x108), each as a resource path plus the id of a tiny DTP 8 bytes before
the pointer:
  square  scaleform\\sharedtextures\\Appearance\\Iron_Man\\IronMan_Outfit35_V1          256x256 BC3
  tall    scaleform\\sharedtextures\\Appearance\\Iron_Man\\256x512\\MP_IronMan_Outfit35_V1  256x512 BC3
The path names the image DRM ``pcx64-w\\Design\\Image Resources\\<path>.drm``, which holds the
texture and a DTP whose only content is a reference (reloc slot 3) to that texture.

A new outfit gets its own copies of those two DRMs (new names, new texture and DTP ids) so the base
outfit keeps its icon.
"""
from __future__ import annotations

import copy
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..formats.dtp import DTP
from . import api, custom, modbuild, texture_import

IMAGE_ROOT = "pcx64-w\\Design\\Image Resources\\"
DTP_BASE = 3980000


def drm_of(path: str) -> str:
    return IMAGE_ROOT + path


def image_slots(d, start: int, size: int) -> List[Tuple[int, str]]:
    """(pointer location, image path) of the UI images a record points at."""
    out = []
    P = d.ptrs if hasattr(d, "ptrs") else d.s0
    for o in sorted(P):
        if start <= o < start + size:
            s = d.cstr(P[o])
            if s and s.lower().startswith("scaleform\\"):
                out.append((o, s))
    return out


def square_and_tall(paths: List[str]) -> Tuple[Optional[str], Optional[str]]:
    sq = next((p for p in paths if "\\256x512\\" not in p.lower() and "mp_" not in p.lower().split("\\")[-1]), None)
    tall = next((p for p in paths if "\\256x512\\" in p.lower()), None)
    return sq, tall


def load_image_drm(fs, path: str):
    """(entry, manifest, texture asset, dtp asset) of an image DRM."""
    e = api.active_entry(fs, drm_of(path))
    m = fs.manifest(e)
    A = list(fs.assets(m, e.name))
    tex = next(a for a in A if a.res_type == 5)
    dtp = next(a for a in A if a.res_type == 7)
    return e, m, tex, dtp


def export(fs, paths: List[str], out_dir: Path) -> List[Path]:
    """Save the images as PNG (named after the image)."""
    from ..formats.texture import parse_texture
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for p in dict.fromkeys(paths):
        try:
            _e, _m, tex, _d = load_image_drm(fs, p)
        except Exception:
            continue
        v = parse_texture(tex)[0]
        f = out_dir / (p.split("\\")[-1] + ".png")
        v.to_image(0).save(f)
        files.append(f)
    return files


def _fit(image: Path, w: int, h: int, out: Path) -> Path:
    """Scale to cover w x h and crop the middle (like the game's own portrait cards)."""
    from PIL import Image
    im = Image.open(image).convert("RGBA")
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    im.crop((x, y, x + w, y + h)).save(out)
    return out


def new_image_drm(fs, base_path: str, new_path: str, image: Path, tex_id: int, dtp_id: int,
                  work: Path, label: str) -> modbuild.Override:
    """A copy of ``base_path``'s image DRM named ``new_path``: its texture (new id) from ``image``,
    its DTP (new id) pointing at that texture."""
    e, m, tex, dtp = load_image_drm(fs, base_path)
    m = copy.deepcopy(m)
    from ..formats.texture import parse_texture
    hdr = parse_texture(tex)[0].header
    work.mkdir(parents=True, exist_ok=True)
    fitted = _fit(image, hdr.width, hdr.height, work / f"{label}_{hdr.width}x{hdr.height}.png")
    plan = texture_import.plan_texture(tex, fitted)
    reps = []
    for i, l in zip(m.ids, m.locs):
        if (i.res_type, i.res_id) == (5, tex.res_id):
            chunk = l.chunk
            custom.retag(i, l, 5, tex_id)
            reps.append(modbuild.Replacement(5, tex_id, plan.chunks[chunk], chunk, f"icon ({image.name})"))
    d = DTP(dtp.parts[0].load())
    d.slots[3] = [(p, tex_id if v == tex.res_id else v) for p, v in d.slots[3]]
    for i, l in zip(m.ids, m.locs):
        if (i.res_type, i.res_id) == (7, dtp.res_id):
            custom.retag(i, l, 7, dtp_id)
    reps.append(modbuild.Replacement(7, dtp_id, d.serialize(), 0, "icon reference", ref_size=d.new_ref_size))
    return modbuild.Override(drm_of(new_path), m, reps)
