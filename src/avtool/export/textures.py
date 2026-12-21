"""Texture export: DDS (exact DXGI format, full mip chain, cubes) + PNG/TGA + JSON."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, List

from ..archive.assets import LogicalAsset
from ..formats.texture import parse_texture

log = logging.getLogger(__name__)
IMAGE_FORMATS = ("png", "tga")


def export_texture(asset: LogicalAsset, out_dir: Path, formats: Iterable[str] = ("dds", "png"),
                   all_variants: bool = True, normal_z: bool = True,
                   png_level: int = 1) -> List[Path]:
    """png_level: zlib level for PNG (1 = fast, ~3x quicker than Pillow's default 6)."""
    formats = {f.lower() for f in formats}
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = parse_texture(asset)
    if not all_variants:
        variants = variants[:1]
    written: List[Path] = []
    infos = []
    for n, v in enumerate(variants):
        stem = f"{asset.res_id}" + ("" if n == 0 else f"_{v.label}")
        if "dds" in formats:
            p = out_dir / f"{stem}.dds"
            p.write_bytes(v.to_dds())
            written.append(p)
        img_fmts = [f for f in IMAGE_FORMATS if f in formats]
        if img_fmts:
            try:
                im = v.to_strip() if v.header.faces > 1 else v.to_image(0, normal_z=normal_z)
                if "tga" in img_fmts and im.mode == "LA":
                    im = im.convert("RGBA")
                for f in img_fmts:
                    p = out_dir / f"{stem}.{f}"
                    im.save(p, compress_level=png_level) if f == "png" else im.save(p)
                    written.append(p)
            except NotImplementedError as e:
                log.warning("texture %d (%s): no image decoder, DDS only (%s)", asset.res_id,
                            v.header.format_name, e)
        info = v.info()
        info["files"] = [p.name for p in written if p.stem == stem]
        infos.append(info)
    if True:   # the sidecar is cheap and always written
        side = out_dir / f"{asset.res_id}.texture.json"
        side.write_text(json.dumps({"id": asset.res_id, "owner": asset.owner, "variants": infos}, indent=1))
        written.append(side)
    return written
