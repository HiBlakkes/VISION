"""Exporters.  ``export_asset`` dispatches on resource type and never raises:
it returns (written_paths, error_message_or_None) so batch jobs keep going."""
from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from ..archive.assets import LogicalAsset
from .raw import export_raw

log = logging.getLogger(__name__)

TEXTURE, MATERIAL, MODEL = 5, 10, 12
DEFAULT_FORMATS = ("raw", "dds", "png", "glb", "obj", "json")


def export_asset(asset: LogicalAsset, out_dir: Path, formats: Iterable[str] = DEFAULT_FORMATS,
                 **opts) -> Tuple[List[Path], Optional[str]]:
    formats = {f.lower() for f in formats}
    written: List[Path] = []
    try:
        if "raw" in formats:
            written += export_raw(asset, out_dir / "raw" / asset.type_name)
        conv = out_dir / asset.type_name
        anim_glb, assets, resolver, skel_cache = (opts.pop("anim_glb", False), opts.pop("assets", ()),
                                                  opts.pop("resolver", None), opts.pop("skel_cache", None))
        if asset.res_type == TEXTURE and formats & {"dds", "png", "tga"}:
            from .textures import export_texture
            written += export_texture(asset, conv, formats, **{k: v for k, v in opts.items()
                                                               if k in ("all_variants", "normal_z", "png_level")})
        elif asset.res_type == MODEL and formats & {"glb", "gltf", "obj", "fbx"}:
            try:
                from .models import export_model
            except ImportError:
                export_model = None
            if export_model:
                written += export_model(asset, conv, formats, **opts)
        elif asset.res_type == MATERIAL and "json" in formats:
            try:
                from .materials import export_material
            except ImportError:
                export_material = None
            if export_material:
                written += export_material(asset, conv, **opts)
        elif asset.res_type == 2 and anim_glb and asset.parts:
            from ..formats import animclip
            from .animation import find_skeleton, write_clip_glb
            clip = animclip.decode(asset.parts[0].load())
            skel = find_skeleton(clip.bones, assets, resolver, asset.owner, skel_cache)
            if skel is None:
                raise ValueError("no skeleton found for this animation")
            conv.mkdir(parents=True, exist_ok=True)
            out = conv / f"{asset.res_id}.glb"
            write_clip_glb(clip, skel, out, asset.res_id)
            written.append(out)
        elif (asset.res_type == 7 and formats & {"glb", "gltf"} and asset.parts
              and asset.parts[0].sub_type == 105):
            from ..formats.skeleton import parse_skeleton
            from .models import write_skeleton_glb
            p = asset.parts[0]
            conv = out_dir / "Skeleton"
            conv.mkdir(parents=True, exist_ok=True)
            out = conv / f"{asset.res_id}.glb"
            write_skeleton_glb(parse_skeleton(asset.res_id, p.load(), p.ref_size, asset.owner), out)
            written.append(out)
        return written, None
    except Exception as e:  # noqa: BLE001 - batch export must survive anything
        log.error("%s from %s: %s", asset.key, asset.owner, e)
        log.debug(traceback.format_exc())
        return written, f"{type(e).__name__}: {e}"
