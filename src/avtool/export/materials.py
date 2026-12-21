"""Material export: JSON sidecar with passes, texture bindings (+format/role), constants."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from ..archive.assets import LogicalAsset
from ..formats.material import Material, guess_role, parse_material
from ..formats.texture import TextureHeader

log = logging.getLogger(__name__)
TEXTURE = 5


def texture_info(siblings: Optional[Dict[tuple, LogicalAsset]], tid: int) -> Optional[dict]:
    """Format/size/role of a texture in the same DRM (reads only its small chunk 0)."""
    a = (siblings or {}).get((TEXTURE, tid))
    if a is None:
        return None
    c0 = [p for p in a.parts if p.chunk == 0]
    if not c0:
        return None
    try:
        h = TextureHeader.parse(max(c0, key=lambda p: p.size).load())
    except Exception:
        return None
    return {"format": h.format_name, "width": h.width, "height": h.height, "mips": h.mips,
            "faces": h.faces, "role": guess_role(h.format_name, h.width),
            "file": f"../Texture/{tid}.png"}


def load_material(asset: LogicalAsset) -> Material:
    p = asset.parts[0]
    return parse_material(asset.res_id, p.load(), p.ref_size)


def material_texture_roles(m: Material, siblings) -> Dict[str, int]:
    """Best albedo / normal texture of a material: largest one of each role in its main pass."""
    best: Dict[str, tuple] = {}
    passes = sorted(m.passes, key=lambda p: -len(p.textures))
    for p in passes[:1]:
        for b in p.textures:
            if b.texture_id is None:
                continue
            info = texture_info(siblings, b.texture_id)
            if not info:
                continue
            area = info["width"] * info["height"]
            r = info["role"]
            if r in ("albedo", "normal") and area > best.get(r, (0, None))[0]:
                best[r] = (area, b.texture_id)
    return {r: tid for r, (_, tid) in best.items()}


def export_material(asset: LogicalAsset, out_dir: Path, siblings=None, **_ignored) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = load_material(asset)
    infos = {t: i for t in m.texture_ids if (i := texture_info(siblings, t))}
    d = m.to_dict(infos)
    d["owner"] = asset.owner
    d["best_textures"] = material_texture_roles(m, siblings)
    p = out_dir / f"{asset.res_id}.material.json"
    p.write_text(json.dumps(d, indent=1))
    return [p]
