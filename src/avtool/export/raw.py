"""Native export: every part of an asset byte-exact, plus a JSON sidecar."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from ..archive.assets import LogicalAsset
from ..archive.drm import RES_EXT, SUB_MAIN


def part_filename(asset: LogicalAsset, part, data: bytes) -> str:
    if asset.label:                                   # loose file from folder mode
        return asset.label
    ext = "mamodeldata" if data[:4] == b"Nesh" else RES_EXT.get(asset.res_type, f"type{asset.res_type}")
    return (f"{asset.res_id}" + (f"_chunk{part.chunk}" if part.chunk else "")
            + ("" if part.sub == SUB_MAIN else f"_sub{part.sub:02X}") + f".{ext}")


def export_raw(asset: LogicalAsset, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written, meta = [], []
    for p in asset.parts:
        data = p.load()
        f = out_dir / part_filename(asset, p, data)
        f.write_bytes(data)
        written.append(f)
        meta.append({"file": f.name, "chunk": p.chunk, "sub": p.sub, "sub_type": p.sub_type,
                     "bytes": len(data), "source": p.source})
    side = out_dir / f"{asset.label or asset.res_id}.{asset.type_name.lower()}.json"
    side.write_text(json.dumps({"type": asset.type_name, "id": asset.res_id, "owner": asset.owner,
                                "parts": meta}, indent=1))
    written.append(side)
    return written
