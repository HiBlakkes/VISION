"""Preview generation (runs in worker threads; returns plain data, no widgets)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Optional

from ..archive.assets import LogicalAsset

MAX_PREVIEW = 512
TEXTURE, MATERIAL, MODEL = 5, 10, 12


@dataclass
class PreviewData:
    title: str
    text: str
    image: Optional[object] = None        # PIL.Image
    scene: Optional[object] = None        # gui.mesh3d.Scene (interactive 3D view)


def _hexdump(b: bytes, n: int = 512) -> str:
    out = []
    for i in range(0, min(len(b), n), 16):
        chunk = b[i:i + 16]
        out.append(f"{i:06X}  {chunk.hex(' '):<48}  {''.join(chr(c) if 32 <= c < 127 else '.' for c in chunk)}")
    return "\n".join(out)


def _texture(a: LogicalAsset) -> PreviewData:
    from ..formats.texture import parse_texture
    vs = parse_texture(a)
    v = vs[0]
    h = v.header
    k = 0
    while k + 1 < h.mips and max(v.mip_dims(k)) > MAX_PREVIEW:
        k += 1
    try:
        img = v.to_strip(k) if h.faces > 1 else v.to_image(k)
    except NotImplementedError as e:
        img = None
        note = f"\n(no preview decoder: {e})"
    else:
        note = ""
    lines = [f"Texture {a.res_id}  [{v.label}]", f"{h.width} x {h.height}  {h.format_name} (engine {h.fmt}, DXGI {h.dxgi})",
             f"mips {h.mips}  faces {h.faces}  kind {h.kind}  flags 0x{h.flags:02X}",
             f"variants: {', '.join(f'{x.label} {x.header.width}x{x.header.height}' for x in vs)}",
             f"preview: mip {k} ({v.mip_dims(k)[0]}x{v.mip_dims(k)[1]})", "", a.describe()]
    return PreviewData(f"Texture {a.res_id}", "\n".join(lines) + note, img)





def _model(a: LogicalAsset, siblings: Dict[tuple, LogicalAsset], resolver=None) -> PreviewData:
    from ..formats.model import load_model
    b = load_model(a, siblings)
    s = b.nesh.summary()
    lines = [f"Model data {b.data_id}" + (f"  (header {b.header.res_id})" if b.header else ""),
             f"meshes {s['meshes']}  parts {s['parts']}  vertices {s['vertices']:,}  triangles {s['triangles']:,}",
             f"LOD levels {s['lod_levels']}  bones {s['bones']}  {s['index_bits']}-bit indices",
             f"attributes: {', '.join(s['attributes'])}"]
    if b.header:
        lines.append(f"material slots: {b.header.material_ids}")
    if s["blend_shape_meshes"]:
        lines.append(f"blend-shape meshes: {s['blend_shape_meshes']}")
    if resolver is not None and b.nesh.bone_ids:
        try:
            sk, info = resolver.for_model(b.nesh, a.owner)
            if sk is not None:
                f = info["fit"]
                lines.append(f"skeleton: {sk.n} bones from {sk.source}; vertex fit median {f['median_cm']:.1f} cm"
                             + (f"; {info['placeholder_bones']} placeholder joints" if info.get("placeholder_bones") else ""))
            else:
                lines.append(f"skeleton: none found ({info.get('reason')})")
        except Exception as e:
            lines.append(f"skeleton lookup failed: {e}")
    scene = None
    if b.nesh.meshes:
        from . import mesh3d
        try:
            scene = mesh3d.scene_from_nesh(b.nesh)
        except Exception as e:                    # a broken mesh must not lose the whole preview
            lines.append(f"3D preview failed: {type(e).__name__}: {e}")
        if scene is not None:
            lines.append(f"3D: {scene.meshes} mesh(es), {scene.parts} part(s), "
                         f"{len(scene.tris):,} triangles --- each mesh at its own highest LOD, "
                         f"level-0 parts always, shadow LODs skipped (model has LODs {scene.lod_note})")
            lines.append("drag rotate | wheel zoom | right-drag pan | double-click reset")
    return PreviewData(f"Model {b.data_id}", "\n".join(lines), None, scene)


def _material(a: LogicalAsset, siblings) -> PreviewData:
    from ..export.materials import load_material, material_texture_roles, texture_info
    m = load_material(a)
    infos = {t: i for t in m.texture_ids if (i := texture_info(siblings, t))}
    d = m.to_dict(infos)
    d["best_textures"] = material_texture_roles(m, siblings)
    return PreviewData(f"Material {a.res_id}", json.dumps(d, indent=1)[:20000])


def build_preview(a: LogicalAsset, siblings: Dict[tuple, LogicalAsset], resolver=None, worker=None) -> PreviewData:
    try:
        if a.res_type == TEXTURE and not a.label.lower().endswith((".dds", ".bin")):
            return _texture(a)
        if a.res_type == MODEL:
            return _model(a, siblings, resolver)
        if a.res_type == MATERIAL:
            return _material(a, siblings)
        if a.label.lower().endswith(".dds"):
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(a.parts[0].load()))
            img.thumbnail((MAX_PREVIEW, MAX_PREVIEW))
            return PreviewData(a.label, f"{a.label}\n{img.size[0]}x{img.size[1]} DDS", img)
    except Exception as e:  # fall back to a hex view when the bytes are readable at all
        msg = f"{a.describe()}\n\npreview failed: {type(e).__name__}: {e}"
        try:
            msg += "\n\n" + _hexdump(a.parts[0].load())
        except Exception:
            msg += "\n(the payload itself could not be read; see Sources below)\n\n" + \
                   "\n".join(p.source for p in a.parts)
        return PreviewData(a.key, msg)
    data = a.parts[0].load()
    return PreviewData(a.label or a.key, f"{a.describe()}\n{len(data):,} bytes\n\n{_hexdump(data)}")
