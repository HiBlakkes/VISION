"""Batch export shared by the CLI and the GUI (progress + cancel aware)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from ..archive.assets import LogicalAsset
from . import export_asset

log = logging.getLogger(__name__)
TEXTURE = 5


@dataclass
class ExportOptions:
    formats: List[str] = field(default_factory=lambda: ["raw", "dds", "png", "glb", "obj", "json"])
    types: Optional[set] = None          # lower-case type names, None = all
    ids: Optional[set] = None
    lods: str = "all"
    noesis: Optional[str] = None
    all_variants: bool = True
    png_level: int = 1
    skeleton_for: Optional[Callable] = None   # (nesh, drm_name) -> (Skeleton | None, info)
    joint_names: str = "global"               # 'global' (g<global id>) or 'local' (bone_NNN)
    anim_glb: bool = False                    # also convert animations to skeleton + motion GLB
    resolver: Optional[object] = None         # SkeletonResolver, for clips whose DRM has no skeleton
    bone_script: bool = False                 # put the Blender "point bones at children" script beside GLBs
    include_shadow: bool = False              # also export shadow-pass parts (flagged in primitive extras)


@dataclass
class ExportReport:
    ok: int = 0
    failed: int = 0
    files: int = 0
    errors: List[str] = field(default_factory=list)

    def add(self, other: "ExportReport") -> None:
        self.ok += other.ok; self.failed += other.failed; self.files += other.files
        self.errors += other.errors


def export_assets(assets: List[LogicalAsset], out_dir: Path, opt: ExportOptions,
                  progress: Optional[Callable[[int, int, str], None]] = None,
                  cancelled: Optional[Callable[[], bool]] = None,
                  selection: Optional[List[LogicalAsset]] = None) -> ExportReport:
    """Export ``assets`` (or just ``selection`` of them; the rest still resolve references)."""
    rep = ExportReport()
    siblings = {(a.res_type, a.res_id): a for a in assets if not a.label}
    pool = selection if selection is not None else assets
    todo = [a for a in pool
            if (not opt.types or a.type_name.lower() in opt.types) and (not opt.ids or a.res_id in opt.ids)]
    todo = _drop_duplicate_model_data(todo)
    skel_cache: list = []                     # the DRM's skeletons, parsed once
    for k, a in enumerate(todo):
        if cancelled and cancelled():
            rep.errors.append("cancelled")
            break
        if progress:
            progress(k, len(todo), a.key)
        written, err = export_asset(a, out_dir, opt.formats, siblings=siblings, lods=opt.lods,
                                    noesis=opt.noesis, all_variants=opt.all_variants,
                                    png_level=opt.png_level, skeleton_for=opt.skeleton_for,
                                    joint_names=opt.joint_names, include_shadow=opt.include_shadow,
                                    anim_glb=opt.anim_glb, assets=assets, resolver=opt.resolver,
                                    skel_cache=skel_cache)
        rep.files += len(written)
        if opt.bone_script and any(str(w).lower().endswith(".glb") for w in written):
            rep.files += _add_bone_script(Path(out_dir))
        if err:
            rep.failed += 1
            rep.errors.append(f"{a.owner} {a.key}: {err}")
        else:
            rep.ok += 1
        if a.res_type == TEXTURE:
            for p in a.parts:
                p.drop()                 # textures are big; keep memory flat
    if progress:
        progress(len(todo), len(todo), "done")
    return rep


BONE_SCRIPT = "vision_connect_bones.py"


def _add_bone_script(out_dir: Path) -> int:
    """Copy the Blender script into the export folder (once); returns the number of files added."""
    from ..core import paths
    dst = out_dir / BONE_SCRIPT
    if dst.exists():
        return 0
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((paths.package_dir() / "data" / BONE_SCRIPT).read_bytes())
    except OSError as e:
        log.warning("could not write %s: %s", dst, e)
        return 0
    return 1


def _drop_duplicate_model_data(todo: List[LogicalAsset]) -> List[LogicalAsset]:
    """A model header and its model data produce the same .glb; export it once (via the header)."""
    from ..formats.model import MODEL, ModelHeader, is_model_header
    covered = set()
    for a in todo:
        if a.res_type == MODEL:
            try:
                if is_model_header(a):
                    h = ModelHeader.parse(a.res_id, a.parts[0].load(), a.parts[0].ref_size)
                    if h.model_data_id is not None:
                        covered.add(h.model_data_id)
            except Exception:
                pass
    return [a for a in todo if not (a.res_type == MODEL and a.res_id in covered and not a.label
                                    and a.parts[0].sub_type != 26)]


MAX_PATH = 240          # Windows stops at 260; keep a margin
RESERVE = 72            # deepest name inside: raw/<Type>/<id>_chunkN_subXX.<ext> + its .json sidecar


def drm_out_dir(root: Path, drm_name: str) -> Path:
    """``<root>/<DRM file name>``, shortened when the name would push what is exported inside it past
    Windows' 260-character path limit (a StreamLayers DRM is named ~150 characters before the
    extension, and its animations/sounds then fail with WinError 206).  The full DRM name stays in
    every sidecar's ``owner``."""
    root = Path(root)
    name = str(drm_name).replace("/", "\\").split("\\")[-1]
    if name.lower().endswith(".drm"):
        name = name[:-4]
    try:
        room = MAX_PATH - len(str(root.resolve())) - RESERVE
    except OSError:
        room = len(name)
    if len(name) > room >= 24:
        import zlib
        name = f"{name[:room - 8]}~{zlib.crc32(name.encode('utf-8')) & 0xFFFFFF:06x}"
    return root / name
