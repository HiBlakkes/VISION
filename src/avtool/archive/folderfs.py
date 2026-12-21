"""'Open already-unpacked folder' backend.

Recognised layouts (all seen in the game folder on 2026-10-19):

* **Dumper / packager folders**: ``<name>.drm/<Type>/<id>[_chunkN][_subXX].<ext>``
  (Extracted_*), including MA.DRM.Dumper's ``Texture/<id>.dds`` + ``*_mip_*.bin``.
* **vanilla-dump**: a flat folder with ``<name>.drm`` (manifest) next to
  ``<id>[_chunkN][_subXX].<ext>`` payloads.
* **CDCE.Unpacker**: ``<locale>/pcx64-w/*.drm`` manifests.  Those made from the
  broken ``Decrypted/`` parts (.001+) are garbage; when a GameFS is attached we
  detect that and read the same DRM from the game's tigers instead.
* **Loose files** (``.mamesh .maskl .mapcd .mamodeldata .matexture ...``).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import cdrm
from .assets import LogicalAsset, Part, group_parts
from .drm import Manifest, RES_TYPES, SUB_MAIN

log = logging.getLogger(__name__)

PAYLOAD_RE = re.compile(r"^(?:Resource_)?(\d+)(?:_chunk(\d+))?(?:_sub([0-9A-Fa-f]{2}))?\.(\w+)$")
EXT_TYPE = {
    "matexture": 5, "mapcd": 5, "dds": 5, "madtp": 7, "mashaderlib": 9, "mashader": 9,
    "mamaterial": 10, "material": 10, "mamodel": 12, "mamodeldata": 12, "mamesh": 12,
    "maskl": 12, "dtp": 7, "shader": 9, "drm": -1,
}
TYPE_BY_FOLDER = {v.lower(): k for k, v in RES_TYPES.items()}
TYPE_BY_FOLDER.update({"dtpdata": 7, "shader": 9, "rendermesh": 12})   # MA.DRM.Dumper folders
RAW_TYPE = 0   # unknown loose file
# bigfile.000.tiger, bigfile.update2.000.001.tiger, bigfile_ultra.003.tiger, bigfile.update1.000_english.000.tiger
VANILLA_TIGER_RE = re.compile(r"^bigfile(\.update\d+\.\d{3})?(_[a-z]+)?\.\d{3}\.tiger$", re.I)


@dataclass
class FolderNode:
    path: Path
    kind: str      # 'dir' | 'drm_dir' | 'drm_file' | 'file'

    @property
    def name(self) -> str:
        return self.path.name


def _read_file(p: Path) -> bytes:
    return cdrm.maybe_decompress(p.read_bytes())


class FolderFS:
    def __init__(self, root: str | Path, game=None):
        self.root = Path(root)
        self.game = game          # optional GameFS for manifest resolution / fallback

    # -- tree ----------------------------------------------------------------
    def children(self, path: Optional[Path] = None) -> List[FolderNode]:
        path = path or self.root
        out = []
        for p in sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if p.suffix.lower() in (".tiger", ".nfo"):
                continue                     # archives are opened with "Open game folder", not here
            if p.is_dir() and self._is_archive_copy_dir(p):
                log.info("skipping %s: it holds tiger archive copies (e.g. TigerDecrypt output)", p)
                continue
            if p.is_dir():
                out.append(FolderNode(p, "drm_dir" if p.suffix.lower() == ".drm" else "dir"))
            elif p.suffix.lower() == ".drm":
                out.append(FolderNode(p, "drm_file"))
            else:
                out.append(FolderNode(p, "file"))
        return out

    @staticmethod
    def _is_archive_copy_dir(p: Path) -> bool:
        r"""True for folders holding copies of the SHIPPED archives (e.g. TigerDecrypt's Decrypted\).
        Folders with built mod archives (bigfile._mod.*) are browsed normally."""
        try:
            return any(VANILLA_TIGER_RE.match(c.name) for c in p.iterdir())
        except OSError:
            return False

    # -- assets ----------------------------------------------------------------
    def assets(self, node: FolderNode) -> List[LogicalAsset]:
        if node.kind == "drm_dir":
            return self._assets_from_dir(node.path, recursive=True, owner=node.name)
        if node.kind == "drm_file":
            return self._assets_from_manifest_file(node.path)
        if node.kind == "file":
            return [self._loose(node.path)]
        return self._assets_from_dir(node.path, recursive=False, owner=node.name)

    def _part_for(self, p: Path, owner: str):
        m = PAYLOAD_RE.match(p.name)
        ext = p.suffix[1:].lower()
        folder_type = TYPE_BY_FOLDER.get(p.parent.name.lower())
        if not m:
            return None
        rid, chunk, sub, ext = int(m.group(1)), int(m.group(2) or 0), m.group(3), m.group(4).lower()
        rt = folder_type or EXT_TYPE.get(ext, RAW_TYPE)
        sub_type = 26 if ext == "mamodel" else -1
        part = Part(chunk, int(sub, 16) if sub else SUB_MAIN, sub_type, p.stat().st_size,
                    lambda p=p: _read_file(p), str(p))
        return rt, rid, owner, part

    def _assets_from_dir(self, d: Path, recursive: bool, owner: str) -> List[LogicalAsset]:
        files = sorted(d.rglob("*") if recursive else d.iterdir())
        items, loose = [], []
        for p in files:
            if not p.is_file() or p.suffix.lower() == ".drm":
                continue
            if p.stat().st_size == 0:
                log.warning("%s is empty (failed dump?); skipped", p)
                continue
            it = self._part_for(p, owner)
            if it:
                items.append(it)
            else:
                loose.append(self._loose(p))
        return group_parts(items) + loose

    def _loose(self, p: Path) -> LogicalAsset:
        ext = p.suffix[1:].lower()
        rt = EXT_TYPE.get(ext, RAW_TYPE)
        a = LogicalAsset(rt if rt >= 0 else RAW_TYPE, 0, str(p.parent), label=p.name)
        a.parts.append(Part(0, SUB_MAIN, 26 if ext == "mamodel" else -1, p.stat().st_size,
                            lambda p=p: _read_file(p), str(p)))
        return a

    def _assets_from_manifest_file(self, p: Path) -> List[LogicalAsset]:
        data = p.read_bytes()
        try:
            data = cdrm.maybe_decompress(data)
        except Exception as e:
            log.warning("%s: CDRM error %s", p, e)
        name = self._game_name(p)
        if Manifest.looks_like(data):
            m = Manifest.parse(data)
            local = self._assets_from_dir(p.parent, recursive=False, owner=p.name)
            if local and any(a.parts and PAYLOAD_RE.match(Path(a.parts[0].source).name) for a in local):
                return local                       # vanilla-dump layout: payloads next to the manifest
            if self.game is None:
                log.warning("%s: manifest only; attach the game folder to read its resources", p)
                return []
            return self.game.assets(m, name)
        # Not a manifest: encrypted / corrupt copy.  Fall back to the game's own copy.
        log.warning("%s is not a readable DRM manifest (starts %s)%s", p, data[:8].hex(),
                    "; reading it from the game archives instead" if self.game else "")
        if self.game is None:
            return []
        e = self.game.resolve(name)
        if e is None:
            log.error("%s not found in the game archives either", name)
            return []
        return self.game.assets(self.game.manifest(e), e.name)

    @staticmethod
    def _game_name(p: Path) -> str:
        parts = list(p.parts)
        low = [x.lower() for x in parts]
        if "pcx64-w" in low:
            return "\\".join(parts[low.index("pcx64-w"):])
        return "pcx64-w\\" + p.name
