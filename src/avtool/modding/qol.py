"""QOL utilities for VISION: save snapshots, mod conflict detection, and no-repack dev mode.

Modeled after Avengers Workshop's saves.c, conflicts.c, and modpkg.c.
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set


def snapshot_saves(save_dir: str, backup_root: str) -> str:
    """Create a timestamped backup of the user's save folder before mod installation."""
    if not os.path.isdir(save_dir):
        raise FileNotFoundError(f"Save directory not found: {save_dir}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(backup_root, f"save_snapshot_{stamp}")
    shutil.copytree(save_dir, dest, dirs_exist_ok=True)
    return dest


def restore_saves(snapshot_dir: str, save_dir: str) -> None:
    """Restore a previously created save snapshot."""
    if not os.path.isdir(snapshot_dir):
        raise FileNotFoundError(f"Snapshot directory not found: {snapshot_dir}")
    shutil.copytree(snapshot_dir, save_dir, dirs_exist_ok=True)


@dataclass
class ModTouch:
    mod_name: str
    touched_ids: Set[str] = field(default_factory=set)


def detect_mod_conflicts(mods: Iterable[ModTouch]) -> Dict[str, List[str]]:
    """Return a map of asset_id -> [mod_names] for any asset touched by 2+ mods."""
    owners: Dict[str, List[str]] = {}
    for m in mods:
        for asset_id in m.touched_ids:
            owners.setdefault(asset_id, []).append(m.mod_name)
    return {aid: names for aid, names in owners.items() if len(names) > 1}


def write_dev_mod_ini(out_dir: str, mod_name: str, drm_rel_paths: Iterable[str]) -> str:
    """Generate a mod.ini with [add.package.*] for version.dll no-repack testing."""
    os.makedirs(out_dir, exist_ok=True)
    ini_path = os.path.join(out_dir, "mod.ini")
    lines = [
        "[mod]",
        f"name={mod_name}",
        "dev_mode=1",
        "",
        "[add.package]",
    ]
    for idx, rel in enumerate(drm_rel_paths):
        lines.append(f"pkg{idx}={rel}")
    with open(ini_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ini_path
