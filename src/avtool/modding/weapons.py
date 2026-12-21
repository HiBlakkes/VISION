"""Custom shields and hammers: the ``new_weapons`` block of a shared mod and the catalogue VISION
publishes for the weapon selectors and Quick Switch (stage 1).

A pack declares designs in its record::

    "new_weapons": {"schema_version": 1, "entries": [{
        "key": "bucky_classic", "kind": "shield", "label": "Bucky Classic",
        "icon": "weapon_icons/bucky_classic.png",
        "routes": {"captain_america": {"part": "Shield", "held": {"path": "charactermesh__..."},
                                       "projectile": {"path": "charactermesh__..."}}}}]}

Apply resolves every path to its package id and writes ``mods/VISIONWeaponCatalogue/catalogue.json``.
Meshes without a row in the hero's weapon actors get one from ``weaponbuild`` (the ``avtool_weapons``
mod), so a pack only has to ship meshes, textures, an icon and the block above.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import struct
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Set, Tuple

from . import weaponbuild

log = logging.getLogger(__name__)

SCHEMA = 1
FOLDER = "VISIONWeaponCatalogue"
ICON_MAX_SIDE = 256                  # provisional limits, to be agreed with the selector developer
ICON_MAX_BYTES = 256 * 1024
FAMILIES = {"shield": ("captain_america",), "hammer": ("thor", "jane_foster")}
_KEY = re.compile(r"[a-z0-9_]{1,48}")
_MESH = re.compile(r"charactermesh__[a-z0-9_]+")


def entries(block) -> list:
    return (block or {}).get("entries") or [] if isinstance(block, dict) else []


def _icon_rel(rel) -> Optional[str]:
    """The icon path if it is a plain relative .png path, else None."""
    if not isinstance(rel, str) or "\\" in rel or ":" in rel or not rel.lower().endswith(".png"):
        return None
    p = PurePosixPath(rel)
    return None if p.is_absolute() or ".." in p.parts else p.as_posix()


def icon_problem(path: Path) -> Optional[str]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return "icon file is missing"
    if size > ICON_MAX_BYTES:
        return f"icon is {size:,} bytes; the limit is {ICON_MAX_BYTES:,}"
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return "icon is not a PNG"
    w, h = struct.unpack(">II", head[16:24])
    if not (0 < w <= ICON_MAX_SIDE and 0 < h <= ICON_MAX_SIDE):
        return f"icon is {w}x{h}; the limit is {ICON_MAX_SIDE}x{ICON_MAX_SIDE}"
    return None


def entry_problems(e, root: Path) -> List[str]:
    """Everything wrong with one entry that can be told without the game."""
    if not isinstance(e, dict):
        return ["entry is not an object"]
    out = []
    if not isinstance(e.get("key"), str) or not _KEY.fullmatch(e["key"]):
        out.append("key must be 1-48 of a-z, 0-9, _")
    kind = e.get("kind")
    if kind not in FAMILIES:
        out.append("kind must be shield or hammer")
    label = e.get("label")
    if not isinstance(label, str) or not label.strip() or len(label) > 64:
        out.append("label must be 1-64 characters")
    rel = _icon_rel(e.get("icon"))
    if rel is None:
        out.append("icon must be a relative .png path inside the pack")
    else:
        p = icon_problem(Path(root) / rel)
        if p:
            out.append(f"{p} ({rel})")
    routes = e.get("routes")
    if not isinstance(routes, dict) or not routes:
        return out + ["routes are missing"]
    for fam, r in routes.items():
        if kind in FAMILIES and fam not in FAMILIES[kind]:
            out.append(f"a {kind} cannot have a {fam} route")
            continue
        if not isinstance(r, dict) or not isinstance(r.get("part"), str) or not 0 < len(r["part"]) <= 32:
            out.append(f"{fam}: part name is missing")
            continue
        for role in ("held", "projectile", "preview"):
            ref = r.get(role)
            if ref is None and role == "preview":
                continue
            if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) \
                    or not _MESH.fullmatch(ref["path"]):
                out.append(f"{fam}: {role} needs a charactermesh__ resource path")
    return out


def check_block(block, root: Path) -> List[str]:
    """Problems that make a pack unacceptable (checked when it is built or imported)."""
    if not isinstance(block, dict):
        return ["new_weapons is not an object"]
    if block.get("schema_version") != SCHEMA:
        return [f"new_weapons schema_version {block.get('schema_version')!r} is not supported "
                f"(this VISION reads {SCHEMA}); update VISION or rebuild the pack"]
    if not isinstance(block.get("entries"), list) or not block["entries"]:
        return ["new_weapons has no entries"]
    out, seen = [], set()
    for n, e in enumerate(block["entries"]):
        key = e.get("key") if isinstance(e, dict) else None
        what = key if isinstance(key, str) else f"entry {n + 1}"
        out += [f"{what}: {p}" for p in entry_problems(e, root)]
        if isinstance(key, str):
            if key in seen:
                out.append(f"{key}: duplicate design key")
            seen.add(key)
    return out


def icon_files(block, src: Path) -> List[Tuple[str, Path]]:
    """(relative path, source file) of every icon the block names that exists under ``src``."""
    out = {}
    for e in entries(block):
        rel = _icon_rel(e.get("icon")) if isinstance(e, dict) else None
        if rel and (Path(src) / rel).is_file():
            out[rel] = Path(src) / rel
    return sorted(out.items())


def store_dir(game_dir: Path, mod: str) -> Path:
    """Where an installed pack's icons are kept."""
    return Path(game_dir) / "mods" / "_installed" / f"{mod}_files"


# ------------------------------------------------------------------------------ resolving
def package_id(fs, path: str) -> Optional[int]:
    """The mesh package id of a charactermesh DRM: the id of its root resource."""
    e = fs.resolve(path)
    if e is None:
        return None
    m = fs.manifest(e)
    return m.ids[m.main_index].res_id if m.main_index < len(m.ids) else None


def resolve(fs, mods, game_dir: Path) -> Tuple[List[dict], List[str]]:
    """The usable designs of the enabled mods with every path resolved, and what was left out."""
    lines: List[str] = []
    designs: List[dict] = []
    ids: Dict[str, Optional[int]] = {}
    owners: Dict[int, Dict[str, Set[str]]] = {}          # package id -> path -> designs
    for mi in mods:
        block = mi.new_weapons if mi.enabled else None
        if not block:
            continue
        root = store_dir(game_dir, mi.name)
        if not isinstance(block, dict) or block.get("schema_version") != SCHEMA:
            lines.append(f"weapons of {mi.name} left out: unsupported new_weapons schema")
            continue
        keys = [e.get("key") for e in entries(block) if isinstance(e, dict)]
        for e in entries(block):
            who = f"{mi.name}:{e.get('key') if isinstance(e, dict) else '?'}"
            bad = entry_problems(e, root)
            if not bad and keys.count(e["key"]) > 1:
                bad = ["duplicate design key"]
            if bad:
                lines.append(f"weapon {who} left out: " + "; ".join(bad))
                continue
            routes = {}
            for fam, r in e["routes"].items():
                out, problem = {"part": r["part"]}, None
                try:
                    for role in ("held", "projectile", "preview"):
                        if role not in r:
                            continue
                        path = r[role]["path"]
                        if path not in ids:
                            ids[path] = package_id(fs, path)
                        if ids[path] is None:
                            problem = f"{role} mesh is not in the game or any enabled mod: {path}"
                            break
                        if r[role].get("package_id") not in (None, ids[path]):
                            problem = f"{role} says package {r[role]['package_id']} but {path} is {ids[path]}"
                            break
                        out[role] = {"package_id": ids[path], "path": path}
                except Exception as x:                    # a damaged pack must not stop Apply
                    problem = f"could not be read ({x})"
                if problem:
                    lines.append(f"weapon {who} ({fam}) left out: {problem}")
                else:
                    routes[fam] = out
            if not routes:
                continue
            designs.append({"key": who, "pack": mi.name, "kind": e["kind"], "label": e["label"],
                            "source": root / _icon_rel(e["icon"]), "routes": routes})
            for r in routes.values():
                for role in ("held", "projectile", "preview"):
                    if role in r:
                        owners.setdefault(r[role]["package_id"], {}).setdefault(r[role]["path"], set()).add(who)
    clash = set()
    for pid, paths in owners.items():
        if len(paths) > 1:
            who = sorted(set().union(*paths.values()))
            lines.append(f"weapons {', '.join(who)} left out: package id {pid} is used by different meshes "
                         f"({', '.join(sorted(paths))})")
            clash.update(who)
    return sorted((d for d in designs if d["key"] not in clash), key=lambda d: d["key"]), lines


class Snapshot:
    """What one Apply is about to publish: catalogue rows, icons and the weapon archive (if any)."""

    def __init__(self):
        self.rows: List[dict] = []
        self.icons: Dict[str, bytes] = {}
        self.lines: List[str] = []
        self.archive: Optional[Tuple[Path, Path]] = None       # (tiger, nfo) of avtool_weapons


def snapshot(fs, mods, game_dir: Path, out_dir: Path) -> Snapshot:
    """``fs`` must have the enabled mods mounted.  A route or design that cannot be used is left out
    and reported.  The weapon archive is built into ``out_dir``, not installed."""
    snap = Snapshot()
    designs, snap.lines = resolve(fs, mods, game_dir)
    wanted = [weaponbuild.Wanted(d["key"], fam, r["part"],
                                 [(role, (r[role]["package_id"], r[role]["path"]))
                                  for role in ("held", "projectile", "preview") if role in r])
              for d in designs for fam, r in d["routes"].items()]
    plan = weaponbuild.plan(fs, wanted)
    snap.lines += plan.lines
    if plan.overrides:
        tiger, nfo, _lines = weaponbuild.build(fs, Path(game_dir), plan.overrides, Path(out_dir))
        snap.archive = (tiger, nfo)
    for d in designs:
        routes = {}
        for fam, r in d["routes"].items():
            why = plan.dropped.get((d["key"], fam))
            if why:
                snap.lines.append(f"weapon {d['key']} ({fam}) left out: {why}")
                continue
            for role in ("held", "projectile", "preview"):
                if role in r:
                    # the row the hero's weapon table has for this mesh
                    r[role]["row"], r[role]["index"] = plan.rows[fam][(r[role]["package_id"], r[role]["path"])]
            routes[fam] = r
        if not routes:
            continue
        data = d["source"].read_bytes()
        icon = f"icons/{hashlib.sha256(data).hexdigest()[:20]}.png"
        snap.icons[icon] = data
        snap.rows.append({"key": d["key"], "pack": d["pack"], "kind": d["kind"], "label": d["label"],
                          "icon": icon, "routes": routes})
    return snap


def collect(game_dir: Path, mods, names=None) -> Snapshot:
    """``snapshot`` against a fresh mount of the game with the enabled mods (only when needed)."""
    if not any(mi.enabled and mi.new_weapons for mi in mods):
        return Snapshot()
    from ..archive.vfs import GameFS
    fs = GameFS(str(game_dir), include_mods=True, names=names)
    try:
        # never read our own previous output back (it may hold an older copy of a pack's mesh)
        for key, s in list(fs.sets.items()):
            if s.label == f"_mod.{weaponbuild.NAME}":
                s.close()
                del fs.sets[key]
        return snapshot(fs, mods, game_dir, Path(game_dir) / "mods" / "_installed" / "weapons_build")
    finally:
        for s in fs.sets.values():
            s.close()


# ------------------------------------------------------------------------------ publishing
def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def publish(game_dir: Path, rows: List[dict], icons: Dict[str, bytes]) -> Path:
    """Write the icons (content-named, never changed) and then swap the catalogue in atomically."""
    from .modbuild import base_nfo_fields
    out = Path(game_dir) / "mods" / FOLDER
    (out / "icons").mkdir(parents=True, exist_ok=True)
    for name, data in icons.items():
        p = out / name
        if not p.is_file() or p.read_bytes() != data:
            _replace(p, data)
    body = json.dumps(rows, sort_keys=True)
    doc = {"schema_version": SCHEMA, "generation": hashlib.sha256(body.encode()).hexdigest()[:16],
           "game_build": str(base_nfo_fields(Path(game_dir))[0]), "entries": rows}
    path = out / "catalogue.json"
    _replace(path, json.dumps(doc, indent=1).encode("utf-8"))
    return path
