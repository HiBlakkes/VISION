"""Where things are, both when run from source (python -m avtool...) and as the portable exes.

Portable build (PyInstaller one-folder):
    <anywhere>\\avtool\\avtool.exe, "avtool Mod Manager.exe", avtool-cli.exe, _internal\\...
Bundled read-only data (name list, skeleton catalog) lives in _internal; anything avtool writes
(log, settings, a rebuilt skeleton catalog) goes next to the exes.

Game folder: the first of
  1. a folder given on the command line,
  2. the exe's (or source tree's) folder or one of its parents holding bigfile.000.nfo
     (so <game>\\tools\\avtool\\avtool.exe finds the game by itself),
  3. the last folder used (settings.json),
  4. Steam's library folders (Windows, and Steam under Proton/Wine via Z:\\home\\...),
otherwise the GUI asks.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional

FROZEN = bool(getattr(sys, "frozen", False))
GAME_SUBDIR = Path("steamapps") / "common" / "Marvels Avengers"
MARKER = "bigfile.000.nfo"


def package_dir() -> Path:
    """The ``avtool`` package (bundled data is under package_dir()/data)."""
    if FROZEN:
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "avtool"
    return Path(__file__).resolve().parents[1]


def app_dir() -> Path:
    """Writable folder of the tool: next to the exes, or the package's parent from source."""
    if FROZEN:
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def data_file(name: str) -> Path:
    """A data file, preferring a writable copy next to the tool over the bundled one."""
    local = app_dir() / "data" / name
    if FROZEN and local.is_file():
        return local
    return package_dir() / "data" / name


def writable_data_file(name: str) -> Path:
    p = app_dir() / "data" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def settings_path() -> Path:
    return app_dir() / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kw) -> None:
    st = load_settings()
    st.update(kw)
    try:
        settings_path().write_text(json.dumps(st, indent=1), encoding="utf-8")
    except OSError:
        pass


def is_game_dir(p) -> bool:
    try:
        return p is not None and (Path(p) / MARKER).is_file()
    except OSError:
        return False


def _steam_roots() -> List[Path]:
    roots = []
    for env in ("PROGRAMFILES(X86)", "PROGRAMFILES"):
        v = os.environ.get(env)
        if v:
            roots.append(Path(v) / "Steam")
    roots += [Path(r"C:\Program Files (x86)\Steam"), Path(r"C:\Program Files\Steam")]
    home = Path.home()
    # Linux Steam seen from inside Wine / Proton (Z: maps to /) and native Linux
    for base in ([Path("Z:/home") / d.name for d in _safe_iter(Path("Z:/home"))] if os.name == "nt" else [home]):
        roots += [base / ".steam" / "steam", base / ".local" / "share" / "Steam",
                  base / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam"]
    return roots


def _safe_iter(p: Path) -> Iterable[Path]:
    try:
        return [d for d in p.iterdir() if d.is_dir()]
    except OSError:
        return []


def _libraries(root: Path) -> List[Path]:
    libs = [root]
    vdf = root / "steamapps" / "libraryfolders.vdf"
    try:
        for m in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(errors="replace")):
            p = m.group(1).replace("\\\\", "\\")
            if os.name == "nt" and p.startswith("/"):
                p = "Z:" + p                       # a Linux path listed by Linux Steam, seen from Wine
            libs.append(Path(p))
    except OSError:
        pass
    return libs


def find_game_dir(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit and is_game_dir(explicit):
        return Path(explicit)
    start = app_dir()
    for p in [start, *start.parents][:5]:
        if is_game_dir(p):
            return p
    last = load_settings().get("game_dir")
    if is_game_dir(last):
        return Path(last)
    seen = set()
    for r in _steam_roots():
        for lib in _libraries(r):
            g = lib / GAME_SUBDIR
            if str(g).lower() in seen:
                continue
            seen.add(str(g).lower())
            if is_game_dir(g):
                return g
    return None


def remember_game_dir(p) -> None:
    if is_game_dir(p):
        save_settings(game_dir=str(Path(p)))
