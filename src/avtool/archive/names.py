"""Tiger name hashes (FNV-1a-64 of the lower-cased backslash path) and name lists.

Verified: 99.1 % of base-set records resolve with MA_PC_Release.list
(60 % update1, 44 % update2: the list predates later patches).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

log = logging.getLogger(__name__)

FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3
PLATFORM_DIR = "pcx64-w"
DEFAULT_LISTS = ("MA_PC_Release.list",)


def fnv1a64(text: str) -> int:
    h = FNV64_OFFSET
    for b in text.lower().replace("/", "\\").encode("utf-8", "replace"):
        h = ((h ^ b) * FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def tiger_path(name: str) -> str:
    """'foo' / 'foo.drm' / 'pcx64-w\\foo.drm' -> 'pcx64-w\\foo.drm'."""
    n = name.replace("/", "\\")
    if "." not in n.rsplit("\\", 1)[-1]:
        n += ".drm"
    if "\\" not in n:
        n = PLATFORM_DIR + "\\" + n
    return n


class NameDB:
    def __init__(self) -> None:
        self.names: Dict[int, str] = {}

    def add(self, names: Iterable[str]) -> int:
        n0 = len(self.names)
        for s in names:
            s = s.strip()
            if s and not s.startswith("#"):
                self.names[fnv1a64(s)] = s
        return len(self.names) - n0

    def load(self, path: str | Path) -> int:
        """Load a name list.  Hashing ~440k names in Python takes ~5 s, so the hashed result is cached in the user's
        app-data folder and reused while the list file is unchanged."""
        import gzip, hashlib, os, pickle
        n0 = len(self.names)
        cache = sig = None
        try:
            st = os.stat(path)
            sig = (str(path), int(st.st_size), int(st.st_mtime))
            base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
            cdir = os.path.join(base, "avtool")
            os.makedirs(cdir, exist_ok=True)
            cache = os.path.join(cdir, "names_" + hashlib.sha1(str(path).encode("utf-8", "replace")).hexdigest()[:16] + ".pkl")
            if os.path.isfile(cache):
                with open(cache, "rb") as f:
                    d = pickle.load(f)
                if d.get("sig") == sig:
                    self.names.update(d["names"])
                    log.info("name list %s: %d names (cached)", path, len(d["names"]))
                    return len(self.names) - n0
        except Exception:
            cache = None
        opener = gzip.open if str(path).endswith(".gz") else open
        d = {}
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for s in f:
                s = s.strip()
                if s and not s.startswith("#"):
                    d[fnv1a64(s)] = s
        self.names.update(d)
        if cache:
            try:
                with open(cache + ".tmp", "wb") as f:
                    pickle.dump({"sig": sig, "names": d}, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(cache + ".tmp", cache)
            except Exception:
                pass
        n = len(self.names) - n0
        log.info("name list %s: %d names", path, n)
        return n

    def load_defaults(self, game_dir: str | Path) -> None:
        from ..core.paths import data_file
        for fn in DEFAULT_LISTS:
            p = Path(game_dir) / fn
            if p.is_file():
                self.load(p)
            elif data_file(fn + ".gz").is_file():      # bundled copy: the game ships no name list
                self.load(data_file(fn + ".gz"))
        bundled = data_file("recovered_names.txt")
        if bundled.is_file():                          # names recovered by hash guessing (DLC heroes)
            self.load(bundled)
        extra = Path(game_dir) / "avtool_names.txt"   # user additions
        if extra.is_file():
            self.load(extra)

    def get(self, h: int) -> Optional[str]:
        return self.names.get(h)

    def display(self, h: int) -> str:
        return self.names.get(h) or f"__unnamed\\{h:016X}"
