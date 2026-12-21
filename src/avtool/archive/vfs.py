"""Virtual filesystem over the game's tiger sets (and over unpacked folders).

    fs = GameFS(r"C:\\...\\Marvels Avengers")
    for e in fs.entries():               # one per (set, record)
        ...
    m = fs.manifest(e)                    # DRM v22 manifest
    for r in fs.resources(m):             # ResourceRef, one per id/location pair
        data = fs.read_resource(r)        # decompressed payload (relocs + body)

Precedence: the engine searches sets highest ``version`` first (mods use 8,
update2 7, update1 6, base 1).  ``resolve()`` mirrors that.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from . import cdrm
from .assets import LogicalAsset, Part, group_parts
from .drm import Manifest, SUB_MAIN
from .names import NameDB, fnv1a64, tiger_path
from .tiger import TigerSet
from .tigercrypt import TigerKeys

log = logging.getLogger(__name__)

KEYS_EXE = "TigerDecrypt.exe"
VANILLA_DLCINDEX = {1, 10, 11}
MOD_DLCINDEX = 12


@dataclass(frozen=True)
class Entry:
    """One tiger record (a DRM manifest, or a raw stream such as .mul audio)."""
    set: TigerSet
    row: int
    hash: int
    name: str            # resolved path, or __unnamed\\<hash>
    named: bool
    sub: int
    size: int

    @property
    def is_drm_name(self) -> bool:
        return self.name.lower().endswith(".drm") or not self.named

    @property
    def locale_name(self) -> str:
        return "" if self.sub == SUB_MAIN else self.set.subs[self.sub]


@dataclass(frozen=True)
class ResourceRef:
    manifest: Manifest
    index: int
    owner: str           # DRM name, for logs/export paths

    @property
    def ident(self):
        return self.manifest.ids[self.index]

    @property
    def loc(self):
        return self.manifest.locs[self.index]


NO_KEYS_HELP = (f"avtool cannot read the game's archives: {KEYS_EXE} (v2.8.2), which holds the archive keys, "
                f"was not found. Put {KEYS_EXE} in the game folder (next to avengers.exe) or next to avtool.exe, "
                f"or choose it when avtool asks, then start avtool again.")


def find_keys_exe(game_dir: Path, explicit=None) -> Optional[Path]:
    """TigerDecrypt.exe: the given path, $AVTOOL_KEYS, the one chosen before (settings), the game
    folder, next to avtool (exe or source) and the folders above it, or the game's tools folder."""
    import os
    from ..core import paths
    cands = [explicit, os.environ.get("AVTOOL_KEYS"), paths.load_settings().get("keys_exe"),
             Path(game_dir) / KEYS_EXE]
    here = paths.app_dir()
    cands += [d / KEYS_EXE for d in [here, *here.parents][:4]]
    tools = Path(game_dir) / "tools"
    try:
        cands += sorted(tools.glob(KEYS_EXE)) + sorted(tools.glob(f"*/{KEYS_EXE}"))
    except OSError:
        pass
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


class GameFS:
    def __init__(self, game_dir: str | Path, keys_exe: Optional[str | Path] = None,
                 names: Optional[NameDB] = None, include_mods: bool = True,
                 allow_plain_vanilla: bool = False):
        """include_mods=False skips bigfile._mod.* / dlcindex >= 12 sets.

        Plaintext copies of the shipped sets (TigerDecrypt output such as the Decrypted folder)
        are refused unless allow_plain_vanilla: their parts .001+ were decrypted with the wrong
        seed and silently yield garbage."""
        self.root = Path(game_dir)
        kp = find_keys_exe(self.root, keys_exe)
        self.keys: Optional[TigerKeys] = None
        self.keys_path: Optional[Path] = kp
        if kp is not None:
            self.keys = TigerKeys.from_exe(kp)
        else:
            try:
                self.keys = TigerKeys.default()
            except Exception as e:
                log.warning("Bundled keys could not be loaded: %s", e)
        self.names = names or NameDB()
        if names is None:
            self.names.load_defaults(self.root)
        self.sets: Dict[int, TigerSet] = {}
        self.errors: List[str] = []
        self.skipped_mods: List[str] = []
        for nfo in sorted(self.root.glob("bigfile*.nfo")):
            if not include_mods and nfo.name.startswith("bigfile._mod."):
                self.skipped_mods.append(nfo.name)
                continue
            try:
                s = TigerSet(nfo, self.keys)
            except Exception as e:  # keep going: one bad set must not hide the rest
                msg = f"{nfo.name}: {e}"
                log.error("skipping set %s", msg)
                self.errors.append(msg)
                continue
            if not include_mods and s.dlcindex >= MOD_DLCINDEX:
                self.skipped_mods.append(nfo.name); s.close(); continue
            if not s.encrypted and s.dlcindex in VANILLA_DLCINDEX and not allow_plain_vanilla:
                msg = (f"{nfo.name}: plaintext copy of a shipped archive (decrypted with TigerDecrypt?); "
                       f"ignored because those copies are corrupt past part .000")
                log.warning(msg); self.errors.append(msg); s.close(); continue
            if s.dlcindex in self.sets:
                msg = f"{nfo.name}: dlcindex {s.dlcindex} already used by {self.sets[s.dlcindex].label}; skipped"
                log.warning(msg)
                self.errors.append(msg)
                continue
            self.sets[s.dlcindex] = s
            log.info("mounted %s", s.describe())
        if self.skipped_mods:
            log.info("ignoring %d mod archive(s): %s", len(self.skipped_mods), ", ".join(self.skipped_mods))

    # -- checks ----------------------------------------------------------------
    def verify(self, per_part: int = 1) -> List[str]:
        """Read a DRM record from every part of every encrypted set and check that it decrypts to
        a CDRM block or a DRM manifest.  Wrong keys (another TigerDecrypt version) or damaged part
        files show up here instead of as "not found" later.  Only DRMs of the main set are tested
        (locale sub-archives may not be installed; other records are not DRMs)."""
        from . import cdrm
        problems = []
        for s in self.sets.values():
            if not s.encrypted:
                continue
            recs = s.records
            seen: Dict[int, int] = {}
            bad = []
            for row in range(len(recs)):
                sp = int(recs["sub_part"][row])
                if sp & 0x3F != SUB_MAIN:
                    continue
                part = sp >> 6
                if seen.get(part, 0) >= per_part:
                    continue
                n = self.names.get(int(recs["hash"][row]))
                if not n or not n.lower().endswith(".drm"):
                    continue
                seen[part] = seen.get(part, 0) + 1
                try:
                    raw = s.read_record(row)
                    ok = cdrm.is_cdrm(raw) or Manifest.looks_like(raw)
                except Exception as x:
                    bad.append(f"part {part}: {x}")
                    continue
                if not ok:
                    bad.append(f"part {part}: {n} does not decrypt")
                if len(seen) >= s.part_count and all(v >= per_part for v in seen.values()):
                    break
            if bad:
                problems.append(f"{s.label}: {len(bad)} of {sum(seen.values())} test reads failed ({'; '.join(bad[:3])})")
        for p in problems:
            log.error("archive check: %s", p)
        if problems:
            problems.append(f"the keys in {self.keys_path} do not fit this game's archives, or archive parts are "
                            f"damaged or missing: use TigerDecrypt v2.8.2 and let Steam verify the game files")
        return problems

    # -- listing ---------------------------------------------------------------
    def search_order(self) -> List[TigerSet]:
        fb = getattr(self, "_fallback", None) or ()
        return sorted((s for d, s in self.sets.items() if d not in fb),
                      key=lambda s: (s.nfo.version, s.dlcindex), reverse=True)

    def fallback_mod_sets(self) -> List[TigerSet]:
        """Enabled mod archives this GameFS was opened without (include_mods=False), mounted on first use.

        They stay out of ``search_order`` (vanilla-only readers are unaffected); only lookups that ask for them
        see them -- e.g. a hero that exists only in a mod (Spider-Man in ps4_spiderman).  Newest first."""
        if getattr(self, "_fallback", None) is None:
            self._fallback = set()
            for nfo in sorted(self.root.glob("bigfile._mod.*.nfo")):        # *.nfo.disabled is not matched
                try:
                    s = TigerSet(nfo, self.keys)
                except Exception as e:
                    log.warning("mod archive %s not readable: %s", nfo.name, e)
                    continue
                if s.dlcindex in self.sets:                 # already mounted normally (or a clash): leave it
                    s.close()
                    continue
                self.sets[s.dlcindex] = s
                self._fallback.add(s.dlcindex)
        return sorted((self.sets[d] for d in self._fallback), key=lambda s: (s.nfo.version, s.dlcindex), reverse=True)

    def close_fallback_mods(self) -> None:
        """Close and unmount the fallback mod archives (their open file handles stop Windows from replacing or
        renaming those files, e.g. when the Mod Manager reinstalls a mod).  They are mounted again on next use."""
        for d in list(getattr(self, "_fallback", None) or ()):
            s = self.sets.pop(d, None)
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        self._fallback = None

    def entries(self, s: TigerSet, include_locales: bool = True) -> Iterator[Entry]:
        recs = s.records
        for row in range(len(recs)):
            sp = int(recs["sub_part"][row])
            sub = sp & 0x3F
            if sub != SUB_MAIN and not include_locales:
                continue
            h = int(recs["hash"][row])
            n = self.names.get(h)
            yield Entry(s, row, h, n or f"__unnamed\\{h:016X}", n is not None, sub, int(recs["size"][row]))

    def resolve(self, name_or_hash, locale_sub: int = SUB_MAIN,
                only_set: Optional[str] = None) -> Optional[Entry]:
        """Entry the engine would use: highest-version set holding that name.

        ``only_set`` (a set label such as 'update2' or 'base') pins the lookup to one set,
        e.g. to read vanilla data while a mod overrides the same DRM."""
        h = name_or_hash if isinstance(name_or_hash, int) else fnv1a64(tiger_path(name_or_hash))
        sets = self.search_order()
        if only_set and not any(s.label == only_set for s in sets):
            sets = [s for s in self.sets.values() if s.label == only_set]      # a fallback mod set
        for s in sets:
            if only_set and s.label != only_set:
                continue
            for row in s.rows_for_hash(h):
                if int(s.records["sub_part"][row]) & 0x3F == locale_sub:
                    n = self.names.get(h)
                    return Entry(s, row, h, n or f"__unnamed\\{h:016X}", n is not None,
                                 locale_sub, int(s.records["size"][row]))
        return None

    # -- reading -----------------------------------------------------------------
    def read_entry(self, e: Entry) -> bytes:
        return cdrm.maybe_decompress(e.set.read_record(e.row))

    def manifest(self, e: Entry) -> Manifest:
        data = self.read_entry(e)
        if not Manifest.looks_like(data):
            raise ValueError(f"{e.name}: not a DRM v22 manifest (starts {data[:8].hex()})")
        return Manifest.parse(data)

    def resources(self, m: Manifest, owner: str = "") -> List[ResourceRef]:
        return [ResourceRef(m, k, owner) for k in range(len(m.ids))]

    def read_resource(self, r: ResourceRef, check_size: bool = True) -> bytes:
        i, l = r.ident, r.loc
        s = self.sets.get(l.archive)
        if s is None:
            raise FileNotFoundError(f"resource {i.type_name}:{i.res_id} lives in archive {l.archive}, "
                                    f"which is not mounted")
        data = cdrm.maybe_decompress(s.read(l.part, l.sub, l.offset, l.size))
        if check_size and len(data) != i.body_size + i.ref_size:
            raise ValueError(f"{i.type_name}:{i.res_id}: payload 0x{len(data):X} != "
                             f"body+refs 0x{i.body_size + i.ref_size:X}")
        return data

    def assets(self, m: Manifest, owner: str = "") -> List[LogicalAsset]:
        """Group a manifest's entries into logical assets with lazy loaders."""
        def item(r: ResourceRef):
            i, l = r.ident, r.loc
            src = f"archive {l.archive} part {l.part} sub 0x{l.sub:X} @0x{l.offset:X}"
            return (i.res_type, i.res_id, owner,
                    Part(l.chunk, l.sub, i.sub_type, i.body_size + i.ref_size,
                         lambda r=r: self.read_resource(r), src, i.ref_size))
        return group_parts(item(r) for r in self.resources(m, owner))

    def close(self) -> None:
        for s in self.sets.values():
            s.close()
