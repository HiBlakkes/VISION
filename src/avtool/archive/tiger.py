"""TAFS v8 tiger sets (bigfile[.<name>].NNN.tiger + sub-archives), read-only.

A *set* is described by one ``.nfo`` in the game root, e.g.
``bigfile.update2.000.000.nfo``; its first line holds
``<name> bap B package P chunk C version V required R bigfile 1 dlcindex D mount M unmount U``.

Files of a set, with prefix = nfo stem minus its last ".000":
    main part n     <prefix>.<n:03>.tiger          bigfile.update2.000.003.tiger
    sub-archive s   <prefix>_<sub>.<n:03>.tiger     bigfile.update2.000_ultra.001.tiger

Header (verified: decrypted part 0 of base/update1/update2, and mod archives)

    0x00 char[4]  'TAFS'
    0x04 u32      version (8)
    0x08 u32      part count (matches the .NNN files on disk)
    0x0C u32      record count
    0x10 u32      dlcindex (1 base, 10 update1, 11 update2, mods >= 12)
    0x14 char[32] platform 'pcx64-w'
    0x34 u32      0xFFFF
    0x38 u32      sub-archive count N
    0x3C N x {u32 locale_mask; u32 kind; char name[16]}     index = sub id
         records, 24 B each (RECORD_DTYPE)

Every record resolves: ~97 % point at a 'CDRM' container; the rest are raw
streams (.mul audio, .ids text).
"""
from __future__ import annotations

import logging
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional

import numpy as np

from .tigercrypt import TigerKeys

log = logging.getLogger(__name__)

MAGIC = b"TAFS"
VERSION = 8
HEADER = struct.Struct("<4sIIII32sII")   # magic ver parts nrec dlcindex platform f34 nsub
SUBARCHIVE = struct.Struct("<II16s")
SUB_MAIN = 0x3F

RECORD_DTYPE = np.dtype([("hash", "<u8"), ("locale", "<u4"), ("size", "<u4"),
                         ("offset", "<u4"), ("package", "<u2"), ("sub_part", "<u2")])

# dlcindex -> cipher set of the shipped archives (TigerDecrypt key tables 0/1/2)
CIPHER_SET_BY_DLCINDEX = {1: 0, 10: 1, 11: 2}

NFO_RE = re.compile(r"^(\S+)\s+bap (\d+) package (\d+) chunk (\d+) version (\d+) required (\d+) "
                    r"bigfile (\d+) dlcindex (\d+) mount (\d+) unmount (\d+)")


@dataclass
class NfoInfo:
    name: str
    package: int
    version: int
    required: int
    dlcindex: int
    mount: int
    extra: List[str] = field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> "NfoInfo":
        lines = text.splitlines()
        m = NFO_RE.match(lines[0].strip()) if lines else None
        if not m:
            raise ValueError(f"unrecognised nfo first line: {lines[:1]}")
        g = m.groups()
        return cls(g[0], int(g[2]), int(g[4]), int(g[5]), int(g[7]), int(g[8]),
                   [l.strip() for l in lines[1:] if l.strip()])


class TigerSet:
    """One archive set: index + byte reader for all of its part/sub files."""

    def __init__(self, nfo_path: str | Path, keys: Optional[TigerKeys], main_file: Optional[Path] = None):
        """``main_file``: the .000.tiger to use when the nfo is not named after it (a disabled
        mod's ``.nfo.disabled``)."""
        nfo_path = Path(nfo_path)
        self.nfo = NfoInfo.parse(nfo_path.read_text(errors="replace"))
        self.root = Path(main_file).parent if main_file else nfo_path.parent
        stem = Path(main_file).name[:-6] if main_file else nfo_path.name[:-4]     # bigfile.update2.000.000
        self.main_file = self.root / f"{stem}.tiger"
        self.prefix = stem[:-4] if stem.endswith(".000") else stem   # bigfile.update2.000
        self.keys = keys
        self._fh: Dict[Path, BinaryIO] = {}
        self._lock = threading.Lock()
        self.layout_note = ""

        with open(self.main_file, "rb") as f:
            self.encrypted = f.read(4) != MAGIC
        if self.encrypted:
            if keys is None:
                raise RuntimeError(f"{self.main_file.name} is encrypted and no TigerDecrypt.exe keys are loaded")
            self.cipher_set = CIPHER_SET_BY_DLCINDEX.get(self.nfo.dlcindex, self.nfo.package - 1)
        else:
            self.cipher_set = None
        self._read_header()

    # -- naming -------------------------------------------------------------
    @property
    def label(self) -> str:
        return self.nfo.name if self.nfo.name != "game" else "base"

    @property
    def dlcindex(self) -> int:
        return self.nfo.dlcindex

    def path(self, part: int, sub: int = SUB_MAIN) -> Path:
        if sub == SUB_MAIN:
            return self.root / f"{self.prefix}.{part:03d}.tiger"
        return self.root / f"{self.prefix}_{self.subs[sub]}.{part:03d}.tiger"

    # -- raw io -------------------------------------------------------------
    def _handle(self, p: Path) -> BinaryIO:
        f = self._fh.get(p)
        if f is None:
            f = self._fh[p] = open(p, "rb")
        return f

    def read(self, part: int, sub: int, offset: int, size: int) -> bytes:
        p = self.path(part, sub)
        with self._lock:                  # GUI worker threads share handles
            f = self._handle(p)
            if self.cipher_set is None:
                f.seek(offset)
                return f.read(size)
            return self.keys.read(f, offset, size, part, self.cipher_set)

    def close(self) -> None:
        for f in self._fh.values():
            f.close()
        self._fh.clear()

    # -- header -------------------------------------------------------------
    def _read_header(self) -> None:
        h = self.read(0, SUB_MAIN, 0, HEADER.size)
        magic, ver, parts, nrec, dlc, plat, f34, nsub = HEADER.unpack(h)
        if magic != MAGIC:
            raise ValueError(f"{self.main_file.name}: bad magic after decryption ({magic!r})")
        if ver != VERSION:
            raise ValueError(f"{self.main_file.name}: TAFS version {ver}, expected {VERSION}")
        self.part_count, self.header_dlcindex = parts, dlc
        self.platform = plat.split(b"\0")[0].decode("ascii", "replace")
        if dlc != self.nfo.dlcindex:
            log.warning("%s: header dlcindex %d != nfo dlcindex %d", self.main_file.name, dlc, self.nfo.dlcindex)
        # +24 slack for the legacy (undeclared sub-archive) mod layout probe
        body = self.read(0, SUB_MAIN, HEADER.size, SUBARCHIVE.size * (nsub + 1) + RECORD_DTYPE.itemsize * nrec)

        def parse(nsub_eff: int):
            subs = [SUBARCHIVE.unpack_from(body, i * 24)[2].split(b"\0")[0].decode("ascii", "replace")
                    for i in range(nsub_eff)]
            recs = np.frombuffer(body, RECORD_DTYPE, nrec, 24 * nsub_eff).copy()
            return subs, recs

        self.subs, self.records = parse(nsub)
        if nrec and not self.encrypted and not self._plausible(nsub, self.records):
            subs2, recs2 = parse(nsub + 1)
            if self._plausible(nsub + 1, recs2):
                self.subs, self.records = subs2, recs2
                self.layout_note = "legacy mod layout: undeclared sub-archive entry before records"
                log.info("%s: %s", self.main_file.name, self.layout_note)
        order = np.argsort(self.records["hash"], kind="stable")
        self._sorted_hash = self.records["hash"][order]
        self._order = order

    def _plausible(self, nsub: int, records: np.ndarray) -> bool:
        """First records must have a size, a valid sub id, and (part 0 main) lie past the header."""
        hdr_end = HEADER.size + 24 * nsub + 24 * len(records)
        fsize = self.main_file.stat().st_size
        for r in records[:8]:
            sub, part = int(r["sub_part"]) & 0x3F, int(r["sub_part"]) >> 6
            if r["size"] == 0 or not (sub == SUB_MAIN or sub < nsub):
                return False
            if sub == SUB_MAIN and part == 0 and not (hdr_end <= r["offset"] and r["offset"] + r["size"] <= fsize):
                return False
        return True

    # -- lookup ---------------------------------------------------------------
    def rows_for_hash(self, h: int) -> List[int]:
        a = np.searchsorted(self._sorted_hash, np.uint64(h), "left")
        b = np.searchsorted(self._sorted_hash, np.uint64(h), "right")
        return [int(x) for x in self._order[a:b]]

    def read_record(self, row: int) -> bytes:
        r = self.records[row]
        sp = int(r["sub_part"])
        return self.read(sp >> 6, sp & 0x3F, int(r["offset"]), int(r["size"]))

    def describe(self) -> str:
        return (f"{self.label}: dlcindex {self.dlcindex}, version {self.nfo.version}, "
                f"{self.part_count} parts, {len(self.records)} records, "
                f"{'encrypted (set %d)' % self.cipher_set if self.encrypted else 'plaintext'}"
                + (f" [{self.layout_note}]" if self.layout_note else ""))
