"""Mod archive builder: bigfile._mod.<name>.000.000.tiger + .nfo that override vanilla DRMs.

How an override works (proven in-game with avengers_mod_packager, MODDING_PIPELINE.md):
  * The engine mounts every ``bigfile*.nfo`` in the GAME ROOT (DLCSystemFS enumerates *.nfo
    in the working directory); a set with ``version 8`` is searched before update2 (7).
  * The mod set holds one record per overridden DRM, keyed by the vanilla name hash; its
    payload is the patched manifest (CDRM).  Untouched manifest entries keep pointing into
    the vanilla archives; replaced ones point into this set (archive = our dlcindex,
    part 0, sub 0x3F, absolute offset, CDRM size).
  * Archive layout = avengers_mod_packager.tiger.TigerWriter (plaintext TAFS v8, no
    sub-archives, records sorted by hash, data from 0x80-aligned start, 16-byte aligned
    blobs padded 01 02 03 .., NEXT marker between consecutive resource blobs).
"""
from __future__ import annotations

import json
import logging
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..archive import cdrm
from ..archive.drm import Manifest, RES_TYPES, SUB_MAIN
from ..archive.names import fnv1a64, tiger_path

log = logging.getLogger(__name__)

MAGIC = b"TAFS"
VERSION = 8
PLATFORM = "pcx64-w"
NEXT_RECORD = b"NEXT\x10\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08"
FIRST_MOD_DLCINDEX = 12
META_NAME = "avmod.json"           # legacy embedded metadata name


def read_embedded_metadata(tiger: Path) -> Optional[dict]:
    """The share metadata embedded in a legacy mod archive, or None.

    VISION builds before 2026-11-12 stored it as an ordinary whole-file record keyed by the path
    hash.  New builds keep the metadata in the share zip instead, but this reader is retained so
    those legacy archives can still be installed.
    """
    from ..archive.tiger import TigerSet
    tiger = Path(tiger)
    if not tiger.is_file():
        return None
    nfo = Path(str(tiger)[:-6] + ".nfo")
    if not nfo.is_file():
        nfo = Path(str(nfo) + ".disabled")
    try:
        s = TigerSet(nfo, None, main_file=tiger)
    except Exception:
        return None
    try:
        h = fnv1a64(tiger_path(META_NAME))
        for row in range(len(s.records)):
            if int(s.records["hash"][row]) != h:
                continue
            from ..archive import cdrm
            data = cdrm.maybe_decompress(s.read_record(row))
            return json.loads(data.decode("utf-8"))
    except Exception:
        return None
    finally:
        try:
            s.close()
        except Exception:
            pass
    return None



@dataclass
class Replacement:
    res_type: int
    res_id: int
    payload: bytes                    # decompressed resource bytes (reloc table + body)
    chunk: int = 0
    label: str = ""
    ref_size: Optional[int] = None    # new reloc-table size (when the payload's table changed)
    blob: Optional[bytes] = None      # pre-built CDRM (e.g. materials.compress_like); else cdrm.compress


@dataclass
class Override:
    drm: str                          # DRM name, e.g. charactermesh__black_widow__default__body__body__default
    manifest: Manifest                # vanilla manifest (will be patched)
    replacements: List[Replacement] = field(default_factory=list)
    extra_entries: list = field(default_factory=list)   # (Identification, Location) copied from other DRMs


class TigerWriter:
    def __init__(self, package: int, record_count: int, align: int = 0x10):
        self.package = package
        self.record_count = record_count
        self.records: List[Tuple[int, int, int, int]] = []     # hash, size, offset, sub_part
        self.blobs: List[Tuple[bytes, bool]] = []
        self.align = align
        hdr = 0x3C + 24 * record_count
        self.cursor = (hdr + 0x7F) & ~0x7F
        self.data_start = self.cursor

    def add_blob(self, blob: bytes, next_record: bool = False) -> int:
        off = self.cursor
        self.blobs.append((blob, next_record))
        self.cursor += len(blob) + ((-len(blob)) % self.align)
        if next_record:
            self.cursor += len(NEXT_RECORD)
        return off

    def add_record(self, name_hash: int, blob: bytes) -> int:
        off = self.add_blob(blob)
        self.records.append((name_hash, len(blob), off, SUB_MAIN))
        return off

    def write(self, path: Path) -> None:
        if len(self.records) != self.record_count:
            raise ValueError(f"declared {self.record_count} records, added {len(self.records)}")
        hdr = bytearray(struct.pack("<4sIIII", MAGIC, VERSION, 1, len(self.records), self.package))
        hdr += PLATFORM.encode("ascii").ljust(32, b"\0")
        hdr += struct.pack("<II", 0xFFFF, 0)
        for h, size, off, sp in sorted(self.records):
            hdr += struct.pack("<QIIIHH", h, 0xFFFFFFFF, size, off, self.package, sp)
        hdr += b"\0" * (self.data_start - len(hdr))
        with open(path, "wb") as f:
            f.write(hdr)
            pos = self.data_start
            for b, nxt in self.blobs:
                f.write(b); pos += len(b)
                pad = (-pos) % self.align
                if pad:
                    f.write(bytes(range(1, pad + 1))); pos += pad
                if nxt:
                    f.write(NEXT_RECORD); pos += len(NEXT_RECORD)


def base_nfo_fields(game_dir: Path) -> Tuple[int, str]:
    """(bap stamp, steamID line) from the shipped nfos; the mount filter compares bap."""
    bap, steam = 1737051083, "custom steamID:997070"
    for fn in ("bigfile.000.nfo", "bigfile.update2.000.000.nfo"):
        p = game_dir / fn
        if p.is_file():
            t = p.read_text(errors="replace")
            m = re.search(r"\bbap (\d+)", t)
            if m:
                bap = int(m.group(1))
            s = re.search(r"^custom steamID:\d+", t, re.M)
            if s:
                steam = s.group(0)
            break
    return bap, steam


def nfo_text(mod_name: str, package: int, bap: int, steam_line: str) -> str:
    """Mirror of avengers_mod_packager.tiger.nfo_text (the format that mounts)."""
    return (f"_mod.{mod_name} bap {bap} package {package} chunk 0 version {VERSION} "
            f"required 1 bigfile 1 dlcindex {package} mount 0 unmount 1\n"
            f"{steam_line}\n"
            f"custom mod:{mod_name}\n")


def used_dlcindices(game_dir: Path | str) -> Dict[int, str]:
    """dlcindex -> nfo for the ACTIVE nfos in the game root (the only ones the engine mounts)."""
    out = {}
    for p in sorted(Path(game_dir).glob("bigfile*.nfo")):
        try:
            m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
        except OSError:
            continue
        if m:
            out.setdefault(int(m.group(1)), p.name)
    return out


def pick_package(game_dir: Path, mod_name: str) -> int:
    """Rebuilding a mod keeps its index; otherwise the LOWEST free index >= 12 (mods 12-15 are
    proven in-game; staying low avoids any fixed-size table the engine might index by it).
    The merged outfit mod (avtool_outfit_info) is always placed above all active/installed mods."""
    used = used_dlcindices(game_dir)
    ours = ("bigfile._mod.avtool_outfit_info.", "bigfile._mod.avtool_weapons.")
    if mod_name == "avtool_weapons":
        # above every installed mod, and clear of the slot the merged outfit mod takes just above them
        others, outfit = {FIRST_MOD_DLCINDEX - 1}, 0
        for p in sorted(Path(game_dir).glob("bigfile._mod.*.nfo*")):
            m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
            if m and p.name.startswith(ours[0]):
                outfit = max(outfit, int(m.group(1)))
            elif m and not p.name.startswith(ours[1]):
                others.add(int(m.group(1)))
        return max(max(others) + 2, outfit + 1)
    if mod_name == "avtool_outfit_info":
        non_merged = {k: nm for k, nm in used.items() if not nm.startswith(ours)}
        for p in sorted(Path(game_dir).glob("bigfile._mod.*.nfo.disabled")):
            if p.name.startswith(ours):
                continue
            m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
            if m:
                non_merged.setdefault(int(m.group(1)), p.name)
        if non_merged:
            return max(non_merged.keys()) + 1
        return FIRST_MOD_DLCINDEX

    for k, nm in used.items():
        if nm.startswith(f"bigfile._mod.{mod_name}.") and k >= FIRST_MOD_DLCINDEX:
            return k
    for p in sorted(Path(game_dir).glob(f"bigfile._mod.{mod_name}.000.000.nfo.disabled")):   # keep a disabled mod's index
        m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
        if m and int(m.group(1)) not in used:
            return int(m.group(1))
    for p in sorted(Path(game_dir).glob("bigfile._mod.*.nfo.disabled")):      # ... and never reuse another's
        m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
        if m:
            used.setdefault(int(m.group(1)), p.name)
    k = FIRST_MOD_DLCINDEX
    while k in used:
        k += 1
    return k


def build(overrides: List[Override], mod_name: str, out_dir: Path, package: int,
          game_dir: Optional[Path] = None,
          files: Optional[List[Tuple[str, bytes, bool]]] = None,
          embed_from: Optional[Dict[int, object]] = None) -> Tuple[Path, Path, List[str]]:
    """``files``: whole game files to replace as their own record -- (game path name, bytes,
    CDRM-compress).  They need no manifest: the engine finds the record by its name hash, which is
    how the game's .mul audio streams (and every other non-DRM file) are stored."""
    files = list(files or [])
    if not re.fullmatch(r"[a-z0-9_]+", mod_name):
        raise ValueError("mod name: lower-case letters, digits and _ only")
    if package < FIRST_MOD_DLCINDEX:
        raise ValueError(f"package/dlcindex must be >= {FIRST_MOD_DLCINDEX} (1, 10, 11 are the shipped sets)")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    w = TigerWriter(package, len(overrides) + len(files))
    pending = []
    decomp = 0
    embedded: Dict[tuple, tuple] = {}
    for ov in overrides:
        m = ov.manifest
        name = tiger_path(ov.drm)
        h = fnv1a64(name)
        lines.append(f"{name}  hash 0x{h:016X}  ({len(m.ids)} resources)")
        if ov.extra_entries:
            # copied entries go before the main (root) entry, like the game's own lists; inserted
            # first so replacements can target them (e.g. a new texture of a carried-over material)
            main = m.main_index
            no_main = main >= len(m.ids)        # object DRMs (dbi_*) have none: main_index 0xFFFFFFFF
            at = len(m.ids) if no_main else main
            for j, (ident, loc) in enumerate(ov.extra_entries):
                m.ids.insert(at + j, ident); m.locs.insert(at + j, loc)
            if not no_main:
                m.main_index = main + len(ov.extra_entries)
            lines.append(f"  + {len(ov.extra_entries)} manifest entries copied from other DRMs (materials, textures, "
                         f"shader libraries); " + ("no main entry (kept)" if no_main else f"main entry now {m.main_index}"))
        for ri, r in enumerate(ov.replacements):
            ks = [k for k, (i, l) in enumerate(zip(m.ids, m.locs))
                  if i.res_type == r.res_type and i.res_id == r.res_id and l.chunk == r.chunk]
            if len(ks) != 1:
                raise ValueError(f"{name}: {RES_TYPES.get(r.res_type, r.res_type)} {r.res_id} chunk {r.chunk}: "
                                 f"{len(ks)} manifest entries (need exactly 1)")
            k = ks[0]
            ident, loc = m.ids[k], m.locs[k]
            if r.ref_size is not None and r.ref_size != ident.ref_size:
                if r.ref_size % 4:
                    raise ValueError("ref_size must be a multiple of 4")
                ident.sub_and_refsize = (ident.sub_and_refsize & 0xFFF) | ((r.ref_size // 4) << 12)
            if len(r.payload) < ident.ref_size:
                raise ValueError(f"{r.res_id}: payload smaller than its {ident.ref_size}-byte reloc table")
            blob = r.blob if r.blob is not None else cdrm.compress(r.payload)
            # EVERY resource blob is followed by alignment padding and the NEXT_RECORD separator,
            # including the last one of a record: the engine's stream reader walks the blobs back to
            # back and expects NEXT before the next CDRM (a missing one crashed cinematics with
            # "Error while reading game data").  add_blob moves the cursor past both, so every later
            # physical offset stays right.
            off = w.add_blob(blob, next_record=True)
            old = (ident.body_size, loc.archive, loc.part, loc.offset)
            ident.body_size = len(r.payload) - ident.ref_size
            loc.offset = off
            loc.archive = package
            loc.sub_part = SUB_MAIN                       # part 0, main set: our archive has one part
            loc.size = len(blob)
            loc.decomp_offset = decomp
            decomp = (decomp + len(r.payload) + 15) & ~15
            lines.append(f"  [{k}] {RES_TYPES.get(r.res_type, r.res_type)} {r.res_id} {r.label}: body "
                         f"0x{old[0]:X} -> 0x{ident.body_size:X}; was archive {old[1]} part {old[2]} @0x{old[3]:X}, "
                         f"now archive {package} @0x{off:X} (CDRM 0x{len(blob):X})")
        # Resources that live in ANOTHER mod's archive (e.g. Spider-Man's, which exists only in ps4_spiderman) are
        # copied into this archive: a location keeps only that mod's dlcindex and offsets, and the dlcindex differs
        # between PCs (15 on one, 20 on another) -- on another PC it pointed into an unrelated mod and crashed.
        if embed_from:
            n_emb = sz_emb = 0
            for ident, loc in zip(m.ids, m.locs):
                if loc.archive < FIRST_MOD_DLCINDEX or loc.archive == package:
                    continue
                src = embed_from.get(loc.archive)
                if src is None:
                    raise ValueError(f"{name}: {RES_TYPES.get(ident.res_type, ident.res_type)} {ident.res_id} lives in "
                                     f"mod archive {loc.archive}, which is not mounted; cannot copy it into this mod")
                key = (loc.archive, loc.part, loc.sub, loc.offset, loc.size)
                got = embedded.get(key)
                if got is None:
                    raw = src.read(loc.part, loc.sub, loc.offset, loc.size)
                    got = embedded[key] = (w.add_blob(raw, next_record=True), decomp)
                    decomp = (decomp + ident.body_size + ident.ref_size + 15) & ~15
                    n_emb += 1; sz_emb += len(raw)
                loc.offset, loc.decomp_offset = got
                loc.archive = package
                loc.sub_part = SUB_MAIN
            if n_emb:
                lines.append(f"  copied {n_emb} resource(s) ({sz_emb:,} bytes) from other mods' archives into this one "
                             f"(their dlcindex differs between PCs)")
        pending.append((h, m))
    for path_name, payload, compress in files:      # whole files first, manifests last
        blob = cdrm.compress(payload) if compress else payload
        h = fnv1a64(tiger_path(path_name))
        off = w.add_blob(blob, next_record=False)
        w.records.append((h, len(blob), off, SUB_MAIN))
        lines.append(f"  file {path_name}  hash 0x{h:016X}: {len(payload):,} bytes"
                     + (" (CDRM)" if compress else " (stored as-is)"))
    for h, m in pending:
        w.add_record(h, cdrm.compress(m.serialize()))
    base = out_dir / f"bigfile._mod.{mod_name}.000"
    tiger = Path(str(base) + ".000.tiger")
    nfo = Path(str(base) + ".000.nfo")
    w.write(tiger)
    bap, steam = base_nfo_fields(game_dir) if game_dir else (1737051083, "custom steamID:997070")
    nfo.write_text(nfo_text(mod_name, package, bap, steam), newline="\n")
    lines.append(f"wrote {tiger.name} ({tiger.stat().st_size:,} bytes, dlcindex {package}) and {nfo.name}")
    return tiger, nfo, lines


def lint(tiger: Path, expect: List[str], files: Optional[List[str]] = None) -> List[str]:
    """Re-read our archive with avtool's own reader; every record inside, every manifest parses.

    ``files`` are whole-file records (no manifest): only their presence and bounds are checked.
    """
    from ..archive.tiger import TigerSet
    problems = []
    nfo = Path(str(tiger)[:-6] + ".nfo")
    s = TigerSet(nfo, None)
    size = tiger.stat().st_size
    hashes = {int(x) for x in s.records["hash"]}
    for n in list(expect) + list(files or []):
        if fnv1a64(tiger_path(n)) not in hashes:
            problems.append(f"record for {n} missing")
    raw = {fnv1a64(tiger_path(n)) for n in (files or [])}
    for row in range(len(s.records)):
        off, sz = int(s.records["offset"][row]), int(s.records["size"][row])
        if off + sz > size:
            problems.append(f"record {row} past end of file")
            continue
        if int(s.records["hash"][row]) in raw:
            if not sz:
                problems.append(f"record {row}: whole-file record is empty")
            continue
        data = cdrm.maybe_decompress(s.read_record(row))
        if not Manifest.looks_like(data):
            problems.append(f"record {row}: not a manifest")
            continue
        m = Manifest.parse(data)
        tags: Dict[int, set] = {}
        for i, l in zip(m.ids, m.locs):
            if l.key & 0xFFFFFFFF != (i.res_type << 24) | i.res_id:
                problems.append(f"{i.type_name} {i.res_id} chunk {l.chunk}: location key 0x{l.key:X} does not match "
                                f"type/id (vanilla rule: chunk << 32 | type << 24 | id)")
            tags.setdefault(i.name_hash, set()).add((i.res_type, i.res_id, l.chunk))
            if l.archive == s.dlcindex:
                if l.offset + l.size > size:
                    problems.append(f"{i.type_name} {i.res_id}: location past end of file")
                    continue
                d = cdrm.maybe_decompress(s.read(l.part, l.sub, l.offset, l.size))
                if len(d) != i.body_size + i.ref_size:
                    problems.append(f"{i.type_name} {i.res_id}: size {len(d)} != body+refs {i.body_size + i.ref_size}")
                # the separator the game's stream reader expects after every blob it walks over
                pad_to = (l.offset + l.size + 15) & ~15
                if pad_to + len(NEXT_RECORD) <= size and s.read(l.part, l.sub, pad_to, len(NEXT_RECORD)) != NEXT_RECORD:
                    problems.append(f"{i.type_name} {i.res_id}: no NEXT_RECORD separator after its blob "
                                    f"(expected at 0x{pad_to:X})")
        dup = [(h, sorted(ks)) for h, ks in tags.items() if len({k[:2] for k in ks}) > 1]
        if dup:
            log.info("record %d: %d identity tags shared by different resources (vanilla does this for "
                     "identical bytes): %s", row, len(dup), dup[:3])
    s.close()
    return problems


def renumber(src: Path, dst_dir: Path, package: int, mod_name: Optional[str] = None,
             game_dir: Optional[Path] = None, relink=None) -> Tuple[Path, Path, List[str]]:
    """Copy an avtool-built mod archive under a different dlcindex.

    The index is stored in the header, in every record, in the .nfo and in each manifest entry that
    points into the archive itself.  ``build`` writes every resource blob first and the manifests
    last, so the resource bytes stay where they are and only the manifests are rewritten (same
    record count, so the header size and data start do not change)."""
    src = Path(src)
    data = src.read_bytes()
    magic, ver, parts, count, old = struct.unpack_from("<4sIIII", data, 0)
    if magic != MAGIC or ver != VERSION or parts != 1:
        raise ValueError(f"{src.name}: not a single-part avtool mod archive")
    if package < FIRST_MOD_DLCINDEX:
        raise ValueError(f"dlcindex must be >= {FIRST_MOD_DLCINDEX}")
    name = mod_name or re.fullmatch(r"bigfile\._mod\.(.+)\.000\.000\.tiger", src.name).group(1)
    recs = [struct.unpack_from("<QIIIHH", data, 0x3C + 24 * k) for k in range(count)]
    first = min(r[3] for r in recs)
    seq = []                       # (hash, sub_part, manifest or None, whole-file bytes or None)
    for h, _ff, size, off, _pk, sp in sorted(recs, key=lambda r: r[3]):
        d = cdrm.maybe_decompress(data[off:off + size])
        if not Manifest.looks_like(d):            # a whole replaced file (e.g. .mul audio): keep as stored
            seq.append((h, sp, None, data[off:off + size]))
            continue
        m = Manifest.parse(d)
        for i, l in zip(m.ids, m.locs):
            if l.archive == old:
                if l.offset + l.size > first:
                    raise ValueError(f"{src.name}: resource data after the manifests; rebuild the mod instead")
                l.archive = package
            elif l.archive >= FIRST_MOD_DLCINDEX and relink is not None:
                relink(i, l)                       # another mod's resource: point at this PC's copy of it
        seq.append((h, sp, m, None))
    hdr = bytearray(struct.pack("<4sIIII", MAGIC, VERSION, 1, count, package))
    hdr += data[0x14:0x3C]
    body = bytearray(data[len(hdr) + 24 * count:first])
    out_recs = []
    pos = first
    blobs = bytearray()
    for h, sp, m, raw in seq:
        b = cdrm.compress(m.serialize()) if m is not None else raw
        out_recs.append((h, len(b), pos, sp))
        blobs += b; pos += len(b)
        pad = (-pos) % 0x10
        blobs += bytes(range(1, pad + 1)); pos += pad
    for h, size, off, sp in sorted(out_recs):
        hdr += struct.pack("<QIIIHH", h, 0xFFFFFFFF, size, off, package, sp)
    dst_dir = Path(dst_dir); dst_dir.mkdir(parents=True, exist_ok=True)
    tiger = dst_dir / f"bigfile._mod.{name}.000.000.tiger"
    nfo = dst_dir / f"bigfile._mod.{name}.000.000.nfo"
    tmp = tiger.with_suffix(".tiger.tmp")
    tmp.write_bytes(bytes(hdr) + bytes(body) + bytes(blobs))
    tmp.replace(tiger)
    bap, steam = base_nfo_fields(game_dir) if game_dir else (1737051083, "custom steamID:997070")
    nfo.write_text(nfo_text(name, package, bap, steam), newline="\n")
    return tiger, nfo, [f"{name}: dlcindex {old} -> {package} ({sum(1 for _h, _s, m, _r in seq if m is not None)} DRMs, "
                        f"{sum(1 for _h, _s, m, _r in seq if m is None)} whole files)"]
