"""Tiger sector cipher (Marvel's Avengers shipped bigfiles).

Port of the user's ``avengers_mod_packager/tigercrypt.py`` (itself a port of
TigerDecrypt v2.8.2 / Avengers.exe 0x12CFAD3), with two changes:

* no ``pefile`` dependency: a ~30-line PE section reader pulls the key tables
  out of ``TigerDecrypt.exe``;
* a numpy path that decrypts many sectors at once.  The cipher is a byte-wise
  feedback cipher *within* a 0x800 sector, but every sector is independent, so
  we vectorise across sectors and loop over the 2048 byte positions.

Verified 2026-10-19: identical output to the reference implementation, and
records in parts .000-.010 / sub-archives decrypt to 'CDRM' at their offsets.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO, Dict, List

try:
    import numpy as np
except ImportError:  # pure-Python fallback still works, just slower
    np = None

SECTOR = 0x800

# RVAs inside TigerDecrypt.exe v2.8.2 (.data) -------------------------------
RVA_PEARSON = 0x5940      # 256 B Pearson table
RVA_BASE_STATE = 0x5040   # 256 B base state used to unwrap the stored keys
RVA_PERMUTATION = 0x3440  # 256 B permutation used by cipher set 1 (update1)
RVA_KEY_PTRS = 0x33F0     # 3 x u64 pointers -> encrypted 256 B key per set
# Cipher set per archive set: 0 = base bigfile, 1 = update1, 2 = update2.
NUM_SETS = 3

# Below this many sectors the per-call numpy overhead outweighs the gain.
_NUMPY_MIN_SECTORS = 12


class _PE:
    """Minimal PE reader: maps RVAs to file bytes via the section table."""

    def __init__(self, data: bytes):
        self.data = data
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            raise ValueError("not a PE file")
        nsec, = struct.unpack_from("<H", data, pe + 6)
        opt_size, = struct.unpack_from("<H", data, pe + 20)
        opt = pe + 24
        magic, = struct.unpack_from("<H", data, opt)
        self.image_base = (struct.unpack_from("<Q", data, opt + 24)[0] if magic == 0x20B
                           else struct.unpack_from("<I", data, opt + 28)[0])
        self.sections = []
        sec = opt + opt_size
        for i in range(nsec):
            vsize, va, rsize, rptr = struct.unpack_from("<IIII", data, sec + 40 * i + 8)
            self.sections.append((va, max(vsize, rsize), rptr, rsize))

    def get(self, rva: int, n: int) -> bytes:
        for va, vsz, rptr, rsz in self.sections:
            if va <= rva < va + vsz:
                off = rva - va
                out = self.data[rptr + off: rptr + min(off + n, rsz)]
                return out + bytes(n - len(out))  # zero-fill .bss tail
        raise ValueError(f"RVA 0x{rva:X} not in any section")

    def ptr(self, rva: int) -> int:
        return struct.unpack("<Q", self.get(rva, 8))[0] - self.image_base


def _feedback_decrypt(buf: bytearray, seed: int, state: bytes) -> None:
    S = bytearray(state)
    i = seed & 0xFF
    prev = 0
    for j in range(len(buf)):
        c = buf[j]
        buf[j] = S[i] ^ S[prev] ^ c
        S[(prev + i) & 0xFF] = c
        prev = c
        i = (i + 1) & 0xFF


class TigerKeys:
    """Key material + sector decryption.  Build with :meth:`default` or :meth:`from_exe`."""

    def __init__(self, pearson: bytes, work: List[bytes], perm: bytes):
        self.P = pearson
        self.work = work          # [cipher set] -> unwrapped 256 B key state
        self.Q = perm
        self._state_cache: Dict[tuple, bytes] = {}

    @classmethod
    def default(cls) -> "TigerKeys":
        """Load bundled keys from data/tiger_keys.json."""
        import json
        key_file = Path(__file__).resolve().parent.parent / "data" / "tiger_keys.json"
        if not key_file.exists():
            raise FileNotFoundError(f"Bundled keys not found at {key_file}")
        with open(key_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        P = bytes.fromhex(data["P"])
        Q = bytes.fromhex(data["Q"])
        work = [bytes.fromhex(w) for w in data["work"]]
        return cls(P, work, Q)

    @classmethod
    def from_exe(cls, path: str | Path) -> "TigerKeys":
        try:
            p = Path(path)
            if p.is_file():
                pe = _PE(p.read_bytes())
                P = pe.get(RVA_PEARSON, 256)
                T = pe.get(RVA_BASE_STATE, 256)
                Q = pe.get(RVA_PERMUTATION, 256)
                h = 8
                for b in bytes(8):
                    h = P[b ^ h]
                work = []
                for s in range(NUM_SETS):
                    k = bytearray(pe.get(pe.ptr(RVA_KEY_PTRS + 8 * s), 256))
                    _feedback_decrypt(k, h, T)   # stored keys are wrapped with the base state
                    work.append(bytes(k))
                return cls(P, work, Q)
        except Exception:
            pass
        return cls.default()

    # -- per-sector parameters -------------------------------------------
    def seed(self, sector_index: int, part: int) -> int:
        h = 8
        for b in struct.pack("<II", (sector_index << 11) & 0xFFFFFFFF, part):
            h = self.P[b ^ h]
        return h

    def state(self, cipher_set: int, seed: int) -> bytes:
        key = (cipher_set, seed)
        st = self._state_cache.get(key)
        if st is not None:
            return st
        s = bytearray(self.work[cipher_set])
        if cipher_set == 1:      # update1 perturbs the key with the seed
            Q, r10 = self.Q, bytes(s)
            a = (seed ^ 0x59) & 0xFF
            i1 = Q[a]; v1 = s[i1]; i2 = Q[(a + 1) & 0xFF]; v2 = s[i2]
            s[i1] = Q[v2]; s[i2] = Q[Q[v1]]
            r9 = (a + 1 + r10[0x1D] + 1) & 0xFF
            i3 = Q[(r9 + 1) & 0xFF]; i4 = Q[r9]
            v3 = s[i3]; v4 = s[i4]
            s[i4] = Q[v3]; s[i3] = Q[Q[v4]]
        st = self._state_cache[key] = bytes(s)
        return st

    # -- decryption --------------------------------------------------------
    def decrypt_sectors(self, raw: bytes, first_sector: int, part: int, cipher_set: int) -> bytes:
        """Decrypt consecutive sectors starting at ``first_sector`` (last may be short)."""
        n = (len(raw) + SECTOR - 1) // SECTOR
        if np is None or n < _NUMPY_MIN_SECTORS:
            out = bytearray()
            for k in range(n):
                buf = bytearray(raw[k * SECTOR:(k + 1) * SECTOR])
                s = self.seed(first_sector + k, part)
                _feedback_decrypt(buf, s, self.state(cipher_set, s))
                out += buf
            return bytes(out)
        return self._decrypt_np(raw, first_sector, part, cipher_set, n)

    def _decrypt_np(self, raw: bytes, first: int, part: int, cs: int, n: int) -> bytes:
        buf = np.zeros((n, SECTOR), dtype=np.uint8)
        flat = np.frombuffer(raw, dtype=np.uint8)
        buf.reshape(-1)[:len(flat)] = flat
        seeds = np.array([self.seed(first + k, part) for k in range(n)], dtype=np.int64)
        S = np.stack([np.frombuffer(self.state(cs, int(s)), dtype=np.uint8) for s in seeds]).copy()
        rows = np.arange(n)
        out = np.empty_like(buf)
        prev = np.zeros(n, dtype=np.int64)
        for j in range(SECTOR):
            i = (seeds + j) & 0xFF
            c = buf[:, j]
            out[:, j] = S[rows, i] ^ S[rows, prev] ^ c
            S[rows, (prev + i) & 0xFF] = c
            prev = c.astype(np.int64)
        return out.reshape(-1)[:len(raw)].tobytes()

    def read(self, f: BinaryIO, offset: int, size: int, part: int, cipher_set: int) -> bytes:
        """Decrypt an arbitrary byte range of an encrypted part file."""
        if size <= 0:
            return b""
        first = offset // SECTOR
        last = (offset + size - 1) // SECTOR
        f.seek(first * SECTOR)
        raw = f.read((last - first + 1) * SECTOR)
        plain = self.decrypt_sectors(raw, first, part, cipher_set)
        s = offset - first * SECTOR
        return plain[s:s + size]
