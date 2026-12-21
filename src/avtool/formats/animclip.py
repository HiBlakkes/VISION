"""Animation clip tracks (type 2): decode both game layouts, encode the batch layout.

Canonical units everywhere above the byte level: rotation = rotation vector in radians,
position = centimetres (local to the parent bone, game axes), scale = factors.  NaN marks a
component the clip does not store (the bone's rest value applies).

  batch     (pointers +0xB8..+0xE0)  rotation stored as angle/pi, position in metres
  keyframe  (pointers +0x60..+0x78)  rotation stored in radians, position in centimetres

Format knowledge ported from arcusmaximus/TrRebootModTools (MIT License, Copyright (c) 2023
arcusmaximus): https://github.com/arcusmaximus/TrRebootModTools
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .dtp import DTP, ENTRY_FMT, SLOT_ORDER

ROT, POS, SCL = 0, 1, 2
_RATES = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23]
_E16 = _RATES.index(16)
_BATCH_PTRS = (0x60, 0xB8, 0xC0, 0xC8, 0xD0, 0xD8, 0xE0, 0xF0)
_PAD = 16                      # zero bytes the game leaves after every batch
MAX_FRAMES = 255 * 16          # the batch count is one byte


class ClipError(ValueError):
    pass


@dataclass
class ClipData:
    nframes: int
    ms_per_frame: int
    bones: List[int]                                  # global bone ids, clip order
    tracks: Dict[int, Dict[int, np.ndarray]] = field(default_factory=dict)   # gid -> attr -> (nframes, 3)
    layout: str = "batch"
    extra_tables: bool = False                        # optional tables a re-encode does not carry over


# ---------------------------------------------------------------- decode
class _Bits:
    def __init__(self, b: bytes, p: int):
        self.b, self.p, self.cur, self.rem = b, p, 0, 0

    def read(self, n: int) -> int:
        r = 0
        while n:
            if not self.rem:
                self.cur = int.from_bytes(self.b[self.p:self.p + 8].ljust(8, b"\0"), "big")
                self.rem = 64
                self.p += 8
            k = min(n, self.rem)
            r = (r << k) | ((self.cur >> (self.rem - k)) & ((1 << k) - 1))
            n -= k
            self.rem -= k
        return r


def decode(raw: bytes) -> ClipData:
    """``raw`` = the resource as exported (relocation table + body)."""
    try:
        d = DTP(raw)
        b = bytes(d.body)
        ptr = dict(d.slots[0])
        nf, msf, nb = struct.unpack_from("<HHH", b, 0x34)
        ids = dict(d.slots[6])
        extra = any(o in ptr for o in (0x80, 0x88, 0x90, 0x98, 0xA0, 0xA8))
        if 0xB8 in ptr:
            return _checked(_decode_batch(b, ptr, ids, nf, msf, nb, extra))
        if 0x68 in ptr:
            return _checked(_decode_keyframe(b, ptr, ids, nf, msf, nb, extra))
    except ClipError:
        raise
    except Exception as e:  # noqa: BLE001 - truncated/unknown data must not look like a crash
        raise ClipError(f"cannot decode this clip: {type(e).__name__}: {e}") from None
    raise ClipError("this animation holds no bone tracks in a known layout")


def _checked(clip: ClipData) -> ClipData:
    """Refuse a clip that "decodes" into nonsense (a layout variant we do not read correctly)."""
    for gid, tr in clip.tracks.items():
        for a, v in tr.items():
            nan = np.isnan(v)
            bad = np.isinf(v).any() or (np.abs(v[~nan]) > 1e5).any()
            if clip.layout == "batch":
                bad = bad or nan.any()
            if bad:
                raise ClipError("this clip uses a layout variant that is not decoded correctly yet")
    return clip


def _decode_batch(b, ptr, ids, nf, msf, nb, extra) -> ClipData:
    bones = [int(v) for _, v in sorted(ids.items())][:nb]
    if len(bones) < nb:
        raise ClipError("bone id list is shorter than the bone count")
    k = 3 if b[0xB2] else 2        # tracks per bone: rotation, position (+ scale); 0 at 0xB2 = no scale channel
    n = nb * k
    nw = (n + 31) // 32
    absent = struct.unpack_from(f"<{nw}I", b, ptr[0xB8])
    fixed = struct.unpack_from(f"<{nw}I", b, ptr[0xC0])
    out = np.full((nf, n, 3), np.nan)
    anim, o = [], ptr.get(0xC8, 0)
    present = []
    for i in range(n):
        if (absent[i // 32] >> (31 - i % 32)) & 1:
            continue
        present.append(i)
        if (fixed[i // 32] >> (31 - i % 32)) & 1:
            out[:, i] = struct.unpack_from("<3f", b, o)
            o += 12
        else:
            anim.append(i)
    na = len(anim)
    nbatch = b[0xB0]
    if na:
        adj = np.frombuffer(b, "<f4", na * 6, ptr[0xD0]).reshape(na, 6).astype(np.float64)
        sizes = struct.unpack_from(f"<{nbatch}H", b, ptr[0xD8])
        pos = ptr[0xE0]
        npk = (na * 4 + 31) // 32
        for bi, size in enumerate(sizes):
            p = pos
            pos += size * 4
            pk = struct.unpack_from(f"<{npk}I", b, p)
            p += 4 * npk
            rates = [_RATES[(pk[k // 8] >> (28 - (k % 8) * 4)) & 15] for k in range(na)]
            ab = np.frombuffer(b, np.uint8, na * 6, p).reshape(na, 3, 2).astype(np.float64)
            p = (p + na * 6 + 3) // 4 * 4
            f0, f1 = bi * 16, min(bi * 16 + 16, nf)
            u = np.zeros((f1 - f0, na, 3))
            u[:] = (ab[:, :, 0] + ab[:, :, 1] * 256) / 65535          # rate 0: one u16 per component
            coded = [k for k in range(na) if rates[k]]
            if coded:
                br = _Bits(b, p)
                vals = [[br.read(rates[k]) / ((1 << rates[k]) - 1) for k in coded for _ in range(3)]
                        for _f in range(f1 - f0)]
                v = np.array(vals).reshape(f1 - f0, len(coded), 3)
                u[:, coded] = v * (ab[coded, :, 1] / 255) + ab[coded, :, 0] / 255
            out[f0:f1, anim] = u * adj[:, 3:] + adj[:, :3]
    clip = ClipData(nf, msf, bones, {}, "batch", extra)
    for i in present:
        a = i % k
        v = out[:, i] * (math.pi if a == ROT else 100.0 if a == POS else 1.0)
        clip.tracks.setdefault(bones[i // k], {})[a] = v
    return clip


class _Reader:
    def __init__(self, b: bytes, p: int):
        self.b, self.p = b, p

    def u8(self):
        v = self.b[self.p]; self.p += 1; return v

    def unpack(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.p)[0]; self.p += struct.calcsize(fmt); return v


def _signed(x: int, bits: int) -> int:
    return -((~x & ((1 << (bits - 1)) - 1)) + 1) if x & (1 << (bits - 1)) else x


def _channel(b: bytes, nf: int, m: _Reader, v: _Reader) -> List[float]:
    if nf == 1:
        return [v.unpack("<f")]
    h = m.unpack("<H")
    t = h & 3
    if t == 1:
        return [v.unpack("<f")] * nf
    if t == 3:
        return [(h >> 2) / 4096.0] * nf
    if t == 0:
        enc = m.unpack("<H")
        if enc == 0:
            return [v.unpack("<f") for _ in range(nf)]
        if enc != 1:
            raise ClipError(f"unknown baked channel encoding {enc}")
        out = [v.unpack("<h") / 4096.0 for _ in range(nf)]
        if nf & 1:
            v.p += 2
        return out
    enc, size = (h >> 2) & 3, (h >> 4) & 3                      # linear keyframes
    if size == 0:
        vs, ds = (h >> 6) & 0x1F, h >> 11
    elif size == 1:
        ds, vs = m.u8(), m.u8()
    elif size == 2:
        ds, vs = m.unpack("<H"), m.unpack("<H")
    else:
        raise ClipError("unknown keyframe size encoding")
    dp = m.p
    durs, frame, half = [], 1, []

    def nibble():
        if half:
            return half.pop()
        x = m.u8()
        half.append(x >> 4)
        return x & 15
    while frame < nf:
        d = nibble()
        if d == 15:
            lo = nibble()
            d = (nibble() << 4) | lo
        if d > 0:
            durs.append(d)
            frame += d
    m.p = dp + ((ds + 1) & ~1)
    vp = v.p
    vals = []
    for _ in range(len(durs) + 1):
        if enc == 0:
            vals.append(v.unpack("<f"))
        elif enc == 1:
            vals.append(v.unpack("<h") / 4096.0)
        elif enc == 2:
            x = v.u8()
            if x & 0x80:
                x = _signed(((x & 0x7F) << 8) | v.u8(), 15)
            else:
                x = _signed(x, 7) * 4
            vals.append(x / 64.0)
        else:
            x = v.u8()
            if x == 0x80:
                x = _signed((v.u8() << 8) | v.u8(), 16)
            else:
                x = _signed(x, 8) * 0x20
            vals.append(x / 4096.0)
    v.p = vp + ((vs + 3) & ~3)
    out = [0.0] * nf
    out[0] = vals[0]
    si = st = 0
    for fr in range(1, nf):
        if fr == st + durs[si]:
            out[fr] = out[st] + vals[si + 1]
            si += 1
            st = fr
        else:
            out[fr] = out[st] + vals[si + 1] * (fr - st) / durs[si]
    return out


def _decode_keyframe(b, ptr, ids, nf, msf, nb, extra) -> ClipData:
    raw = struct.unpack_from(f"<{nb}H", b, ptr[0x60])
    bones = [int(ids.get(ptr[0x60] + 2 * k, raw[k])) for k in range(nb)]
    flags, m, v = _Reader(b, ptr[0x68]), _Reader(b, ptr[0x70]), _Reader(b, ptr[0x78] + 4)
    clip = ClipData(nf, msf, bones, {}, "keyframe", extra)
    for g in bones:
        f = flags.u8()
        if f & 0x88:
            f = ((flags.u8() << 8) | f) & 0x7777
        for a in range(3):
            comp = [None] * 4
            for e in range(4):
                if f & 1:
                    comp[e] = _channel(b, nf, m, v)
                f >>= 1
            if any(c is not None for c in comp[:3]):
                arr = np.full((nf, 3), np.nan)
                for e in range(3):
                    if comp[e] is not None:
                        arr[:, e] = comp[e]
                clip.tracks.setdefault(g, {})[a] = arr
    return clip


# ---------------------------------------------------------------- encode
class _BitWriter:
    def __init__(self):
        self.words, self.cur, self.n = [], 0, 0

    def write16(self, v: int):
        self.cur = (self.cur << 16) | v
        self.n += 16
        if self.n == 64:
            self.words.append(self.cur)
            self.cur = self.n = 0

    def bytes(self) -> bytes:
        w = list(self.words)
        if self.n:
            w.append(self.cur << (64 - self.n))
        return b"".join(x.to_bytes(8, "big") for x in w)


def encode(template: bytes, clip: ClipData, res_id: int) -> bytes:
    """A batch-layout resource for ``clip``.  ``template`` is the clip it replaces: its bounds,
    frame rate and flags are kept.  Every track must be fully finite."""
    d = DTP(template)
    nf, bones = clip.nframes, clip.bones
    if not 1 <= nf <= MAX_FRAMES:
        raise ClipError(f"{nf} frames; a clip holds 1 to {MAX_FRAMES}")
    nb = len(bones)
    n = nb * 3
    nw = (n + 31) // 32
    absent, fixed = [0] * nw, [0] * nw
    anim_tracks, fixed_values = [], []
    for k, gid in enumerate(bones):
        for a in range(3):
            i = k * 3 + a
            v = clip.tracks.get(gid, {}).get(a)
            if v is None:
                absent[i // 32] |= 1 << (31 - i % 32)
                continue
            if v.shape != (nf, 3) or not np.isfinite(v).all():
                raise ClipError(f"bone {gid}: track {a} is incomplete")
            v = v / (math.pi if a == ROT else 100.0 if a == POS else 1.0)
            if np.abs(v - v[0]).max() <= 1e-6:
                fixed[i // 32] |= 1 << (31 - i % 32)
                fixed_values.append(v[0])
            else:
                anim_tracks.append(v)
    na = len(anim_tracks)
    nbatch = (nf + 15) // 16
    batches = []
    rng = b""
    if na:
        stack = np.stack(anim_tracks, 1)                       # (nf, na, 3)
        mn = stack.min(0)
        span = stack.max(0) - mn
        span[span <= 1e-12] = 1.0
        rng = np.concatenate([mn, span], 1).astype("<f4").tobytes()
        # normalise against the float32 values the game will read back
        stored = np.frombuffer(rng, "<f4").reshape(na, 6).astype(np.float64)
        u = np.clip((stack - stored[:, :3]) / stored[:, 3:], 0.0, 1.0)
        npk = (na * 4 + 31) // 32
        for bi in range(nbatch):
            ub = u[bi * 16:bi * 16 + 16]
            lo, hi = ub.min(0), ub.max(0)
            m = np.clip(np.floor(lo * 255 + 1e-9), 0, 255)
            s = np.clip(np.ceil(np.maximum(hi - m / 255, 0) * 255 - 1e-9), 1, 255)
            const = (hi - lo).max(1) <= 1e-9                   # per track
            ab = np.stack([m, s], -1).astype(np.uint8)         # (na, 3, 2)
            if const.any():
                q16 = np.clip(np.rint(ub[0, const] * 65535), 0, 65535).astype("<u2")
                ab[const] = np.frombuffer(q16.tobytes(), np.uint8).reshape(-1, 3, 2)
            pk = [0] * npk
            for k in range(na):
                if not const[k]:
                    pk[k // 8] |= _E16 << (28 - (k % 8) * 4)
            q = np.clip(np.rint((ub - m / 255) / (s / 255) * 65535), 0, 65535).astype(np.int64)
            bw = _BitWriter()
            for x in q[:, ~const].ravel().tolist():
                bw.write16(x)
            blob = struct.pack(f"<{npk}I", *pk) + ab.tobytes()
            blob += b"\0" * (-len(blob) % 4) + bw.bytes() + b"\0" * _PAD
            blob += b"\0" * (-len(blob) % 4)
            if len(blob) // 4 > 0xFFFF:
                raise ClipError("a 16-frame batch is too large for this format")
            batches.append(blob)
    else:
        nbatch = 0
    sizes = b"".join(struct.pack("<H", len(x) // 4) for x in batches)
    sizes += b"\0" * (-len(sizes) % 4)
    ids = struct.pack("<H", 0xD00F) * nb
    ids += b"\0" * (-len(ids) % 4)

    hdr = bytearray(0xF8)
    hdr[:0x44] = bytes(d.body[:0x44])
    struct.pack_into("<H", hdr, 0x34, nf)
    struct.pack_into("<H", hdr, 0x38, nb)
    hdr[0x3A:0x40] = bytes(6)
    hdr[0xB0], hdr[0xB2], hdr[0xB3] = nbatch, 1, 1
    regions = [struct.pack(f"<{nw}I", *absent), struct.pack(f"<{nw}I", *fixed),
               np.asarray(fixed_values, "<f4").tobytes(), rng, sizes, b"".join(batches)]
    body = bytearray(hdr) + ids
    targets = {0x60: 0xF8}
    for off, reg in zip((0xB8, 0xC0, 0xC8, 0xD0, 0xD8, 0xE0), regions):
        targets[off] = len(body)
        body += reg
    targets[0xF0] = len(body)
    body += b"\0" * 4

    slots = {k: [] for k in SLOT_ORDER}
    slots[0] = [(o, targets[o]) for o in _BATCH_PTRS]
    slots[5] = [(0x30, res_id)]
    slots[6] = [(0xF8 + 2 * k, int(g)) for k, g in enumerate(bones)]
    tbl = bytearray(struct.pack("<7I", *[len(slots.get(i, [])) for i in range(7)]))
    for k in SLOT_ORDER:
        for e in slots[k]:
            tbl += struct.pack(ENTRY_FMT.get(k, "<II"), *e)
    while len(tbl) % 16:
        tbl += d.pad
    return bytes(tbl) + bytes(body)
