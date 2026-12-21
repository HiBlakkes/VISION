"""Skeletons: DTP resources with sub type 105.

Decoded 2026-10-19 (crowd, Iron Man, Thor, Cap, Widow, Ms. Marvel, Hulk skeletons):

  body
    0x00 ptr -> 8-byte slot holding ptr -> bone array (always 0xA8 -> 0xC0 so far)
    0x08 u16 bone count      0x0A u16 flags
    0x30 ptr -> u16[count]   GLOBAL BONE IDS, written at load time from reloc slot 6
                             entries (offset, value); on disk the array holds 0xD00F filler
    0x10..0x90 more ptrs (index lists / per-bone u8 classes; not needed for export)
  bone (0x60 bytes)
    0x00 f32[4] local translation (relative to parent, w = 0)
    0x10 f32[16] world bind matrix, row-major, translation in row 3 (game space: Z-up cm)
    0x50 i32 parent (-1 = root)    0x54 u32 flags    0x58 8 bytes 0

Global bone ids are shared across ALL characters: every hero and the crowd share a
122-bone core with identical ids and hierarchy; heroes append their own ids.  Bind poses
are per body type (male heroes and crowd identical to <1 mm; female ~12 cm different).
A mesh's bone index i is skeleton bone i (verified: Iron Man vertices sit a median 15 cm
from their dominant bone).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .reloc import parse_refs

SKELETON_DTP_SUBTYPE = 105
BONE = 0x60


@dataclass
class Skeleton:
    res_id: int
    world: np.ndarray        # (n, 4, 4) row-major game-space bind matrices
    local_t: np.ndarray      # (n, 3) local translations
    parents: np.ndarray      # (n,) int
    global_ids: np.ndarray   # (n,) int, -1 = unknown
    flags: int
    source: str = ""

    @property
    def n(self) -> int:
        return len(self.parents)

    @property
    def positions(self) -> np.ndarray:
        return self.world[:, 3, :3]

    def to_dict(self) -> dict:
        return {"res_id": self.res_id, "bones": self.n, "source": self.source,
                "parents": self.parents.tolist(), "global_ids": self.global_ids.tolist(),
                "bind_positions_cm": np.round(self.positions, 4).tolist()}


def parse_skeleton(res_id: int, payload: bytes, ref_size: int, source: str = "") -> Skeleton:
    t = parse_refs(payload, ref_size if ref_size >= 0 else None)
    body = payload[(ref_size if ref_size >= 0 else t.size):]
    ptr = dict(t.internal)
    n, flags = struct.unpack_from("<HH", body, 8)
    slot = ptr.get(0)
    base = ptr.get(slot) if slot is not None else None
    if base is None or base + n * BONE > len(body):
        raise ValueError(f"skeleton {res_id}: bone array pointer missing or out of range")
    rec = np.frombuffer(body, np.uint8, n * BONE, base).reshape(n, BONE)
    f = np.frombuffer(rec[:, :0x50].tobytes(), "<f4").reshape(n, 20)
    parents = np.frombuffer(rec[:, 0x50:0x54].tobytes(), "<i4").astype(np.int64)
    if n and (parents[0] >= 0 or np.any(parents[1:] >= np.arange(1, n))):
        raise ValueError(f"skeleton {res_id}: parent indices are not topologically ordered")
    gids = np.full(n, -1, np.int64)
    g0 = ptr.get(0x30)
    if g0 is not None:
        for off, val in t.other.get(6, []):
            k = (off - g0) // 2
            if 0 <= k < n and (off - g0) % 2 == 0:
                gids[k] = val
    return Skeleton(res_id, f[:, 4:20].reshape(n, 4, 4).astype(np.float64), f[:, :3].astype(np.float64),
                    parents, gids, flags, source)


def vertex_fit(skel: Skeleton, nesh, sample: int = 4000) -> dict:
    """How well a mesh sits on a skeleton: distance from vertices to their dominant bone."""
    dists, outside, total = [], 0.0, 0.0
    pos = skel.positions
    for mi, m in enumerate(nesh.meshes):
        D = nesh.decode(mi)
        if "SkinIndices" not in D or "Position" not in D or not m.bone_palette:
            continue
        try:
            j, w = nesh.skin(mi, D)
        except ValueError:
            continue
        if j is None:
            continue
        outside += float(w[j >= skel.n].sum()); total += float(w.sum())
        step = max(1, len(j) // sample)
        jj, ww, P = j[::step], w[::step], D["Position"][::step]
        dom = jj[np.arange(len(jj)), ww.argmax(1)]
        ok = dom < skel.n
        dists.append(np.linalg.norm(P[ok] - pos[dom[ok]], axis=1))
    d = np.concatenate(dists) if dists else np.zeros(0)
    return {"median_cm": float(np.median(d)) if len(d) else None,
            "p95_cm": float(np.percentile(d, 95)) if len(d) else None,
            "weight_on_missing_bones": round(outside / total, 4) if total else 0.0}
