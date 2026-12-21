"""Pre-flight validation gate for custom character/weapon meshes and .drm sections.

Modeled after Avengers Workshop's suitcraft/sc_overify.c and sc_gate.c to catch
engine-crashing bounds, bone-index, and section-fixup issues before repacking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass
class VerifyResult:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def verify_mesh_buffers(
    vertices_count: int,
    indices: Sequence[int],
    bone_indices: Iterable[int] = (),
    max_bones: int = 256,
) -> VerifyResult:
    """Validate vertex/index buffer bounds and bone-index ranges."""
    res = VerifyResult()
    if vertices_count <= 0:
        res.fail("Mesh has 0 vertices")
        return res
    if len(indices) % 3 != 0:
        res.fail(f"Index count ({len(indices)}) is not a multiple of 3")
    if indices:
        max_idx = max(indices)
        min_idx = min(indices)
        if min_idx < 0 or max_idx >= vertices_count:
            res.fail(
                f"Index out of bounds: [{min_idx}, {max_idx}] for {vertices_count} vertices"
            )
    for b in bone_indices:
        if b < 0 or b >= max_bones:
            res.fail(f"Bone index {b} out of range [0, {max_bones})")
            break
    return res


def verify_drm_section(data: bytes, expected_min_size: int = 16) -> VerifyResult:
    """Basic structural check on a .drm section payload before packaging."""
    res = VerifyResult()
    if len(data) < expected_min_size:
        res.fail(f"DRM section too small: {len(data)} bytes < {expected_min_size}")
        return res
    if len(data) % 4 != 0:
        res.warn(f"DRM section length ({len(data)}) is not 4-byte aligned")
    return res


def normalize_material_tex_name(name: str) -> str:
    """Normalize texture/material names using Workshop's charimport rules."""
    s = name.strip().lower()
    for prefix in ("tex_", "tx_", "mat_", "mi_", "t_", "m_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    parts = s.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        s = parts[0]
    return s
