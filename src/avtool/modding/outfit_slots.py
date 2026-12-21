"""Outfit & existing character body-slot and facial morph validation helpers.

Modeled after Avengers Workshop's herobody.c, outfit.c, and render/face/.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

STANDARD_BODY_SLOTS = (
    "head",
    "hair",
    "torso",
    "arms",
    "hands",
    "legs",
    "feet",
    "cape_or_attach",
)


def validate_outfit_slots(present_slots: Iterable[str]) -> Dict[str, List[str]]:
    """Check an outfit/character assembly against standard hero body slots."""
    present = {s.strip().lower() for s in present_slots}
    missing = [s for s in STANDARD_BODY_SLOTS if s not in present and s != "cape_or_attach"]
    unknown = sorted(s for s in present if s not in STANDARD_BODY_SLOTS)
    return {"missing_core": missing, "unknown": unknown}


def validate_morph_deltas(delta_count: int, vertex_count: int) -> bool:
    """Verify facial morph target delta count matches the target head mesh."""
    return delta_count > 0 and vertex_count > 0 and delta_count <= vertex_count
