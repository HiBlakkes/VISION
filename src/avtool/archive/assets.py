"""Backend-neutral asset objects consumed by the format parsers and exporters.

A *logical asset* is everything one manifest holds for a (type, id): a model
header + model data, or a texture's chunk 0 + mip chunks + ultra variant.
Each piece is a :class:`Part` with a lazy ``load()``, so listing a DRM never
touches resource payloads.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .drm import RES_TYPES, SUB_MAIN


@dataclass
class Part:
    chunk: int
    sub: int                      # 0x3F main, else sub-archive id (e.g. ultra)
    sub_type: int                 # Identification sub type (Model: 26 = header)
    size: int                     # decompressed size if known, else on-disk size
    loader: Callable[[], bytes]
    source: str = ""              # human-readable origin (archive/offset or file path)
    ref_size: int = -1            # relocation table size (-1 = unknown: infer from the payload)
    _cache: Optional[bytes] = field(default=None, repr=False)

    def load(self) -> bytes:
        if self._cache is None:
            self._cache = self.loader()
        return self._cache

    def drop(self) -> None:
        self._cache = None


@dataclass
class LogicalAsset:
    res_type: int
    res_id: int
    owner: str                    # DRM name (or folder) it came from
    parts: List[Part] = field(default_factory=list)
    label: str = ""               # file name for loose files in folder mode

    @property
    def type_name(self) -> str:
        return RES_TYPES.get(self.res_type, f"type{self.res_type}")

    @property
    def size(self) -> int:
        return sum(p.size for p in self.parts)

    @property
    def key(self) -> str:
        return f"{self.type_name}:{self.res_id}"

    def chunks(self, sub: Optional[int] = None) -> Dict[int, bytes]:
        return {p.chunk: p.load() for p in self.parts if sub is None or p.sub == sub}

    def describe(self) -> str:
        bits = [f"chunk{p.chunk}" + ("" if p.sub == SUB_MAIN else f"/sub{p.sub:02X}") for p in self.parts]
        return f"{self.key} ({len(self.parts)} parts: {', '.join(bits)})"


def group_parts(items) -> List[LogicalAsset]:
    """items: iterable of (res_type, res_id, owner, Part) -> grouped, manifest order kept."""
    groups: "OrderedDict[tuple, LogicalAsset]" = OrderedDict()
    for rt, rid, owner, part in items:
        a = groups.get((rt, rid))
        if a is None:
            a = groups[(rt, rid)] = LogicalAsset(rt, rid, owner)
        a.parts.append(part)
    return list(groups.values())
