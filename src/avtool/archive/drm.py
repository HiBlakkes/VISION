"""DRM v22 manifest ("section list").

A .drm is NOT self-contained: it lists resources and, for each, where its
bytes live inside a tiger set.

    header   7 x u32: version(22) inc_len dep_len pad_len flags count main_index
    ids      count x 32 B  (Identification)
    includes inc_len bytes   (other DRM names, NUL separated)
    deps     dep_len bytes
    locs     count x 24 B  (Location)

Engine reader: Avengers.exe 0x15B3AB0 (checks version 0x16, header size
28 + inc + dep + count*0x38).  Byte-identical round-trip verified.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List

VERSION = 22
HEADER = struct.Struct("<7I")

RES_TYPES = {
    2: "Animation", 5: "Texture", 6: "Sound", 7: "DTP", 8: "Script", 9: "ShaderLib",
    10: "Material", 11: "Object", 12: "Model", 13: "CollisionMesh",
}
# Extensions follow the MA.DRM.Dumper / avengers_mod_packager conventions.
RES_EXT = {2: "maanim", 5: "matexture", 6: "fsb", 7: "madtp", 8: "mascript", 9: "mashaderlib",
           10: "mamaterial", 11: "maobject", 12: "mamodel", 13: "macollision"}

SUB_MAIN = 0x3F


@dataclass
class Identification:
    """32 bytes."""
    body_size: int
    res_type: int
    flags: int
    pad0: int
    name_hash: int
    sub_and_refsize: int
    res_id: int
    locale: int
    pad1: int

    STRUCT = struct.Struct("<IBBhQIIII")

    @property
    def sub_type(self) -> int:          # e.g. Model: 26 = header, else model data
        return (self.sub_and_refsize >> 1) & 0x7F

    @property
    def ref_size(self) -> int:          # size of the relocation table preceding the body
        return (self.sub_and_refsize >> 12) * 4

    @property
    def type_name(self) -> str:
        return RES_TYPES.get(self.res_type, f"type{self.res_type}")


@dataclass
class Location:
    """24 bytes."""
    key: int            # low 32: (type << 24) | id ; high 32: chunk index
    offset: int         # absolute offset in the tiger part file
    archive: int        # dlcindex of the tiger set (1 base, 10 update1, 11 update2, mods >= 12)
    sub_part: int       # sub | part << 6 ; sub 0x3F = main set, else sub-archive (locale/ultra)
    size: int           # on-disk (CDRM) size
    decomp_offset: int

    STRUCT = struct.Struct("<QIHHII")

    @property
    def sub(self) -> int:
        return self.sub_part & 0x3F

    @property
    def part(self) -> int:
        return self.sub_part >> 6

    @property
    def chunk(self) -> int:
        return self.key >> 32


@dataclass
class Manifest:
    version: int
    flags: int
    main_index: int
    ids: List[Identification] = field(default_factory=list)
    locs: List[Location] = field(default_factory=list)
    includes: bytes = b""
    deps: bytes = b""
    trailing: bytes = b""
    pad_len: int = 0

    @staticmethod
    def looks_like(buf: bytes) -> bool:
        if len(buf) < HEADER.size:
            return False
        ver, inc, dep, _pad, _fl, n, _main = HEADER.unpack_from(buf, 0)
        return ver == VERSION and HEADER.size + inc + dep + n * 56 <= len(buf)

    @classmethod
    def parse(cls, buf: bytes) -> "Manifest":
        ver, inc, dep, pad, flags, n, main = HEADER.unpack_from(buf, 0)
        if ver != VERSION:
            raise ValueError(f"DRM version {ver}, expected {VERSION}")
        p = HEADER.size
        ids = []
        for _ in range(n):
            ids.append(Identification(*Identification.STRUCT.unpack_from(buf, p)))
            p += Identification.STRUCT.size
        deps = buf[p:p + dep]; p += dep
        includes = buf[p:p + inc]; p += inc
        locs = []
        for _ in range(n):
            locs.append(Location(*Location.STRUCT.unpack_from(buf, p)))
            p += Location.STRUCT.size
        if p > len(buf):
            raise ValueError("truncated manifest")
        return cls(ver, flags, main, ids, locs, includes, deps, buf[p:], pad)

    def serialize(self) -> bytes:
        out = bytearray(HEADER.pack(self.version, len(self.includes), len(self.deps), self.pad_len,
                                    self.flags, len(self.ids), self.main_index))
        for i in self.ids:
            out += Identification.STRUCT.pack(i.body_size, i.res_type, i.flags, i.pad0, i.name_hash,
                                              i.sub_and_refsize, i.res_id, i.locale, i.pad1)
        out += self.deps + self.includes
        for l in self.locs:
            out += Location.STRUCT.pack(l.key, l.offset, l.archive, l.sub_part, l.size, l.decomp_offset)
        return bytes(out + self.trailing)

    def include_names(self) -> List[str]:
        return [s.decode("ascii", "replace") for s in self.includes.split(b"\0") if s]

    def entry_name(self, k: int, data_magic: bytes = b"") -> str:
        """File name used by the dumper layout: <id>[_chunkN][_subXX].<ext>."""
        i, l = self.ids[k], self.locs[k]
        name = f"{i.res_id}" + (f"_chunk{l.chunk}" if l.chunk else "") + \
               ("" if l.sub == SUB_MAIN else f"_sub{l.sub:02X}")
        ext = "mamodeldata" if data_magic == b"Nesh" else RES_EXT.get(i.res_type, f"type{i.res_type}")
        return f"{name}.{ext}"
