"""DXBC (Direct3D 11 shader bytecode) reflection: the RDEF chunk.

Shader libraries (resource type 9) hold one or more DXBC blobs; their RDEF chunk names every
texture/sampler/constant buffer the shader binds and every constant-buffer variable with its
offset, size, type and default value.  Layout = the public D3D11 reflection format (RD11).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

INPUT_TYPES = {0: "cbuffer", 1: "tbuffer", 2: "texture", 3: "sampler", 4: "uav_rwtyped", 5: "structured",
               6: "uav_rwstructured", 7: "byteaddress", 8: "uav_rwbyteaddress", 9: "uav_append",
               10: "uav_consume", 11: "uav_rwstructured_counter"}
DIMS = {0: "unknown", 1: "buffer", 2: "1d", 3: "1darray", 4: "2d", 5: "2darray", 6: "2dms", 7: "2dmsarray",
        8: "3d", 9: "cube", 10: "cubearray", 11: "bufferex"}
VAR_TYPES = {0: "void", 1: "bool", 2: "int", 3: "float", 19: "uint", 39: "double"}
CLASSES = {0: "scalar", 1: "vector", 2: "matrix_rows", 3: "matrix_cols", 4: "object", 5: "struct"}
SHADER_KIND = {0xFFFF: "pixel", 0xFFFE: "vertex", 0x4753: "geometry", 0x4853: "hull", 0x4453: "domain",
               0x4353: "compute"}


@dataclass
class Binding:
    name: str
    kind: str
    bind_point: int
    bind_count: int
    dimension: str


@dataclass
class Variable:
    name: str
    offset: int
    size: int
    type_name: str
    rows: int
    cols: int
    elements: int
    default: Optional[bytes] = None
    used: bool = True

    def default_values(self) -> Optional[list]:
        if self.default is None:
            return None
        fmt = {"float": "f", "int": "i", "uint": "I", "bool": "I"}.get(self.type_name)
        if not fmt:
            return None
        n = len(self.default) // 4
        return list(struct.unpack(f"<{n}{fmt}", self.default[:4 * n]))


@dataclass
class CBuffer:
    name: str
    size: int
    variables: List[Variable] = field(default_factory=list)


@dataclass
class Reflection:
    kind: str
    bindings: List[Binding] = field(default_factory=list)
    cbuffers: List[CBuffer] = field(default_factory=list)
    creator: str = ""

    def textures(self) -> Dict[int, str]:
        return {b.bind_point + k: b.name for b in self.bindings if b.kind == "texture" for k in range(b.bind_count)}

    def cbuffer_slots(self) -> Dict[int, str]:
        return {b.bind_point: b.name for b in self.bindings if b.kind == "cbuffer"}


def _cstr(b: bytes, o: int) -> str:
    e = b.index(b"\0", o)
    return b[o:e].decode("ascii", "replace")


def chunks(blob: bytes) -> Dict[bytes, bytes]:
    if blob[:4] != b"DXBC":
        raise ValueError("not DXBC")
    total, n = struct.unpack_from("<II", blob, 24)
    out = {}
    for k in range(n):
        o = struct.unpack_from("<I", blob, 32 + 4 * k)[0]
        tag, size = blob[o:o + 4], struct.unpack_from("<I", blob, o + 4)[0]
        out.setdefault(tag, blob[o + 8:o + 8 + size])
    return out


def reflect(blob: bytes) -> Reflection:
    c = chunks(blob)
    r = c.get(b"RDEF")
    if r is None:
        raise ValueError("no RDEF chunk")
    cb_n, cb_o, rb_n, rb_o, ver, _flags, creator_o = struct.unpack_from("<7I", r, 0)
    prog = ver >> 16
    sm5 = r[28:32] == b"RD11"
    ref = Reflection(SHADER_KIND.get(prog, f"0x{prog:X}"), creator=_cstr(r, creator_o) if creator_o < len(r) else "")
    rb_size = 32 if sm5 else 32
    for k in range(rb_n):
        no, typ, _ret, dim, _ns, bp, bc, _fl = struct.unpack_from("<8I", r, rb_o + rb_size * k)
        ref.bindings.append(Binding(_cstr(r, no), INPUT_TYPES.get(typ, str(typ)), bp, bc, DIMS.get(dim, str(dim))))
    var_size = 40 if sm5 else 24
    for k in range(cb_n):
        no, vn, vo, size, _fl, _ty = struct.unpack_from("<6I", r, cb_o + 24 * k)
        cb = CBuffer(_cstr(r, no), size)
        for j in range(vn):
            base = vo + var_size * j
            vno, so, vs, vfl, to, do = struct.unpack_from("<6I", r, base)
            cls, ty, rows, cols, el, _mem, _mo = struct.unpack_from("<7H", r, to)
            default = r[do:do + vs] if do else None
            cb.variables.append(Variable(_cstr(r, vno), so, vs, VAR_TYPES.get(ty, str(ty)), rows, cols, el, default,
                                         bool(vfl & 2)))
        ref.cbuffers.append(cb)
    return ref


def find_blobs(data: bytes) -> List[bytes]:
    """Every DXBC blob inside a shader library (located by magic, sized by its own header)."""
    out, i = [], 0
    while True:
        i = data.find(b"DXBC", i)
        if i < 0:
            return out
        if i + 32 <= len(data):
            total = struct.unpack_from("<I", data, i + 24)[0]
            if 32 < total <= len(data) - i:
                out.append(data[i:i + total])
                i += total
                continue
        i += 4
