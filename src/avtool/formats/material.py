"""Materials (resource type 10).

Body layout (decoded 2026-10-19 on Iron Man classic materials; validated by
the survey in the step-4 notes):

  0x00 u32[8] header words (0x00 = 0x1D, 0x08 = 0x0F ...)
  0x94 char[4] 'DtaM'
  0x98 + 8k  pointer to pass k (k = 0..7, null = unused pass; slot 0 is a depth/shadow
             pass with only a vertex stage)

  pass (0x118 bytes)
    +0x08  ShaderLib ref     vertex stage
    +0x30  ptr               (shared block near the end of the body; meaning unknown)
    +0xC8  ShaderLib ref     pixel stage
    +0xD0  u8 texture count, u8 ?, u8 ?, u8 ?
    +0xE0  ptr               texture table (count x 24-byte entries)
    +0xE8  u32               number of float4 material constants
    +0xF0  ptr               material constants (the "cb3" block: tint, UV scale, ...)
    +0xF8  4 x ptr           further constant blocks (size = gap to the next target)

  texture entry (24 bytes)
    +0x00 Texture ref   +0x08 u32 class (0/1/2; 1 seen on sRGB albedo)
    +0x0C f32  +0x10 f32   +0x14 u8 shader slot  +0x15 u8 0xFF  +0x16 u8 flags  +0x17 u8 filter
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .reloc import RefTable, parse_refs

MAGIC = b"DtaM"
MAGIC_OFF = 0x94
PASS_SLOTS = range(0x98, 0xD8, 8)
PASS_SIZE = 0x118
TEX_ENTRY = 24
TEXTURE, SHADERLIB = 5, 9
PASS_NAMES = {0: "depth", 2: "main", 3: "main_alt", 4: "forward"}   # tentative


@dataclass
class TextureBinding:
    texture_id: Optional[int]
    shader_slot: int
    klass: int
    params: List[float]
    flags: int
    filter: int
    extra: bool = False          # entry beyond the pass's counted textures


@dataclass
class Pass:
    index: int
    offset: int
    vertex_shader: Optional[int]
    pixel_shader: Optional[int]
    textures: List[TextureBinding] = field(default_factory=list)
    constants: List[List[float]] = field(default_factory=list)
    extra_blocks: List[List[float]] = field(default_factory=list)
    counts: List[int] = field(default_factory=list)
    const_offset: Optional[int] = None      # body offset of the float4 constants (MaterialParams)
    binding_offsets: List[int] = field(default_factory=list)   # body offset of each texture entry


@dataclass
class Material:
    res_id: int
    header_words: List[int]
    passes: List[Pass]
    texture_ids: List[int]
    shader_ids: List[int]
    refs: RefTable
    layout_ok: bool
    notes: List[str] = field(default_factory=list)

    def to_dict(self, texture_info: Optional[Dict[int, dict]] = None) -> dict:
        ti = texture_info or {}
        return {
            "id": self.res_id,
            "layout_decoded": self.layout_ok,
            "notes": self.notes,
            "header_words": [f"0x{w:08X}" for w in self.header_words],
            "textures": [{"id": t, **({"info": ti[t]} if t in ti else {})} for t in self.texture_ids],
            "shaders": self.shader_ids,
            "passes": [{
                "index": p.index, "name": PASS_NAMES.get(p.index, f"pass{p.index}"),
                "vertex_shader": p.vertex_shader, "pixel_shader": p.pixel_shader,
                "counts": p.counts,
                "textures": [{"texture_id": b.texture_id, "slot": b.shader_slot, "class": b.klass,
                              "params": b.params, "flags": f"0x{b.flags:02X}", "filter": f"0x{b.filter:02X}",
                              "extra": b.extra, "runtime_bound": b.texture_id is None,
                              **({"role_guess": ti[b.texture_id].get("role")} if b.texture_id in ti else {})}
                             for b in p.textures],
                "constants_float4": p.constants,
                "extra_blocks_float": p.extra_blocks,
            } for p in self.passes],
        }


def _floats(body: bytes, start: int, n_bytes: int) -> List[float]:
    n = max(0, min(n_bytes, len(body) - start)) // 4
    return [round(x, 6) for x in struct.unpack_from(f"<{n}f", body, start)] if n else []


def parse_material(res_id: int, payload: bytes, ref_size: int) -> Material:
    refs = parse_refs(payload, ref_size if ref_size >= 0 else None)
    rs = ref_size if ref_size >= 0 else refs.size
    body = payload[rs:]
    ptr = dict(refs.internal)
    ext = {e.offset: e for e in refs.external}
    tex_ids = [e.res_id for e in refs.externals_of(TEXTURE)]
    shd_ids = [e.res_id for e in refs.externals_of(SHADERLIB)]
    words = list(struct.unpack_from("<8I", body, 0)) if len(body) >= 32 else []
    m = Material(res_id, words, [], list(dict.fromkeys(tex_ids)), list(dict.fromkeys(shd_ids)), refs,
                 layout_ok=body[MAGIC_OFF:MAGIC_OFF + 4] == MAGIC)
    if not m.layout_ok:
        m.notes.append("no 'DtaM' marker at 0x94: pass layout not decoded, references only")
        return m
    targets = sorted(set(ptr.values()) | {len(body)})

    def block_len(start: int) -> int:
        nxt = [t for t in targets if t > start]
        return min((nxt[0] if nxt else len(body)) - start, 0x400)

    def ref_at(o: int, rtype: int) -> Optional[int]:
        e = ext.get(o)
        return e.res_id if e and e.res_type == rtype else None

    for k, slot in enumerate(PASS_SLOTS):
        P = ptr.get(slot)
        if P is None or P + PASS_SIZE > len(body):
            continue
        p = Pass(k, P, ref_at(P + 0x08, SHADERLIB), ref_at(P + 0xC8, SHADERLIB),
                 counts=list(body[P + 0xD0:P + 0xD4]))
        ntex = body[P + 0xD0]
        T = ptr.get(P + 0xE0)
        if T is not None:
            # Tables often hold more entries than counts[0] (extra entries carry textures too);
            # read up to the next pointer target and keep entries that are counted or referenced.
            n_room = max(ntex, block_len(T) // TEX_ENTRY)
            for j in range(n_room):
                o = T + j * TEX_ENTRY
                if o + TEX_ENTRY > len(body):
                    break
                tid = ref_at(o, TEXTURE)
                if j >= ntex and tid is None:
                    continue
                klass, f0, f1 = struct.unpack_from("<Iff", body, o + 8)
                slot_b, _ff, flags, filt = body[o + 0x14:o + 0x18]
                b = TextureBinding(tid, slot_b, klass, [round(f0, 6), round(f1, 6)], flags, filt)
                b.extra = j >= ntex
                p.textures.append(b)
                p.binding_offsets.append(o)
        nconst = struct.unpack_from("<I", body, P + 0xE8)[0]
        C = ptr.get(P + 0xF0)
        if C is not None and nconst < 4096:
            fl = _floats(body, C, nconst * 16)
            p.constants = [fl[i:i + 4] for i in range(0, len(fl), 4)]
            p.const_offset = C
        for q in range(4):
            B = ptr.get(P + 0xF8 + 8 * q)
            p.extra_blocks.append(_floats(body, B, block_len(B)) if B is not None else [])
        m.passes.append(p)
    return m


def guess_role(fmt_name: str, width: int) -> str:
    """Heuristic texture role from its format (for sidecars and glTF hookup only)."""
    f = fmt_name.upper()
    if width <= 8:
        return "constant"
    if f.startswith("BC5") or f == "R8G8":
        return "normal"
    if f.endswith("SRGB") or f.startswith("BC1"):
        return "albedo"
    if f.startswith("BC4") or f == "R8":
        return "mask"
    if f.startswith("BC6H"):
        return "hdr"
    return "data"
