"""Shader Model 4/5 bytecode (DXBC SHEX/SHDR) decoder and a constant-usage tracer.

Decodes instructions and operands (public D3D10/11 token format) and traces, component by
component, where each material constant (a constant-buffer element) flows: into the coordinates of
a texture sample (UV tiling/offset), into arithmetic together with a texture's sampled value (tint,
strength, blend), or into an output.  Used to give material parameters meaningful names.
"""
from __future__ import annotations

import struct
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

OP = {0: "add", 1: "and", 2: "break", 3: "breakc", 4: "call", 5: "callc", 6: "case", 7: "continue", 8: "continuec",
      9: "cut", 10: "default", 11: "deriv_rtx", 12: "deriv_rty", 13: "discard", 14: "div", 15: "dp2", 16: "dp3",
      17: "dp4", 18: "else", 19: "emit", 20: "emitthencut", 21: "endif", 22: "endloop", 23: "endswitch", 24: "eq",
      25: "exp", 26: "frc", 27: "ftoi", 28: "ftou", 29: "ge", 30: "iadd", 31: "if", 32: "ieq", 33: "ige", 34: "ilt",
      35: "imad", 36: "imax", 37: "imin", 38: "imul", 39: "ine", 40: "ineg", 41: "ishl", 42: "ishr", 43: "itof",
      44: "label", 45: "ld", 46: "ld_ms", 47: "log", 48: "loop", 49: "lt", 50: "mad", 51: "min", 52: "max",
      53: "customdata", 54: "mov", 55: "movc", 56: "mul", 57: "ne", 58: "nop", 59: "not", 60: "or", 61: "resinfo",
      62: "ret", 63: "retc", 64: "round_ne", 65: "round_ni", 66: "round_pi", 67: "round_z", 68: "rsq", 69: "sample",
      70: "sample_c", 71: "sample_c_lz", 72: "sample_l", 73: "sample_d", 74: "sample_b", 75: "sqrt", 76: "switch",
      77: "sincos", 78: "udiv", 79: "ult", 80: "uge", 81: "umul", 82: "umad", 83: "umax", 84: "umin", 85: "ushr",
      86: "utof", 87: "xor", 108: "lod", 109: "gather4", 110: "sample_pos", 111: "sample_info", 121: "bufinfo",
      122: "deriv_rtx_coarse", 123: "deriv_rtx_fine", 124: "deriv_rty_coarse", 125: "deriv_rty_fine",
      126: "gather4_c", 127: "gather4_po", 128: "gather4_po_c", 129: "rcp", 130: "f32tof16", 131: "f16tof32",
      132: "uaddc", 133: "usubb", 134: "countbits", 135: "firstbit_hi", 136: "firstbit_lo", 137: "firstbit_shi",
      138: "ubfe", 139: "ibfe", 140: "bfi", 141: "bfrev", 142: "swapc", 163: "ld_uav_typed", 164: "store_uav_typed",
      165: "ld_raw", 166: "store_raw", 167: "ld_structured", 168: "store_structured"}
DECL = set(range(88, 108)) | set(range(143, 163)) | {113, 114, 115, 116}
NO_DEST = {2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 18, 19, 20, 21, 22, 23, 31, 44, 48, 58, 62, 63, 76, 164, 166, 168}
TWO_DEST = {38, 77, 78, 81, 132, 133, 142}
SAMPLE = {69, 70, 71, 72, 73, 74, 108, 109, 126, 127, 128, 45, 46}
DOT = {15: 2, 16: 3, 17: 4}
# operand types
TEMP, INPUT, OUTPUT, ITEMP, IMM32, IMM64, SAMPLER, RESOURCE, CB, ICB = range(10)


@dataclass
class Operand:
    type: int
    index: Tuple[int, ...]
    comps: List[int]               # dest: written components; source: component read per lane (len 4 or 1)
    relative: bool = False
    imm: Optional[list] = None


@dataclass
class Instr:
    op: int
    operands: List[Operand]

    @property
    def name(self) -> str:
        return OP.get(self.op, f"op{self.op}")


def _operand(t: List[int], i: int) -> Tuple[Operand, int]:
    tok = t[i]; i += 1
    ncomp = tok & 3
    sel = (tok >> 2) & 3
    otype = (tok >> 12) & 0xFF
    idim = (tok >> 20) & 3
    reps = [(tok >> 22) & 7, (tok >> 25) & 7, (tok >> 28) & 7]
    ext = tok >> 31
    while ext:
        ext = t[i] >> 31; i += 1
    if ncomp == 0:
        comps = []
    elif ncomp == 1:
        comps = [0]
    elif ncomp == 2:
        if sel == 0:
            m = (tok >> 4) & 0xF
            comps = [c for c in range(4) if m >> c & 1]
        elif sel == 1:
            sw = (tok >> 4) & 0xFF
            comps = [(sw >> (2 * k)) & 3 for k in range(4)]
        else:
            comps = [(tok >> 4) & 3] * 4
    else:
        comps = []
    index, rel = [], False
    for d in range(idim):
        r = reps[d]
        if r == 0:
            index.append(t[i]); i += 1
        elif r == 1:
            index.append(t[i + 1]); i += 2
        elif r == 2:
            _o, i = _operand(t, i); index.append(0); rel = True
        elif r == 3:
            index.append(t[i]); i += 1
            _o, i = _operand(t, i); rel = True
        elif r == 4:
            index.append(t[i + 1]); i += 2
            _o, i = _operand(t, i); rel = True
    imm = None
    if otype == IMM32:
        n = 1 if ncomp == 1 else 4
        imm = t[i:i + n]; i += n
    elif otype == IMM64:
        n = 2 if ncomp == 1 else 8
        imm = t[i:i + n]; i += n
    return Operand(otype, tuple(index), comps, rel, imm), i


def decode(shex: bytes) -> List[Instr]:
    t = list(struct.unpack(f"<{len(shex) // 4}I", shex[:len(shex) // 4 * 4]))
    n = t[1]
    i, out = 2, []
    while i < min(n, len(t)):
        tok = t[i]
        op = tok & 0x7FF
        if op == 53:                                   # customdata: length in the next dword
            i += t[i + 1]
            continue
        length = (tok >> 24) & 0x7F
        if length == 0:
            break
        end = i + length
        if op in DECL:
            i = end
            continue
        j = i + 1
        ext = tok >> 31
        while ext:
            ext = t[j] >> 31; j += 1
        ops = []
        while j < end:
            o, j = _operand(t, j)
            ops.append(o)
        out.append(Instr(op, ops))
        i = end
    return out


# ------------------------------------------------------------------------------- tracing
@dataclass
class Usage:
    uv_of: Dict[int, int] = field(default_factory=dict)          # texture slot -> hops
    with_tex: Dict[Tuple[str, int], int] = field(default_factory=dict)   # (op, texture slot) -> count (direct)
    outputs: Set[int] = field(default_factory=set)
    ops: Dict[str, int] = field(default_factory=lambda: defaultdict(int))


def trace(instrs: List[Instr], cb_slot: int, tex_dims: Dict[int, int], max_hops: int = 3) -> Dict[Tuple[int, int], Usage]:
    """Per (cb element, component): how the shader uses it.  Labels flow forward through
    registers with a hop count; texture samples start ("tex", N) labels."""
    state: Dict[Tuple[int, int, int], Dict[tuple, int]] = {}
    usage: Dict[Tuple[int, int], Usage] = defaultdict(Usage)

    def src_labels(o: Operand, lane: int) -> Dict[tuple, int]:
        if not o.comps:
            return {}
        c = o.comps[lane] if lane < len(o.comps) else o.comps[0]
        if o.type == CB and o.index and o.index[0] == cb_slot and len(o.index) > 1:
            return {("cb", o.index[1], c): 0}
        if o.type in (TEMP, INPUT, ITEMP, OUTPUT):
            return state.get((o.type, o.index[0] if o.index else 0, c), {})
        return {}

    def merge(dst: Dict[tuple, int], src: Dict[tuple, int], add: int = 1):
        for k, h in src.items():
            h2 = h + add
            if h2 <= max_hops and (k not in dst or dst[k] > h2):
                dst[k] = h2

    for ins in instrs:
        ops = ins.operands
        if ins.op in NO_DEST or not ops:
            continue
        nd = 2 if ins.op in TWO_DEST else 1
        dests, srcs = ops[:nd], ops[nd:]
        direct_cb = [s for s in srcs if s.type == CB and s.index and s.index[0] == cb_slot]
        if ins.op in SAMPLE:
            res = next((s for s in srcs if s.type == RESOURCE), None)
            slot = res.index[0] if res is not None and res.index else -1
            coord = srcs[0]
            ndim = tex_dims.get(slot, 2)
            labs: Dict[tuple, int] = {}
            for lane in range(min(ndim, 4)):
                merge(labs, src_labels(coord, lane), 0)
            for k, h in labs.items():
                if k[0] == "cb":
                    u = usage[(k[1], k[2])]
                    u.uv_of[slot] = min(u.uv_of.get(slot, 99), h)
            for d in dests:
                for c in d.comps:
                    state[(d.type, d.index[0] if d.index else 0, c)] = {("tex", slot): 0}
            continue
        new = {}
        for d in dests:
            for lane, c in enumerate(d.comps if d.comps else [0]):
                labs: Dict[tuple, int] = {}
                for s in srcs:
                    if ins.op in DOT:
                        for l2 in range(DOT[ins.op]):
                            merge(labs, src_labels(s, l2))
                    else:
                        merge(labs, src_labels(s, c if len(s.comps) == 4 else 0))
                new[(d.type, d.index[0] if d.index else 0, c)] = labs
                if d.type == OUTPUT:
                    for k in labs:
                        if k[0] == "cb":
                            usage[(k[1], k[2])].outputs.add(d.index[0] if d.index else 0)
        # direct combinations: a constant operand in the same instruction as texture-derived values
        if direct_cb:
            texs = set()
            for s in srcs:
                if s.type in (TEMP, INPUT, ITEMP):
                    for lane in range(4):
                        for k, h in src_labels(s, lane).items():
                            if k[0] == "tex" and h <= 1:
                                texs.add(k[1])
            for s in direct_cb:
                for c in set(s.comps):
                    u = usage[(s.index[1], c)]
                    u.ops[ins.name] += 1
                    for tx in texs:
                        u.with_tex[(ins.name, tx)] = u.with_tex.get((ins.name, tx), 0) + 1
        state.update(new)
    return usage
