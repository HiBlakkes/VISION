"""Full SM4/SM5 (DXBC SHEX) decoder: declarations, operand modifiers, relative indexing, immediates."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# operand types
T_TEMP, T_INPUT, T_OUTPUT, T_ITEMP, T_IMM32, T_IMM64, T_SAMPLER, T_RESOURCE, T_CB, T_ICB = range(10)
T_LABEL, T_PRIMID, T_ODEPTH, T_NULL = 10, 11, 12, 13
T_COVERAGE_OUT = 15
T_ODEPTH_GE, T_ODEPTH_LE = 0x26, 0x27

OPN = {0: "add", 1: "and", 2: "break", 3: "breakc", 4: "call", 5: "callc", 6: "case", 7: "continue", 8: "continuec",
       9: "cut", 10: "default", 11: "deriv_rtx", 12: "deriv_rty", 13: "discard", 14: "div", 15: "dp2", 16: "dp3",
       17: "dp4", 18: "else", 19: "emit", 20: "emitthencut", 21: "endif", 22: "endloop", 23: "endswitch", 24: "eq",
       25: "exp", 26: "frc", 27: "ftoi", 28: "ftou", 29: "ge", 30: "iadd", 31: "if", 32: "ieq", 33: "ige", 34: "ilt",
       35: "imad", 36: "imax", 37: "imin", 38: "imul", 39: "ine", 40: "ineg", 41: "ishl", 42: "ishr", 43: "itof",
       44: "label", 45: "ld", 46: "ld_ms", 47: "log", 48: "loop", 49: "lt", 50: "mad", 51: "min", 52: "max",
       53: "customdata", 54: "mov", 55: "movc", 56: "mul", 57: "ne", 58: "nop", 59: "not", 60: "or", 61: "resinfo",
       62: "ret", 63: "retc", 64: "round_ne", 65: "round_ni", 66: "round_pi", 67: "round_z", 68: "rsq", 69: "sample",
       70: "sample_c", 71: "sample_c_lz", 72: "sample_l", 73: "sample_d", 74: "sample_b", 75: "sqrt", 76: "switch",
       77: "sincos", 78: "udiv", 79: "ult", 80: "uge", 81: "umul", 82: "umad", 83: "umax", 84: "umin", 85: "ushr",
       86: "utof", 87: "xor", 88: "dcl_resource", 89: "dcl_constant_buffer", 90: "dcl_sampler", 91: "dcl_index_range",
       95: "dcl_input", 96: "dcl_input_sgv", 97: "dcl_input_siv", 98: "dcl_input_ps", 99: "dcl_input_ps_sgv",
       100: "dcl_input_ps_siv", 101: "dcl_output", 102: "dcl_output_sgv", 103: "dcl_output_siv", 104: "dcl_temps",
       105: "dcl_indexable_temp", 106: "dcl_global_flags", 108: "lod", 109: "gather4", 110: "sample_pos",
       111: "sample_info", 121: "bufinfo", 122: "deriv_rtx_coarse", 123: "deriv_rtx_fine", 124: "deriv_rty_coarse",
       125: "deriv_rty_fine", 126: "gather4_c", 127: "gather4_po", 128: "gather4_po_c", 129: "rcp",
       130: "f32tof16", 131: "f16tof32", 132: "uaddc", 133: "usubb", 134: "countbits", 135: "firstbit_hi",
       136: "firstbit_lo", 137: "firstbit_shi", 138: "ubfe", 139: "ibfe", 140: "bfi", 141: "bfrev", 142: "swapc",
       161: "dcl_resource_raw", 162: "dcl_resource_structured", 165: "ld_raw", 167: "ld_structured",
       166: "store_raw", 168: "store_structured"}
NAME2OP = {v: k for k, v in OPN.items()}
SV = {0: "undefined", 1: "position", 2: "clip_distance", 3: "cull_distance", 4: "rt_array_index",
      5: "viewport_index", 6: "vertex_id", 7: "primitive_id", 8: "instance_id", 9: "is_front_face",
      10: "sample_index"}


@dataclass
class Operand:
    type: int
    index: Tuple[int, ...] = ()
    rel: Tuple[Optional["Operand"], ...] = ()   # relative operand per index dim (or None)
    swz: Tuple[int, ...] = (0, 1, 2, 3)          # source: component per lane ; dest: written comps (ordered)
    ncomp: int = 4
    neg: bool = False
    abs: bool = False
    imm: Optional[Tuple[int, ...]] = None
    scalar_sel: bool = False


@dataclass
class Instr:
    op: int
    ops: List[Operand]
    sat: bool = False
    test_nz: bool = False
    offs: Tuple[int, int, int] = (0, 0, 0)
    aux: int = 0                                  # resinfo return type etc.

    @property
    def name(self):
        return OPN.get(self.op, f"op{self.op}")


@dataclass
class Program:
    kind: str = ""
    major: int = 5
    ntemps: int = 0
    itemps: Dict[int, Tuple[int, int]] = field(default_factory=dict)   # reg -> (size, comps)
    cbs: Dict[int, int] = field(default_factory=dict)                   # slot -> vec4 count (0 = dynamic)
    cb_dyn: Dict[int, bool] = field(default_factory=dict)
    res: Dict[int, Tuple[str, int]] = field(default_factory=dict)       # slot -> (kind, stride)
    samplers: Dict[int, int] = field(default_factory=dict)              # slot -> mode
    inputs: Dict[int, int] = field(default_factory=dict)                # reg -> mask
    in_sv: Dict[int, str] = field(default_factory=dict)
    in_interp: Dict[int, int] = field(default_factory=dict)
    outputs: Dict[int, int] = field(default_factory=dict)
    out_sv: Dict[int, str] = field(default_factory=dict)
    icb: Optional[List[int]] = None
    instrs: List[Instr] = field(default_factory=list)
    flags: int = 0


def _operand(t, i, program=False):
    tok = t[i]; i += 1
    ncomp_code = tok & 3
    sel = (tok >> 2) & 3
    otype = (tok >> 12) & 0xFF
    idim = (tok >> 20) & 3
    reps = [(tok >> 22) & 7, (tok >> 25) & 7, (tok >> 28) & 7]
    ext = tok >> 31
    neg = ab = False
    while ext:
        e = t[i]; i += 1
        if (e & 0x3F) == 1:
            m = (e >> 6) & 0xFF
            neg = m in (1, 3)
            ab = m in (2, 3)
        ext = e >> 31
    ncomp = {0: 0, 1: 1, 2: 4, 3: 4}[ncomp_code]
    swz = (0, 1, 2, 3)
    scalar_sel = False
    if ncomp_code == 2:
        if sel == 0:
            m = (tok >> 4) & 0xF
            swz = tuple(c for c in range(4) if m >> c & 1)
        elif sel == 1:
            sw = (tok >> 4) & 0xFF
            swz = tuple((sw >> (2 * k)) & 3 for k in range(4))
        else:
            swz = ((tok >> 4) & 3,) * 4
            scalar_sel = True
    elif ncomp_code == 1:
        swz = (0, 0, 0, 0)
    index, rels = [], []
    for d in range(idim):
        r = reps[d]
        rel = None
        if r == 0:
            index.append(t[i]); i += 1
        elif r == 1:
            index.append(t[i + 1]); i += 2
        elif r == 2:
            rel, i = _operand(t, i); index.append(0)
        elif r == 3:
            index.append(t[i]); i += 1
            rel, i = _operand(t, i)
        elif r == 4:
            index.append(t[i + 1]); i += 2
            rel, i = _operand(t, i)
        rels.append(rel)
    imm = None
    if otype in (T_IMM32, T_IMM64) and ncomp_code == 2:
        swz = (0, 1, 2, 3)
    if otype == T_IMM32:
        n = 1 if ncomp_code == 1 else 4
        imm = tuple(t[i:i + n]); i += n
        if n == 1:
            imm = imm * 4
    elif otype == T_IMM64:
        n = 2 if ncomp_code == 1 else 8
        imm = tuple(t[i:i + n]); i += n
    return Operand(otype, tuple(index), tuple(rels), swz, ncomp, neg, ab, imm, scalar_sel), i


def decode(shex: bytes) -> Program:
    t = list(struct.unpack(f"<{len(shex) // 4}I", shex[:len(shex) // 4 * 4]))
    P = Program()
    ver = t[0]
    P.kind = {0: "ps", 1: "vs", 2: "gs", 3: "hs", 4: "ds", 5: "cs"}.get(ver >> 16, "?")
    P.major = (ver >> 4) & 15
    n = t[1]
    i = 2
    while i < min(n, len(t)):
        tok = t[i]
        op = tok & 0x7FF
        if op == 53:
            cls = tok >> 11
            ln = t[i + 1]
            if cls == 3:                       # immediate constant buffer
                P.icb = t[i + 2:i + ln]
            i += ln
            continue
        length = (tok >> 24) & 0x7F
        if length == 0:
            break
        end = i + length
        j = i + 1
        ext = tok >> 31
        offs = (0, 0, 0)
        aux = 0
        while ext:
            e = t[j]; j += 1
            et = e & 0x3F
            if et == 1:
                def s4(v):
                    return v - 16 if v >= 8 else v
                offs = (s4((e >> 9) & 15), s4((e >> 13) & 15), s4((e >> 17) & 15))
            ext = e >> 31
        if op in (88, 89, 90, 91, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 161, 162) or \
                (op >= 143 and op != 165 and op != 167 and op not in (163, 164, 166, 168) and op < 175):
            _decl(P, op, tok, t, j, end)
            i = end
            continue
        ops = []
        while j < end:
            o, j = _operand(t, j)
            ops.append(o)
        sat = bool(tok & 0x2000)
        if op == 61:
            aux = (tok >> 11) & 3
        P.instrs.append(Instr(op, ops, sat, bool(tok & 0x40000), offs, aux))
        i = end
    return P


def _decl(P: Program, op, tok, t, j, end):
    if op == 106:
        P.flags = (tok >> 11) & 0x1FFF
        return
    if op == 104:
        P.ntemps = t[j]
        return
    if op == 105:
        reg, size, comps = t[j], t[j + 1], t[j + 2]
        P.itemps[reg] = (size, comps)
        return
    if op in (88, 89, 90, 91, 95, 96, 97, 98, 99, 100, 101, 102, 103, 161, 162):
        o, k = _operand(t, j)
        idx = o.index[-1] if o.index else 0
        if op == 88:
            P.res[o.index[0]] = (f"dim{(tok >> 11) & 31}", 0)
        elif op == 161:
            P.res[o.index[0]] = ("raw", 0)
        elif op == 162:
            P.res[o.index[0]] = ("structured", t[k])
        elif op == 89:
            dyn = ((tok >> 11) & 1) == 1
            P.cbs[o.index[0]] = o.index[1] if len(o.index) > 1 else 0
            P.cb_dyn[o.index[0]] = dyn
        elif op == 90:
            P.samplers[o.index[0]] = (tok >> 11) & 15
        elif op in (95, 96, 97, 98, 99, 100):
            if o.type == T_INPUT:
                P.inputs[idx] = P.inputs.get(idx, 0) | sum(1 << c for c in o.swz)
                if op in (97, 99, 100):
                    P.in_sv[idx] = SV.get(t[k] & 0xFFFF, str(t[k]))
                if op in (98, 99, 100):
                    P.in_interp[idx] = (tok >> 11) & 15
        elif op in (101, 102, 103):
            if o.type == T_OUTPUT:
                P.outputs[idx] = P.outputs.get(idx, 0) | sum(1 << c for c in o.swz)
                if op in (102, 103):
                    P.out_sv[idx] = SV.get(t[k] & 0xFFFF, str(t[k]))
            elif o.type == T_ODEPTH:
                P.outputs[-1] = 1


def isgn(chunk: bytes):
    """Input/output signature: list of (name, semantic_index, sv, reg, mask, rwmask)."""
    n = struct.unpack_from("<I", chunk, 0)[0]
    out = []
    for k in range(n):
        base = 8 + 24 * k
        no, si, sv, ct, reg, mm = struct.unpack_from("<IIIIIB", chunk, base)[:6]
        rw = chunk[base + 21]
        nm = chunk[no:chunk.index(b"\0", no)].decode()
        out.append((nm, si, sv, reg, mm & 15, rw & 15))
    return out
