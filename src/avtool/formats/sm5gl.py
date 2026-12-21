"""SM4/SM5 (DXBC) -> GLSL 4.30 translator.

Registers are stored as raw 32-bit patterns (uvec4); every operation reinterprets its sources as
float / int / uint exactly as the D3D instruction defines, so integer/bit tricks in the material
shaders (packing, bfi, f32tof16 ...) behave identically to the game.
"""
from __future__ import annotations

import os as _os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import sm5dec as D
from .sm5dec import (T_TEMP, T_INPUT, T_OUTPUT, T_ITEMP, T_IMM32, T_IMM64, T_SAMPLER, T_RESOURCE, T_CB, T_ICB,
                     T_NULL, T_ODEPTH, Operand, Instr, Program)

COMP = "xyzw"

PREAMBLE = r"""
uvec4 M_(bvec4 b){ return uvec4(b) * 0xFFFFFFFFu; }
uvec4 SEL_(uvec4 c, uvec4 a, uvec4 b){ return uvec4(c.x!=0u?a.x:b.x, c.y!=0u?a.y:b.y, c.z!=0u?a.z:b.z, c.w!=0u?a.w:b.w); }
float F_(uint u){ return uintBitsToFloat(u); }
uvec4 FTOU_(vec4 f){ return uvec4(clamp(f, 0.0, 4294967040.0)); }
ivec4 FTOI_(vec4 f){ return ivec4(clamp(f, -2147483648.0, 2147483520.0)); }
uvec4 UBFE_(uvec4 w, uvec4 o, uvec4 s){
  w &= 31u; o &= 31u;
  uvec4 m = (uvec4(1u) << w) - 1u;
  return (s >> o) & m;
}
uvec4 IBFE_(uvec4 w, uvec4 o, ivec4 s){
  w &= 31u; o &= 31u;
  ivec4 r;
  for (int k = 0; k < 4; k++) {
    int ww = int(w[k]);
    if (ww == 0) { r[k] = 0; continue; }
    int oo = int(o[k]);
    int sh = 32 - ww - oo;
    if (sh >= 0) { r[k] = (s[k] << sh) >> (32 - ww); }
    else { r[k] = s[k] >> oo; }
  }
  return uvec4(r);
}
uvec4 BFI_(uvec4 w, uvec4 o, uvec4 ins, uvec4 base){
  w &= 31u; o &= 31u;
  uvec4 m = ((uvec4(1u) << w) - 1u) << o;
  return ((ins << o) & m) | (base & ~m);
}
uvec4 FIRSTHI_(uvec4 v){ ivec4 r = findMSB(v); return uvec4(r.x<0?0xFFFFFFFFu:uint(31-r.x), r.y<0?0xFFFFFFFFu:uint(31-r.y), r.z<0?0xFFFFFFFFu:uint(31-r.z), r.w<0?0xFFFFFFFFu:uint(31-r.w)); }
uvec4 FIRSTLO_(uvec4 v){ ivec4 r = findLSB(v); return uvec4(r.x<0?0xFFFFFFFFu:uint(r.x), r.y<0?0xFFFFFFFFu:uint(r.y), r.z<0?0xFFFFFFFFu:uint(r.z), r.w<0?0xFFFFFFFFu:uint(r.w)); }
uvec4 FIRSTSHI_(ivec4 v){ ivec4 r = findMSB(v); return uvec4(r.x<0?0xFFFFFFFFu:uint(31-r.x), r.y<0?0xFFFFFFFFu:uint(31-r.y), r.z<0?0xFFFFFFFFu:uint(31-r.z), r.w<0?0xFFFFFFFFu:uint(31-r.w)); }
uvec4 F32TOF16_(vec4 f){ return uvec4(packHalf2x16(vec2(f.x,0.)), packHalf2x16(vec2(f.y,0.)), packHalf2x16(vec2(f.z,0.)), packHalf2x16(vec2(f.w,0.))); }
vec4 F16TOF32_(uvec4 u){ return vec4(unpackHalf2x16(u.x & 0xFFFFu).x, unpackHalf2x16(u.y & 0xFFFFu).x, unpackHalf2x16(u.z & 0xFFFFu).x, unpackHalf2x16(u.w & 0xFFFFu).x); }
vec4 RCP_(vec4 v){ return vec4(1.0) / v; }
"""


def _fl(u: int) -> str:
    f = struct.unpack("<f", struct.pack("<I", u))[0]
    if f != f or f in (float("inf"), float("-inf")):
        return f"uintBitsToFloat(0x{u:08X}u)"
    if u == 0x80000000:
        return "-0.0"
    s = repr(f)
    if "e" not in s and "." not in s:
        s += ".0"
    return s


@dataclass
class Translated:
    glsl: str
    kind: str
    cbs: Dict[int, int]                      # slot -> vec4 count
    samplers: List[Tuple[int, int]]          # (texture slot, sampler slot) combined uniforms "t{T}s{S}"
    texdims: Dict[int, str]
    structured: Dict[int, int]               # slot -> float count of uniform array sb{slot}
    inputs: List[Tuple[str, int, int]]       # (semantic, index, mask) vertex attributes (vs) or varyings (ps)
    outputs: List[Tuple[str, int, int]]
    out_names: Dict[int, str]
    in_names: Dict[int, str]
    warnings: List[str] = field(default_factory=list)
    uses_derivs: bool = False
    quals: Dict[str, str] = field(default_factory=dict)


class Emitter:
    def __init__(self, blob: bytes, stage: str, sb_floats: int = 256, quals=None, float_out: bool = False, cb_max=None,
                 stub_tex=None):
        self.float_out = float_out
        self.stub_tex = set(stub_tex or ())   # texture slots that are not bound: reads return 0.5 (keeps the sampler count under the GL limit)
        self.cb_max = cb_max or {}
        self.quals = quals or {}
        self.out_quals: Dict[str, str] = {}
        from . import dxbc
        self.blob = blob
        self.c = dxbc.chunks(blob)
        sh = self.c.get(b"SHEX") or self.c[b"SHDR"]
        self.P = D.decode(sh)
        self.stage = stage
        self.isg = D.isgn(self.c[b"ISGN"])
        osg = self.c.get(b"OSGN")
        if osg is None:
            osg = self.c[b"OSG5"]
        self.osg = D.isgn(osg)
        self.sb_floats = sb_floats
        self.cbp = 'vcb' if stage == 'vs' else 'pcb'
        self.warn: List[str] = []
        self.samps: Dict[Tuple[int, int], None] = {}
        self.L: List[str] = []
        self.ind = 1
        self.tmpn = 0
        self.uses_derivs = False
        self.in_sem = {e[3]: e for e in self.isg}
        self.out_sem = {e[3]: e for e in self.osg}

    # ------------------------------------------------------------------ operands
    def idx_expr(self, o: Operand, d: int) -> str:
        base = o.index[d]
        r = o.rel[d] if d < len(o.rel) else None
        if r is None:
            return str(base)
        reg = self.reg_native(r)
        lane = r.swz[0] if r.swz else 0
        s = f"int({reg}.{COMP[lane]})"
        return f"({base} + {s})" if base else s

    def reg_native(self, o: Operand) -> str:
        """Name of a register as uvec4-valued lvalue/rvalue (before swizzle)."""
        t = o.type
        if t == T_TEMP:
            return f"r{o.index[0]}"
        if t == T_INPUT:
            return f"v{o.index[0]}" if not o.rel or o.rel[0] is None else f"vin[{self.idx_expr(o, 0)}]"
        if t == T_OUTPUT:
            return f"o{o.index[0]}"
        if t == T_ITEMP:
            return f"x{o.index[0]}[{self.idx_expr(o, 1)}]"
        raise ValueError(f"reg_native type {t}")

    def src(self, o: Operand, kind: str) -> str:
        """Source operand as a vec4/ivec4/uvec4 expression (4 lanes, swizzled)."""
        t = o.type
        swz = "".join(COMP[c] for c in (o.swz if len(o.swz) == 4 else (list(o.swz) + [o.swz[-1]] * 4)[:4]))
        native = "u"
        if t in (T_IMM32,):
            v = o.imm
            if kind == "f":
                e = "vec4(" + ",".join(_fl(v[c]) for c in o.swz[:4]) + ")"
            elif kind == "i":
                e = "ivec4(" + ",".join(str(struct.unpack("<i", struct.pack("<I", v[c]))[0]) if v[c] != 0x80000000 else "int(0x80000000u)" for c in o.swz[:4]) + ")"
            else:
                e = "uvec4(" + ",".join(f"{v[c]}u" for c in o.swz[:4]) + ")"
            return self._mod(e, o, kind)
        if t == T_CB:
            slot = o.index[0]
            e = f"{self.cbp}{slot}[{self.idx_expr(o, 1)}].{swz}"
            native = "f"
        elif t == T_ICB:
            e = f"icb[{self.idx_expr(o, 0)}].{swz}"
        elif t in (T_TEMP, T_INPUT, T_OUTPUT, T_ITEMP):
            e = f"{self.reg_native(o)}.{swz}"
        elif t == D.T_PRIMID:
            e = "uvec4(uint(gl_PrimitiveID))"
        else:
            raise ValueError(f"unsupported source operand type {t}")
        if native == "u":
            if kind == "f":
                e = f"uintBitsToFloat({e})"
            elif kind == "i":
                e = f"ivec4({e})"
        else:
            if kind == "u":
                e = f"floatBitsToUint({e})"
            elif kind == "i":
                e = f"floatBitsToInt({e})"
        return self._mod(e, o, kind)

    def _mod(self, e, o, kind):
        if o.abs:
            e = f"abs({e})"
        if o.neg:
            e = f"-({e})"
        return e

    def dest_assign(self, o: Operand, val: str, kind: str, sat: bool = False):
        """Emit assignment of vec4-valued `val` (type per kind) into masked dest."""
        if o.type == T_NULL:
            return
        if sat and kind == "f":
            val = f"clamp({val}, 0.0, 1.0)"
        if kind == "f":
            u = f"floatBitsToUint({val})"
        elif kind == "i":
            u = f"uvec4({val})"
        else:
            u = val
        if o.type == T_ODEPTH:
            self.emit(f"gl_FragDepth = uintBitsToFloat({u}.x);")
            return
        comps = "".join(COMP[c] for c in o.swz)
        reg = self.reg_native(o)
        self.emit(f"{reg}.{comps} = ({u}).{comps};")

    def emit(self, s: str):
        self.L.append("  " * self.ind + s)

    # ------------------------------------------------------------------ resources
    def tex_name(self, res: Operand, smp: Optional[Operand]) -> str:
        t = res.index[0]
        s = smp.index[0] if smp is not None else -1
        self.samps[(t, s)] = None
        return f"t{t}s{s}" if s >= 0 else f"t{t}"

    def tex_swz(self, res: Operand) -> str:
        return "".join(COMP[c] for c in res.swz)

    def texdim(self, slot: int) -> str:
        k = self.P.res.get(slot, ("dim3", 0))[0]
        return {"dim2": "1D", "dim3": "2D", "dim5": "3D", "dim6": "Cube", "dim7": "1DArray", "dim8": "2DArray"}.get(k, "2D")

    # ------------------------------------------------------------------ instruction emit
    def f2(self, ins: Instr, fn: str, nsrc: int):
        """Per-component float op: dest, src... ."""
        d, ss = ins.ops[0], ins.ops[1:1 + nsrc]
        e = fn.format(*[self.src(s, "f") for s in ss])
        self.dest_assign(d, e, "f", ins.sat)

    def cmp(self, ins, kindname, fn):
        d, a, b = ins.ops[:3]
        e = f"M_({fn}({self.src(a, kindname)}, {self.src(b, kindname)}))"
        self.dest_assign(d, e, "u")

    def cond(self, ins: Instr, o: Operand) -> str:
        s = self.src(o, "u")
        return f"({s}.x {'!=' if ins.test_nz else '=='} 0u)"

    def instr(self, ins: Instr):
        n = ins.name
        o = ins.ops
        F = self.f2
        if n == "mov":
            kind = "u"
            self.dest_assign(o[0], self.src(o[1], "f") if ins.sat or o[1].neg or o[1].abs else self.src(o[1], "u"),
                             "f" if (ins.sat or o[1].neg or o[1].abs) else "u", ins.sat)
        elif n == "add":
            F(ins, "{0} + {1}", 2)
        elif n == "mul":
            F(ins, "{0} * {1}", 2)
        elif n == "mad":
            F(ins, "{0} * {1} + {2}", 3)
        elif n == "div":
            F(ins, "{0} / {1}", 2)
        elif n == "min":
            F(ins, "min({0}, {1})", 2)
        elif n == "max":
            F(ins, "max({0}, {1})", 2)
        elif n == "frc":
            F(ins, "fract({0})", 1)
        elif n == "round_ne":
            F(ins, "roundEven({0})", 1)
        elif n == "round_ni":
            F(ins, "floor({0})", 1)
        elif n == "round_pi":
            F(ins, "ceil({0})", 1)
        elif n == "round_z":
            F(ins, "trunc({0})", 1)
        elif n == "sqrt":
            F(ins, "sqrt({0})", 1)
        elif n == "rsq":
            F(ins, "inversesqrt({0})", 1)
        elif n == "rcp":
            F(ins, "RCP_({0})", 1)
        elif n == "exp":
            F(ins, "exp2({0})", 1)
        elif n == "log":
            F(ins, "log2({0})", 1)
        elif n in ("dp2", "dp3", "dp4"):
            k = int(n[2])
            a, b = self.src(o[1], "f"), self.src(o[2], "f")
            sw = COMP[:k]
            self.dest_assign(o[0], f"vec4(dot(({a}).{sw}, ({b}).{sw}))", "f", ins.sat)
        elif n == "movc":
            self.dest_assign(o[0], f"SEL_({self.src(o[1], 'u')}, {self.src(o[2], 'u')}, {self.src(o[3], 'u')})", "u")
        elif n == "eq":
            self.cmp(ins, "f", "equal")
        elif n == "ne":
            self.cmp(ins, "f", "notEqual")
        elif n == "lt":
            self.cmp(ins, "f", "lessThan")
        elif n == "ge":
            self.cmp(ins, "f", "greaterThanEqual")
        elif n == "ieq":
            self.cmp(ins, "i", "equal")
        elif n == "ine":
            self.cmp(ins, "i", "notEqual")
        elif n == "ilt":
            self.cmp(ins, "i", "lessThan")
        elif n == "ige":
            self.cmp(ins, "i", "greaterThanEqual")
        elif n == "ult":
            self.cmp(ins, "u", "lessThan")
        elif n == "uge":
            self.cmp(ins, "u", "greaterThanEqual")
        elif n == "iadd":
            self.dest_assign(o[0], f"{self.src(o[1], 'i')} + {self.src(o[2], 'i')}", "i")
        elif n == "imad":
            self.dest_assign(o[0], f"{self.src(o[1], 'i')} * {self.src(o[2], 'i')} + {self.src(o[3], 'i')}", "i")
        elif n == "umad":
            self.dest_assign(o[0], f"{self.src(o[1], 'u')} * {self.src(o[2], 'u')} + {self.src(o[3], 'u')}", "u")
        elif n == "imul":
            a, b = self.src(o[2], "i"), self.src(o[3], "i")
            if o[0].type != T_NULL:
                self.emit("{ ivec4 hi_, lo_; imulExtended(%s, %s, hi_, lo_); " % (a, b))
                self.ind += 1
                self.dest_assign(o[0], "hi_", "i"); self.dest_assign(o[1], "lo_", "i")
                self.ind -= 1; self.emit("}")
            else:
                self.dest_assign(o[1], f"{a} * {b}", "i")
        elif n == "umul":
            a, b = self.src(o[2], "u"), self.src(o[3], "u")
            if o[0].type != T_NULL:
                self.emit("{ uvec4 hi_, lo_; umulExtended(%s, %s, hi_, lo_); " % (a, b))
                self.ind += 1
                self.dest_assign(o[0], "hi_", "u"); self.dest_assign(o[1], "lo_", "u")
                self.ind -= 1; self.emit("}")
            else:
                self.dest_assign(o[1], f"{a} * {b}", "u")
        elif n == "udiv":
            a, b = self.src(o[2], "u"), self.src(o[3], "u")
            self.emit("{ uvec4 a_ = %s, b_ = %s; uvec4 bz_ = SEL_(M_(equal(b_, uvec4(0u))), uvec4(1u), b_);" % (a, b))
            self.ind += 1
            self.dest_assign(o[0], "SEL_(M_(equal(b_, uvec4(0u))), uvec4(0xFFFFFFFFu), a_ / bz_)", "u")
            self.dest_assign(o[1], "SEL_(M_(equal(b_, uvec4(0u))), uvec4(0xFFFFFFFFu), a_ % bz_)", "u")
            self.ind -= 1; self.emit("}")
        elif n == "ineg":
            self.dest_assign(o[0], f"-({self.src(o[1], 'i')})", "i")
        elif n == "imax":
            self.dest_assign(o[0], f"max({self.src(o[1], 'i')}, {self.src(o[2], 'i')})", "i")
        elif n == "imin":
            self.dest_assign(o[0], f"min({self.src(o[1], 'i')}, {self.src(o[2], 'i')})", "i")
        elif n == "umax":
            self.dest_assign(o[0], f"max({self.src(o[1], 'u')}, {self.src(o[2], 'u')})", "u")
        elif n == "umin":
            self.dest_assign(o[0], f"min({self.src(o[1], 'u')}, {self.src(o[2], 'u')})", "u")
        elif n == "ishl":
            self.dest_assign(o[0], f"{self.src(o[1], 'i')} << (ivec4({self.src(o[2], 'u')} & 31u))", "i")
        elif n == "ishr":
            self.dest_assign(o[0], f"{self.src(o[1], 'i')} >> (ivec4({self.src(o[2], 'u')} & 31u))", "i")
        elif n == "ushr":
            self.dest_assign(o[0], f"{self.src(o[1], 'u')} >> ({self.src(o[2], 'u')} & 31u)", "u")
        elif n == "and":
            self.dest_assign(o[0], f"{self.src(o[1], 'u')} & {self.src(o[2], 'u')}", "u")
        elif n == "or":
            self.dest_assign(o[0], f"{self.src(o[1], 'u')} | {self.src(o[2], 'u')}", "u")
        elif n == "xor":
            self.dest_assign(o[0], f"{self.src(o[1], 'u')} ^ {self.src(o[2], 'u')}", "u")
        elif n == "not":
            self.dest_assign(o[0], f"~{self.src(o[1], 'u')}", "u")
        elif n == "itof":
            self.dest_assign(o[0], f"vec4({self.src(o[1], 'i')})", "f", ins.sat)
        elif n == "utof":
            self.dest_assign(o[0], f"vec4({self.src(o[1], 'u')})", "f", ins.sat)
        elif n == "ftoi":
            self.dest_assign(o[0], f"FTOI_({self.src(o[1], 'f')})", "i")
        elif n == "ftou":
            self.dest_assign(o[0], f"FTOU_({self.src(o[1], 'f')})", "u")
        elif n == "f32tof16":
            self.dest_assign(o[0], f"F32TOF16_({self.src(o[1], 'f')})", "u")
        elif n == "f16tof32":
            self.dest_assign(o[0], f"F16TOF32_({self.src(o[1], 'u')})", "f")
        elif n == "countbits":
            self.dest_assign(o[0], f"uvec4(bitCount({self.src(o[1], 'u')}))", "u")
        elif n == "firstbit_hi":
            self.dest_assign(o[0], f"FIRSTHI_({self.src(o[1], 'u')})", "u")
        elif n == "firstbit_lo":
            self.dest_assign(o[0], f"FIRSTLO_({self.src(o[1], 'u')})", "u")
        elif n == "firstbit_shi":
            self.dest_assign(o[0], f"FIRSTSHI_({self.src(o[1], 'i')})", "u")
        elif n == "bfrev":
            self.dest_assign(o[0], f"bitfieldReverse({self.src(o[1], 'u')})", "u")
        elif n == "ubfe":
            self.dest_assign(o[0], f"UBFE_({self.src(o[1], 'u')}, {self.src(o[2], 'u')}, {self.src(o[3], 'u')})", "u")
        elif n == "ibfe":
            self.dest_assign(o[0], f"IBFE_({self.src(o[1], 'u')}, {self.src(o[2], 'u')}, {self.src(o[3], 'i')})", "u")
        elif n == "bfi":
            self.dest_assign(o[0], f"BFI_({self.src(o[1], 'u')}, {self.src(o[2], 'u')}, {self.src(o[3], 'u')}, {self.src(o[4], 'u')})", "u")
        elif n == "sincos":
            a = self.src(o[2], "f")
            self.emit("{ vec4 a_ = %s;" % a)
            self.ind += 1
            if o[0].type != T_NULL:
                self.dest_assign(o[0], "sin(a_)", "f")
            if o[1].type != T_NULL:
                self.dest_assign(o[1], "cos(a_)", "f")
            self.ind -= 1; self.emit("}")
        elif n in ("deriv_rtx", "deriv_rtx_coarse", "deriv_rtx_fine"):
            self.uses_derivs = True
            self.dest_assign(o[0], f"dFdx({self.src(o[1], 'f')})", "f", ins.sat)
        elif n in ("deriv_rty", "deriv_rty_coarse", "deriv_rty_fine"):
            self.uses_derivs = True
            self.dest_assign(o[0], f"(-dFdy({self.src(o[1], 'f')}))", "f", ins.sat)
        elif n in ("sample", "sample_l", "sample_b", "sample_d", "sample_c", "sample_c_lz"):
            self.sample(ins)
        elif n == "ld":
            self.ld(ins)
        elif n == "ld_structured":
            self.ld_structured(ins)
        elif n == "resinfo":
            self.resinfo(ins)
        elif n == "lod":
            self.warn.append("lod unsupported")
            self.dest_assign(o[0], "vec4(0.0)", "f")
        elif n == "if":
            self.emit(f"if {self.cond(ins, o[0])} {{"); self.ind += 1
        elif n == "else":
            self.ind -= 1; self.emit("} else {"); self.ind += 1
        elif n == "endif":
            self.ind -= 1; self.emit("}")
        elif n == "loop":
            self.emit("for (int lc_ = 0; lc_ < 4096; lc_++) {"); self.ind += 1
        elif n == "endloop":
            self.ind -= 1; self.emit("}")
        elif n == "break":
            self.emit("break;")
        elif n == "breakc":
            self.emit(f"if {self.cond(ins, o[0])} break;")
        elif n == "continue":
            self.emit("continue;")
        elif n == "continuec":
            self.emit(f"if {self.cond(ins, o[0])} continue;")
        elif n == "ret":
            self.emit("return;")
        elif n == "retc":
            self.emit(f"if {self.cond(ins, o[0])} return;")
        elif n == "discard":
            if self.stage == "ps":
                self.emit(f"if {self.cond(ins, o[0])} discard;")
        elif n == "switch":
            self.emit(f"switch (int({self.src(o[0], 'i')}.x)) {{"); self.ind += 1
        elif n == "case":
            self.emit(f"case {struct.unpack('<i', struct.pack('<I', o[0].imm[0]))[0]}:")
        elif n == "default":
            self.emit("default:")
        elif n == "endswitch":
            self.ind -= 1; self.emit("}")
        elif n == "nop":
            pass
        else:
            self.warn.append(f"unsupported op {n}")
            self.emit(f"/* unsupported {n} */")

    def sample(self, ins: Instr):
        n = ins.name
        o = ins.ops
        d, coord, res, smp = o[0], o[1], o[2], o[3]
        if res.index[0] in self.stub_tex:
            self.dest_assign(d, "vec4(0.5)", "f", ins.sat)
            return
        nm = self.tex_name(res, smp)
        dim = self.texdim(res.index[0])
        nc = {"1D": 1, "2D": 2, "3D": 3, "Cube": 3, "1DArray": 2, "2DArray": 3}[dim]
        c = f"({self.src(coord, 'f')}).{COMP[:nc]}"
        if nc == 1:
            c = f"({self.src(coord, 'f')}).x"
        off = ins.offs
        offs = ""
        if off != (0, 0, 0) and dim in ("2D", "3D"):
            offs = f"ivec{2 if dim == '2D' else 3}({','.join(str(v) for v in off[:2 if dim == '2D' else 3])})"
        sw = self.tex_swz(res)
        if n == "sample":
            f = f"textureOffset({nm}, {c}, {offs})" if offs else f"texture({nm}, {c})"
        elif n == "sample_l":
            lod = f"{self.src(o[4], 'f')}.x"
            f = f"textureLodOffset({nm}, {c}, {lod}, {offs})" if offs else f"textureLod({nm}, {c}, {lod})"
        elif n == "sample_b":
            f = f"texture({nm}, {c}, {self.src(o[4], 'f')}.x)"
        elif n == "sample_d":
            nn = nc
            f = f"textureGrad({nm}, {c}, ({self.src(o[4], 'f')}).{COMP[:nn]}, ({self.src(o[5], 'f')}).{COMP[:nn]})"
        else:
            self.warn.append("sample_c not supported")
            f = "vec4(1.0)"
        self.dest_assign(d, f"({f}).{sw}", "f", ins.sat)

    def ld(self, ins: Instr):
        o = ins.ops
        d, addr, res = o[0], o[1], o[2]
        slot = res.index[0]
        if slot in self.stub_tex:
            self.dest_assign(d, "vec4(0.5)", "f")
            return
        nm = self.tex_name(res, None)
        dim = self.texdim(slot)
        a = self.src(addr, "i")
        sw = self.tex_swz(res)
        if dim == "2D":
            f = f"texelFetch({nm}, ({a}).xy, ({a}).w)"
        elif dim == "3D":
            f = f"texelFetch({nm}, ({a}).xyz, ({a}).w)"
        else:
            f = f"texelFetch({nm}, ({a}).x, ({a}).w)"
        self.dest_assign(d, f"({f}).{sw}", "f")

    def ld_structured(self, ins: Instr):
        o = ins.ops
        d, idx, off, res = o[0], o[1], o[2], o[3]
        slot = res.index[0]
        stride = self.P.res.get(slot, ("structured", 16))[1]
        self.sb_used[slot] = max(self.sb_used.get(slot, 0), self.sb_floats)
        i = self.src(idx, "u"); b = self.src(off, "u")
        self.emit("{ uint w_ = (%s.x * %du + %s.x) / 4u;" % (i, stride, b))
        self.ind += 1
        comps = res.swz
        vals = ", ".join(f"sb{slot}[min(w_ + {c}u, {self.sb_floats - 1}u)]" for c in comps)
        self.dest_assign(d, f"vec4({vals})", "f")
        self.ind -= 1; self.emit("}")

    def resinfo(self, ins: Instr):
        o = ins.ops
        d, lod, res = o[0], o[1], o[2]
        if res.index[0] in self.stub_tex:
            self.dest_assign(d, "vec4(1.0)", "f")
            return
        nm = self.tex_name(res, None)
        dim = self.texdim(res.index[0])
        ts = f"textureSize({nm}, int({self.src(lod, 'u')}.x))"
        lv = f"textureQueryLevels({nm})"
        e = {"1D": f"ivec4({ts}, 1, 1, {lv})",
             "2D": f"ivec4({ts}, 1, {lv})",
             "Cube": f"ivec4({ts}, 1, {lv})",
             "1DArray": f"ivec4({ts}, 1, {lv})",
             "3D": f"ivec4({ts}, {lv})",
             "2DArray": f"ivec4({ts}, {lv})"}.get(dim, f"ivec4({ts}, 1, {lv})")
        self.dest_assign(d, f"vec4({e})", "f")

    # ------------------------------------------------------------------ program
    def vname(self, sem: str, idx: int) -> str:
        return f"{sem.replace('SV_', 'SV')}{idx}"

    def build(self) -> Translated:
        P = self.P
        self.sb_used: Dict[int, int] = {}
        # body first (collect used resources)
        self.ind = 1
        body_start = len(self.L)
        for ins in P.instrs:
            self.instr(ins)
        body = self.L[body_start:]
        self.L = []
        g: List[str] = ["#version 430 core", PREAMBLE]
        # constant buffers
        for slot, cnt in sorted(P.cbs.items()):
            n_ = max(cnt, 1)
            if slot in self.cb_max:
                n_ = min(n_, self.cb_max[slot])
            g.append(f"layout(std140) uniform {self.cbp.upper()}{slot} {{ vec4 {self.cbp}{slot}[{n_}]; }};")
        if P.icb:
            vals = ",".join(f"uvec4({P.icb[k]}u,{P.icb[k+1]}u,{P.icb[k+2]}u,{P.icb[k+3]}u)" for k in range(0, len(P.icb), 4))
            g.append(f"const uvec4 icb[{len(P.icb)//4}] = uvec4[{len(P.icb)//4}]({vals});")
        for (t, s) in self.samps:
            dim = self.texdim(t)
            nm = f"t{t}s{s}" if s >= 0 else f"t{t}"
            g.append(f"uniform sampler{dim} {nm};")
        for slot, n in self.sb_used.items():
            g.append(f"uniform float sb{slot}[{n}];")
        g.append("uniform vec4 u_viewport;")
        for r in range(P.ntemps):
            g.append(f"uvec4 r{r};")
        for r, (size, comps) in P.itemps.items():
            g.append(f"uvec4 x{r}[{size}];")
        ins_list, outs_list = [], []
        in_names: Dict[int, str] = {}
        out_names: Dict[int, str] = {}
        main_pre: List[str] = []
        main_post: List[str] = []
        if self.stage == "vs":
            for reg, mask in sorted(P.inputs.items()):
                e = self.in_sem.get(reg)
                if e is None:
                    continue
                nm = e[0]
                if nm.upper() in ("SV_INSTANCEID", "SV_VERTEXID"):
                    g.append(f"uvec4 v{reg};")
                    main_pre.append(f"v{reg} = uvec4({'uint(gl_InstanceID)' if nm.upper() == 'SV_INSTANCEID' else 'uint(gl_VertexID)'}, 0u,0u,0u);")
                    continue
                an = "a_" + self.vname(nm, e[1])
                g.append(f"in vec4 {an};")
                g.append(f"uvec4 v{reg};")
                main_pre.append(f"v{reg} = floatBitsToUint({an});")
                in_names[reg] = an
                ins_list.append((nm, e[1], mask))
            for reg, mask in sorted(P.outputs.items()):
                e = self.out_sem.get(reg)
                if e is None:
                    continue
                g.append(f"uvec4 o{reg};")
                if e[0].upper() == "SV_POSITION":
                    main_post.append(f"gl_Position = uintBitsToFloat(o{reg}); gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;")
                else:
                    vn = "io_" + self.vname(e[0], e[1])
                    g.append(f"{self.quals.get(vn, '')}out vec4 {vn};")
                    main_post.append(f"{vn} = uintBitsToFloat(o{reg});")
                    out_names[reg] = vn
                    outs_list.append((e[0], e[1], mask))
        else:
            for reg, mask in sorted(P.inputs.items()):
                e = self.in_sem.get(reg)
                if e is None:
                    continue
                g.append(f"uvec4 v{reg};")
                if e[0].upper() == "SV_POSITION":
                    main_pre.append(f"v{reg} = floatBitsToUint(vec4(gl_FragCoord.x, u_viewport.y - gl_FragCoord.y, gl_FragCoord.z, {_FCW}));")
                    continue
                if e[0].upper() == "SV_ISFRONTFACE":
                    main_pre.append(f"v{reg} = uvec4(gl_FrontFacing ? 0xFFFFFFFFu : 0u);")
                    continue
                if e[0].upper() in ("SV_SAMPLEINDEX", "SV_PRIMITIVEID", "SV_COVERAGE", "SV_RENDERTARGETARRAYINDEX", "SV_VIEWPORTARRAYINDEX"):
                    main_pre.append(f"v{reg} = uvec4(0u);")
                    continue
                vn = "io_" + self.vname(e[0], e[1])
                interp = P.in_interp.get(reg, 2)
                qual = "flat " if interp == 1 else ("noperspective " if interp in (4, 5) else "")
                g.append(f"{qual}in vec4 {vn};")
                self.out_quals[vn] = qual
                main_pre.append(f"v{reg} = floatBitsToUint({vn});")
                in_names[reg] = vn
                ins_list.append((e[0], e[1], mask))
            for reg, mask in sorted(P.outputs.items()):
                if reg < 0:
                    continue
                g.append(f"uvec4 o{reg};")
                if self.float_out:
                    g.append(f"layout(location={reg}) out vec4 outv{reg};")
                    main_post.append(f"outv{reg} = uintBitsToFloat(o{reg});")
                else:
                    g.append(f"layout(location={reg}) out uvec4 outv{reg};")
                    main_post.append(f"outv{reg} = o{reg};")
                outs_list.append(("SV_TARGET", reg, mask))
                out_names[reg] = f"outv{reg}"
        g.append("void body() {")
        g.extend(body)
        g.append("}")
        g.append("void main() {")
        for r in range(P.ntemps):
            g.append(f"  r{r} = uvec4(0u);")
        for reg in P.outputs:
            if reg >= 0:
                g.append(f"  o{reg} = uvec4(0u);")
        for s in main_pre:
            g.append("  " + s)
        g.append("  body();")
        for s in main_post:
            g.append("  " + s)
        g.append("}")
        glsl = "\n".join(g)
        return Translated(glsl, self.stage, dict(P.cbs), list(self.samps.keys()),
                          {t: self.texdim(t) for t in P.res}, {k: v for k, v in self.sb_used.items()},
                          ins_list, outs_list, out_names, in_names, self.warn, self.uses_derivs, dict(self.out_quals))


def translate(blob: bytes, stage: str, sb_floats: int = 256, quals=None, float_out: bool = False,
              cb_max=None, stub_tex=None) -> Translated:
    return Emitter(blob, stage, sb_floats, quals, float_out, cb_max, stub_tex).build()

# SV_Position.w: the game's shaders rebuild world position from it as view-space depth (1/gl_FragCoord.w, not 1/w)
_FCW = '1.0/gl_FragCoord.w'
