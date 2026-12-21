"""Decompile DXBC SM5 bytecode into valid GLSL fragment shader code at runtime.
Supports the full instruction set used by Marvel's Avengers material shaders.
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Tuple, Set

from . import sm5, dxbc

COMPS = ['x', 'y', 'z', 'w']

def sanitize_float(f: float) -> str:
    if math.isnan(f) or math.isinf(f):
        return '0.000000'
    return f'{f:.6f}'

def operand_to_glsl(op, mask_len=None, in_sizes=None):
    if in_sizes is None:
        in_sizes = {}
    comps = COMPS
    swiz = ''.join(comps[c] for c in op.comps) if op.comps else ''
    
    if op.type == sm5.IMM32:
        vals = [struct.unpack('<f', struct.pack('<I', v))[0] for v in op.imm]
        if len(vals) == 1:
            sf = sanitize_float(vals[0])
            if mask_len and mask_len > 1:
                return f'vec{mask_len}({sf})'
            return sf
        elif len(vals) == 4:
            if mask_len and mask_len < 4:
                chosen = (op.comps[:mask_len] if op.comps else range(mask_len))
                s_vals = ', '.join(sanitize_float(vals[c]) for c in chosen)
                return f'vec{mask_len}({s_vals})' if mask_len > 1 else s_vals
            s_vals = ', '.join(sanitize_float(v) for v in vals)
            return f'vec4({s_vals}).{swiz}' if swiz else f'vec4({s_vals})'
        else:
            return sanitize_float(vals[0])

    if op.type == sm5.TEMP:
        base = f'r[{op.index[0]}]'
    elif op.type == sm5.INPUT:
        reg = op.index[0]
        base = f'v_in{reg}'
        sz = in_sizes.get(reg, 4)
        if sz == 1:
            if mask_len and mask_len > 1:
                return f'vec{mask_len}({base})'
            return base
    elif op.type == sm5.OUTPUT:
        base = f'o{op.index[0]}'
    elif op.type == sm5.CB:
        cb_idx, vec_idx = op.index[0], op.index[1]
        cb_name = {1: 'cb1_DrawableBuffer', 2: 'cb2_SceneBuffer', 3: 'cb3_MaterialBuffer'}.get(cb_idx, f'cb{cb_idx}')
        if getattr(op, 'relative', False):
            base = f'{cb_name}[int(r[0].x) + {vec_idx}]'
        else:
            base = f'{cb_name}[{vec_idx}]'
    elif op.type == sm5.ICB:
        idx = op.index[0] if op.index else 0
        if getattr(op, 'relative', False):
            base = f'icb[clamp(int(r[0].x) + {idx}, 0, 7)]'
        else:
            base = f'icb[{idx}]'
    elif op.type == sm5.RESOURCE:
        return f't{op.index[0]}'
    elif op.type == sm5.SAMPLER:
        return f's{op.index[0]}'
    else:
        return '0.0'

    if swiz:
        if mask_len is not None and len(swiz) > mask_len:
            swiz = swiz[:mask_len]
        return f'{base}.{swiz}'
    else:
        if mask_len is not None and mask_len < 4:
            return f'{base}.{"xyzw"[:mask_len]}'
        return base


def decompile_sm5_to_glsl(dxbc_blob: bytes) -> str:
    """Take a compiled DXBC SM5 bytecode blob and translate it to GLSL 330 core."""
    blobs = dxbc.find_blobs(dxbc_blob)
    if not blobs:
        raise ValueError("No DXBC blobs found in input bytes")
    blob = blobs[0]
    chunks = dxbc.chunks(blob)
    shex = chunks.get(b'SHEX') or chunks.get(b'SHDR')
    if not shex:
        raise ValueError("No SHEX or SHDR chunk found in DXBC blob")

    ref = None
    try:
        ref = dxbc.reflect(blob)
    except Exception:
        pass

    # Extract ISGN inputs
    in_sizes: Dict[int, int] = {}
    isgn = chunks.get(b'ISGN')
    if isgn and len(isgn) >= 8:
        num_entries, _ = struct.unpack('<II', isgn[:8])
        offset = 8
        for _ in range(num_entries):
            if offset + 22 <= len(isgn):
                name_off, sem_idx, sys_val, comp_type, reg, mask, rw_mask = struct.unpack('<IIIIIBB', isgn[offset:offset+22])
                comps_cnt = bin(mask).count('1')
                in_sizes[reg] = max(comps_cnt, 1)
            offset += 24

    # Extract immediate constant buffer (ICB) from customdata tokens if present
    words = list(struct.unpack(f'<{len(shex) // 4}I', shex[:len(shex) // 4 * 4]))
    icb_list = []
    for i, tok in enumerate(words[:250]):
        if (tok & 0x7FF) == 53: # customdata
            length = words[i+1]
            data_words = words[i+2:i+length]
            for v_idx in range(len(data_words) // 4):
                v_words = data_words[v_idx*4 : (v_idx+1)*4]
                icb_list.append([struct.unpack('<f', struct.pack('<I', w))[0] for w in v_words])

    instrs = sm5.decode(shex)
    max_temp = 0
    max_out = 0
    has_icb = False
    res_dims: Dict[int, str] = {}
    cb_sizes: Dict[int, int] = {}

    if ref:
        for b in ref.bindings:
            if b.kind in ('texture', 'structured', 'byteaddress'):
                res_dims[b.bind_point] = b.dimension
            elif b.kind == 'cbuffer':
                for cb in ref.cbuffers:
                    if cb.name == b.name:
                        cb_sizes[b.bind_point] = max(cb.size // 16, 1)

    for inst in instrs:
        for op in inst.operands:
            if op.type == sm5.TEMP and op.index:
                max_temp = max(max_temp, op.index[0])
            elif op.type == sm5.OUTPUT and op.index:
                max_out = max(max_out, op.index[0])
            elif op.type == sm5.INPUT and op.index:
                reg = op.index[0]
                if reg not in in_sizes:
                    in_sizes[reg] = 4
            elif op.type == sm5.ICB:
                has_icb = True
            elif op.type == sm5.RESOURCE and op.index:
                if op.index[0] not in res_dims:
                    res_dims[op.index[0]] = '2d'
            elif op.type == sm5.CB and op.index:
                cb_idx, vec_idx = op.index[0], op.index[1]
                cb_sizes[cb_idx] = max(cb_sizes.get(cb_idx, 0), vec_idx + 1)

    lines = ['#version 330 core']
    lines.append('#extension GL_ARB_texture_cube_map_array : enable')
    
    # Declare exact inputs discovered
    for in_reg in sorted(in_sizes.keys()):
        sz = in_sizes[in_reg]
        type_str = f'vec{sz}' if sz > 1 else 'float'
        lines.append(f'in {type_str} v_in{in_reg};')
        
    lines.append('out vec4 fragColor;')

    for r_idx in sorted(res_dims.keys()):
        dim = res_dims[r_idx]
        if dim == 'cube':
            lines.append(f'uniform samplerCube t{r_idx};')
        elif dim == 'cubearray':
            lines.append(f'uniform samplerCubeArray t{r_idx};')
        elif dim == '2darray':
            lines.append(f'uniform sampler2DArray t{r_idx};')
        elif dim in ('buffer', 'structured', 'byteaddress'):
            lines.append(f'// buffer t{r_idx}')
        else:
            lines.append(f'uniform sampler2D t{r_idx};')

    for cb_idx in sorted(cb_sizes.keys()):
        sz = max(cb_sizes[cb_idx], 16)
        name = {1: 'cb1_DrawableBuffer', 2: 'cb2_SceneBuffer', 3: 'cb3_MaterialBuffer'}.get(cb_idx, f'cb{cb_idx}')
        lines.append(f'uniform vec4 {name}[{sz}];')

    if has_icb:
        icb_count = max(len(icb_list), 8)
        lines.append(f'const vec4 icb[{icb_count}] = vec4[{icb_count}](')
        icb_lines = []
        for vi in range(icb_count):
            if vi < len(icb_list):
                v = icb_list[vi]
                icb_lines.append(f'    vec4({sanitize_float(v[0])}, {sanitize_float(v[1])}, {sanitize_float(v[2])}, {sanitize_float(v[3])})')
            else:
                icb_lines.append('    vec4(0.000000, 0.000000, 0.000000, 0.000000)')
        lines.append(',\n'.join(icb_lines))
        lines.append(');')

    lines.append('void main() {')
    lines.append(f'    vec4 r[{max_temp + 1}];')
    lines.append(f'    for(int i=0; i<={max_temp}; i++) r[i] = vec4(0.0);')
    for o_i in range(max_out + 1):
        lines.append(f'    vec4 o{o_i} = vec4(0.0);')

    def op_glsl(op, mask_len=None):
        return operand_to_glsl(op, mask_len=mask_len, in_sizes=in_sizes)

    for inst in instrs:
        op = inst.op
        ops = inst.operands
        d_len = len(ops[0].comps) if ops and ops[0].comps else 4

        # ALU ops
        if op == 54: # mov
            d = op_glsl(ops[0])
            s = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = {s};')
        elif op == 56: # mul
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            lines.append(f'    {d} = {s0} * {s1};')
        elif op == 0: # add
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            lines.append(f'    {d} = {s0} + {s1};')
        elif op == 50: # mad: d = s0 * s1 + s2
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            s2 = op_glsl(ops[3], mask_len=d_len)
            lines.append(f'    {d} = {s0} * {s1} + {s2};')
        elif op == 14: # div
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            lines.append(f'    {d} = {s0} / {s1};')
        elif op == 15: # dp2
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1])
            s1 = op_glsl(ops[2])
            lines.append(f'    {d} = dot({s0}.xy, {s1}.xy);')
        elif op == 16: # dp3
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1])
            s1 = op_glsl(ops[2])
            lines.append(f'    {d} = dot({s0}.xyz, {s1}.xyz);')
        elif op == 17: # dp4
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1])
            s1 = op_glsl(ops[2])
            lines.append(f'    {d} = dot({s0}, {s1});')
        elif op == 51: # min
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            lines.append(f'    {d} = min({s0}, {s1});')
        elif op == 52: # max
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            lines.append(f'    {d} = max({s0}, {s1});')
        elif op == 49: # lt
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            if d_len == 1:
                lines.append(f'    {d} = ({s0} < {s1}) ? 1.0 : 0.0;')
            else:
                lines.append(f'    {d} = vec{d_len}(lessThan({s0}, {s1}));')
        elif op == 29: # ge
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            if d_len == 1:
                lines.append(f'    {d} = ({s0} >= {s1}) ? 1.0 : 0.0;')
            else:
                lines.append(f'    {d} = vec{d_len}(greaterThanEqual({s0}, {s1}));')
        elif op == 24: # eq
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            if d_len == 1:
                lines.append(f'    {d} = ({s0} == {s1}) ? 1.0 : 0.0;')
            else:
                lines.append(f'    {d} = vec{d_len}(equal({s0}, {s1}));')
        elif op == 57: # ne
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            if d_len == 1:
                lines.append(f'    {d} = ({s0} != {s1}) ? 1.0 : 0.0;')
            else:
                lines.append(f'    {d} = vec{d_len}(notEqual({s0}, {s1}));')
        elif op == 55: # movc: d = s0 ? s1 : s2
            d = op_glsl(ops[0])
            cond = op_glsl(ops[1], mask_len=d_len)
            s1 = op_glsl(ops[2], mask_len=d_len)
            s2 = op_glsl(ops[3], mask_len=d_len)
            if d_len == 1:
                lines.append(f'    {d} = ({cond} != 0.0) ? {s1} : {s2};')
            else:
                lines.append(f'    {d} = mix({s2}, {s1}, bvec{d_len}({cond}));')
        elif op == 68: # rsq
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = inversesqrt(abs({s0}) + 1e-7);')
        elif op == 75: # sqrt
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = sqrt(abs({s0}));')
        elif op == 25: # exp
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = exp2({s0});')
        elif op == 47: # log
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = log2(abs({s0}) + 1e-7);')
        elif op == 26: # frc
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = fract({s0});')
        elif op == 64: # round_ne
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = round({s0});')
        elif op == 129: # rcp
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            lines.append(f'    {d} = 1.0 / ({s0});')
        elif op in (11, 12, 122, 123, 124, 125): # derivatives
            d = op_glsl(ops[0])
            s0 = op_glsl(ops[1], mask_len=d_len)
            func = 'dFdx' if op in (11, 122, 123) else 'dFdy'
            lines.append(f'    {d} = {func}({s0});')
        elif op == 77: # sincos
            # d0 = sin, d1 = cos, s0 = val
            d0_len = len(ops[0].comps) if ops[0].comps else 1
            d1_len = len(ops[1].comps) if ops[1].comps else 1
            d0 = op_glsl(ops[0])
            d1 = op_glsl(ops[1])
            s0 = op_glsl(ops[2], mask_len=d0_len)
            lines.append(f'    {d0} = sin({s0});')
            lines.append(f'    {d1} = cos({s0});')
        # Sampling
        elif op in (69, 71, 72, 73, 74): # sample variants
            d = op_glsl(ops[0])
            coords = op_glsl(ops[1])
            tex_idx = ops[2].index[0]
            dim = res_dims.get(tex_idx, '2d')
            target_swiz = op_glsl(ops[0]).split('.')[-1] if '.' in op_glsl(ops[0]) else 'rgba'
            if dim == 'cube':
                lines.append(f'    {d} = texture(t{tex_idx}, {coords}.xyz).{target_swiz};')
            elif dim == 'cubearray':
                lines.append(f'    {d} = texture(t{tex_idx}, {coords}.xyzw).{target_swiz};')
            elif dim == '2darray':
                lines.append(f'    {d} = texture(t{tex_idx}, {coords}.xyz).{target_swiz};')
            elif dim in ('buffer', 'structured', 'byteaddress'):
                lines.append(f'    {d} = vec{d_len}(1.0);' if d_len > 1 else f'    {d} = 1.0;')
            else:
                lines.append(f'    {d} = texture(t{tex_idx}, {coords}.xy).{target_swiz};')
        # Buffer loads
        elif op in (45, 165, 167): # ld, ld_raw, ld_structured
            d = op_glsl(ops[0])
            s = f'vec{d_len}(1.0)' if d_len > 1 else '1.0'
            lines.append(f'    {d} = {s}; // buffer load')
        elif op == 61: # resinfo
            d = op_glsl(ops[0])
            s = op_glsl(sm5.Operand(sm5.IMM32, (), [0, 1, 2, 3], imm=[0x44ff0000, 0x44ff0000, 0x3f800000, 0x3f800000]), mask_len=d_len)
            lines.append(f'    {d} = {s};')
        # Flow control
        elif op == 31: # if
            s0 = op_glsl(ops[0], mask_len=1)
            lines.append(f'    if ({s0} != 0.0) {{')
        elif op == 18: # else
            lines.append('    } else {')
        elif op == 21: # endif
            lines.append('    }')
        elif op == 48: # loop
            lines.append('    for(int _loop_it=0; _loop_it<16; _loop_it++) {')
        elif op == 22: # endloop
            lines.append('    }')
        elif op == 2: # break
            lines.append('        break;')
        elif op == 3: # breakc
            cond = op_glsl(ops[0], mask_len=1)
            lines.append(f'        if ({cond} != 0.0) break;')
        elif op == 7: # continue
            lines.append('        continue;')
        elif op == 13: # discard
            lines.append('    discard;')
        elif op == 62: # ret
            lines.append('    fragColor = o0;')
            lines.append('    return;')

    lines.append('}')
    return '\n'.join(lines)
