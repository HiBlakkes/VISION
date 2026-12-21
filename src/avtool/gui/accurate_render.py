"""Game-accurate material preview.

Runs the *actual* DXBC vertex + pixel shaders of a material (translated to GLSL by ``formats.sm5gl``)
on the GPU, exactly the way the game's G-buffer pass does, then resolves the G-buffer with a small
PBR lighting pass (studio presets) so material parameters and textures can be tweaked with live,
in-game-faithful feedback.

Headless: uses ``moderngl`` (pip install moderngl) with its own OpenGL context, and returns an RGBA
image the Qt viewport paints.  Nothing here imports Qt.

What is exact:   the material's own shader math (texture blends, masks, zone colours, normal maps,
                 detail layers, emissive, cel-shade ramps ...), every constant and texture binding.
What is approximated: the *lighting* (the game's deferred lights, shadows, probes and post-processing
                 are not available outside a level) -- albedo, specular colour, gloss, normal and
                 emissive are the game's values; they are lit by the preview light rig.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("avtool.gui.accurate_render")

try:
    import moderngl
except Exception:          # moderngl not installed -> viewport falls back to the legacy shader
    moderngl = None

from ..formats import sm5gl, dxbc

DEBUG_VIEWS = ["Final", "Albedo", "Specular colour", "Gloss", "Normal", "Emissive",
               "G-buffer A", "G-buffer B", "G-buffer C", "G-buffer D", "Raw output 0"]


# ----------------------------------------------------------------------------------------------
# data classes
# ----------------------------------------------------------------------------------------------
@dataclass
class TexData:
    """A texture ready for upload: uint8 pixels, (h, w, c) with c in (1, 4)."""
    pixels: np.ndarray
    srgb: bool = False

    def key(self):
        return (id(self.pixels), self.srgb)


@dataclass
class MaterialSpec:
    """Everything needed to draw one material slot (built by modding.material_preview)."""
    ps: bytes                                   # DXBC pixel shader blob
    vs: bytes                                   # DXBC vertex shader blob (static, non-skinned variant)
    cb3: np.ndarray                             # (n, 4) float32 MaterialBuffer constants
    textures: Dict[int, TexData] = field(default_factory=dict)   # shader slot -> texture
    label: str = ""
    version: int = 0                            # bump when constants/textures change
    state: tuple = ()                           # material header words 3..6 (render-state bits: forward/blend class)
    role: str = ""                              # pass role chosen by build_spec (deferred / forward / light-listed)


# ----------------------------------------------------------------------------------------------
# lighting rig / resolve shader
# ----------------------------------------------------------------------------------------------
FULLSCREEN_VS = """#version 430 core
out vec2 uv;
void main(){
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

RESOLVE_FS = """#version 430 core
in vec2 uv;
out vec4 fragColor;
uniform usampler2D g0; uniform usampler2D g1; uniform usampler2D g2; uniform usampler2D g3; uniform usampler2D g4;
uniform vec4 u_cam_right; uniform vec4 u_cam_up; uniform vec4 u_cam_fwd;   // world axes of the camera
uniform vec4 u_tan;                       // tan(fov/2)*aspect, tan(fov/2)
uniform vec3 u_ldir[3]; uniform vec3 u_lcol[3];   // world-space directions TO the lights, radiance
uniform vec3 u_ambient;
uniform float u_spec_strength;
uniform int u_debug;
uniform float u_emissive_scale;

const float PI = 3.14159265;
float sat(float x){ return clamp(x, 0.0, 1.0); }

vec3 oct_decode(uint packed12x2){
  int xi = int(packed12x2 & 0xFFFu); xi = (xi >= 2048) ? xi - 4096 : xi;
  int yi = int((packed12x2 >> 12) & 0xFFFu); yi = (yi >= 2048) ? yi - 4096 : yi;
  vec2 e = vec2(float(xi), float(yi)) / 2047.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return normalize(n);
}

vec3 env(vec3 d, float rough){
  // soft studio dome (Z up) + broad softboxes in the direction of the key lights
  float up = d.z * 0.5 + 0.5;
  vec3 horizon = u_ambient * 1.6 + 0.04;
  vec3 zenith  = u_ambient * 2.4 + 0.10;
  vec3 ground  = u_ambient * 0.55;
  vec3 c = mix(ground, horizon, smoothstep(0.0, 0.5, up));
  c = mix(c, zenith, smoothstep(0.5, 1.0, up));
  float sharp = mix(120.0, 6.0, rough * rough);
  for (int i = 0; i < 3; i++)
    c += u_lcol[i] * pow(max(dot(d, u_ldir[i]), 0.0), sharp) * (sharp + 2.0) / (2.0 * PI) * 0.35 * (1.0 - 0.6 * rough);
  return c;
}

float D_ggx(float nh, float a){ float a2 = a * a; float d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d + 1e-6); }
float V_smith(float nv, float nl, float a){
  float k = a * 0.5;
  return 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k) + 1e-5);
}

void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  uvec4 r0 = texelFetch(g0, p, 0);
  if (r0.x == 0u) discard;
  uvec4 r2 = texelFetch(g2, p, 0);
  vec4  r3 = uintBitsToFloat(texelFetch(g3, p, 0));
  vec4  r4 = uintBitsToFloat(texelFetch(g4, p, 0));

  vec3 N = oct_decode(r0.y & 0xFFFFFFu);
  vec3 albedo = max(r3.rgb, 0.0);
  vec3 F0 = vec3(float((r2.x >> 8) & 255u), float((r2.x >> 16) & 255u), float((r2.x >> 24) & 255u)) / 255.0;
  F0 = F0 * F0;
  float gloss = clamp(r3.a, 0.0, 1.0);
  // Permutations without an RT3 write (targets 0,1,2[,4] only: skin, cloth, PS4-ported suits ...) never fill
  // the albedo/gloss target; their surface colour is the sqrt-RGB in RT2 instead and they have no F0.
  if (all(equal(floatBitsToUint(r3), uvec4(0u)))) {
    albedo = F0;
    F0 = vec3(0.04);
    gloss = 0.35;
  }
  // shading model 12 (low nibble of RT0.x) is hair: it stores no normal (RT0.y's oct bits are 0, which decodes to
  // straight up) because the engine shades strands along their tangent.  Lit with that "up" normal every strand
  // gets grazing-angle Fresnel and turns into a grey sheen; light it as a dark dielectric facing the camera instead.
  bool hair = (r0.x & 0xFu) == 12u;
  if (hair) {
    F0 = vec3(0.04);
    gloss = min(gloss, 0.3);
  }
  float rough = clamp(1.0 - gloss, 0.04, 1.0);
  vec3 emissive = max(r4.rgb, 0.0) * u_emissive_scale;

  float gA = float(r0.x >> 24) / 255.0;
  float gB = float((r0.x >> 16) & 255u) / 255.0;
  float gC = float((r0.x >> 9) & 127u) / 127.0;
  float gD = float(r0.y >> 24) / 255.0;

  if (u_debug != 0) {
    vec3 o = vec3(0.0);
    if (u_debug == 1) o = albedo;
    else if (u_debug == 2) o = F0;
    else if (u_debug == 3) o = vec3(gloss);
    else if (u_debug == 4) o = N * 0.5 + 0.5;
    else if (u_debug == 5) o = emissive;
    else if (u_debug == 6) o = vec3(gA);
    else if (u_debug == 7) o = vec3(gB);
    else if (u_debug == 8) o = vec3(gC);
    else if (u_debug == 9) o = vec3(gD);
    else if (u_debug == 10) o = uintBitsToFloat(texelFetch(g0, p, 0)).xyz;
    fragColor = vec4(o, 1.0);
    return;
  }

  vec2 ndc = (gl_FragCoord.xy / vec2(textureSize(g0, 0))) * 2.0 - 1.0;
  vec3 vdir = normalize(u_cam_right.xyz * (ndc.x * u_tan.x) + u_cam_up.xyz * (ndc.y * u_tan.y) + u_cam_fwd.xyz);
  vec3 V = -vdir;
  if (hair) N = normalize(V + vec3(0.0, 0.0, 0.35));
  float nv = max(dot(N, V), 1e-3);
  float a = rough * rough;

  // ambient: hemisphere diffuse + environment specular
  float hemi = N.z * 0.5 + 0.5;
  vec3 amb = mix(u_ambient * 0.55, u_ambient * 1.5, hemi);
  vec3 diff = albedo * amb;
  vec3 R = reflect(-V, N);
  vec3 Fenv = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - nv, 5.0);
  vec3 spec = Fenv * env(R, rough) * u_spec_strength;

  for (int i = 0; i < 3; i++) {
    vec3 L = u_ldir[i];
    float nl = sat(dot(N, L));
    if (nl <= 0.0) continue;
    vec3 H = normalize(L + V);
    float nh = sat(dot(N, H)), vh = sat(dot(V, H));
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
    diff += albedo * u_lcol[i] * nl;
    spec += F * (D_ggx(nh, max(a, 0.002)) * V_smith(nv, nl, a)) * u_lcol[i] * nl * PI * u_spec_strength;
  }
  if (hair) spec *= 0.25;                 // a soft sheen only: the engine's strand lobes are much narrower
  fragColor = vec4(diff * (1.0 - 0.0) + spec + emissive, 1.0);
}
"""

FINAL_FS = """#version 430 core
in vec2 uv;
out vec4 fragColor;
uniform sampler2D color;
uniform sampler2D depth;
uniform float u_exposure;
uniform vec3 u_bg;
uniform int u_tonemap;
uniform int u_ss;

vec3 aces(vec3 x){ const float a=2.51,b=0.03,c=2.43,d=0.59,e=0.14; return clamp((x*(a*x+b))/(x*(c*x+d)+e),0.0,1.0); }
vec3 to_srgb(vec3 c){ return mix(c*12.92, 1.055*pow(c, vec3(1.0/2.4)) - 0.055, step(0.0031308, c)); }

void main(){
  ivec2 base = ivec2(gl_FragCoord.xy) * u_ss;
  vec3 acc = vec3(0.0); float cov = 0.0;
  for (int y = 0; y < u_ss; y++) for (int x = 0; x < u_ss; x++) {
    ivec2 q = base + ivec2(x, y);
    float d = texelFetch(depth, q, 0).r;
    if (d < 1.0) {
      vec3 c = texelFetch(color, q, 0).rgb * u_exposure;
      c = (u_tonemap != 0) ? aces(c) : clamp(c, 0.0, 1.0);
      acc += to_srgb(c); cov += 1.0;
    }
  }
  float n = float(u_ss * u_ss);
  vec3 bg = u_bg * (n - cov);
  fragColor = vec4((acc + bg) / n, 1.0);
}
"""


def _perspective_row(fovy: float, aspect: float, zn: float, zf: float) -> np.ndarray:
    t = 1.0 / math.tan(fovy / 2.0)
    P = np.zeros((4, 4))
    P[0, 0] = t / aspect
    P[1, 1] = t
    P[2, 2] = zf / (zf - zn)
    P[2, 3] = 1.0
    P[3, 2] = -zn * zf / (zf - zn)
    return P


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], float)


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], float)


def _trans(x, y, z):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m


def _vec4_array(n: int, values: Dict[int, object]) -> np.ndarray:
    a = np.zeros((n, 4), np.float32)
    for k, v in values.items():
        if 0 <= k < n:
            v = np.asarray(v, np.float32).reshape(-1)
            a[k, :len(v)] = v[:4]
    return a


# ----------------------------------------------------------------------------------------------
# renderer
# ----------------------------------------------------------------------------------------------
def _scalar_output(glsl: str) -> bool:
    """True when a forward PS's final colour is a single scalar replicated into rgba."""
    import re
    m = re.search(r"o0\.xyzw = \((r\d+)\.xyzw\)\.xyzw;", glsl)
    if not m:
        return False
    reg = m.group(1)
    last = None
    for line in glsl.split("body()")[1].split("\n"):
        if line.strip().startswith(reg + ".xyzw ="):
            last = line
    if not last or "texture(" in last or "vec4(" in last.replace("floatBitsToUint(vec4(", ""):
        return False
    sw = re.findall(r"\.([xyzw]{4})\b", last.split("=", 1)[1])
    sw = [x for x in sw if x != "xyzw"]
    return bool(sw) and all(len(set(x)) == 1 for x in sw)


def _os_env(name: str) -> str:
    import os
    return os.environ.get(name, "")


class AccurateRenderer:
    """One headless GL context; renders scenes with per-slot game shaders into an RGBA image."""

    SS = 2                       # supersampling factor

    def __init__(self):
        if moderngl is None:
            raise RuntimeError("moderngl is not installed (pip install moderngl)")
        try:
            self.ctx = moderngl.create_standalone_context(require=430)
        except Exception:
            self.ctx = moderngl.create_standalone_context(backend="egl", require=430)
        self.ctx.gc_mode = None
        self._progs: Dict[Tuple[int, int], dict] = {}       # (hash ps, hash vs) -> build info
        self._tex_cache: Dict[tuple, object] = {}
        self._tex_used: set = set()                    # texture keys touched by the frame being drawn
        self._tex_keep: Dict[tuple, object] = {}       # keeps each cached texture's pixel array alive so id() keys are never reused
        self._mesh = None
        self._mesh_src = None
        self._gb = None
        self._gb_size = None
        self._resolve_prog = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=RESOLVE_FS)
        self._final_prog = self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=FINAL_FS)
        self._empty_vao = self.ctx.vertex_array(self._resolve_prog, [])
        self._empty_vao_f = self.ctx.vertex_array(self._final_prog, [])
        self.errors: Dict[int, str] = {}                      # slot -> last build error
        log.info("accurate renderer: %s", self.ctx.info.get("GL_RENDERER"))

    # -- scene --------------------------------------------------------------------------------
    def set_scene(self, scene) -> None:
        with self.ctx:
            self._set_scene(scene)

    def _set_scene(self, scene) -> None:
        """scene: CharacterMeshScene (glTF axes, metres, centred)."""
        if scene is None:
            self._mesh = None
            self._mesh_src = None
            return
        if self._mesh_src is scene:
            return
        V = np.asarray(scene.vertices, np.float32)
        g = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)          # glTF Y-up -> game Z-up
        pos = g(V[:, 0:3]) * 100.0                                          # centimetres
        nrm = g(V[:, 3:6])
        uv0 = V[:, 6:8].astype(np.float32)
        uv1 = getattr(scene, "uv2", None)
        uv1 = np.asarray(uv1, np.float32) if uv1 is not None else uv0
        n = len(V)
        p4 = np.zeros((n, 4), np.float32); p4[:, :3] = pos
        n4 = np.zeros((n, 4), np.float32); n4[:, :3] = nrm
        a0 = np.zeros((n, 4), np.float32); a0[:, :2] = uv0
        a1 = np.zeros((n, 4), np.float32); a1[:, :2] = uv1
        ctx = self.ctx
        self._mesh = {
            "bufs": {"a_POSITION0": ctx.buffer(p4.tobytes()), "a_NORMAL0": ctx.buffer(n4.tobytes()),
                     "a_TEXCOORD0": ctx.buffer(a0.tobytes()), "a_TEXCOORD1": ctx.buffer(a1.tobytes())},
            "zero": ctx.buffer(np.zeros((n, 4), np.float32).tobytes()),
            "ibo": {s: ctx.buffer(np.ascontiguousarray(i, np.uint32).tobytes()) for s, i in scene.slot_indices.items()},
            "radius": float(scene.radius),
            "vaos": {},
        }
        self._mesh_src = scene

    # -- shader programs ----------------------------------------------------------------------
    def _build(self, spec: MaterialSpec) -> dict:
        bound = frozenset(spec.textures)
        key = (hash(spec.ps), hash(spec.vs), bound)
        b = self._progs.get(key)
        if b is not None:
            return b
        ps_probe = sm5gl.translate(spec.ps, "ps")
        deferred = len(ps_probe.outputs) > 1
        # engine textures the preview cannot supply (shadow maps, probes, ...) are stubbed instead of bound:
        # many permutations declare more samplers than the GL limit allows
        stub = {t for t, _s in ps_probe.samplers if t not in bound}
        # real GPUs cap the fragment samplers per program (GL_MAX_TEXTURE_IMAGE_UNITS, often 16-32): drop the least
        # significant bound textures (tiny constant fallbacks, then the smallest maps) to constants until it fits
        try:
            lim = int(self.ctx.info.get("GL_MAX_TEXTURE_IMAGE_UNITS", 16)) - 2
        except Exception:
            lim = 14
        live = sorted({(t, s) for t, s in ps_probe.samplers if t not in stub})
        if len(live) > lim:
            order = sorted({t for t, _s in live}, key=lambda t: (max(spec.textures[t].pixels.shape[:2]) if t in spec.textures else 0, -t))
            for t in order:
                if len({(a, b2) for a, b2 in live if a not in stub}) <= lim:
                    break
                stub.add(t)
            log.warning("preview: %d samplers > GL limit %d: %d textures replaced by constants", len(live), lim + 2, len(stub & {t for t, _ in live}))
        ps = sm5gl.translate(spec.ps, "ps", float_out=not deferred, stub_tex=stub)
        vs = sm5gl.translate(spec.vs, "vs", quals=ps.quals, cb_max={0: 256})
        _uvm = re.search(r"\b(v\d+) = floatBitsToUint\(io_TEXCOORD0\)", ps.glsl)
        if 99 in spec.textures and deferred and _uvm and re.search(r"o2\.x = \(uvec4\(\d+u,\d+u,\d+u,\d+u\)\)\.x;", ps.glsl):
            # colour-map override for shaders that write a constant surface colour (eyes): RT2 = 0x36 | sqrt(rgb) << 8
            ps.glsl = ps.glsl.replace("uniform vec4 u_viewport;", "uniform vec4 u_viewport;\nuniform sampler2D t99s11;", 1)
            ps.glsl = ps.glsl.replace("  body();\n", "  body();\n  { vec3 c_ = texture(t99s11, uintBitsToFloat(" + _uvm.group(1) + ".xy)).rgb; uvec3 q_ = uvec3(clamp(sqrt(c_), 0.0, 1.0) * 255.0 + 0.5);\n"
                                      "    o2.x = (o2.x & 0xFFu) | (q_.x << 8) | (q_.y << 16) | (q_.z << 24); }\n", 1)
            ps.samplers = list(ps.samplers) + [(99, 11)]
        prog = self.ctx.program(vertex_shader=vs.glsl, fragment_shader=ps.glsl)
        # sampler objects by engine sampler name
        smp_names = {}
        try:
            r = dxbc.reflect(spec.ps)
            for x in r.bindings:
                if x.kind == "sampler":
                    smp_names[x.bind_point] = x.name
        except Exception:
            pass
        b = {"prog": prog, "ps": ps, "vs": vs, "deferred": deferred, "smp_names": smp_names,
             "samplers": {}, "ntargets": (max(o[1] for o in ps.outputs) + 1) if ps.outputs else 1,
             "written": sorted({o[1] for o in ps.outputs}) if ps.outputs else [0]}
        self._progs[key] = b
        return b

    def _sampler(self, b: dict, sslot: int):
        s = b["samplers"].get(sslot)
        if s is not None:
            return s
        ctx = self.ctx
        nm = b["smp_names"].get(sslot, "")
        clamp = "Clamp" in nm
        if "Point" in nm:
            filt = (moderngl.NEAREST, moderngl.NEAREST)
        elif "Bilinear" in nm:
            filt = (moderngl.LINEAR_MIPMAP_NEAREST, moderngl.LINEAR)
        else:
            filt = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        s = ctx.sampler(filter=filt, repeat_x=not clamp, repeat_y=not clamp, anisotropy=8.0)
        b["samplers"][sslot] = s
        return s

    def _texture(self, td: TexData):
        k = td.key()
        self._tex_used.add(k)
        t = self._tex_cache.get(k)
        if t is not None:
            return t
        px = td.pixels
        h, w = px.shape[:2]
        c = 1 if px.ndim == 2 or px.shape[2] == 1 else 4
        if c == 4 and px.shape[2] != 4:
            px = np.dstack([px[..., :3], np.full((h, w, 1), 255, np.uint8)]) if px.shape[2] == 3 else px
        t = self.ctx.texture((w, h), c, np.ascontiguousarray(px).tobytes(),
                             internal_format=(0x8C43 if (c == 4 and td.srgb) else None))
        t.build_mipmaps()
        self._tex_cache[k] = t
        self._tex_keep[k] = td.pixels
        return t

    # -- frame --------------------------------------------------------------------------------
    def _ensure_targets(self, W: int, H: int, ntargets: int):
        if self._gb_size == (W, H, ntargets, self.SS) and self._gb is not None:
            return
        ctx = self.ctx
        if self._gb:
            for o in self._gb["objs"]:
                o.release()
        w, h = W * self.SS, H * self.SS
        g = [ctx.texture((w, h), 4, dtype="u4") for _ in range(5)]
        for t in g:
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        depth = ctx.depth_texture((w, h))
        depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        depth.compare_func = ''
        color = ctx.texture((w, h), 4, dtype="f2")
        out = ctx.texture((W, H), 4)
        fb_g = ctx.framebuffer(color_attachments=g, depth_attachment=depth)
        fb_c = ctx.framebuffer(color_attachments=[color], depth_attachment=depth)
        fb_res = ctx.framebuffer(color_attachments=[color])
        fb_out = ctx.framebuffer(color_attachments=[out])
        self._gb = {"g": g, "depth": depth, "color": color, "out": out, "fb_g": fb_g, "fb_c": fb_c,
                    "fb_res": fb_res, "fb_out": fb_out,
                    "objs": g + [depth, color, out, fb_g, fb_c, fb_res, fb_out]}
        self._gb_size = (W, H, ntargets, self.SS)

    def _vao(self, b: dict, slot: int):
        m = self._mesh
        k = (id(b["prog"]), slot)
        v = m["vaos"].get(k)
        if v is None:
            content = []
            prog = b["prog"]
            for nm in ("a_POSITION0", "a_NORMAL0", "a_TEXCOORD0", "a_TEXCOORD1"):
                if nm in prog:
                    content.append((m["bufs"][nm], "4f", nm))
            for nm in prog:
                if nm.startswith("a_") and nm not in m["bufs"]:
                    content.append((m["zero"], "4f", nm))
            v = self.ctx.vertex_array(prog, content, index_buffer=m["ibo"][slot])
            m["vaos"][k] = v
        return v

    _dump_t = 0.0

    def _dump_gbuffer(self, gb, W, H, yaw, pitch, zoom, pan, materials) -> None:
        """Diagnostics (only with the environment variable AVTOOL_GBUFFER_DUMP=1): with the Albedo debug view on, save the raw G-buffer next to the exe (gbuffer_dump.npz, at most
        every 10 s) so GPU-specific results can be compared offline against a software-GL render."""
        import time as _t, os as _os, sys as _sys
        if _t.time() - self._dump_t < 10.0:
            return
        self._dump_t = _t.time()
        try:
            d = _os.path.dirname(_sys.executable) if getattr(_sys, "frozen", False) else _os.getcwd()
            arrs = {f"rt{i}": np.frombuffer(t.read(), np.uint32).reshape(t.height, t.width, 4) for i, t in enumerate(gb["g"])}
            arrs["depth"] = np.frombuffer(gb["depth"].read(), np.float32).reshape(gb["depth"].height, gb["depth"].width)
            arrs["cam"] = np.array([W, H, yaw, pitch, zoom, pan[0], pan[1], self.SS], np.float64)
            arrs["gl"] = np.array([str(self.ctx.info.get(k, "")) for k in ("GL_RENDERER", "GL_VERSION", "GL_VENDOR")])
            arrs["slots"] = np.array(sorted(materials), np.int32)
            np.savez_compressed(_os.path.join(d, "gbuffer_dump.npz"), **arrs)
            log.warning("G-buffer dump written to %s", _os.path.join(d, "gbuffer_dump.npz"))
        except Exception as e:
            log.warning("G-buffer dump failed: %s", e)

    def render(self, *a, **k) -> np.ndarray:
        """See _render.  Makes this renderer's own GL context current for the call."""
        with self.ctx:
            self._tex_used = set()
            try:
                return self._render(*a, **k)
            finally:
                self._prune_textures()

    def _prune_textures(self, limit: int = 48) -> None:
        """Free GPU textures of materials no longer on screen (the cache otherwise grows with every material tried)."""
        if len(self._tex_cache) <= limit:
            return
        for key in [x for x in self._tex_cache if x not in self._tex_used]:
            tex = self._tex_cache.pop(key)
            self._tex_keep.pop(key, None)
            try:
                tex.release()
            except Exception:
                pass

    def _render(self, W: int, H: int, *, yaw: float, pitch: float, zoom: float, pan: Tuple[float, float],
               materials: Dict[int, MaterialSpec], preset: dict, debug: int = 0, exposure: float = 1.0,
               tonemap: bool = True, bg: Tuple[float, float, float] = (0.12, 0.13, 0.16)) -> np.ndarray:
        """Returns (H, W, 4) uint8 RGBA (rows top-down)."""
        if self._mesh is None:
            raise RuntimeError("no scene")
        ctx = self.ctx
        W = max(int(W), 8); H = max(int(H), 8)
        mesh = self._mesh
        # ---- camera (same orbit as the legacy viewport; units: cm, game axes (Z up), D3D-style view) ----
        r = mesh["radius"] * 100.0
        dist = (r * 2.3) / max(zoom, 0.1)
        S = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)    # game -> glTF axes
        gl_view = _trans(pan[0] * r, pan[1] * r, -dist) @ _rot_x(pitch) @ _rot_y(yaw)
        Vc = np.diag([1, 1, -1, 1.0]) @ gl_view @ S                  # column-vector view, +z forward
        fovy = math.radians(45.0)
        aspect = W / H
        zn, zf = max(dist * 0.02, 1.0), dist * 8.0
        Pc = _perspective_row(fovy, aspect, zn, zf).T
        MVP_rows = (Pc @ Vc).T
        V_rows = Vc.T
        Vinv_rows = np.linalg.inv(V_rows)
        eye = np.linalg.inv(Vc)[:3, 3]
        right_w, up_w, fwd_w = Vc[0, :3], Vc[1, :3], Vc[2, :3]
        tan_y = math.tan(fovy / 2.0)
        tan_x = tan_y * aspect

        w0 = {8: [1, 0, 0, 0], 9: [0, 1, 0, 0], 10: [0, 0, 1, 0], 11: [0, 0, 1, 0],
              20: [1, 0, 0, 0], 21: [0, 1, 0, 0], 22: [0, 0, 1, 0], 23: [0, 0, 0, 1]}
        for k in range(4):
            w0[16 + k] = MVP_rows[k]
        cb_world = _vec4_array(256, w0)
        cb_stream = _vec4_array(2, {0: [1, 0, 0, 0], 1: [1, 1, 0, 0]})
        sw, sh = W * self.SS, H * self.SS
        sc = {k: V_rows[k] for k in range(4)}
        sc.update({
            10: [eye[0], eye[1], eye[2], 0],
            18: [tan_x, tan_y, 0, 0], 20: [0, 0, 0, 1],
            22: [0, 0, 1.0 / sw, 1.0 / sh],
            23: [0, 1, 0, 0],
            24: [1, 1, 0, 1], 25: [0, 0, 0, 0],
            43: [-1, 1, 2.0 / sw, -2.0 / sh],
            85: Pc[0], 86: Pc[1], 87: Pc[2], 88: Pc[3],
            93: [1, 1, 1, 1],
            131: [0, 0, 0, 0], 133: [zn, zf, 0, 0], 135: [0, 0, 0, 0],
        })
        for k in range(4):
            sc[89 + k] = Vinv_rows[k]
        cb_scene = _vec4_array(309, sc)
        cb_draw = _vec4_array(260, {4: [1, 0, 1, 1]})
        cb_inst = _vec4_array(2048, {})
        shared_cb = {"VCB0": cb_world, "VCB3": cb_stream, "PCB1": cb_draw, "PCB2": cb_scene, "PCB5": cb_inst}

        # ---- build per-slot programs ----
        builds = {}
        nt = 1
        for slot, spec in materials.items():
            if slot not in mesh["ibo"]:
                continue
            try:
                b = self._build(spec)
            except Exception as e:                                   # keep rendering the other slots
                msg = str(e)[:400]
                if self.errors.get(slot) != msg:
                    log.warning("slot %s: shader build failed: %s", slot, msg)
                self.errors[slot] = msg
                continue
            self.errors.pop(slot, None)
            builds[slot] = b
            if b["deferred"]:
                nt = max(nt, b["ntargets"])
        self._ensure_targets(W, H, nt)
        gb = self._gb

        # ---- pass 1: deferred slots -> G-buffer ----
        gb["fb_g"].use()
        ctx.viewport = (0, 0, sw, sh)
        gb["fb_g"].color_mask = tuple((True, True, True, True) for _ in gb["g"])
        gb["fb_g"].clear(0, 0, 0, 0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.CULL_FACE); ctx.disable(moderngl.BLEND)
        ctx.depth_func = "<="
        have_def = False

        def draw(slot, b, spec):
            prog = b["prog"]
            bufs = []
            unit = 0
            cbs = dict(shared_cb)
            n3 = b["ps"].cbs.get(3, spec.cb3.shape[0])
            c3 = np.zeros((max(n3, 1), 4), np.float32)
            m = min(len(spec.cb3), len(c3)); c3[:m] = spec.cb3[:m]
            cbs["PCB3"] = c3
            for nm, arr in cbs.items():
                if nm not in prog:
                    continue
                blk = prog[nm]
                size = blk.size
                data = np.ascontiguousarray(arr, np.float32).tobytes()
                data = (data + b"\0" * size)[:size]
                bf = ctx.buffer(data)
                blk.binding = len(bufs)
                bf.bind_to_uniform_block(len(bufs))
                bufs.append(bf)
            used_smp = []
            for (t, s) in b["ps"].samplers:
                td = spec.textures.get(t)
                name = f"t{t}s{s}" if s >= 0 else f"t{t}"
                if name not in prog:
                    continue
                if td is None:
                    td = _FALLBACK
                tx = self._texture(td)
                tx.use(unit)
                smp = self._sampler(b, s)
                smp.use(unit)
                used_smp.append((smp, unit))
                prog[name].value = unit
                unit += 1
            for slot_sb, n in b["ps"].structured.items():
                arr = np.zeros(n, np.float32); arr[5] = 1.0; arr[11] = 1.0
                prog[f"sb{slot_sb}"].value = [float(x) for x in arr]
            if "u_viewport" in prog:
                prog["u_viewport"].value = (float(sw), float(sh), 0.0, 0.0)
            self._vao(b, slot).render()
            for smp, u in used_smp:
                smp.clear(u)                       # leave the units clean for texelFetch passes
            for bf in bufs:
                bf.release()

        # Slots whose shader leaves some G-buffer targets unwritten (masked below) must be drawn FIRST: drawn after
        # another slot, they would keep that slot's values in those targets wherever they cover it (e.g. the arms'
        # skin showing the suit's albedo behind them).  Drawn first, anything behind them fails the depth test.
        nall = len(gb["g"])
        order = sorted(builds.items(), key=lambda kv: len(set(kv[1].get("written", range(nall)))) >= nall)
        for slot, b in order:
            if b["deferred"]:
                have_def = True
                # a shader that writes only RT0..RT2 leaves the other attachments *undefined* on real GPUs (AMD writes
                # garbage / zeros there; software GL leaves them alone): mask them off so RT3/RT4 keep their cleared 0
                wr = set(b.get("written", range(len(gb["g"]))))
                gb["fb_g"].color_mask = tuple((True, True, True, True) if i in wr else (False, False, False, False)
                                              for i in range(len(gb["g"])))
                draw(slot, b, materials[slot])
        gb["fb_g"].color_mask = tuple((True, True, True, True) for _ in gb["g"])

        if debug == 1 and _os_env("AVTOOL_GBUFFER_DUMP") == "1":     # opt-in diagnostics only
            self._dump_gbuffer(gb, W, H, yaw, pitch, zoom, pan, materials)

        # ---- pass 2: resolve G-buffer -> colour ----
        gb["fb_res"].use()
        gb["fb_res"].clear(0, 0, 0, 0)
        ctx.disable(moderngl.DEPTH_TEST)
        if have_def:
            rp = self._resolve_prog
            for i, t in enumerate(gb["g"]):
                t.use(i)
                if f"g{i}" in rp:
                    rp[f"g{i}"].value = i
            if "u_cam_right" in rp: rp["u_cam_right"].value = (*right_w, 0.0)
            if "u_cam_up" in rp: rp["u_cam_up"].value = (*up_w, 0.0)
            if "u_cam_fwd" in rp: rp["u_cam_fwd"].value = (*fwd_w, 0.0)
            if "u_tan" in rp: rp["u_tan"].value = (tan_x, tan_y, 0.0, 0.0)
            # preset directions are camera-relative (x right, y up, z towards the viewer)
            def to_world(d):
                d = np.asarray(d, np.float64); d = d / (np.linalg.norm(d) + 1e-9)
                return d[0] * right_w + d[1] * up_w + d[2] * (-fwd_w)
            dirs, cols = [], []
            for kd, kc in (("key_dir", "key_col"), ("fill_dir", "fill_col"), ("rim_dir", "rim_col")):
                dirs.append(to_world(preset[kd])); cols.append(np.asarray(preset[kc], np.float64) *
                                                            (1.0 if kd == "key_dir" else (0.55 if kd == "fill_dir" else 0.8)))
            if "u_ldir" in rp: rp["u_ldir"].value = [tuple(map(float, d)) for d in dirs]
            if "u_lcol" in rp: rp["u_lcol"].value = [tuple(map(float, c * 1.5)) for c in cols]
            if "u_ambient" in rp: rp["u_ambient"].value = tuple(float(x) for x in np.asarray(preset["ambient"]) * 0.6)
            if "u_spec_strength" in rp: rp["u_spec_strength"].value = float(0.6 + preset.get("specular_strength", 0.35))
            if "u_debug" in rp: rp["u_debug"].value = int(debug)
            if "u_emissive_scale" in rp: rp["u_emissive_scale"].value = 1.0
            self._empty_vao.render(moderngl.TRIANGLES, vertices=3)

        # ---- pass 3: forward slots (cel etc.) over the resolved colour, depth-tested against G-buffer ----
        any_fwd = any(not b["deferred"] for b in builds.values())
        if any_fwd:
            gb["fb_c"].use()
            ctx.viewport = (0, 0, sw, sh)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.depth_func = "<="
            # forward slots can be translucent (glasses lenses, visors, glass): blend by the shader's own alpha
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            for slot, b in builds.items():
                if not b["deferred"]:
                    if _scalar_output(b["ps"].glsl):
                        # writes one scalar to rgba: a colourless coverage layer. Hair-like ones (brows, lashes, liner)
                        # darken what is behind them; glass / wet-eye sheens need engine light state, so they are skipped.
                        sp = materials[slot]
                        mx = max([max(t.pixels.shape[:2]) for t in sp.textures.values()] or [0])
                        if len(sp.state) >= 4:
                            # header words 3..6 of the material: w6 bit21 = glass/reflection layer, w3 bits4-5 == 1 = wet/sheen layer
                            skip = bool(sp.state[3] & 0x200000) or ((sp.state[0] >> 4) & 3) == 1
                        else:
                            skip = mx <= 16 or mx == 512
                        if skip:
                            continue
                        ctx.blend_func = moderngl.ZERO, moderngl.ONE_MINUS_SRC_ALPHA
                        draw(slot, b, materials[slot])
                        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
                        continue
                    draw(slot, b, materials[slot])
            ctx.disable(moderngl.BLEND)

        # ---- pass 4: tonemap + downsample ----
        gb["fb_out"].use()
        ctx.viewport = (0, 0, W, H)
        ctx.disable(moderngl.DEPTH_TEST)
        gb["color"].use(0); gb["depth"].use(1)
        fp = self._final_prog
        fp["color"].value = 0; fp["depth"].value = 1
        fp["u_exposure"].value = float(exposure)
        fp["u_bg"].value = tuple(float(x) for x in bg)
        fp["u_tonemap"].value = 1 if (tonemap and debug == 0) else 0
        fp["u_ss"].value = int(self.SS)
        self._empty_vao_f.render(moderngl.TRIANGLES, vertices=3)
        img = np.frombuffer(gb["out"].read(), np.uint8).reshape(H, W, 4)[::-1]
        return np.ascontiguousarray(img)


_FALLBACK = TexData(np.full((4, 4, 4), 128, np.uint8), False)
