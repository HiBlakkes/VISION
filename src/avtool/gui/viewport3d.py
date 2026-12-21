"""Interactive 3D character viewport for Mod Workshop:
Hardware-accelerated OpenGL rendering (with PySide6 QtOpenGLWidgets) of character meshes,
slot-by-slot dynamic material and diffuse texture application, and selectable lighting presets.
"""
from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from PySide6.QtCore import QPoint, Qt, Signal
    from PySide6.QtGui import (QColor, QFont, QIcon, QImage, QMatrix4x4,
                               QPainter, QPixmap, QVector3D)
    from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
                                   QPushButton, QSizePolicy, QSlider, QToolButton,
                                   QVBoxLayout, QWidget)
except ImportError:
    pass

try:
    from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader,
                                  QOpenGLShaderProgram, QOpenGLTexture,
                                  QOpenGLVertexArrayObject)
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
except (ImportError, Exception):
    QOpenGLWidget = None  # type: ignore
    QOpenGLBuffer = None  # type: ignore
    QOpenGLShader = None  # type: ignore
    QOpenGLShaderProgram = None  # type: ignore
    QOpenGLTexture = None  # type: ignore
    QOpenGLVertexArrayObject = None  # type: ignore

try:
    _c_glDrawElements = ctypes.windll.opengl32.glDrawElements
    _c_glDrawElements.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    _c_glDrawElements.restype = None
except Exception:
    _c_glDrawElements = None

log = logging.getLogger("avtool.gui.viewport3d")

# -----------------------------------------------------------------------------
# Lighting Presets
# -----------------------------------------------------------------------------
LIGHTING_PRESETS = {
    "Studio Neutral": {
        "description": "Clean 3-point studio lighting with neutral white key and soft fill.",
        "key_dir": [-0.35, 0.65, 0.65],
        "key_col": [1.0, 0.98, 0.95],
        "fill_dir": [0.65, 0.20, 0.40],
        "fill_col": [0.70, 0.80, 0.95],
        "rim_dir": [0.0, -0.60, -0.80],
        "rim_col": [0.90, 0.95, 1.0],
        "ambient": [0.22, 0.23, 0.25],
        "specular_strength": 0.35,
        "rim_strength": 0.45,
    },
    "Dramatic Rim / Hero": {
        "description": "High-contrast comic hero lighting with intense rim silhouettes.",
        "key_dir": [-0.60, 0.30, 0.35],
        "key_col": [1.0, 0.92, 0.85],
        "fill_dir": [0.10, 0.10, 0.95],
        "fill_col": [0.20, 0.28, 0.45],
        "rim_dir": [-0.85, 0.25, -0.45],
        "rim_col": [0.40, 0.80, 1.0],
        "ambient": [0.09, 0.10, 0.12],
        "specular_strength": 0.65,
        "rim_strength": 1.25,
    },
    "Outdoor Sunlight": {
        "description": "Bright direct overhead sunlight with warm ground bounce and sky ambient.",
        "key_dir": [0.45, 0.85, 0.30],
        "key_col": [1.0, 0.96, 0.88],
        "fill_dir": [-0.40, -0.70, 0.10],
        "fill_col": [0.35, 0.30, 0.25],
        "rim_dir": [0.0, -0.40, -0.90],
        "rim_col": [0.65, 0.75, 0.90],
        "ambient": [0.28, 0.35, 0.45],
        "specular_strength": 0.40,
        "rim_strength": 0.50,
    },
    "Warm Golden Hour": {
        "description": "Low-angle amber sunset with deep twilight sky fill and golden rim.",
        "key_dir": [-0.80, 0.30, 0.40],
        "key_col": [1.0, 0.62, 0.28],
        "fill_dir": [0.75, 0.25, -0.20],
        "fill_col": [0.45, 0.30, 0.55],
        "rim_dir": [-0.20, 0.80, -0.55],
        "rim_col": [1.0, 0.80, 0.40],
        "ambient": [0.22, 0.18, 0.28],
        "specular_strength": 0.55,
        "rim_strength": 0.90,
    },
    "Cool Sci-Fi / Cyberpunk": {
        "description": "Neon cyan key light with hot magenta rim and dark blue atmosphere.",
        "key_dir": [-0.60, 0.50, 0.50],
        "key_col": [0.10, 0.90, 1.0],
        "fill_dir": [0.60, -0.20, 0.40],
        "fill_col": [0.15, 0.20, 0.40],
        "rim_dir": [0.70, 0.0, -0.70],
        "rim_col": [1.0, 0.15, 0.75],
        "ambient": [0.08, 0.10, 0.20],
        "specular_strength": 0.75,
        "rim_strength": 1.10,
    },
}

# Color palette for slot color-coding
SLOT_PALETTE = np.array([
    [210, 60, 60],    # Slot 0: Crimson Red
    [50, 110, 220],   # Slot 1: Royal Blue
    [230, 190, 40],   # Slot 2: Gold
    [50, 180, 90],    # Slot 3: Emerald
    [160, 70, 210],   # Slot 4: Purple
    [230, 120, 40],   # Slot 5: Orange
    [40, 200, 200],   # Slot 6: Cyan
    [220, 80, 150],   # Slot 7: Magenta
    [140, 140, 140],  # Slot 8: Silver
    [90, 60, 40],     # Slot 9: Brown
    [180, 180, 190],  # Slot 10: Platinum
    [70, 130, 120],   # Slot 11: Teal
], dtype=np.float32) / 255.0


# -----------------------------------------------------------------------------
# Mesh Scene Data
# -----------------------------------------------------------------------------
@dataclass
class CharacterMeshScene:
    """Pre-processed character geometry ready for OpenGL VBO/IBO upload."""
    vertices: np.ndarray             # (N, 8): pos(3), norm(3), uv(2)
    slot_indices: Dict[int, np.ndarray] # slot_id -> (M,) uint32 triangle indices
    radius: float
    center: np.ndarray               # (3,) float32
    total_triangles: int
    num_meshes: int
    num_parts: int
    slot_materials: Dict[int, object] = field(default_factory=dict)
    slot_prim_keys: Dict[int, List[str]] = field(default_factory=dict)
    uv2: Optional[np.ndarray] = None   # (N, 2) second UV set (Texcoord2) for game-accurate shading
    slot_search: Dict[int, List[str]] = field(default_factory=dict)   # extra DRMs to find a slot's material in
    components: List[str] = field(default_factory=list)               # native component DRMs merged in


COMPONENT_SLOT_BASE = 1000


def merge_components(main: CharacterMeshScene, comps) -> CharacterMeshScene:
    """``main`` plus native components (the outfit's separate objects, e.g. Kate's long hair), in one scene.

    comps: [(drm name, CharacterMeshScene, material ids by slot)].  Component slots are numbered from
    COMPONENT_SLOT_BASE (100 per component); their material is the id and ``slot_search`` names the DRM.
    """
    verts = [main.vertices]
    uv2s = [main.uv2 if main.uv2 is not None else main.vertices[:, 6:8]]
    idx = dict(main.slot_indices)
    mats = dict(main.slot_materials)
    search = dict(main.slot_search)
    base = len(main.vertices)
    tris = main.total_triangles
    names = list(main.components)
    for k, (drm, sc, mids) in enumerate(comps):
        if sc is None:
            continue
        v = sc.vertices.copy()
        v[:, :3] += (sc.center - main.center).astype(np.float32)      # both were centred on their own bounds
        verts.append(v)
        uv2s.append(sc.uv2 if sc.uv2 is not None else v[:, 6:8])
        for s, ii in sc.slot_indices.items():
            ns = COMPONENT_SLOT_BASE + 100 * k + int(s)
            idx[ns] = (ii + base).astype(np.uint32)
            if 0 <= int(s) < len(mids or []) and mids[int(s)]:
                mats[ns] = int(mids[int(s)])
            search[ns] = [drm]
        base += len(v)
        tris += sc.total_triangles
        names.append(drm)
    return CharacterMeshScene(vertices=np.vstack(verts).astype(np.float32), slot_indices=idx, radius=main.radius,
                              center=main.center, total_triangles=tris, num_meshes=main.num_meshes,
                              num_parts=main.num_parts, slot_materials=mats, slot_prim_keys=dict(main.slot_prim_keys),
                              uv2=np.vstack(uv2s).astype(np.float32), slot_search=search, components=names)


def scene_from_character(nesh, *, keep_lods: Optional[Tuple[int, ...]] = None) -> Optional[CharacterMeshScene]:
    """Build OpenGL-ready vertex and per-slot index buffers from model Nesh data."""
    from ..export.models import to_gltf_space
    
    verts_list = []
    uv2_list = []
    slot_tris: Dict[int, List[np.ndarray]] = {}
    base_vertex = 0
    total_triangles = 0
    mesh_count = len(nesh.meshes)
    part_count = 0

    for mi, m in enumerate(nesh.meshes):
        D = nesh.decode(mi)
        if "Position" not in D:
            continue
        
        P = to_gltf_space(np.asarray(D["Position"], np.float64)).astype(np.float32)
        
        # Normals
        if "Normal" in D:
            N = to_gltf_space(np.asarray(D["Normal"], np.float64)).astype(np.float32)
            n_len = np.linalg.norm(N, axis=1, keepdims=True)
            n_len[n_len == 0] = 1.0
            N = N / n_len
        else:
            N = np.zeros_like(P)
            N[:, 1] = 1.0
            
        # UV coordinates: prioritize Texcoord1 (primary diffuse UV in Foundation Engine) then Texcoord0
        uv_key = "Texcoord1" if "Texcoord1" in D else ("Texcoord0" if "Texcoord0" in D else None)
        if uv_key is not None:
            UV = np.asarray(D[uv_key], np.float32).copy()
            if UV.shape[1] > 2:
                UV = UV[:, :2]
            # Foundation Engine NESH decode inverts V; flip back so (0,0) is top-left matching glTF and texture coordinates
            UV[:, 1] = 1.0 - UV[:, 1]
        else:
            UV = np.zeros((len(P), 2), np.float32)
            
        # second UV set (the game's TEXCOORD1: masks / detail layers); same V convention as UV above
        if "Texcoord2" in D:
            UV2 = np.asarray(D["Texcoord2"], np.float32)[:, :2].copy()
            UV2[:, 1] = 1.0 - UV2[:, 1]
        else:
            UV2 = UV.copy()

        # Concatenate vertex attributes: Pos(3), Norm(3), UV(2) -> 8 floats
        V = np.hstack([P, N, UV])
        
        # Determine LODs for parts: highest level available per mesh
        if keep_lods is not None:
            mesh_keep = set(keep_lods)
        else:
            lods = sorted({p.lod for p in m.parts if not p.is_shadow})
            nz = [x for x in lods if x > 0]
            mesh_keep = {0, min(nz)} if nz else {0}

        part_added = False
        for p in m.parts:
            if p.is_shadow:
                continue
            if p.lod not in mesh_keep:
                continue
            tris = nesh.triangles(mi, p, D["Position"])
            if len(tris) == 0:
                continue
            
            slot = int(p.material_slot)
            slot_tris.setdefault(slot, []).append(tris.astype(np.uint32) + base_vertex)
            total_triangles += len(tris)
            part_count += 1
            part_added = True
            
        if part_added:
            verts_list.append(V)
            uv2_list.append(UV2)
            base_vertex += len(V)

    if not verts_list or total_triangles == 0:
        return None

    all_verts = np.vstack(verts_list)
    # Center geometry
    lo = all_verts[:, :3].min(axis=0)
    hi = all_verts[:, :3].max(axis=0)
    center = (lo + hi) / 2.0
    all_verts[:, :3] -= center
    radius = float(np.max(hi - lo)) / 2.0 or 1.0

    merged_indices = {s: np.concatenate(t_list) for s, t_list in slot_tris.items()}
    return CharacterMeshScene(
        vertices=all_verts,
        slot_indices=merged_indices,
        radius=radius,
        center=center,
        total_triangles=total_triangles,
        num_meshes=mesh_count,
        num_parts=part_count,
        uv2=np.vstack(uv2_list).astype(np.float32),
    )


def scene_from_gltf(path: str | Path, model_spec: Optional[dict] = None) -> Optional[CharacterMeshScene]:
    """Build OpenGL-ready vertex and per-slot index buffers from a glTF/GLB 3D model."""
    from ..export.models import to_gltf_space
    from ..modding import gltf_in

    p = Path(path)
    if not p.is_file():
        return None

    try:
        scene = gltf_in.load(str(p))
    except Exception as e:
        log.warning("Failed to load glTF file %s: %s", p, e)
        return None

    if not scene or not scene.prims:
        return None

    verts_list = []
    uv2_list = []
    slot_tris: Dict[int, List[np.ndarray]] = {}
    base_vertex = 0
    total_triangles = 0
    prim_count = len(scene.prims)

    # Material mapping from model spec (materials dict: node/mat name -> assigned material)
    mat_map = (model_spec or {}).get("materials", {})
    slot_materials: Dict[int, object] = {}
    slot_prim_keys: Dict[int, List[str]] = {}

    # A glTF export carries every LOD band and the shadow-pass copies of each piece, all on top of each
    # other: drawing them all z-fights (speckled skin, suit colour through the chin). Show what the game
    # shows up close: shadow pieces out, LOD 0 (all distances) plus the nearest LOD level.
    _lods = sorted({p.lod for p in scene.prims if p.lod and p.lod > 0 and not (p.extras or {}).get("shadow")})
    _keep_lods = {None, 0, _lods[0]} if _lods else {None, 0}

    for mi, prim in enumerate(scene.prims):
        if (prim.extras or {}).get("shadow") or prim.lod not in _keep_lods:
            continue
        # Position in view space (to_gltf_space converts game-space cm to Y-up m)
        P = to_gltf_space(prim.pos).astype(np.float32)

        # Normals
        if prim.nrm is not None:
            N = to_gltf_space(prim.nrm).astype(np.float32)
            n_len = np.linalg.norm(N, axis=1, keepdims=True)
            n_len[n_len == 0] = 1.0
            N = N / n_len
        else:
            N = np.zeros_like(P)
            N[:, 1] = 1.0

        # UV coordinates: prioritize uvs[0]
        if prim.uvs and len(prim.uvs) > 0:
            UV = prim.uvs[0].astype(np.float32)
            if UV.shape[1] > 2:
                UV = UV[:, :2]
        else:
            UV = np.zeros((len(P), 2), np.float32)

        # Concatenate vertex attributes: Pos(3), Norm(3), UV(2) -> 8 floats
        V = np.hstack([P, N, UV])
        verts_list.append(V)
        if prim.uvs and len(prim.uvs) > 1:
            uv2_list.append(prim.uvs[1][:, :2].astype(np.float32))
        else:
            uv2_list.append(UV.astype(np.float32))

        # Determine mapped material for this primitive
        mat_ref = None
        if prim.node_name in mat_map:
            mat_ref = mat_map[prim.node_name]
        elif prim.material_name in mat_map:
            mat_ref = mat_map[prim.material_name]
        elif prim.mat_id is not None:
            mat_ref = prim.mat_id
        elif prim.slot >= 0:
            mat_ref = prim.slot

        slot_id = mi
        slot_materials[slot_id] = mat_ref
        slot_prim_keys[slot_id] = [k for k in (prim.node_name, prim.material_name, f"{prim.node_name}#{prim.slot}") if k]

        tris = prim.idx.astype(np.uint32)
        slot_tris.setdefault(slot_id, []).append(tris + base_vertex)
        total_triangles += len(tris) // 3
        base_vertex += len(V)

    if not verts_list or total_triangles == 0:
        return None

    all_verts = np.vstack(verts_list)
    # Center geometry
    lo = all_verts[:, :3].min(axis=0)
    hi = all_verts[:, :3].max(axis=0)
    center = (lo + hi) / 2.0
    all_verts[:, :3] -= center
    radius = float(np.max(hi - lo)) / 2.0 or 1.0

    merged_indices = {s: np.concatenate(t_list) for s, t_list in slot_tris.items()}
    return CharacterMeshScene(
        vertices=all_verts,
        slot_indices=merged_indices,
        radius=radius,
        center=center,
        total_triangles=total_triangles,
        num_meshes=prim_count,
        num_parts=prim_count,
        slot_materials=slot_materials,
        slot_prim_keys=slot_prim_keys,
        uv2=np.vstack(uv2_list).astype(np.float32),
    )


# -----------------------------------------------------------------------------
# OpenGL Shaders (DirectX 11 / Foundation Engine Multi-Material Pipeline)
# -----------------------------------------------------------------------------
VERT_SHADER_SRC = """#version 120
attribute vec3 in_position;
attribute vec3 in_normal;
attribute vec2 in_texcoord;

uniform mat4 u_mvp;
uniform mat4 u_mv;
uniform mat3 u_normalMatrix;
uniform int u_materialType; // 3 = Cel-Outline (Inverted Hull)

varying vec3 v_normal;
varying vec3 v_viewPos;
varying vec2 v_texcoord;

void main() {
    vec3 pos = in_position;
    vec3 norm = in_normal;
    if (u_materialType == 3) {
        // Cel-Outline inverted-hull vertex extrusion along normal
        pos += norm * 0.005;
    }
    v_normal = normalize(u_normalMatrix * norm);
    vec4 vp = u_mv * vec4(pos, 1.0);
    v_viewPos = vp.xyz;
    v_texcoord = in_texcoord;
    gl_Position = u_mvp * vec4(pos, 1.0);
}
"""

FRAG_SHADER_SRC = """#version 120
varying vec3 v_normal;
varying vec3 v_viewPos;
varying vec2 v_texcoord;

uniform int u_shadingMode;     // 0 = Textured/Lit, 1 = Material Slots, 2 = Clay, 3 = Wire
uniform int u_materialType;    // 0 = PBR Standard, 1 = Cel-Shade, 2 = Metallic Armor, 3 = Cel-Outline, 4 = Skin SSS, 5 = Glass
uniform vec3 u_slotTint;
uniform vec3 u_slotColor;      // Palette debug color

// Texture Samplers (matching D3D11 Foundation Engine shader bindings)
uniform int u_hasDiffuse;
uniform sampler2D u_diffuseTexture;     // t0 / outfit.color / comic base albedo

uniform int u_hasNormal;
uniform sampler2D u_normalTexture;      // t1 / outfit.normal / cel normal

uniform int u_hasRoughness;
uniform sampler2D u_roughnessTexture;   // t2 / outfit.map_2 / toon ramp / metallic flake

uniform int u_hasDetailNormal;
uniform sampler2D u_detailNormalTexture;// t13 / t15 / shadow tone map

// Material Constants (from cb3 MaterialBuffer / UI controls)
uniform float u_roughnessVal;
uniform float u_metallicVal;
uniform float u_normalIntensity;
uniform vec2 u_detailTiling;
uniform float u_detailIntensity;
uniform vec3 u_shadowTint;
uniform float u_toonThreshold;
uniform float u_toonSharpness;
uniform float u_opacity;

// Lighting parameters (view-space directions)
uniform vec3 u_keyDir;
uniform vec3 u_keyCol;
uniform vec3 u_fillDir;
uniform vec3 u_fillCol;
uniform vec3 u_rimDir;
uniform vec3 u_rimCol;
uniform vec3 u_ambient;
uniform float u_specularStrength;
uniform float u_rimStrength;

// Screen-space derivative Cotangent Frame for glTF / game models without explicit tangent stream
mat3 cotangent_frame(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-6);
    return mat3(T * invmax, B * invmax, N);
}

void main() {
    if (u_shadingMode == 1) {
        // Material Slot Debug Palette
        vec3 N = normalize(v_normal);
        float diff = max(dot(N, normalize(u_keyDir)), 0.0) * 0.7 + 0.3;
        gl_FragColor = vec4(u_slotColor * diff, 1.0);
        return;
    }

    vec3 N = normalize(v_normal);
    vec3 V = normalize(-v_viewPos);
    mat3 TBN = cotangent_frame(N, -v_viewPos, v_texcoord);

    // Foundation Engine Normal Mapping & Detail Normal Blending
    if (u_hasNormal == 1) {
        vec4 nSample = texture2D(u_normalTexture, v_texcoord);
        vec3 nMap;
        // Check for BC5 / two-channel normal format (Red/Green stored, Blue reconstructed)
        if (nSample.b < 0.05) {
            vec2 nxy = nSample.rg * 2.0 - 1.0;
            float nz = sqrt(max(0.0, 1.0 - dot(nxy, nxy)));
            nMap = vec3(nxy, nz);
        } else {
            nMap = nSample.rgb * 2.0 - 1.0;
        }
        nMap.xy *= u_normalIntensity;

        // Detail Normal Map Blending (RNM / linear blend for fabric/metal micro-detail)
        if (u_hasDetailNormal == 1 && u_materialType != 1) {
            vec4 dSample = texture2D(u_detailNormalTexture, v_texcoord * u_detailTiling);
            vec2 dxy = (dSample.b < 0.05 ? dSample.rg : dSample.xy) * 2.0 - 1.0;
            float dz = sqrt(max(0.0, 1.0 - dot(dxy, dxy)));
            vec3 dMap = normalize(vec3(dxy * u_detailIntensity, dz));
            nMap = normalize(nMap + vec3(dMap.xy, 0.0));
        }
        N = normalize(TBN * normalize(nMap));
    }

    vec3 baseColor;
    if (u_shadingMode == 2) {
        baseColor = vec3(0.72, 0.74, 0.78);
    } else {
        vec4 tex = (u_hasDiffuse == 1) ? texture2D(u_diffuseTexture, v_texcoord) : vec4(1.0);
        baseColor = tex.rgb * u_slotTint;
    }

    // --- Material Type 3: Cel-Outline (Inverted Ink Hull) ---
    if (u_materialType == 3) {
        gl_FragColor = vec4(baseColor, u_opacity);
        return;
    }

    // --- Material Type 1: Captain America Cel-Shade (Foundation Engine DXBC 312260 Evaluation) ---
    if (u_materialType == 1) {
        vec3 Lkey = normalize(u_keyDir);
        float nDotL = dot(N, Lkey);

        // Multi-level stepped comic cell banding matching shader 312260
        float toonFactor;
        if (u_hasRoughness == 1) {
            float rampU = clamp(nDotL * 0.5 + 0.5, 0.01, 0.99);
            vec4 rampSample = texture2D(u_roughnessTexture, vec2(rampU, 0.5));
            toonFactor = rampSample.r;
        } else {
            // Stepped 3-tone posterized cel ramp
            float s1 = step(0.15, nDotL);
            float s2 = step(0.55, nDotL);
            toonFactor = 0.22 + 0.38 * s1 + 0.40 * s2;
        }

        // Stepped halftone / shadow tone mapping
        vec3 shadowTone = baseColor * u_shadowTint;
        if (u_hasDetailNormal == 1) {
            vec4 stSample = texture2D(u_detailNormalTexture, v_texcoord * 2.0);
            shadowTone *= stSample.rgb;
        }

        vec3 litColor = baseColor * (u_keyCol + u_ambient * 0.5);
        vec3 comicColor = mix(shadowTone, litColor, toonFactor);

        // Crisp ink rim / silhouette contour
        float nDotV = max(dot(N, V), 0.0);
        float inkContour = smoothstep(0.12, 0.28, nDotV);
        comicColor *= inkContour;

        // Hard-edge comic ink specular sheen
        vec3 H = normalize(Lkey + V);
        float nDotH = max(dot(N, H), 0.0);
        if (nDotH > 0.88 && nDotL > 0.2) {
            comicColor += u_keyCol * 0.85;
        }

        gl_FragColor = vec4(comicColor, 1.0);
        return;
    }

    // --- Material Type 0 / 2 / 4 / 5: PBR, Metal Armor, Skin SSS, Glass ---
    float roughness = clamp(u_roughnessVal, 0.04, 1.0);
    float metallic = (u_materialType == 2) ? max(0.85, u_metallicVal) : clamp(u_metallicVal, 0.0, 1.0);

    if (u_hasRoughness == 1) {
        vec4 rSample = texture2D(u_roughnessTexture, v_texcoord);
        roughness = clamp(rSample.g * roughness, 0.04, 1.0);
        if (rSample.b > 0.01) metallic = clamp(rSample.b * metallic, 0.0, 1.0);
    }

    vec3 Lkey = normalize(u_keyDir);
    vec3 Hkey = normalize(Lkey + V);
    float nDotLkey = max(dot(N, Lkey), 0.0);
    float nDotV = max(dot(N, V), 1e-4);
    float nDotH = max(dot(N, Hkey), 0.0);
    float vDotH = max(dot(V, Hkey), 0.0);

    // Microfacet specular distribution
    float shininess = max(2.0, (2.0 / (roughness * roughness)) - 2.0);
    float specKey = pow(nDotH, min(shininess, 512.0)) * u_specularStrength;

    // Metallic Flake specular sparkle for Iron Man armor
    if (u_materialType == 2) {
        float flake = sin(v_texcoord.x * 200.0) * cos(v_texcoord.y * 200.0);
        specKey += max(0.0, flake) * 0.4 * pow(nDotH, 128.0);
    }

    // Subsurface Scattering bleed for Skin
    vec3 sssBleed = vec3(0.0);
    if (u_materialType == 4) {
        float sssFactor = max(0.0, dot(normalize(-Lkey), V));
        sssBleed = vec3(0.8, 0.2, 0.1) * sssFactor * 0.4;
    }

    // Schlick's Fresnel
    vec3 f0 = mix(vec3(0.04), baseColor, metallic);
    vec3 F = f0 + (1.0 - f0) * pow(1.0 - vDotH, 5.0);
    float fresnelRim = pow(1.0 - nDotV, 3.0) * u_rimStrength;

    vec3 diffuseLight = u_ambient
                      + (nDotLkey * u_keyCol)
                      + (max(dot(N, normalize(u_fillDir)), 0.0) * u_fillCol * 0.7)
                      + (max(dot(N, normalize(u_rimDir)), 0.0) * u_rimCol * 0.5)
                      + sssBleed;

    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 finalColor = (kD * baseColor * diffuseLight)
                    + (F * specKey * u_keyCol * (u_materialType == 2 ? 2.5 : 1.5))
                    + (fresnelRim * u_rimCol * 0.5 * (1.0 - metallic));

    float alpha = (u_materialType == 5) ? u_opacity : 1.0;
    gl_FragColor = vec4(finalColor, alpha);
}
"""


# -----------------------------------------------------------------------------
# Character viewport: the game-accurate renderer (accurate_render.py) shown in a plain QWidget
# -----------------------------------------------------------------------------
class AccurateViewport(QWidget):
    """Shows frames from the game-accurate renderer.  Frames are cached; while the camera moves they are drawn
    without supersampling, and a full-quality frame follows shortly after the interaction stops."""

    cameraChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtCore import QTimer
        self.setMinimumSize(160, 160)
        self.setFocusPolicy(Qt.StrongFocus)
        self._yaw = 0.50
        self._pitch = -0.10
        self._zoom = 1.0
        self._pan = [0.0, -0.05]
        self._drag: Optional[Tuple[str, QPoint]] = None
        self._scene: Optional[CharacterMeshScene] = None
        self._exact_specs: Dict[int, object] = {}
        self._specs_ver = 0
        self.active_preset = "Studio Neutral"
        self.acc_debug = 0
        self.acc_exposure = 1.0
        self._acc = None
        self._acc_error = ""
        self._frame_arr = None
        self._frame_img: Optional[QImage] = None
        self._frame_key = None
        self._fast = False
        self.accurateStatus = None   # optional callback(str)
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(160)
        self._settle.timeout.connect(self._on_settled)

    # -- public setters
    def set_scene(self, scene: Optional[CharacterMeshScene]):
        self._scene = scene
        self._exact_specs.clear()
        self._specs_ver += 1
        self._frame_key = None
        self.reset_camera()

    def set_lighting_preset(self, preset_name: str):
        if preset_name in LIGHTING_PRESETS:
            self.active_preset = preset_name
            self.update()

    def swap_scene(self, scene: Optional[CharacterMeshScene]):
        """Replace the geometry (e.g. with native components added) keeping the camera and slot materials."""
        self._scene = scene
        self._specs_ver += 1
        self._frame_key = None
        self.update()

    def set_slot_exact_material(self, slot_id: int, spec):
        """spec: accurate_render.MaterialSpec (the material's real shaders / constants / textures) or None."""
        if spec is None:
            if self._exact_specs.pop(slot_id, None) is None:
                return
        else:
            if self._exact_specs.get(slot_id) is spec:
                return
            self._exact_specs[slot_id] = spec
        self._specs_ver += 1
        self.update()

    def clear_exact_materials(self):
        self._exact_specs.clear()
        self._specs_ver += 1
        self.update()

    def set_accurate_debug(self, idx: int):
        self.acc_debug = int(idx)
        self.update()

    def set_accurate_exposure(self, value: float):
        self.acc_exposure = float(value)
        self.update()

    def reset_camera(self):
        self._yaw = 0.50
        self._pitch = -0.10
        self._zoom = 1.0
        self._pan = [0.0, -0.05]
        self.update()
        self.cameraChanged.emit()

    # -- rendering
    def _notify_accurate(self, msg: str):
        cb = self.accurateStatus
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def _on_settled(self):
        if self._fast:
            self._fast = False
            self.update()

    def _bump_interaction(self):
        self._fast = True
        self._settle.start()
        self.update()
        self.cameraChanged.emit()

    def _ensure_frame(self) -> bool:
        if self._scene is None or not self._exact_specs or self._acc_error:
            return False
        dpr = self.devicePixelRatio()
        w = max(int(self.width() * dpr), 8)
        h = max(int(self.height() * dpr), 8)
        ss = 1 if self._fast else 2
        key = (w, h, ss, self._yaw, self._pitch, self._zoom, tuple(self._pan), self.active_preset,
               self.acc_debug, self.acc_exposure, self._specs_ver, id(self._scene))
        if key == self._frame_key and self._frame_img is not None:
            return True
        try:
            if self._acc is None:
                from .accurate_render import AccurateRenderer
                self._acc = AccurateRenderer()
            acc = self._acc
            acc.SS = ss
            if getattr(acc, "_mesh_src", None) is not self._scene:
                acc.set_scene(self._scene)
            preset = LIGHTING_PRESETS.get(self.active_preset, LIGHTING_PRESETS["Studio Neutral"])
            arr = np.ascontiguousarray(acc.render(w, h, yaw=self._yaw, pitch=self._pitch, zoom=self._zoom,
                                                  pan=(self._pan[0], self._pan[1]), materials=self._exact_specs,
                                                  preset=preset, debug=self.acc_debug, exposure=self.acc_exposure))
            errs = dict(acc.errors)
        except Exception as e:
            log.warning("Accurate renderer unavailable: %s", e)
            self._acc_error = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
            self._notify_accurate("Preview renderer unavailable: %s" % self._acc_error)
            return False
        self._frame_arr = arr           # the QImage reads this buffer directly (no copy)
        self._frame_img = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888)
        self._frame_key = key
        if errs:
            self._notify_accurate("Shader problem in slot(s) %s: %s" % (sorted(errs), next(iter(errs.values()))[:160]))
        else:
            self._notify_accurate("")
        return True

    def paintEvent(self, ev):
        p = QPainter(self)
        ok = self._ensure_frame()
        if ok:
            p.drawImage(self.rect(), self._frame_img)
        else:
            p.fillRect(self.rect(), QColor(31, 33, 41))
            p.setPen(QColor(136, 144, 156))
            if self._acc_error:
                msg = "Preview renderer unavailable:\n" + self._acc_error
            elif self._scene is None:
                msg = "No model loaded"
            else:
                msg = "Loading materials..."
            p.drawText(self.rect().adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap, msg)
        p.end()

    # -- mouse input
    def mousePressEvent(self, ev):
        mode = "pan" if ev.button() in (Qt.RightButton, Qt.MiddleButton) else "rotate"
        self._drag = (mode, ev.position().toPoint())
        ev.accept()

    def mouseMoveEvent(self, ev):
        if self._drag is None:
            return
        mode, last = self._drag
        pt = ev.position().toPoint()
        dx = pt.x() - last.x()
        dy = pt.y() - last.y()
        if mode == "rotate":
            self._yaw += dx * 0.012
            self._pitch = max(-1.5, min(1.5, self._pitch + dy * 0.012))
        else:
            scale = 0.003 / max(self._zoom, 0.1)
            self._pan[0] += dx * scale
            self._pan[1] -= dy * scale
        self._drag = (mode, pt)
        self._bump_interaction()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self._settle.start()
        ev.accept()

    def wheelEvent(self, ev):
        self._zoom = max(0.2, min(12.0, self._zoom * 1.0015 ** ev.angleDelta().y()))
        self._bump_interaction()

    def mouseDoubleClickEvent(self, ev):
        self.reset_camera()
        ev.accept()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_R:
            self.reset_camera()
        else:
            super().keyPressEvent(ev)


class CharacterPreviewPanel(QWidget):
    """Complete 3D character preview container with lighting preset dropdown,
    shading mode selector, reset button, and status bar.
    """
    closeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(180)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Controls bar
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        top_bar.setSpacing(4)

        title_lbl = QLabel("3D Preview")
        f_title = QFont(self.font())
        f_title.setBold(True)
        title_lbl.setFont(f_title)
        top_bar.addWidget(title_lbl)

        # Lighting preset
        top_bar.addWidget(QLabel("Light:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(LIGHTING_PRESETS.keys()))
        self.preset_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        top_bar.addWidget(self.preset_combo)

        self.acc_view = QComboBox()
        self.acc_view.addItems(["Final", "Albedo", "Specular colour", "Gloss", "Normal", "Emissive",
                                "G-buffer A", "G-buffer B", "G-buffer C", "G-buffer D", "Raw output 0"])
        self.acc_view.setToolTip("Show an intermediate game output instead of the lit result (for tuning materials)")
        self.acc_view.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.acc_view.currentIndexChanged.connect(self._on_acc_view_changed)
        top_bar.addWidget(self.acc_view)
        self.acc_exposure = QSlider(Qt.Horizontal)
        self.acc_exposure.setRange(-30, 30)
        self.acc_exposure.setValue(0)
        self.acc_exposure.setMaximumWidth(80)
        self.acc_exposure.setToolTip("Exposure (-3..+3 stops)")
        self.acc_exposure.valueChanged.connect(self._on_acc_exposure_changed)
        top_bar.addWidget(self.acc_exposure)

        # Reset button
        btn_reset = QPushButton("Reset")
        btn_reset.setToolTip("Reset Camera (or double-click / press R in viewport)")
        btn_reset.clicked.connect(self._reset_camera)
        top_bar.addWidget(btn_reset)

        top_bar.addStretch(1)

        # Close button (✕)
        btn_close = QToolButton()
        btn_close.setText("✕")
        btn_close.setToolTip("Hide 3D Preview (toggle in toolbar)")
        btn_close.clicked.connect(self.closeRequested.emit)
        top_bar.addWidget(btn_close)

        layout.addLayout(top_bar)

        self.viewport = AccurateViewport(self)
        self.viewport.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.viewport, 1)

        # Bottom info bar
        self.info_lbl = QLabel("No character model loaded")
        self.info_lbl.setWordWrap(True)
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() - 1.0))
        self.info_lbl.setFont(f)
        self.info_lbl.setStyleSheet("color: #88909c;")
        layout.addWidget(self.info_lbl)
        self.viewport.accurateStatus = self._on_accurate_status

    def set_scene(self, scene: Optional[CharacterMeshScene], label_name: str = ""):
        self.viewport.set_scene(scene)
        if scene is not None:
            lbl = f"{label_name + ': ' if label_name else ''}{scene.num_meshes} mesh(es) · {len(scene.slot_indices)} material slots · {scene.total_triangles:,} triangles  (Drag: rotate | Right-drag: pan | Wheel: zoom)"
            self._info_base = lbl
            self.info_lbl.setText(lbl)
        else:
            self._info_base = "No character model loaded"
            self.info_lbl.setText("No character model loaded")

    def set_character(self, nesh, outfit_name: str = ""):
        if nesh is None:
            self.set_scene(None)
            return
        scene = scene_from_character(nesh)
        self.set_scene(scene, outfit_name)

    def set_gltf(self, glb_path: str | Path, model_spec: Optional[dict] = None, name: str = "") -> Optional[CharacterMeshScene]:
        scene = scene_from_gltf(glb_path, model_spec)
        self.set_scene(scene, name or Path(glb_path).name)
        return scene

    def _on_preset_changed(self, name: str):
        self.viewport.set_lighting_preset(name)

    def _on_acc_view_changed(self, idx: int):
        if hasattr(self.viewport, "set_accurate_debug"):
            self.viewport.set_accurate_debug(idx)

    def _on_acc_exposure_changed(self, v: int):
        if hasattr(self.viewport, "set_accurate_exposure"):
            self.viewport.set_accurate_exposure(2.0 ** (v / 10.0))

    def _on_accurate_status(self, msg: str):
        base = getattr(self, "_info_base", "")
        self.info_lbl.setText(base + (("\n" + msg) if msg else ""))

    def _reset_camera(self):
        self.viewport.reset_camera()
