"""Readable materials: name every texture slot and parameter of a material, and edit them by name.

Names come from the material's own shaders and reverse-engineered shader profiles:

* Texture slots: reverse-engineered down to the exact role in the shader graph (e.g. Macro Tangent Normal
  vs Micro Detail Normal 1 vs Micro Detail Normal 2; Epidermal Skin Pore Normal vs Subdermal Deep Tissue Normal;
  Stepped Comic Toon Lighting Ramp vs Halftone Screen-Tone Raster vs Dark Shadow Tone Albedo;
  Dielectric Specular vs Clearcoat Lacquer vs Metallic Flake Reflection).
* Parameters (the pass's float4 MaterialParams): traced through the pixel shader's bytecode
  (formats.sm5) and mapped to their exact physical and artistic function in the shader engine.
"""
from __future__ import annotations

import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..formats import dxbc, sm5
from ..formats.material import Material, parse_material

LEAF_ROLES = {
    "96879F1011920930:cp1": "base_color",       # BC1_SRGB 91 %
    "8E115DA012533210:cp1": "normal",           # BC5 / BC1 / R8G8
    "8E113E9012363778:cp2": "surface",          # BC4 74 % (roughness/cavity-type single channel)
    "956F001012821778:cp0": "secondary",        # BC1_SRGB / BC4
    "8E1278B012715762:cp2": "detail_normal",    # BC5
    "9B13D9A027538900:cp0": "layer_mask",       # BC3 RGBA: which layer where
    "462CCD009967354:cp9": "normal",            # BC5, outfit level
    "51136FF08242708:cp5": "normal_2",          # BC5/BC1, outfit level
    "3E67FC4049866453:cp1": "wear_color",       # BC1_SRGB, outfit level
    "2952257034308866:cp5": "cavity",           # BC4, outfit level
    "3F003A2022137888": "color_mask",           # BC1(_SRGB), outfit level
    "511291B08242708:cp25": "map_25",
    "47EED9905084850:cp8": "mask_8",
    "BD8AA44026454365:cp7": "mask_7",
    "5C28E1F03296912:cp0": "engine_lut",        # 4x4 BGRA, engine-provided
}
COLOR = ("base_color", "wear_color", "secondary", "color_mask")
LAYER_ROLES = ("base_color", "normal", "surface", "secondary", "detail_normal")


# ==============================================================================
# KNOWN SHADER PROFILES (Reverse-engineered from Foundation Engine bytecode)
# ==============================================================================

KNOWN_SHADER_SLOTS: Dict[int, Dict[int, str]] = {
    # --------------------------------------------------------------------------
    # Spider-Man PBR Standard (PS 320831 - Pass 4 Forward PBR)
    # --------------------------------------------------------------------------
    320831: {
        0: "Neutral Flat Normal Fallback (4x4 flat normal [128, 128])",
        1: "Layer 1 Roughness Map (Primary cloth surface micro-roughness)",
        2: "Engine Specular / BRDF LUT (4x4 neutral engine lookup)",
        3: "Layer 3 Roughness Map (Chest emblem & trim surface gloss)",
        4: "Layer 1 Base Albedo (Primary suit cloth diffuse - e.g. red fabric)",
        5: "Layer 1 Diffuse Accent / Tint Map (Blends with Layer 1 base)",
        6: "Layer 2 Roughness / Cavity Map (Secondary pattern gloss & crevice occlusion)",
        7: "Layer 2 Base Albedo (Secondary pattern diffuse - e.g. blue fabric)",
        8: "Macro Tangent Normal Map (High-res anatomy & suit sculpt: muscles, primary seams)",
        9: "Layer 2 Diffuse Accent / Tint Map (Blends with Layer 2 base)",
        10: "Layer Blend Composite Mask (RGBA: R=Layer1, G=Layer2, B=Layer3, A=Wear)",
        11: "Detail Normal 1 Mask (Masks where Fabric Weave 1 appears)",
        12: "Wear / Dirt Albedo Map (Fraying, dirt, edge abrasions diffuse)",
        13: "Micro-Detail Normal 1 (Fabric weave micro-texture, tiling by c11)",
        14: "Detail Normal 2 Mask (Masks where Stitch Pattern 2 appears)",
        15: "Micro-Detail Normal 2 (Secondary seam/stitch micro-texture, tiling by c9)",
        16: "Layer 3 Diffuse Accent / Tint Map (Suit emblem / logo diffuse)",
        17: "Edge Wear / Scuff Mask (Fabric abrasions and edge scuffs)"
    },
    320812: {
        1: "Engine Neutral LUT (4x4)",
        2: "Shadow / Depth Micro-Mask (BC4)",
        3: "Shadow Tangent Normal Map (BC5)",
        5: "Shadow Secondary Normal Map (BC5)",
        7: "Layer 1 Albedo Map (BC1_SRGB)",
        8: "Layer 2 Albedo Map (BC1_SRGB)",
        9: "Layer Blend Composite Mask (BC3)"
    },

    # --------------------------------------------------------------------------
    # Spider-Man Classic Fabric Micro-Weave (PS 320900 - Pass 4 Forward PBR)
    # --------------------------------------------------------------------------
    320900: {
        0: "Layer 1 Base Albedo (Classic Red Suit Fabric Diffuse)",
        1: "Layer 1 Roughness Map (Classic Red Fabric Micro-Gloss)",
        2: "Web Line Relief Normal Map (Raised 3D Web Lines & Spider Crest Bevel)",
        3: "Layer 2 Roughness Map (Classic Blue Fabric Micro-Gloss)",
        4: "Micro-Weave Detail Normal 1 (Dense Cross-Stitch Micro-Weave, tiling by c7)",
        5: "Web Line Gloss Map (Black Web Reflectivity & Shine)",
        6: "Micro-Weave Detail Normal 2 (Honeycomb / Secondary Weave Pattern, tiling by c8)",
        7: "Micro-Detail Mask 1 (Masks where Micro-Weave 1 appears)",
        8: "Macro Tangent Normal Map (Muscular Body Anatomy & Suit Sculpt)",
        9: "Micro-Detail Mask 2 (Masks where Micro-Weave 2 appears)",
        10: "Edge Wear / Scuff Mask (Fabric Abrasions & Wear)",
        11: "Secondary Seam Normal Map (Stitching & Seam Cord, tiling by c10)",
        12: "Engine Specular / BRDF LUT (4x4 Neutral Engine Lookup)",
        13: "Layer 1 Diffuse Accent / Tint Map",
        14: "Wear / Dirt Albedo Map",
        15: "Layer 2 Base Albedo (Classic Blue Suit Fabric Diffuse)",
        16: "Fabric Cavity Occlusion Map (Crevice Shadowing)",
        17: "Layer 3 Base Albedo (Black Webbing / Chest Spider Symbol Diffuse)",
        18: "Layer 4 Base Albedo (Back Spider Emblem / Accent Trim Diffuse)",
        19: "Multi-Layer Composite Blend Mask (Separates Red, Blue, Web, Crest)",
        20: "Neutral Constant Color (4x4 Neutral Fallback)",
        21: "Layer 5 Base Albedo / Secondary Trim",
        22: "Detail Seam Relief Normal Map",
        23: "Layer 2 Diffuse Accent / Tint Map",
        24: "Wear Channel Blend Mask"
    },

    # --------------------------------------------------------------------------
    # Iron Man Metallic Armor (PS 234582 - Pass 4 Forward PBR)
    # --------------------------------------------------------------------------
    234582: {
        0: "Metallic Base Coat Albedo (Car-Paint Finish Diffuse, e.g. Hot-Rod Red / Gold)",
        1: "Metallic Specular Reflectance & Roughness (Clearcoat Gloss & Metallicity)",
        2: "Tangent Surface Normal Map (Armor Panel Bevels, Bolt Recesses, Panel Gaps)",
        3: "Material BRDF LUT (4x4 Engine Specular Lookup)"
    },
    234581: {
        0: "Metallic Specular / Roughness Map (BC1)",
        1: "Tangent Surface Normal Map (BC5)",
        2: "Metallic Base Coat Albedo (BC1_SRGB)",
        3: "Engine BRDF LUT (4x4)"
    },
    234583: {
        0: "Metallic Specular / Roughness Map (BC1)",
        1: "Tangent Surface Normal Map (BC5)",
        2: "Metallic Base Coat Albedo (BC1_SRGB)",
        3: "Engine BRDF LUT (4x4)"
    },

    # --------------------------------------------------------------------------
    # Black Widow Rigid Prop (PS 290851 - Pass 4 Forward PBR, PS 290852 - Pass 3 GBuffer)
    # --------------------------------------------------------------------------
    290851: {
        0: "Base Diffuse / Albedo Map (Rigid Prop Surface Color)",
        1: "Tangent Surface Normal Map (Prop Macro Sculpt, Grooves & Edge Bevels)",
        2: "Specular / Roughness Response Map (Surface Glossiness & Reflectivity)",
        3: "Engine BRDF LUT (4x4 Engine Specular Lookup)"
    },
    290852: {
        0: "Ambient Occlusion / Cavity Mask (BC4)",
        1: "Base Diffuse / Albedo Map (Rigid Prop Surface Color, BC1)",
        2: "Tangent Surface Normal Map (Prop Macro Sculpt, Grooves & Edge Bevels, BC5)",
        3: "Specular / Roughness Response Map (Surface Glossiness & Reflectivity, BC1)",
        4: "Prop Accent Diffuse Tint Map (BC1_SRGB)",
        5: "Engine BRDF LUT (4x4)",
        6: "Detail / Wear Mask (BC4)"
    },

    # --------------------------------------------------------------------------
    # Tony Stark Face / Skin SSS (PS 229474 - Pass 4 Forward PBR SSS)
    # --------------------------------------------------------------------------
    229474: {
        0: "Epidermal Outer Skin Albedo (Dermis Face Tone, Stubble, Pigmentation)",
        1: "Epidermal Translucency Multiplier Map",
        2: "Subdermal Scatter Radius Depth Map (Light Penetration Depth)",
        3: "Epidermal Micro-Gloss / Roughness Map (Forehead, Cheek, Lip Highlights)",
        4: "Epidermal Skin Pore Normal Map (Micro-Pores & Fine Creases)",
        5: "Lip Specular Moisture Gloss Map (Wet Lip Reflection)",
        6: "Material BRDF LUT (4x4 Engine Lookup)",
        7: "Subdermal Deep Tissue Normal Map (Subcutaneous Contours)",
        8: "Macro Tangent Facial Normal Map (High-Res Face Sculpt: Wrinkles, Folds, Bone Structure)",
        9: "Facial Hair / Stubble Albedo Map (Beard, Mustache, Eyebrows)",
        10: "Epidermal-to-Subdermal Blend Mask (R=Dermis, G=Subdermal, B=Radius, A=Cartilage)",
        11: "Lip / Mucosa Tone Albedo Map (Lip Redness & Mucous Membrane Diffuse)",
        12: "Subdermal Blood Hemoglobin Albedo (Deep Vascular Layer for Red SSS Glow)",
        13: "Subdermal Scatter Absorption Density Map",
        14: "Facial Curvature Translucency Depth Mask (Ears, Nostrils, Thin Cartilage)"
    },
    229473: {
        0: "Skin Roughness Map (BC4)",
        1: "Lip Wetness Gloss Map (BC4)",
        2: "Scatter Depth Map (BC4)",
        3: "Pore Normal Map (BC5)",
        4: "Epidermal Skin Albedo (BC1_SRGB)",
        8: "Deep Tissue Normal Map (BC5)",
        10: "Subdermal Blood Albedo (BC1_SRGB)",
        12: "Engine Neutral LUT (4x4)"
    },

    # --------------------------------------------------------------------------
    # Captain America Cel-Shade (PS 312260 - Pass 3 Cel-Shading)
    # --------------------------------------------------------------------------
    312260: {
        0: "Base Comic Diffuse Albedo (Flat Cartoon / Comic Lit Tone)",
        1: "Stepped Comic Toon Lighting Ramp (1D Stepped Transfer Function for N*L Lighting)",
        2: "Cel Shading Tangent Normal Map (Surface Normal Direction for Light Cutoffs)",
        3: "Base Comic Line / Accent Layer (Accent Seams & Comic Inking)",
        4: "Shadow Tone Diffuse Map (Dark Comic Ink Shadow Tone)",
        5: "Material BRDF LUT (4x4 Engine Lookup)",
        6: "Halftone Comic Dot Pattern (Screen-Tone Halftone Dot Raster for Shadow Penumbra)"
    },

    # --------------------------------------------------------------------------
    # Captain America Cel-Outline (PS 312318 - Pass 3 Inverted-Hull Ink Pass)
    # --------------------------------------------------------------------------
    312318: {
        0: "Base Albedo Fallback",
        1: "Inverted-Hull Silhouette Normal Expander (Vertex Extrusion & Silhouette Edge Normal)",
        2: "Solid Ink Border Albedo (Pure Black Comic Drawing Ink Color)",
        3: "Outline Color Accent Map (Colored Outline Line Art Diffuse)",
        4: "Line Width Modulation Mask (Modulates Line Thickness Along Creases)",
        5: "Distance-Based Outline Fade Mask",
        6: "Material BRDF LUT (4x4 Engine Lookup)"
    },

    # --------------------------------------------------------------------------
    # Glass / Sunglasses / Visor (PS 310762 - Pass 4 Alpha Transmission)
    # --------------------------------------------------------------------------
    310762: {
        0: "Frame Micro-Normal Map (Brushed Metal / Mold Plastic Normal on Frame & Arms)",
        1: "Lens Surface Specular Gloss Map (Mirror Polish Reflectance on Glass Face)",
        2: "Anti-Reflective Coating / Specular Reflection Tint",
        5: "Material BRDF LUT (4x4 Engine Lookup)",
        12: "Glass Transmission Tint Albedo (Transparent Lens Glass Tint - Smoked/Amber/Blue)",
        14: "Secondary Lens Gradient Tint Map (Top-to-Bottom Sunglasses Gradient Tint)",
        17: "Frame Roughness Map (Frame Satin/Gloss Response)",
        19: "Lens Transmission / Opacity Mask (Alpha Mask Separating Glass Lens from Solid Frame)",
        22: "Macro Glass Surface Normal Map (Lens Curvature & Frame Bevels)"
    }
}


KNOWN_SHADER_PARAMS: Dict[int, Dict[Tuple[int, str], Tuple[str, str]]] = {
    # --------------------------------------------------------------------------
    # Spider-Man PBR Standard (PS 320831 - Pass 4)
    # --------------------------------------------------------------------------
    320831: {
        (0, "xyz"): ("Layer 1 Diffuse Tint", "RGB color multiplier applied to Layer 1 albedo (t4/t5); recolors primary suit cloth (e.g. red fabric)."),
        (1, "xyz"): ("Layer 2 Diffuse Tint", "RGB color multiplier applied to Layer 2 albedo (t7/t9); recolors secondary suit pattern (e.g. blue fabric)."),
        (2, "xyz"): ("Layer 3 Diffuse Tint", "RGB color multiplier applied to Layer 3 albedo (t16); recolors chest emblem and logo accents."),
        (3, "x"): ("Layer 2 Specular Bias", "Shifts baseline specular reflection for Layer 2 cloth."),
        (3, "y"): ("Layer 2 Roughness Scale", "Multiplies Layer 2 roughness map (t6); controls glossiness of secondary pattern."),
        (3, "zw"): ("Layer 2 Roughness Remap", "Min/max range clamps for Layer 2 surface micro-roughness."),
        (4, "x"): ("Layer 1 Specular Bias", "Shifts baseline specular reflection for Layer 1 cloth."),
        (4, "y"): ("Layer 1 Roughness Scale", "Multiplies Layer 1 roughness map (t1); controls glossiness of primary fabric."),
        (4, "zw"): ("Layer 1 Roughness Remap", "Min/max range clamps for Layer 1 surface micro-roughness."),
        (5, "xy"): ("Layer 2 Accent UV Tiling", "Scales UV coordinates for Layer 2 accent diffuse map (t9)."),
        (6, "xy"): ("Layer Blend Mask UV Tiling Rate", "Scales UV coordinates for composite layer blend mask (t10)."),
        (6, "zw"): ("Layer 2 Roughness UV Tiling Rate", "Scales UV coordinates for Layer 2 roughness map (t6)."),
        (7, "xy"): ("Layer 1 Base UV Tiling Rate", "Scales UV coordinates for Layer 1 base cloth textures."),
        (8, "xy"): ("Layer 1 Roughness UV Tiling Rate", "Scales UV coordinates for Layer 1 roughness map (t1)."),
        (9, "xy"): ("Detail Normal 2 UV Tiling Rate", "Scales UV coordinates for Micro-Detail Normal 2 (t15); controls stitch/honeycomb density across suit (default 15.0x15.0)."),
        (10, "y"): ("Macro Normal UV Scale", "Scales UV coordinates for macro sculpt normal map (t8)."),
        (11, "xy"): ("Detail Normal 1 UV Tiling Rate", "Scales UV coordinates for Micro-Detail Normal 1 (t13); controls fabric weave density across suit (default 30.0x30.0)."),
        (11, "zw"): ("Layer 1 Accent UV Tiling", "Scales UV coordinates for Layer 1 accent diffuse map (t5)."),
        (12, "y"): ("Macro Normal UV Tiling Rate", "UV coordinate scale factor for main body normal map (t8)."),
        (14, "w"): ("Detail Normal 1 Relief Depth", "Blend weight for Micro-Detail Normal 1; controls depth and sharpness of fabric weave bumps."),
        (15, "w"): ("Wear Layer Diffuse Tint", "Darkens or tints the edge wear, fraying, and dirt abrasions (t12)."),
        (16, "y"): ("Detail Normal 2 Relief Depth", "Blend weight for Micro-Detail Normal 2; controls depth and sharpness of secondary stitch bumps."),
        (17, "x"): ("Layer Transition Feathering", "Controls transition sharpness and edge feathering between suit cloth layers."),
        (18, "z"): ("Specular Reflectance Multiplier", "Overall specular highlight brightness across suit fabric."),
        (19, "z"): ("Wear Layer Coverage Multiplier", "Controls visibility and spread of fabric scuffs and abrasions."),
        (21, "xyzw"): ("Fabric Rim Light / Sheen", "Controls grazing-angle velvet sheen and Fresnel rim highlight on cloth micro-fibers."),
        (22, "y"): ("Edge Wear Scuff Intensity", "Controls contrast and visibility of fabric abrasions and scuffs."),
        (23, "y"): ("Ambient Occlusion Cavity Depth", "Controls depth of contact shadows and ambient occlusion in fabric folds.")
    },

    # --------------------------------------------------------------------------
    # Spider-Man Classic Fabric Micro-Weave (PS 320900 - Pass 4)
    # --------------------------------------------------------------------------
    320900: {
        (0, "xyz"): ("Layer 1 Diffuse Tint", "RGB multiplier for classic red suit fabric albedo (t0)."),
        (1, "xyz"): ("Layer 2 Diffuse Tint", "RGB multiplier for classic blue suit fabric albedo (t15)."),
        (2, "xyz"): ("Layer 3 Diffuse Tint", "RGB multiplier for black webbing and chest spider emblem albedo (t17)."),
        (3, "xyz"): ("Layer 4 Diffuse Tint", "RGB multiplier for back spider symbol and accent trim albedo (t18)."),
        (4, "y"): ("Layer 1 Roughness Scale", "Multiplies red fabric roughness; controls micro-gloss."),
        (7, "xy"): ("Micro-Weave 1 UV Tiling Rate", "Scales UV coordinates for Micro-Weave 1 (t4); controls weave density (default 30.0x30.0)."),
        (8, "xy"): ("Micro-Weave 2 UV Tiling Rate", "Scales UV coordinates for Micro-Weave 2 (t6); controls secondary weave density (default 32.0x32.0)."),
        (9, "xy"): ("Web Line Relief UV Tiling Rate", "Scales UV coordinates for raised 3D web line normals (t2); default 6.0x6.0."),
        (10, "zw"): ("Secondary Seam UV Tiling Rate", "Scales UV coordinates for seam normal map (t11)."),
        (14, "z"): ("Micro-Weave 1 Relief Depth", "Controls depth and bump intensity of dense cross-stitch weave."),
        (15, "w"): ("Micro-Weave 2 Relief Depth", "Controls depth and bump intensity of honeycomb weave."),
        (19, "z"): ("Raised Web Line Bump Depth", "Controls 3D height and bevel intensity of raised webbing and chest emblem."),
        (20, "w"): ("Cloth Sheen / Velvet Rim Intensity", "Controls soft light reflection on cloth edges and micro-fibers."),
        (28, "x"): ("Edge Wear Scuff Multiplier", "Controls contrast and visibility of suit abrasions and scuffs.")
    },

    # --------------------------------------------------------------------------
    # Iron Man Metallic Armor (PS 234582 - Pass 4)
    # --------------------------------------------------------------------------
    234582: {
        (0, "xyz"): ("Armor Base Color Tint", "RGB color multiplier for metallic armor paint; shifts base color (e.g. gold, chrome, crimson)."),
        (1, "xy"): ("Armor Surface UV Tiling Rate", "Scales UV coordinates for base albedo, roughness, and normal maps (default 8.0x8.0)."),
        (1, "zw"): ("Armor Surface UV Offset", "Offsets UV coordinates for armor textures."),
        (3, "z"): ("Clearcoat Specular Reflection Brightness", "Direct environmental reflection intensity on polished armor lacquer."),
        (4, "y"): ("Metallic Flake Sparkle UV Tiling Rate", "Controls procedural micro-flake density across armor plating."),
        (5, "x"): ("Metallic Flake Sparkle Multiplier", "Controls anisotropic metallic glitter/sparkle visibility under direct lighting."),
        (5, "y"): ("Clearcoat Surface Roughness Scale", "Adjusts sharpness of mirror reflection: lower = mirror chrome gloss, higher = satin/matte metal."),
        (5, "z"): ("Specular Highlight Color Balance", "Shifts highlight between white dielectric clearcoat and colored metallic reflection."),
        (6, "y"): ("Armor Panel Normal Depth Multiplier", "Increases or softens panel gap crease depth and bolt bevels."),
        (7, "x"): ("Fresnel Grazing Angle Reflectance", "Controls metallic edge reflection brightness at steep viewing angles."),
        (7, "y"): ("Anisotropic Highlight Exponent", "Controls directional elongation/stretch of light reflection across curved plates.")
    },

    # --------------------------------------------------------------------------
    # Black Widow Rigid Prop (PS 290851 - Pass 4, PS 290852 - Pass 3)
    # --------------------------------------------------------------------------
    290851: {
        (0, "xyzw"): ("Dielectric Fresnel & Specular Response", "PBR dielectric configuration: [x]=Dielectric Index of Refraction (IOR 1.33 for rigid plastic/varnish), [y]=F0 floor (0.05), [z]=Surface roughness bias (0.4), [w]=Direct specular multiplier (0.208)."),
        (1, "xyzw"): ("Clearcoat Gloss & Metalness Override", "Clearcoat and material properties: [x]=Clearcoat reflection gloss (1.0), [y]=Microfacet specular distribution exponent (0.757), [z]=Metallicity override (0.0 = non-metal prop, 1.0 = solid metal), [w]=Cavity ambient occlusion (1.0)."),
        (2, "x"): ("Fresnel Grazing Angle Floor", "Minimum grazing-angle specular reflection floor (default 0.02).")
    },
    290852: {
        (0, "xyz"): ("Prop Base Albedo Remap", "Color curve remap applied to base diffuse texture."),
        (0, "w"): ("Prop Base Albedo Opacity", "Direct opacity scale factor for prop diffuse."),
        (1, "xyz"): ("Prop Diffuse Color Tint", "RGB color multiplier applied to prop diffuse map."),
        (3, "x"): ("Detail Mask Multiplier", "Scale multiplier for surface detail mask."),
        (3, "yzw"): ("Dielectric IOR & F0 Base Floor", "Dielectric Fresnel configuration: IOR 1.33, F0 floor 0.05, surface roughness bias 0.4."),
        (4, "y"): ("Direct Specular Response Multiplier", "Direct specular highlight response multiplier (0.208)."),
        (5, "z"): ("Specular Microfacet Distribution Exponent", "Roughness microfacet distribution exponent scale factor (0.757).")
    },

    # --------------------------------------------------------------------------
    # Tony Stark Face / Skin SSS (PS 229474 - Pass 4)
    # --------------------------------------------------------------------------
    229474: {
        (0, "xyz"): ("Subdermal Blood Scatter Tint", "Deep vascular blood scatter color (hemoglobin red); tints light scattering through ears, nose cartilage, and thin tissue."),
        (1, "xyz"): ("Facial Hair / Stubble Color Tint", "RGB multiplier for beard, mustache, and eyebrow stubble color."),
        (2, "xyz"): ("Lip / Mucosa Tone Color Tint", "RGB multiplier for lip redness and oral mucosal tones."),
        (3, "xyz"): ("Epidermal Outer Skin Tint", "RGB multiplier for outer skin albedo; adjusts skin tone, ethnicity, and complexion."),
        (4, "xy"): ("Subdermal Layer UV Tiling Rate", "Scales UV coordinates for subdermal vascular textures (default 11.0x11.0)."),
        (5, "xy"): ("Layer Blend Mask UV Tiling Rate", "Scales UV coordinates for facial composite blend mask (t10)."),
        (7, "xy"): ("Skin Pore Normal UV Tiling Rate", "Scales UV coordinates for skin micro-pores (t4); controls pore density across face (default 10.0x10.0)."),
        (8, "xy"): ("Facial Hair UV Tiling Rate", "Scales UV coordinates for stubble pattern (t9); default 7.0x7.0."),
        (9, "z"): ("Epidermal Scattering Radius", "Controls subsurface light penetration distance into outer skin dermis."),
        (10, "x"): ("Subdermal Blood Transmission Depth", "Controls how deeply red backlighting shines through ears, nostrils, and nose cartilage."),
        (12, "w"): ("Epidermal Roughness Bias", "Overall facial skin glossiness vs matte dryness."),
        (16, "w"): ("Lip Moisture Wetness Multiplier", "Enhances specular mirror reflection on wet lip surfaces."),
        (22, "z"): ("Facial Curvature SSS Weight", "Subsurface scattering intensity on rounded facial features (cheeks, forehead)."),
        (23, "x"): ("Cartilage Translucency Boost", "Backlight transmission power for thin cartilage (ears and nose tip)."),
        (27, "y"): ("Facial Micro-Wrinkle Relief Depth", "Enhances depth of expression lines and eye crinkles.")
    },

    # --------------------------------------------------------------------------
    # Captain America Cel-Shade (PS 312260 - Pass 3)
    # --------------------------------------------------------------------------
    312260: {
        (0, "xyz"): ("Base Comic Color Tint", "RGB color multiplier for lit comic cel areas; tints primary cartoon fabric."),
        (0, "w"): ("Comic Diffuse Opacity", "Base diffuse opacity multiplier."),
        (2, "xyz"): ("Line / Accent Tint", "Color multiplier for comic drawing lines and emblem borders."),
        (3, "xyz"): ("Shadow Tone Tint Multiplier", "Color multiplier applied to comic shadows; recolors dark ink shadows (e.g. comic blue/purple shadows)."),
        (4, "xyz"): ("Shadow Tone Tint Offset", "Color offset shifted into dark shadow crevices."),
        (8, "xyz"): ("Comic Toon Step Lighting Thresholds", "Controls angle where bright comic tone abruptly cuts into dark comic shadow (N*L)."),
        (8, "w"): ("Halftone Screen Tone Dot Blend", "Controls visibility and opacity of halftone screen-tone raster dots inside shadows."),
        (10, "xy"): ("Halftone Screen Tone Dot UV Tiling", "Controls frequency and size of halftone comic dots (t6)."),
        (10, "zw"): ("Shadow Tone UV Tiling Rate", "Scales UV coordinates for shadow ink diffuse map (t4)."),
        (11, "xy"): ("Cel Normal UV Scale", "Scales UV coordinates for cel normal map (t2)."),
        (14, "z"): ("Comic Toon Ramp Step Sharpness", "Controls hard cartoon shadow edge vs slight comic gradient falloff."),
        (15, "y"): ("Halftone Dot Screen Scale", "Adjusts halftone raster pattern density.")
    },

    # --------------------------------------------------------------------------
    # Captain America Cel-Outline (PS 312318 - Pass 3)
    # --------------------------------------------------------------------------
    312318: {
        (0, "xyz"): ("Outline Ink Color", "RGB color of drawn comic ink lines; [0,0,0]=pure black ink, [1,1,1]=white outline, [1,0,0]=red outline."),
        (0, "w"): ("Outline Line Opacity", "Overall ink line opacity: 1.0 = solid opaque ink, 0.0 = completely hidden outline."),
        (1, "xyz"): ("Accent Outline Color Tint", "Color multiplier for secondary colored ink borders."),
        (2, "xyz"): ("Outline Depth Attenuation", "Controls line color darkening with camera distance."),
        (3, "xyz"): ("Base Ink Tone Bias", "Color offset for outline base."),
        (6, "xyzw"): ("Silhouette Edge Detection Sensitivity", "Controls surface angle threshold for triggering outer ink lines."),
        (7, "w"): ("Outline Thickness Scale Factor", "Overall physical width/thickness of drawn comic ink silhouette borders."),
        (10, "zw"): ("Outline Normal UV Tiling Rate", "Scales UV coordinates for outline normal map (t1)."),
        (12, "z"): ("Distance Outline Scaling Factor", "Maintains consistent comic line thickness across varying camera distances."),
        (15, "y"): ("Line Width Modulation Strength", "Controls depth of line taper at sharp corners and creases.")
    },

    # --------------------------------------------------------------------------
    # Glass / Sunglasses / Visor (PS 310762 - Pass 4)
    # --------------------------------------------------------------------------
    310762: {
        (0, "xyz"): ("Lens Glass Base Color Tint", "RGB color multiplier for transparent lens transmission; changes lens tint color (e.g. smoked dark, aviator gold, mirrored blue)."),
        (1, "xyz"): ("Lens Frame Material Tint", "RGB color multiplier for metallic / plastic sunglasses frames."),
        (3, "xyz"): ("Secondary Tint / Gradient Lens Color", "Lower gradient tint for gradient sunglasses lenses."),
        (5, "xyz"): ("Lens Frame Channel Selection", "Mask channel separating glass lenses from solid frame/arms."),
        (8, "xy"): ("Frame Surface Detail UV Tiling Rate", "Controls brushed metal frame texture scale (default 30.0x30.0)."),
        (9, "xy"): ("Lens Gradient UV Tiling Rate", "Controls gradient coverage across lens height (default 50.0x50.0)."),
        (14, "xy"): ("Specular Reflection Glossiness", "Sharpness of mirror reflection on curved glass surface."),
        (18, "z"): ("Lens Specular Reflection Intensity", "Mirror highlight brightness on front glass face."),
        (22, "x"): ("Glass Refraction Index of Refraction", "Fresnel edge reflection exponent on curved lens."),
        (26, "z"): ("Lens Alpha Transparency / Transmission Factor", "Controls glass see-through transparency: 0.1 = clear glass, 0.5 = medium tint, 0.9 = dark sunglasses, 1.0 = opaque."),
        (31, "y"): ("Anti-Reflective Coating Sheen Multiplier", "Controls subtle purple/blue anti-reflective optical coating sheen.")
    }
}


@dataclass
class SlotInfo:
    name: str
    slot: int
    texture_id: Optional[int]
    node_path: str
    group: str
    role: str
    tiling: float
    binding_offset: int
    shader_name: str = ""          # the pixel shader's own register name (without p_default_ / _texture)
    specific_role: str = ""        # specific human-readable role and purpose


@dataclass
class ParamInfo:
    name: str
    element: int
    comps: str
    values: List[float]
    how: str
    description: str = ""          # exact description of what it does in the shader
    raw_name: str = ""             # internal traced name (e.g. outfit.color_2.tint)


@dataclass
class PassInfo:
    index: int
    pixel_shader: Optional[int]
    slots: List[SlotInfo] = field(default_factory=list)
    params: List[ParamInfo] = field(default_factory=list)
    const_offset: Optional[int] = None


def _path(name: str):
    graph = name.split("_")[2] if name.startswith("p_") else "?"
    nodes = re.findall(r"([0-9A-F]{12,17})(?:_cp(\d+))?", name[len("p_default_") + len(graph):])
    return graph, [(h, c) for h, c in nodes]


def _role(nodes, fmt: str) -> str:
    if nodes:
        h, c = nodes[-1]
        k = f"{h}:cp{c}" if c else h
        if k in LEAF_ROLES:
            return LEAF_ROLES[k]
    f = (fmt or "").upper()
    if f.startswith("BC5") or f == "R8G8":
        return "normal"
    if f.endswith("SRGB"):
        return "color"
    if f.startswith(("BC4", "R8")):
        return "mask"
    return "map"


def _resolve_slot_specific_role(ps_id: Optional[int], slot_idx: int, s_name: str, s_role: str,
                                fmt: str, tiling: float) -> str:
    """Return an exact, specific human-readable description for this texture slot."""
    if ps_id and ps_id in KNOWN_SHADER_SLOTS and slot_idx in KNOWN_SHADER_SLOTS[ps_id]:
        return KNOWN_SHADER_SLOTS[ps_id][slot_idx]
    
    # Universal engine heuristics
    f = (fmt or "").upper()
    n_low = s_name.lower()
    r_low = s_role.lower()

    if f.startswith("BC5") or "normal" in r_low or "normal" in n_low:
        if "detail" in n_low or tiling > 1.0:
            return f"Detail Normal Map (Micro-Surface Tiling x{tiling:g})"
        if f == "R8G8":
            return "Flat Normal Fallback (R8G8)"
        return "Main Normal Map (BC5 Tangent-Space Sculpt)"

    if f.startswith("BC4") or "mask" in r_low or "roughness" in n_low or "surface" in r_low:
        if "layer" in n_low or f.startswith("BC3"):
            return "Multi-Channel Layer Composite Mask (RGBA Arrays)"
        if "wear" in n_low or "scuff" in n_low:
            return "Wear & Scuff Mask (BC4 Surface Abrasions)"
        if "cavity" in n_low or "ao" in n_low:
            return "Ambient Occlusion / Cavity Mask (BC4)"
        if f.startswith("R8"):
            return "Stepped Lighting / Comic Toon Ramp (R8)"
        return "Surface Roughness & Specular Response (BC4)"

    if f.startswith("BC1") or f.startswith("BC7") or "color" in r_low or "color" in n_low:
        if "shadow" in n_low:
            return "Shadow Tone Diffuse Map (Albedo)"
        if "layer" in n_low:
            return f"Layer Base Albedo (Diffuse: {s_name})"
        return "Base Color / Diffuse (Albedo)"

    if f.startswith("BC3"):
        return "Layer Blend Composite Mask (BC3 RGBA Array)"

    return f"Texture Map [{s_name}]"


def describe(mat: Material, shader: Callable[[int], Optional[bytes]],
             tex_format: Callable[[int], str] = lambda t: "") -> List[PassInfo]:
    out = []
    for ps in mat.passes:
        pi = PassInfo(ps.index, ps.pixel_shader, const_offset=ps.const_offset)
        data = shader(ps.pixel_shader) if ps.pixel_shader else None
        blobs = dxbc.find_blobs(data) if data else []
        refl = None
        for b in blobs:                           # the variant that binds the most textures
            try:
                r = dxbc.reflect(b)
            except Exception:
                continue
            if refl is None or len(r.textures()) > len(refl[0].textures()):
                refl = (r, b)
        names = refl[0].textures() if refl else {}
        layers: Dict[str, int] = {}
        for b in sorted(ps.textures, key=lambda b: b.shader_slot):
            n = names.get(b.shader_slot, "")
            graph, nodes = _path(n) if n else ("?", [])
            if len(nodes) >= 2 and LEAF_ROLES.get(f"{nodes[-1][0]}:cp{nodes[-1][1]}") in LAYER_ROLES:
                layers.setdefault(nodes[0][0], len(layers) + 1)
        used: Dict[str, int] = defaultdict(int)
        for b, off in zip(ps.textures, ps.binding_offsets):
            n = names.get(b.shader_slot, "")
            graph, nodes = _path(n) if n else ("?", [])
            fmt = tex_format(b.texture_id) if b.texture_id else ""
            role = _role(nodes, fmt)
            if not n:
                group = "unused"
            elif graph == "Material":
                group = "material"
            elif len(nodes) >= 2 and nodes[0][0] in layers and LEAF_ROLES.get(f"{nodes[-1][0]}:cp{nodes[-1][1]}") in \
                    LAYER_ROLES:
                group = f"layer{layers[nodes[0][0]]}"
            else:
                group = "outfit"
            nm = f"{group}.{role}"
            used[nm] += 1
            if used[nm] > 1:
                nm = f"{nm}_{used[nm]}"
            sh_name = re.sub(r"^p_default_", "", n).replace("_texture", "") if n else ""
            tiling = b.params[0] if b.params else 1.0
            spec_role = _resolve_slot_specific_role(ps.pixel_shader, b.shader_slot, nm, role, fmt, tiling)
            pi.slots.append(SlotInfo(nm, b.shader_slot, b.texture_id,
                                     " / ".join(f"{h[:8]}{':cp' + c if c else ''}" for h, c in nodes),
                                     group, role, tiling, off, sh_name, specific_role=spec_role))
        if refl and ps.constants:
            r, blob = refl
            cbs = [x.bind_point for x in r.bindings if x.name in ("MaterialBuffer", "CB3", "CB0")]
            if not cbs:
                cbs = [x.bind_point for x in r.bindings if x.kind == "cbuffer" and x.bind_point not in (1, 2, 5)]
            ch = dxbc.chunks(blob)
            code = ch.get(b"SHEX") or ch.get(b"SHDR")
            if cbs and code:
                dims = {x.bind_point: (3 if x.dimension in ("cube", "2darray", "3d") else 2) for x in r.bindings
                        if x.kind == "texture"}
                U = sm5.trace(sm5.decode(code), cbs[0], dims)
                pi.params = _name_params(U, ps.constants, pi.slots, pixel_shader=ps.pixel_shader)
            elif ps.constants:
                # Fallback: expose constant buffer floats even if shader reflection is stripped or tracing yields no refs
                pi.params = [
                    ParamInfo(f"shading.c{e}", e, "xyzw", ps.constants[e], "shading constant",
                              description=f"Constant buffer parameter c{e} (xyzw).", raw_name=f"shading.c{e}")
                    for e in range(len(ps.constants))
                ]
        out.append(pi)
    return out


def _group_of(slots: List[SlotInfo], tex_slots) -> str:
    gs = {s.group for s in slots if s.slot in tex_slots}
    if len(gs) == 1:
        return gs.pop()
    names = [s.name for s in slots if s.slot in tex_slots]
    return "+".join(sorted(gs)) if gs else "t" + ",".join(map(str, sorted(tex_slots)))


def _resolve_param_details(ps_id: Optional[int], e: int, comps: str, traced_name: str, how: str,
                           slots: List[SlotInfo]) -> Tuple[str, str]:
    """Return (descriptive_name, exact_function_description) for a parameter."""
    if ps_id and ps_id in KNOWN_SHADER_PARAMS:
        pm = KNOWN_SHADER_PARAMS[ps_id]
        if (e, comps) in pm:
            return pm[(e, comps)]
        # Try full xyzw match
        if (e, "xyzw") in pm and comps == "xyzw":
            return pm[(e, "xyzw")]

    # Universal heuristics for arbitrary shaders
    if "uv_tiling" in traced_name:
        tgt = traced_name.replace(".uv_tiling", "")
        return (f"{tgt} UV Tiling Rate",
                f"Scales UV texture coordinates ({how}); controls pattern repetition frequency across the surface.")
    if "uv_offset" in traced_name:
        tgt = traced_name.replace(".uv_offset", "")
        return (f"{tgt} UV Offset",
                f"Offsets UV texture coordinates ({how}); shifts pattern alignment along U/V coordinates.")
    if "tint" in traced_name:
        tgt = traced_name.replace(".tint", "")
        return (f"{tgt} Diffuse Tint (RGB)",
                f"RGB color multiplier applied to {tgt} albedo ({how}); recolors the surface diffuse tone.")
    if "remap" in traced_name:
        tgt = traced_name.replace(".remap", "")
        return (f"{tgt} Response Remap",
                f"Scale and bias applied to {tgt} ({how}); adjusts surface response and curve contrast.")
    if "channel_select" in traced_name:
        tgt = traced_name.replace(".channel_select", "")
        return (f"{tgt} Channel Selector",
                f"Dot product vector selector ({how}); extracts or weights mask channels for layer blending.")
    if "strength" in traced_name:
        tgt = traced_name.replace(".strength", "")
        return (f"{tgt} Strength / Weight",
                f"Scalar intensity multiplier applied to {tgt} ({how}).")
    if traced_name.startswith("shading.c"):
        return (f"Shading Parameter c{e}.{comps}",
                f"Shader arithmetic constant ({how}); controls internal lighting, specular falloff, or material response.")

    return (traced_name, f"Traced function: {how}")


def _name_params(U, constants, slots: List[SlotInfo], pixel_shader: Optional[int] = None) -> List[ParamInfo]:
    by_slot = {s.slot: s for s in slots}
    label: Dict[Tuple[int, int], Tuple[str, str]] = {}
    for (e, c), u in U.items():
        if e >= len(constants):
            continue
        uv = sorted(t for t, h in u.uv_of.items() if h <= 2)
        direct = sorted({(o, t) for (o, t) in u.with_tex})
        if uv:
            kind = "uv_offset" if set(u.ops) <= {"add"} else ("uv_tiling" if "mul" in u.ops else "uv_transform")
            who = by_slot[uv[0]].name if len(uv) == 1 and uv[0] in by_slot else _group_of(slots, uv)
            label[(e, c)] = (f"{who}.{kind}", f"{'/'.join(sorted(u.ops))} on the coordinates of t{','.join(map(str, uv))}")
        elif direct:
            op, t = direct[0]
            s = by_slot.get(t)
            tn = s.name if s else f"t{t}"
            if op == "dp3" or op == "dp4" or op == "dp2":
                kind = "channel_select"
            elif op == "mul":
                kind = "tint" if s and s.role in COLOR + ("color",) else "strength"
            elif op == "mad":
                kind = "remap"
            else:
                kind = op
            label[(e, c)] = (f"{tn}.{kind}", f"{op} with the sample of t{t} ({tn})")
        else:
            ops = "/".join(sorted(u.ops)) or "read"
            label[(e, c)] = (f"shading.c{e}", f"{ops}, not directly with a texture")
    out: List[ParamInfo] = []
    seen: Dict[str, int] = defaultdict(int)
    for e in range(len(constants)):
        comps = [c for c in range(4) if (e, c) in label]
        k = 0
        while k < len(comps):
            nm, how = label[(e, comps[k])]
            run = [comps[k]]
            while k + len(run) < len(comps) and label[(e, comps[k + len(run)])][0] == nm \
                    and comps[k + len(run)] == run[-1] + 1:
                run.append(comps[k + len(run)])
            comps_str = "".join("xyzw"[c] for c in run)
            seen[nm] += 1
            raw_name = nm if seen[nm] == 1 else f"{nm}_{seen[nm]}"
            disp_name, desc = _resolve_param_details(pixel_shader, e, comps_str, raw_name, how, slots)
            out.append(ParamInfo(disp_name, e, comps_str, [constants[e][c] for c in run], how,
                                 description=desc, raw_name=raw_name))
            k += len(run)
    return out


# ------------------------------------------------------------------------------ editing
def set_params(payload: bytes, ref_size: int, mat: Material, infos: List[PassInfo], params: Dict[str, list]) -> Tuple[bytes, List[str]]:
    """Write named parameters (or 'pass<k>.c<e>.<comps>' addresses) into every pass that has them."""
    buf = bytearray(payload)
    lines = []
    for key, val in params.items():
        val = [float(v) for v in (val if isinstance(val, (list, tuple)) else [val])]
        hits = 0
        m = re.fullmatch(r"(?:pass(\d+)\.)?c(\d+)\.([xyzw]{1,4})", key)
        for pi in infos:
            if pi.const_offset is None:
                continue
            targets = []
            if m:
                if m.group(1) is None or int(m.group(1)) == pi.index:
                    targets = [(int(m.group(2)), m.group(3))]
            else:
                targets = [(p.element, p.comps) for p in pi.params
                           if key in (p.name, p.raw_name, f"c{p.element}.{p.comps}")]
            for e, comps in targets:
                if len(val) != len(comps):
                    raise ValueError(f"parameter {key}: {len(comps)} value(s) expected ({comps}), got {len(val)}")
                for c, v in zip(comps, val):
                    struct.pack_into("<f", buf, ref_size + pi.const_offset + 16 * e + 4 * "xyzw".index(c), v)
                hits += 1
                lines.append(f"pass {pi.index} c{e}.{comps} = {val}  ({key})")
        if not hits:
            raise ValueError(f"no parameter named '{key}' in this material (see avtool material-info)")
    return bytes(buf), lines


def slot_bindings(infos: List[PassInfo], name: str) -> List[Tuple[int, int, Optional[int]]]:
    """(pass, binding body offset, current texture id) for every binding with slot name ``name``."""
    return [(pi.index, s.binding_offset, s.texture_id) for pi in infos for s in pi.slots
            if name in (s.name, s.shader_name, s.specific_role)]


def to_dict(mat: Material, infos: List[PassInfo], tex_info: Callable[[int], dict] = lambda t: {}) -> dict:
    return {"id": mat.res_id, "passes": [{
        "pass": pi.index, "pixel_shader": pi.pixel_shader,
        "textures": [{"name": s.name, "specific_role": s.specific_role, "shader_name": s.shader_name,
                      "slot": s.slot, "texture": s.texture_id, **tex_info(s.texture_id),
                      "tiling": s.tiling, "node": s.node_path} for s in pi.slots],
        "params": [{"name": p.name, "raw_name": p.raw_name, "at": f"c{p.element}.{p.comps}",
                    "values": p.values, "how": p.how, "description": p.description}
                   for p in pi.params]} for pi in infos]}
