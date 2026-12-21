# avtool: Marvel's Avengers (PC) asset browser / extractor

Reads the shipped encrypted tiger archives directly (keys come from your
`TigerDecrypt.exe`), browses every set (base, update1, update2, mods), previews
textures / models / materials, and exports them natively and as DDS/PNG/TGA,
glTF/OBJ/FBX and JSON sidecars.

```
pip install -e ".[gui]"               # or: pip install numpy pillow PySide6
avtool-gui                            # or: python -m avtool.gui
avtool --help                         # or: python -m avtool --help
```

## GUI

* **Left**: tiger sets (searched highest version first, like the engine), an
  *All sets (engine view)* root, and any *unpacked folders* you open.
* **Middle**: entries of the selected folder (type to filter; **Enter** searches
  the whole set), and the assets of the selected DRM (type filter on the right).
* **Right**: preview (texture image at <=512 px, model wireframe, material JSON,
  hex for everything else) and details.
* **Export**: selected assets, selected DRMs, or everything listed (batch, with
  progress + Cancel). Errors are logged and skipped, never fatal.

## CLI

```
python -m avtool sets
python -m avtool list --set update2 --filter ironman
python -m avtool info charactermesh__ironman__classic__body__body__default --set update2
python -m avtool extract <drm> out --set update2                 (raw payloads only)
python -m avtool export  <drm> out --set update2 [--types Texture,Model] [--formats raw,dds,png,glb,obj,fbx,json]
python -m avtool export  --filter charactermesh__ironman__ out --set update2      (batch)
python -m avtool folder  ..\Extracted_Classic                      (unpacked-folder mode)
python -m avtool skeletons                                         (catalogue: 1,067 skeletons)
python -m avtool skeletons --for charactermesh__thor__default__body__body__default --out thor_rig.glb
python -m avtool skeletons --export-global global_skeleton.glb     (union of hero rigs by global bone id)
```

`--no-mods` (before the command) ignores `bigfile._mod.*` archives; the GUI has an
**Ignore mods** toggle. Plaintext copies of the shipped archives (TigerDecrypt's
`Decrypted\` folder) are always refused: their parts .001+ are corrupt.

Without `--set`, a name resolves the way the game resolves it (mods win).

## Importing a mesh (mod archives)

```
python -m avtool import-model my_suit.glb charactermesh__black_widow__default__body__body__default --mod my_suit --install
```

Replaces the target DRM's model data with the glTF and writes `bigfile._mod.<mod>.000.000.tiger/.nfo`
(plaintext TAFS v8, `version 8`, lowest free `dlcindex` >= 12) into the game folder; the engine mounts
every `bigfile*.nfo` there and searches mod sets first. Only the model data is replaced: the model
header, materials and textures stay vanilla. To remove a mod, rename its `.nfo` to `.nfo.disabled`.

* Start from an avtool export (`export <drm> out --types Model --formats glb --shadow-parts`) and edit it
  in Blender. For editing, `--lods 1` exports only the closest detail level: with all levels, Blender shows
  them on top of each other and the face overlay shells z-fight (they use decal shaders in-game).
* `--also piece.glb` merges extra pieces (e.g. a jacket costume DRM) into the same model;
  `--exclude-material <id>` drops primitives of one material (e.g. a built-in hair the target outfit
  already loads as its own hair piece).
* Materials named `slot_<n>__mat_<id>` go to the target slot that holds the same material (outfits
  share head/eye/lash materials under different slot numbers).
  Keep the armature; joints are matched to the target by **global bone id** (joint extras / `g<id>`
  names), so a mesh from another outfit of the same hero drives the target rig correctly.
* Materials must stay named `slot_<n>` with n < the target's slot count (an out-of-range slot stops a
  suit drawing; `--slot-map 3:0,5:1` remaps).
* LOD nodes keep their distance bands (node extras) and the new model gets those bands; a glTF with
  no LOD names is drawn at every distance. Shadows: the glTF's own shadow-pass primitives
  (`--shadow-parts` export), else the target's shadow meshes, else generated from the farthest LOD.
* Vertices weighted to bones the target lacks (e.g. runtime cloth bones) take the weights of the
  nearest vertex on known bones.
* The target's face (blend-shape mesh) is kept byte for byte at its original file offsets so facial
  animation keeps working; primitives exported from a face mesh are skipped.
* Vertices are written in the target's own vertex formats (per material slot and LOD); re-encoding
  every vanilla vertex of the Black Widow body reproduces the game's bytes exactly.
* With the `version.dll` hook layer: only archives claimed by a custom outfit card (`archivePackage`)
  are gated per outfit; rebuild the DLL (build_dll.bat) after updating dllmain.cpp.

## Mod packages (`avtool pack`)

One folder = one mod: a `mod.json` plus your files. `avtool mod-init <folder> --name my_mod --target <outfit DRM>`
writes a starter; `avtool pack <folder> [--install]` builds `build/bigfile._mod.<name>.000.000.tiger/.nfo`,
self-checks it and (with `--install`) copies it into the game folder.

```json
{
  "name": "my_widow_mod",
  "targets": {
    "charactermesh__black_widow__solo_21__body__body__default": {
      "search": ["charactermesh__dbi_widow_dustwalker_costume__default__body__body__default"],
      "model": {"glb": "body.glb", "also": ["jacket.glb"], "keep_face": false, "exclude_materials": [2661071]},
      "new_textures": [{"name": "jacket_albedo", "file": "jacket.png", "like": 94938}],
      "new_materials": [{"name": "jacket_mat", "copy_of": 2904872, "textures": {"94938": "jacket_albedo"}}],
      "materials": {"2904872": "jacket_mat"},
      "replace": [{"type": "texture", "id": 85135, "file": "leather.png"}]
    },
    "charactermesh__black_widow__mcu_blackwidow_17__body__body__default": {"face_replace": "face.glb"}
  }
}
```

Per outfit (all optional):

| key | what it does |
|---|---|
| `search` | extra DRMs to look in for templates (`like`, `copy_of`, replaced ids) |
| `model` | replace the body mesh from glTF(s) (`also` merges more, e.g. a jacket); materials the glTF uses but the outfit lacks are brought from the glTF's source DRM |
| `face_edit` / `face_replace` | same-topology face edit / a new face mesh from Blender (see below) |
| `new_textures` | a new texture from an image; `like` = an existing texture whose format/size/layout it takes (the image is resized to it) |
| `new_materials` | a copy of material `copy_of` under a new id, `textures` = old texture id -> new texture name or an existing id |
| `materials` | swap materials in the outfit's model header (old id -> new name/id) |
| `add_materials` | extra model-header slots (only needed when no imported mesh uses the new material) |
| `replace` | replace an existing resource by `type`/`id`: textures from PNG/TGA/DDS; `animation` (2), `sound` (6), `dtp` (7), `script` (8), `shaderlib` (9), `material` (10), `object` (11), `model` (12), `collisionmesh` (13) from a raw file (`avtool extract` or a raw export) |
| `files` | replace whole game files that live in no DRM (no manifest), e.g. a `.mul` voice line: `{"path": "<exact game path>", "file": "line.mul", "compress": true}` |

### Replacing animations, sounds and other whole files

`replace` takes any resource type by name or number, and the file is the payload to store: a raw
export of that resource (byte-exact, `type`/`id`/`chunk` naming) or your own file of the same kind.
The build checks it before writing:

* **sound (6)**: must be a sound bank the game can load: an optional 20-byte wrapper and `FSB5` at
  +0 or +20; the sample table is parsed and the sizes must fit the file.
* resources the game reads with a **relocation table** (`ref` > 0: models, animations): the file must
  start with a readable table; the new file's table sets the new `ref` size and its body the rest.
* everything else is stored byte for byte and the sizes are recomputed from the file.

```json
"targets": {
  "<stream layer DRM>": {"replace": [{"type": "animation", "id": 41114, "file": "intro.maanim"},
                                       {"type": "sound", "id": 2541, "file": "shout.fsb"}]}
},
"files": [{"path": "pcx64-w\\Audio\\Streams\\vo\\systemic\\...\\d101_ban_010_120_jane.mul",
            "file": "jane.mul"}]
```

`files` entries get their own archive record, found by the hash of the exact path (case-insensitive),
so the archive needs no manifest: that is how the game stores its `.mul` audio streams. The path is
normalised like the game's (`\` separators); `"compress": false` stores it uncompressed. A `.drm`
path is refused unless `"allow_drm": true`, because a DRM is a package -- replace what is inside it
with `replace` instead. Animations are only *stored*: avtool has no animation decoder, so author the
payload of a working animation of the same puppet (see `CHARACTER_CREATION_FEASIBILITY_2026-10-27.md`).

Sound banks are read and described (FSB5 name, codec, rate, channels, length) but not **decoded**: this
game's banks are FMOD 'preencode' Vorbis with the codebook (setup) header stored outside the bank, so
avtool can store and validate them, not play them. Measurements and what playback would need:
`tools\vision_fix\MEDIA_FEASIBILITY_2026-11-07.md`.

New names work anywhere an id does, and in glTF material names: `slot_new__mat_jacket_mat`.
New ids are kept in `ids.lock.json` (rebuilds keep them) and skip ids used by other installed avtool mods.
`pack` warns when another installed mod overrides the same outfit (only one can win: rename the other
mod's `.nfo` to `.nfo.disabled` while testing).

Blender notes: export glTF binary with Shape Keys, Normals and (for full model imports) "Include All Bone
Influences"; keep material names (`slot_<n>__mat_<id>`). Blender drops avtool's per-piece labels, so a
face edited in Blender goes through `face_edit` / `face_replace`, which only take the face from the file.

### Mod Workshop (GUI)

`python -m avtool.gui.modder [game folder] [mod folder]`, or **Mod Workshop…** in the main avtool GUI
(`python -m avtool.gui`; needs `pip install PySide6`). It edits the same `mod.json`.

The left side lists the **assets in the mod**; each add button first asks which outfit it is for.

* **Models** – an outfit's whole model replaced by one glTF. The glTF's objects are the submeshes;
  shape keys make an animated face; number prefixes on object names (`001_...`) set the order;
  material names are a game material id or the name of one of the mod's new materials. The panel shows
  the material slots and parts (from the mod's last build once built): swap a slot's material or move
  one part to another material.
* **Materials** – *edit* an outfit's material, or a *new* material (a copy of a game material). Texture
  slots show thumbnails, the shader's own register name and a role name (double-click to pick a
  texture or make a new one from an image); parameters by position (`cN.xyzw`, the game stores no
  names for them) with the role traced from the shader, values editable in place.
* **Textures** – *replace* an outfit's texture from an image, or a *new* texture in the format and size
  of an existing one.
* **Files** – *Replace file...*: pick a DRM (any outfit, stream layer, ...) and one of its resources
  (animation, sound, ...) or a whole game file such as a `.mul` voice line, then the file that replaces
  it. Sound banks are checked on the spot; the panel shows the size and the build re-checks everything.
* Changed materials and textures always get **new ids**, and only that outfit is repointed to them;
  every other outfit keeps the originals.
* **Build / Build & Install** run `avtool pack`; the log shows the result.

### New outfits (extra costume slots)

```json
"new_outfits": [{"key": "prime_alt", "base": "BlackWidow_13_StarkTech", "name": "Prime",
                 "description": "...", "rarity": "exotic"}]
```

A new outfit is a copy of `base` (an outfit record key: Workshop **New outfit...** lists them) with
its own card and its own model file, `charactermesh__<hero>__<mod>_<key>__body__body__default`.
Give it a model like any outfit: a `targets` entry for that name (Workshop: **Give it a model**).
The outfit tables are shared by every mod, so the Mod Manager adds the new outfits of all enabled
mods when it merges. Keys are fixed once used: saves remember the outfit by an id made from the
mod name and key. Removing the mod while the outfit is worn falls back to the hero's default
outfit (tested). The first build for a hero looks up its 12-ish costume files once (about a minute).

### Submesh materials

`"model": {"materials": {"001_prime": "jacket_mat", "body#1": 3907698}}` gives glTF submeshes a
material without renaming them in Blender (`object#k` = the k-th part of an object, counting
from 0). The Workshop's model panel lists your glTF's submeshes and lets you pick these.

### Outfit info and the Mod Manager

`mod.json` can rename outfits and change their description, rarity and icon:

```json
"outfit_info": {
  "bw_hooded_default": {"name": "Shadow Hood", "description": "A custom hood.", "rarity": "exotic",
                        "icon": "hood_icon.png"}
}
```

Keys come from `avtool outfits --hero Widow` (or the Workshop's **Outfit info...** picker). Rarity:
common, uncommon, rare, epic, legendary, exotic. These all live in one shared game table (the item
catalog in `globalreplayinfo`), so a mod never replaces it itself: `avtool pack --install` records
the mod's outfit info and the **Mod Manager** merges the outfit info of every enabled mod into one
archive, `avtool_outfit_info` (lower in the list wins). Icons are replaced in the mod's own archive.

`avtool_mod_manager.bat` / `python -m avtool.gui.manager` (or **Mod Manager...** in the Workshop):
tick mods on/off (renames their `.nfo`), reorder, see which mods replace the same game files.
CLI: `avtool mods [list|enable|disable|order|apply] [names]`.

## Sharing a mod (`avtool share`)

    python -m avtool share export fortniteprime            # -> <game>/mods/_shared/fortniteprime.avmod.zip
    python -m avtool share install fortniteprime.avmod.zip

The Mod Manager has the same two buttons: **Export for sharing...** and **Install shared mod...**

- **The zip contains:** the mod archive and `avmod.json` (its outfit info and new outfits). The other player needs avtool.
- **Installing with avtool:**
  - gives the archive the next free archive number on that PC by rewriting the header, the .nfo and the manifest entries;
  - refuses the install if the archive's new resource ids collide with another installed mod;
  - registers the outfit info and rebuilds the merged outfit info from that player's own game and enabled mods.
- **Hook DLLs:** a hook DLL that blocks mod meshes (ARIF's `version.dll`) must be removed. The Mod Manager and installs warn when one is present.

## Output layout

```
out/<drm>/raw/<Type>/<id>[_chunkN][_subXX].<ext>   byte-exact payloads + JSON
out/<drm>/raw/Animation/<id>.maanim   .fsb for sound banks (a 20-byte wrapper + FSB5)
out/<drm>/Texture/<id>.dds|.png  <id>.texture.json  (ultra/main variants: <id>_<variant>.*)
out/<drm>/Model/<data id>.glb  <id>_lod1.obj/.mtl  <id>.model.json  (.fbx with Noesis)
out/<drm>/Material/<id>.material.json
```

A DRM name too long for Windows' 260-character path limit (the StreamLayers ones are ~150 characters,
and animations/sounds live there) is shortened to `<name>~<hash>` so its files export at all; the full
name is in every sidecar's `owner`.

glTF: Y-up metres, every LOD as its own node, all UV sets, vertex colours, and a real
armature (hierarchy, bind pose, inverse binds) from the character's skeleton. Joints are
named `bone_<NNN>` (mesh bone index, compatible with `avengers_mod_packager import-model`)
or `g<global id>` (export option); every joint's `extras` holds both. Materials are
`slot_<n>__mat_<id>` with albedo/normal hooked to `../Texture/<id>.png`.
`<id>.skeleton.json` and `<id>.model.json` record which skeleton was used and how well
the mesh fits it.

## Skeletons

Skeletons are DTP resources (sub type 105) stored in hero/puppet/costume DRMs
(`av1_ui_puppet_<hero>`, `dbi_<hero>_<outfit>_costume`, `playable_base`, ...), never in
the charactermesh DRMs. Every skeleton maps its bones to **global bone ids**: all heroes
and the crowd share a 122-bone core (same ids, same hierarchy), heroes add their own.
Bind poses are per body type (male heroes = crowd male; female; Hulk).

For each mesh the exporter picks the catalogued skeleton with the right bone count / hero
name whose bones the vertices fit best. A few outfits (Hulk feral, Kamala, Widow) use a
handful of runtime bones that no shipped skeleton contains; those become `placeholder`
joints under the root (the JSON reports how much skin weight they carry; ~0.3% so far).

## Unpacked-folder mode

Understands `Extracted_*` / `avtool extract` folders (`<name>.drm/<Type>/<id>...`),
MA.DRM.Dumper folders (`<Type>/Resource_<id>.<ext>`), vanilla-dump folders, loose
`.mamesh/.mapcd/.matexture/...` files, and CDCE.Unpacker `pcx64-w\*.drm`
manifests. Unreadable DRMs (e.g. made from a bad `Decrypted\` copy) are re-read
from the game archives when a game folder is open.

## Known limits

* DLC hero DRMs are mostly unnamed in `MA_PC_Release.list`; `data/recovered_names.txt`
  adds 33 names found by hash guessing (Hawkeye, Kate Bishop, Winter Soldier, ...).
* **FBX** goes through `Noesis64.exe ?cmode` (set the path in the export dialog
  or `AVTOOL_NOESIS`); untested from the build environment.
* Texture engine formats 26/35/87 and UV attribute type 21 follow inferred rules
  (flagged in the sidecars).
* Material pass names and texture-entry `class` meanings are tentative; all raw
  values are kept in the JSON.

## Skeletons and animations (GLB)

* Joints are named `g<global bone id>` by default (shared by every character, survives Blender) and have identity
  rest rotations, so an exported animation's action plays on an exported mesh's armature.
* Export: File browser -> Export, "Convert animations to GLB"; skeleton resources export with the GLB format.
  CLI: `anim <drm> <id> --out clip.glb`, `export <drm> out --anim-glb`.
* Bones connected end to end in Blender: export keeps "Include the Blender script ..." ticked (CLI `--bone-script`);
  import your GLBs, run `vision_connect_bones.py` from Blender's Scripting tab. Keys are converted to match.
* In a mod, replace an `animation` or a skeleton (`type` 7) with a `.glb`
  (`"replace": [{"type": "animation", "id": 8994, "file": "clap.glb"}]`). Export from Blender at 30 fps.
* A re-encoded clip is always the batch layout; a replaced clip's extra tables (purpose unknown) are dropped.
  A skeleton replacement moves bones only: the bone list and hierarchy stay the game's.

## Custom shields and hammers

A pack can carry a `new_weapons` block (`schema_version` 1): `entries` with `key`, `kind` (`shield`/`hammer`),
`label`, `icon` (relative PNG, at most 256x256 and 256 KB) and `routes` per hero (`captain_america`, `thor`,
`jane_foster`), each with `part`, `held.path`, `projectile.path` and optionally `preview.path`.
The pack only needs the mesh DRMs, their textures and materials, the icon and this block: no weapon actor tables.

* Put the block in `mod.json` (with the icons beside it), or in `record.new_weapons` of a pack's `avmod.json`.
* Such packs use avmod format 3, so older VISION versions refuse them.
* Apply adds a model and appearance row to every weapon actor of the hero for each mesh that has none, in one
  generated mod, `avtool_weapons`. Existing rows (including a legacy pack's) keep their order; new rows are
  appended at the same index in every actor. Thrown hammers also get the hero marker row in `pr_hammer*`.
* A design is left out, with the reason in the Apply log, if a mesh is missing or the hero's table would pass
  32 rows (the selectors' limit).
* Apply writes `mods/VISIONWeaponCatalogue/catalogue.json` with the package id, row name and row index of
  every route.
* The weapon selectors need their own update to read the catalogue. Rows built by VISION are not yet tested
  in game.
