"""avtool command line.

    python -m avtool sets
    python -m avtool list   [--set update2] [--filter ironman] [--limit 50]
    python -m avtool info   <drm name | 0xHASH>
    python -m avtool extract <drm name | 0xHASH> <out_dir>          raw payloads, dumper layout
    python -m avtool folder <unpacked dir> [--no-game]
    python -m avtool export <drm | 0xHASH | unpacked path> <out_dir> [--set S] [--types Texture,Model]
                            [--formats raw,dds,png,tga,glb,obj,fbx,json] [--ids 87901,2653723]
    python -m avtool export --filter charactermesh__ironman__ <out_dir> [--set update2]   (batch)
    python -m avtool import-model <mesh.glb> <target drm> --mod <name> [--install] [--slot-map 3:0,5:1]
                            replace the target's model data with the glTF; builds bigfile._mod.<name>
    python -m avtool anim   <drm | 0xHASH> [id]                       animation container readout (frames, bounds, track blocks)

``--game`` defaults to the folder two levels above this package
(<game>/tools/avtool), so running from the game's tools folder needs no flags.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .archive.drm import RES_TYPES
from .archive.folderfs import FolderFS
from .archive.vfs import Entry, GameFS
from .core import log as logsetup

log = logging.getLogger("avtool")
from .core.paths import find_game_dir
DEFAULT_GAME = find_game_dir() or Path(__file__).resolve().parents[2]


def _entry(fs: GameFS, spec: str, only_set=None) -> Entry:
    key = int(spec, 16) if spec.lower().startswith("0x") else spec
    e = fs.resolve(key, only_set=only_set)
    if e is None:
        raise SystemExit(f"not found in {only_set or 'any mounted set'}: {spec}")
    others = [s.label for s in fs.search_order() if s is not e.set and s.rows_for_hash(e.hash)]
    if others:
        print(f"note: using {e.set.label}; also present in {', '.join(others)} (pick one with --set)")
    return e


def cmd_sets(fs: GameFS, a) -> int:
    for s in fs.search_order():
        named = sum(1 for h in s.records["hash"] if int(h) in fs.names.names)
        print(f"{s.describe()}\n    names resolved {named}/{len(s.records)}; subs: {', '.join(s.subs) or '-'}")
    for e in fs.errors:
        print("ERROR", e)
    return 0


def cmd_list(fs: GameFS, a) -> int:
    n = 0
    sets = [s for s in fs.search_order() if not a.set or s.label == a.set]
    for s in sets:
        for e in fs.entries(s, include_locales=a.locales):
            if a.filter and a.filter.lower() not in e.name.lower():
                continue
            loc = f" [{e.locale_name}]" if e.locale_name else ""
            print(f"{s.label:>12}  0x{e.hash:016X}  {e.size:>10}  {e.name}{loc}")
            n += 1
            if n >= a.limit:
                print(f"... (--limit {a.limit})")
                return 0
    return 0


def cmd_info(fs: GameFS, a) -> int:
    e = _entry(fs, a.drm, a.set)
    m = fs.manifest(e)
    print(f"{e.name}  (set {e.set.label}, record {e.row}, {e.size} B on disk)")
    print(f"DRM v{m.version}: {len(m.ids)} entries, main index {m.main_index}, includes {m.include_names()}")
    for asset in fs.assets(m, e.name):
        print("  " + asset.describe())
    return 0


def cmd_extract(fs: GameFS, a) -> int:
    e = _entry(fs, a.drm, a.set)
    m = fs.manifest(e)
    from .export.batch import drm_out_dir
    base = drm_out_dir(Path(a.out_dir), e.name)
    base.mkdir(parents=True, exist_ok=True)
    stem = base.name if base.name.lower().endswith(".drm") else base.name + ".drm"
    (base / (stem + ".manifest")).write_bytes(m.serialize())
    index, ok = [], 0
    for k, r in enumerate(fs.resources(m, e.name)):
        i, l = r.ident, r.loc
        rec = {"index": k, "type": i.type_name, "id": i.res_id, "chunk": l.chunk, "sub": l.sub,
               "sub_type": i.sub_type, "archive": l.archive, "part": l.part, "offset": l.offset}
        try:
            data = fs.read_resource(r)
            name = m.entry_name(k, data[:4])
            out = base / i.type_name / name
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(data)
            rec["file"] = str(out.relative_to(base)); ok += 1
        except Exception as x:
            rec["error"] = str(x)
            log.error("[%d] %s:%d: %s", k, i.type_name, i.res_id, x)
        index.append(rec)
    (base / "index.json").write_text(json.dumps({"drm": e.name, "set": e.set.label, "resources": index}, indent=1))
    print(f"{e.name}: {ok}/{len(m.ids)} resources -> {base}")
    return 0 if ok == len(m.ids) else 1


def cmd_folder(fs, a) -> int:
    ffs = FolderFS(a.path, fs)

    def walk(path, depth):
        for node in ffs.children(path):
            pad = "  " * depth
            if node.kind == "dir":
                print(f"{pad}{node.name}/")
                if depth < a.depth:
                    walk(node.path, depth + 1)
            elif node.kind in ("drm_dir", "drm_file"):
                assets = ffs.assets(node)
                kinds = {}
                for x in assets:
                    kinds[x.type_name] = kinds.get(x.type_name, 0) + 1
                print(f"{pad}{node.name}  [{node.kind}] {len(assets)} assets {kinds}")
            else:
                x = ffs.assets(node)[0]
                print(f"{pad}{node.name}  [{x.type_name}] {x.size} B")
    walk(None, 0)
    return 0


def _export_assets(assets, out_dir: Path, a) -> tuple:
    from .export.batch import ExportOptions, export_assets
    opt = ExportOptions(formats=a.formats.split(","), joint_names=a.joint_names,
                        anim_glb=a.anim_glb, resolver=a._resolver, bone_script=a.bone_script,
                        skeleton_for=None if a.no_skeleton or a._resolver is None else a._resolver.for_model,
                        types={t.strip().lower() for t in a.types.split(",")} if a.types else None,
                        ids={int(x) for x in a.ids.split(",")} if a.ids else None,
                        lods=a.lods, noesis=a.noesis, include_shadow=a.shadow_parts)
    rep = export_assets(assets, out_dir, opt)
    for e in rep.errors:
        print(f"  FAIL {e}")
    return rep.ok, rep.failed, rep.files


def cmd_export(fs, a) -> int:
    out = Path(a.out_dir)
    jobs = []                                    # (label, assets-callable)
    if a.filter:
        sets = [s for s in fs.search_order() if not a.set or s.label == a.set]
        seen = set()
        for s in sets:
            for e in fs.entries(s, include_locales=False):
                if e.hash in seen or a.filter.lower() not in e.name.lower() or not e.name.lower().endswith(".drm"):
                    continue
                seen.add(e.hash)
                jobs.append((e.name, lambda e=e: fs.assets(fs.manifest(e), e.name)))
    elif Path(a.target).exists():
        ffs = FolderFS(Path(a.target).parent, fs)
        pth = Path(a.target)
        kind = ("drm_dir" if pth.suffix.lower() == ".drm" else "dir") if pth.is_dir() else \
               ("drm_file" if pth.suffix.lower() == ".drm" else "file")
        from .archive.folderfs import FolderNode
        jobs.append((pth.name, lambda: ffs.assets(FolderNode(pth, kind))))
    else:
        e = _entry(fs, a.target, a.set)
        jobs.append((e.name, lambda: fs.assets(fs.manifest(e), e.name)))
    tot_ok = tot_fail = 0
    from .export.batch import drm_out_dir
    for label, get in jobs:
        dest = drm_out_dir(out, label)
        try:
            assets = get()
        except Exception as x:
            print(f"FAIL {label}: {x}"); tot_fail += 1; continue
        ok, fail, files = _export_assets(assets, dest, a)
        tot_ok += ok; tot_fail += fail
        print(f"{label}: {ok} assets exported ({files} files), {fail} failed -> {dest}")
    if len(jobs) > 1:
        print(f"batch: {len(jobs)} DRMs, {tot_ok} assets ok, {tot_fail} failed (details in avtool.log)")
    return 0 if tot_fail == 0 else 1


def cmd_skeletons(fs, a) -> int:
    from .archive.skeletons import SkeletonResolver, global_skeleton
    from .export.models import write_skeleton_glb
    if a.rescan:
        def prog(done, total, label):
            print(f"\r  {done:,}/{total:,} records ({label})", end="", flush=True)
        n = SkeletonResolver.rescan(fs, progress=prog)
        print(f"\ncatalogue rebuilt: {n} distinct skeletons")
    r = SkeletonResolver(fs)
    if a.for_drm:
        e = _entry(fs, a.for_drm, a.set)
        from .formats.model import is_model_header, load_model
        assets = fs.assets(fs.manifest(e), e.name)
        sib = {(x.res_type, x.res_id): x for x in assets}
        for x in assets:
            if x.res_type == 12 and is_model_header(x):
                b = load_model(x, sib)
                sk, info = r.for_model(b.nesh, e.name)
                print(json.dumps(info, indent=1))
                if sk is not None and a.out:
                    write_skeleton_glb(sk, Path(a.out), a.joint_names)
                    print(f"wrote {a.out}")
        return 0
    if a.export_global:
        sk, prov = global_skeleton(r)
        write_skeleton_glb(sk, Path(a.export_global), "global")
        side = Path(a.export_global).with_suffix(".json")
        d = sk.to_dict(); d["defined_by"] = prov
        side.write_text(json.dumps(d, indent=0))
        print(f"global skeleton: {sk.n} bones -> {a.export_global} (+ {side.name})")
        return 0
    for e in r.entries[:a.limit]:
        src = e["sources"][0]
        print(f"{e['bones']:5d} bones  {e['height_cm']:7.1f} cm  x{e['copies']:<3d} {src['drm'].split(chr(92))[-1]} ({src['set']}, DTP {src['res_id']})")
    return 0


def cmd_import_model(fs, a) -> int:
    import shutil
    from .modding.api import import_model
    slot_map = {}
    for pair in (a.slot_map or "").split(","):
        if pair.strip():
            src, dst = pair.split(":")
            slot_map[int(src)] = int(dst)
    out = Path(a.out) if a.out else Path(a.game) / "mods" / a.mod / "build"
    try:
        r = import_model(Path(a.game), [Path(a.glb)] + [Path(x) for x in (a.also or [])], a.target, a.mod, out, a.package, slot_map,
                         a.model_id, not a.no_keep_face, not a.no_shadows, not a.no_skeleton, fs,
                         exclude_materials=set(a.exclude_material or []),
                         materials_from=a.materials_from or [], bring_materials=not a.no_materials)
    except Exception as x:
        log.debug("import failed", exc_info=True)
        print(f"FAILED: {x}")
        return 1
    print("\n".join(r.lines))
    if a.install:
        for f in (r.tiger, r.nfo):
            dst = Path(a.game) / f.name
            shutil.copyfile(f, dst)
            print(f"installed {dst}")
        print("start the game from its folder; the mod set mounts automatically")
    else:
        print(f"built in {out} (add --install to copy the .tiger/.nfo into the game folder)")
    return 0


def cmd_pack(fs, a) -> int:
    from .modding.packager import pack, PackError
    try:
        r = pack(Path(a.mod_dir), Path(a.game), Path(a.out) if a.out else None, a.install, fs)
    except Exception as x:
        log.debug("pack failed", exc_info=True)
        print(f"FAILED: {x}")
        return 1
    print("\n".join(r.lines))
    if not r.installed:
        print(f"built {r.tiger.name} in {r.tiger.parent} (add --install to copy it into the game folder)")
    return 0


def cmd_mod_init(fs, a) -> int:
    from .modding.packager import init
    p = init(Path(a.mod_dir), a.name or Path(a.mod_dir).name.lower(), a.target)
    print(f"wrote {p}; edit it, put your files next to it, then: avtool pack {a.mod_dir} --install")
    return 0


def cmd_material_info(fs, a) -> int:
    import json as _json
    from .formats.material import parse_material
    from .formats.texture import TextureHeader
    from .modding import material_info as MI
    e = _entry(fs, a.drm, a.set)
    m = fs.manifest(e)
    A = {(x.res_type, x.res_id): x for x in fs.assets(m, e.name)}
    mats = [a.material] if a.material else sorted(i for (t, i) in A if t == 10)
    if not a.material:
        print(f"{e.name}: {len(mats)} materials: {mats}  (avtool material-info {a.drm} <id>)")
        return 0
    if (10, a.material) not in A:
        print(f"material {a.material} is not in {e.name}")
        return 1
    pt = A[(10, a.material)].parts[0]
    mat = parse_material(a.material, pt.load(), pt.ref_size)
    def fmt(tid):
        x = A.get((5, tid))
        if not x:
            return {}
        try:
            h = TextureHeader.parse(next(p for p in x.parts if p.chunk == 0).load()[:0x28])
            return {"format": h.format_name, "size": f"{h.width}x{h.height}"}
        except Exception:
            return {}
    sh = lambda sid: A[(9, sid)].parts[0].load() if (9, sid) in A else None
    infos = MI.describe(mat, sh, lambda t: fmt(t).get("format", ""))
    d = MI.to_dict(mat, infos, fmt)
    for p in d["passes"]:
        if a.pass_ is not None and p["pass"] != a.pass_:
            continue
        print(f"== material {a.material}, pass {p['pass']} (pixel shader {p['pixel_shader']}): "
              f"{len(p['textures'])} textures, {len(p['params'])} parameters")
        for t in sorted(p["textures"], key=lambda t: t["slot"]):
            print(f"   t{t['slot']:<2} {t['name']:28} texture {t['texture']!s:>7} {t.get('format', ''):9} {t.get('size', ''):10} tiling {t['tiling']:g}")
        for q in p["params"]:
            print(f"   {q['at']:9} {q['name']:36} = {q['values']}   ({q['how']})")
    if a.json:
        Path(a.json).write_text(_json.dumps(d, indent=1))
        print(f"wrote {a.json}")
    return 0


def cmd_outfits(fs, a) -> int:
    from .modding import catalog as CAT
    cat = CAT.load(fs)
    n = 0
    for it in cat.items:
        if a.kind != "all" and it.kind != a.kind:
            continue
        if a.hero and a.hero.lower() not in it.hero.lower():
            continue
        if a.filter and a.filter.lower() not in f"{it.key} {it.name}".lower():
            continue
        print(f"{it.key:44} {it.hero:14} {it.rarity_name:10} {it.name}")
        n += 1
    print(f"{n} item(s); use the key (first column) in mod.json \"outfit_info\"")
    return 0


def cmd_mods(fs, a) -> int:
    from .modding import manager as MG
    G = Path(a.game)
    try:
        if a.action in ("enable", "disable"):
            for nm in a.names:
                MG.set_enabled(G, nm, a.action == "enable")
                print(f"{a.action}d {nm}")
            print("\n".join(MG.apply(G, fs)))
        elif a.action == "order":
            MG.set_order(G, a.names)
            print("\n".join(MG.apply(G, fs)))
        elif a.action == "apply":
            print("\n".join(MG.apply(G, fs)))
        mods = MG.list_mods(G, fs.names)
    except MG.ManagerError as x:
        print(f"FAILED: {x}")
        return 1
    if a.action == "list":
        for mi in mods:
            print(f"{'[x]' if mi.enabled else '[ ]'} {mi.name:28} {'avtool' if mi.avtool else 'other':7} "
                  f"outfit info: {len(mi.outfit_info):3}   replaces: {', '.join(o.split(chr(92))[-1] for o in mi.overrides[:4])}"
                  f"{' ...' if len(mi.overrides) > 4 else ''}")
    return 0


def cmd_share(fs, a) -> int:
    from .modding import share as SH, manager as MG
    G = Path(a.game)
    try:
        if a.action == "export":
            lines = SH.export(G, a.what, Path(a.out or (G / "mods" / "_shared")), fs)
        else:
            lines = SH.install(G, Path(a.what), fs)
    except (SH.ShareError, MG.ManagerError, ValueError) as x:
        print(f"FAILED: {x}")
        return 1
    print("\n".join(lines))
    return 0


def cmd_anim(fs, a) -> int:
    from .formats.animation import AnimError, Animation
    e = _entry(fs, a.drm, a.set)
    m = fs.manifest(e)
    if a.out:
        if a.id is None:
            print("--out needs an animation id")
            return 2
        from .archive.skeletons import SkeletonResolver
        from .export.animation import find_skeleton, write_clip_glb
        from .formats import animclip
        assets = fs.assets(m, e.name)
        x = next((x for x in assets if (x.res_type, x.res_id) == (2, a.id)), None)
        if x is None:
            print(f"no animation {a.id} in {e.name}")
            return 1
        try:
            clip = animclip.decode(x.parts[0].load())
            skel = find_skeleton(clip.bones, assets, SkeletonResolver(fs), e.name)
            if skel is None:
                raise animclip.ClipError("no skeleton found for this animation")
            print(json.dumps(write_clip_glb(clip, skel, Path(a.out), a.id)))
        except animclip.ClipError as ex:
            print(f"animation {a.id}: {ex}")
            return 1
        print(f"wrote {a.out}")
        return 0
    shown = bad = 0
    for r in fs.resources(m, e.name):
        if r.ident.res_type != 2 or (a.id is not None and r.ident.res_id != a.id):
            continue
        try:
            anim = Animation.from_payload(fs.read_resource(r), r.ident)
        except AnimError as ex:
            print(f"animation {r.ident.res_id}: {ex}")
            bad += 1
            continue
        print(anim.summary())
        shown += 1
    if not shown and not bad:
        print(f"no animations in {e.name}" + (f" with id {a.id}" if a.id is not None else ""))
        return 1
    print(f"{shown} animation(s) read" + (f", {bad} unreadable" if bad else ""))
    return 0 if not bad else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="avtool")
    p.add_argument("--game", default=str(DEFAULT_GAME), help="game folder (with the .nfo/.tiger files)")
    p.add_argument("--keys", help="path to TigerDecrypt.exe (default: <game>/TigerDecrypt.exe)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--no-mods", action="store_true", help="ignore bigfile._mod.* archives")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("sets")
    x = s.add_parser("list"); x.add_argument("--set"); x.add_argument("--filter")
    x.add_argument("--limit", type=int, default=100); x.add_argument("--locales", action="store_true")
    x = s.add_parser("info"); x.add_argument("drm"); x.add_argument("--set")
    x = s.add_parser("extract"); x.add_argument("drm"); x.add_argument("out_dir"); x.add_argument("--set")
    x = s.add_parser("folder"); x.add_argument("path"); x.add_argument("--depth", type=int, default=2)
    x.add_argument("--no-game", action="store_true")
    x = s.add_parser("export"); x.add_argument("target"); x.add_argument("out_dir", nargs="?")
    x.add_argument("--set"); x.add_argument("--filter"); x.add_argument("--types"); x.add_argument("--ids")
    x.add_argument("--formats", default="raw,dds,png,glb,obj,json")
    x.add_argument("--lods", default="all", help="'all' or comma list of LOD levels (1 = highest); level 0 (eyes, teeth and other parts shared by every LOD) is always included")
    x.add_argument("--noesis", help="path to Noesis64.exe for FBX conversion")
    x.add_argument("--shadow-parts", action="store_true",
                   help="also export the shadow-pass meshes (flagged; import-model reuses them as the shadow)")
    x.add_argument("--no-skeleton", action="store_true", help="joints at origin instead of the real skeleton")
    x.add_argument("--joint-names", choices=("local", "global"), default="global",
                   help="global = g<global bone id>, local = bone_NNN")
    x.add_argument("--bone-script", action="store_true",
                   help="add the Blender script that points bones at their children")
    x.add_argument("--anim-glb", action="store_true", help="also write animations as skeleton + motion .glb")
    x = s.add_parser("skeletons", help="list / rebuild the skeleton catalogue, export skeletons")
    x.add_argument("--rescan", action="store_true"); x.add_argument("--limit", type=int, default=40)
    x.add_argument("--for", dest="for_drm", help="show (and with --out export) the skeleton a DRM's mesh uses")
    x.add_argument("--out"); x.add_argument("--set")
    x.add_argument("--export-global", metavar="OUT.glb", help="union of hero skeletons keyed by global bone id")
    x.add_argument("--joint-names", choices=("local", "global"), default="global")
    x = s.add_parser("import-model", help="replace a DRM's model data with a glTF mesh (builds a mod archive)")
    x.add_argument("glb"); x.add_argument("target", help="target DRM, e.g. charactermesh__black_widow__default__body__body__default")
    x.add_argument("--mod", required=True, help="mod name (lower-case, digits, _) -> bigfile._mod.<name>")
    x.add_argument("--also", action="append", metavar="GLB", help="more glTFs merged into the same model (e.g. a jacket piece)")
    x.add_argument("--out", help="build folder (default <game>/mods/<mod>/build)")
    x.add_argument("--install", action="store_true", help="copy the built .tiger/.nfo into the game folder")
    x.add_argument("--package", type=int, help="dlcindex for the mod set (default: next free, >= 12)")
    x.add_argument("--slot-map", help="glTF material slot -> target slot, e.g. 3:0,5:1")
    x.add_argument("--model-id", type=int, help="model data id when the DRM holds several models")
    x.add_argument("--no-keep-face", action="store_true", help="do not carry the target's blend-shape (face) mesh over")
    x.add_argument("--no-shadows", action="store_true", help="do not generate shadow-pass parts")
    x.add_argument("--materials-from", action="append", metavar="DRM",
                   help="DRM(s) holding the glTF's materials (default: the source DRM recorded in avtool exports)")
    x.add_argument("--no-materials", action="store_true", help="do not bring the source's materials (slot numbers only)")
    x.add_argument("--exclude-material", action="append", type=int, metavar="ID",
                   help="drop glTF primitives whose material is slot_<n>__mat_<ID> (e.g. a built-in hair the target already has)")
    x.add_argument("--no-skeleton", action="store_true", help="match joints by bone index only (no global ids)")
    x = s.add_parser("anim", help="read an animation resource: frames, bounds and the raw track blocks")
    x.add_argument("drm"); x.add_argument("id", nargs="?", type=int, help="only this animation id")
    x.add_argument("--set"); x.add_argument("--out", metavar="OUT.glb", help="export clip <id> as skeleton + motion")
    x = s.add_parser("pack", help="build a mod from a mod folder (mod.json: replace / add textures, materials, models, faces)")
    x.add_argument("mod_dir"); x.add_argument("--out", help="build folder (default <mod_dir>/build)")
    x.add_argument("--install", action="store_true", help="copy the built .tiger/.nfo into the game folder")
    x = s.add_parser("mod-init", help="create a mod folder with a starter mod.json")
    x.add_argument("mod_dir"); x.add_argument("--name"); x.add_argument("--target", help="outfit DRM to start with")
    x = s.add_parser("material-info", help="show a material's texture slots and parameters with readable names")
    x.add_argument("drm"); x.add_argument("material", nargs="?", type=int)
    x.add_argument("--pass", dest="pass_", type=int, help="only this pass (main shading is usually the last)")
    x.add_argument("--json", help="also write the description as JSON"); x.add_argument("--set")
    x = s.add_parser("outfits", help="list the item catalog (outfits): key, hero, rarity, name")
    x.add_argument("--hero", help="e.g. Widow, Kate"); x.add_argument("--filter")
    x.add_argument("--kind", default="PlayerOutfit", help="PlayerOutfit (default), Player, ... or all")
    x = s.add_parser("mods", help="mod manager: list / enable / disable / order / apply (merges outfit info)")
    x.add_argument("action", choices=("list", "enable", "disable", "order", "apply"), nargs="?", default="list")
    x.add_argument("names", nargs="*")
    x = s.add_parser("share", help="export an installed mod as <name>.avmod.zip, or install one")
    x.add_argument("action", choices=("export", "install"))
    x.add_argument("what", help="export: the mod's name; install: the .avmod.zip")
    x.add_argument("--out", help="export: folder for the zip (default <game>/mods/_shared)")
    a = p.parse_args(argv)
    if a.cmd == "export" and a.out_dir is None:
        if not a.filter:
            p.error("export needs <target> <out_dir>, or --filter <text> <out_dir>")
        a.out_dir, a.target = a.target, None
    logsetup.setup(a.verbose)
    mods = not a.no_mods and a.cmd not in ("import-model", "pack", "outfits", "mods", "share")          # imports always start from vanilla
    fs = None if getattr(a, "no_game", False) else GameFS(a.game, a.keys, include_mods=mods)
    a._resolver = None
    if fs is not None and a.cmd == "export" and not a.no_skeleton:
        from .archive.skeletons import SkeletonResolver
        a._resolver = SkeletonResolver(fs)
    fn = {"sets": cmd_sets, "list": cmd_list, "info": cmd_info, "extract": cmd_extract, "folder": cmd_folder,
          "export": cmd_export, "skeletons": cmd_skeletons, "import-model": cmd_import_model,
          "pack": cmd_pack, "mod-init": cmd_mod_init, "material-info": cmd_material_info,
          "outfits": cmd_outfits, "mods": cmd_mods, "share": cmd_share, "anim": cmd_anim}[a.cmd]
    return fn(fs, a)


if __name__ == "__main__":
    sys.exit(main())
