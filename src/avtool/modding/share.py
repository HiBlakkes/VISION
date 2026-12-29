"""Sharing installed mods: one zip that someone else can install.

    <mod>.avmod.zip
      avmod.json                                  what avtool needs to install it (outfit info, new outfits)
      bigfile._mod.<mod>.000.000.tiger / .nfo     the mod archive
      README.txt                                  install instructions

Older VISION builds also embedded this metadata inside the archive as a whole-file record named
``avmod.json``; install still reads that legacy record when the zip has no ``avmod.json``, but new
builds keep the metadata only in the zip.  Installing with avtool (``avtool share install`` or the
Mod Manager) gives the archive the next free archive number on that PC (``modbuild.renumber``),
registers its metadata and rebuilds the merged outfit-info archive from that player's own game files
and enabled mods.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional

from . import manager as MG
from . import modbuild
from . import weapons

log = logging.getLogger(__name__)
FORMAT = 3                       # newest format read; 3 = has new_weapons, so older VISION refuses it
PLAIN_FORMAT = 2                 # packs without weapons stay readable by older VISION

README = """VISION / avtool mod

Install:
  1. Open VISION Mod Manager.
  2. Press "Install shared mod..." and choose this zip.
  3. Tick the mod in the list; VISION merges its outfit names automatically.

Do not unzip this file into the game folder by hand.
"""


class ShareError(Exception):
    pass


def _clean_record(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("source",)}
    nos = []
    for d in out.get("new_outfits") or []:
        d = dict(d)
        d.pop("icon", None)            # a path on the author's PC; the icons are already in the archive
        nos.append(d)
    out["new_outfits"] = nos
    if not out.get("new_weapons"):
        out.pop("new_weapons", None)
    info = {}
    for k, v in (out.get("outfit_info") or {}).items():
        v = dict(v)
        if v.get("icon"):
            v["icon"] = Path(str(v["icon"]).replace("\\", "/")).name     # informational only
        info[k] = v
    out["outfit_info"] = info
    return out


def _archive_of(G: Path, name: str) -> Optional[Path]:
    t = G / f"bigfile._mod.{name}.000.000.tiger"
    return t if t.is_file() else None


def _record_for(game_dir: Path, name: str, mod_dir: Optional[Path] = None) -> Optional[dict]:
    """Find the metadata for a mod even when it was built but never installed."""
    G = Path(game_dir)
    rp = MG.registry(G) / f"{name}.json"
    if rp.is_file():
        try:
            return _clean_record(json.loads(rp.read_text(encoding="utf-8")))
        except ValueError:
            pass
    if mod_dir:
        p = Path(mod_dir) / "build" / "avmod.json"
        if p.is_file():
            try:
                return _clean_record((json.loads(p.read_text(encoding="utf-8")).get("record") or {}))
            except ValueError:
                pass
    tiger = _archive_of(G, name)
    if tiger is not None:
        meta = modbuild.read_embedded_metadata(tiger)
        if meta and meta.get("record"):
            return _clean_record(meta["record"])
    return None


def export(game_dir: Path, name: str, out_dir: Path, fs=None, mod_dir: Optional[Path] = None) -> List[str]:
    """Write ``<out_dir>/<name>.avmod.zip``; returns log lines (last one names the zip)."""
    G = Path(game_dir)
    rec = _record_for(G, name, mod_dir)
    if not rec:
        raise ShareError(f"{name}: no metadata found. Build the mod first (Build / Build & Install); "
                         f"VISION writes build/avmod.json next to the archive.")
    lines = []
    with tempfile.TemporaryDirectory() as td:
        T = Path(td)
        files = []
        tiger = _archive_of(G, name) if rec.get("archive", True) else None
        if tiger is None and rec.get("archive", True) and mod_dir:
            local = Path(mod_dir) / "build" / f"bigfile._mod.{name}.000.000.tiger"
            if local.is_file():
                tiger = local
        if tiger is not None:
            shutil.copyfile(tiger, T / tiger.name)
            nfo = G / f"bigfile._mod.{name}.000.000.nfo"
            if not nfo.is_file() and mod_dir:
                nfo = Path(mod_dir) / "build" / f"bigfile._mod.{name}.000.000.nfo"
            nfo = nfo if nfo.is_file() else Path(str(nfo) + ".disabled")
            if nfo.is_file():
                shutil.copyfile(nfo, T / f"bigfile._mod.{name}.000.000.nfo")
            files = [tiger.name, f"bigfile._mod.{name}.000.000.nfo"]
            if (T / files[1]).is_file():
                uses = _uses_mods(G, T / files[1], rec.get("uses_mods") or {})
                rec = {k: v for k, v in rec.items() if k != "uses_mods"}
                if uses:
                    rec["uses_mods"] = uses
        block = rec.get("new_weapons")
        if block:
            # icons: from the installed copy, else the build folder or the mod folder
            roots = [weapons.store_dir(G, name)] + ([Path(mod_dir) / "build", Path(mod_dir)] if mod_dir else [])
            for root in roots:
                if not weapons.check_block(block, root):
                    break
            else:
                raise ShareError(f"{name}: " + "; ".join(weapons.check_block(block, roots[0])[:6]))
            for rel, src_file in weapons.icon_files(block, root):
                (T / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_file, T / rel)
        (T / "avmod.json").write_text(json.dumps({"format": FORMAT if block else PLAIN_FORMAT,
                                                  "made_with": "avtool", "name": name,
                                                  "record": rec, "files": files}, indent=1), encoding="utf-8")
        (T / "README.txt").write_text(README, encoding="utf-8")
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        z = out_dir / f"{name}.avmod.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(T.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(T).as_posix())
    lines.append(f"wrote {z} ({z.stat().st_size:,} bytes; avmod.json + README.txt inside)")
    return lines


def _uses_mods(G: Path, nfo: Path, known: dict) -> dict:
    """{dlcindex: mod name} of the other mods whose resources the archive points into, read from the archive itself."""
    import re
    from ..archive.tiger import TigerSet
    from ..archive import cdrm
    from ..archive.drm import Manifest
    s = TigerSet(nfo, None)
    try:
        used = set()
        for row in range(len(s.records)):
            d = cdrm.maybe_decompress(s.read_record(row))
            if Manifest.looks_like(d):
                used |= {l.archive for l in Manifest.parse(d).locs
                         if l.archive >= modbuild.FIRST_MOD_DLCINDEX and l.archive != s.dlcindex}
    finally:
        s.close()
    if not used:
        return {}
    here = {}
    for p in sorted(G.glob("bigfile._mod.*.000.000.nfo")) + sorted(G.glob("bigfile._mod.*.000.000.nfo.disabled")):
        try:                                                        # an enabled mod wins an index over a disabled one
            m = re.search(r"\bdlcindex (\d+)", p.read_text(errors="replace"))
        except OSError:
            continue
        if m:
            here.setdefault(int(m.group(1)), p.name[len("bigfile._mod."):].split(".000.000.nfo")[0])
    out = {}
    for d in sorted(used):
        n = here.get(d) or known.get(str(d))
        if n:
            out[str(d)] = n
    return out


def _meta_from_archive(path: Path) -> Optional[dict]:
    meta = modbuild.read_embedded_metadata(path)
    return (meta or {}).get("record")


def _recover_meta(candidate: Path, fs=None) -> Optional[dict]:
    """Auto-recover mod metadata from an archive when avmod.json was omitted."""
    if not candidate or not candidate.is_file():
        return None
    name = candidate.name
    if name.startswith("bigfile._mod.") and name.endswith(".000.000.tiger"):
        name = name[len("bigfile._mod."):-len(".000.000.tiger")]
    else:
        name = candidate.stem
    from ..archive.tiger import TigerSet
    nfo = Path(str(candidate)[:-6] + ".nfo")
    if not nfo.is_file():
        nfo = Path(str(nfo) + ".disabled")
    if not nfo.is_file():
        try:
            nfo = candidate.parent / f"bigfile._mod.{name}.000.000.nfo"
            nfo.write_text(f"_mod.{name} bap 0 package 12 chunk 0 version 8 required 1 bigfile 1 dlcindex 12 mount 0 unmount 1\ncustom mod:{name}\n")
        except Exception:
            pass
    try:
        s = TigerSet(nfo, None, main_file=candidate)
    except Exception:
        return None
    outfit_info = {}
    new_outfits = []
    try:
        names_dict = fs.names.names if fs and hasattr(fs, "names") else {}
        for row in range(len(s.records)):
            h = int(s.records["hash"][row])
            drm = names_dict.get(h)
            if drm and "charactermesh__" in drm:
                parts = drm.split("__")
                if len(parts) >= 3:
                    hero = parts[1]
                    tag = parts[2]
                    if tag.startswith(name + "_") or "_" in tag:
                        key = tag[len(name)+1:] if tag.startswith(name + "_") else tag
                        new_outfits.append({
                            "hero": hero.replace("_", ""),
                            "base": f"{hero}_default",
                            "key": key,
                            "name": key.replace("_", " ").title(),
                            "rarity": "epic"
                        })
                    else:
                        outfit_info[drm] = {
                            "name": f"{hero.replace('_', ' ').title()} - {tag.replace('_', ' ').title()}"
                        }
    except Exception as x:
        log.warning("error inspecting archive records: %s", x)
    finally:
        try:
            s.close()
        except Exception:
            pass
    return {
        "name": name,
        "archive": True,
        "outfit_info": outfit_info,
        "new_outfits": new_outfits,
        "recovered": True
    }


def _find_metadata(root: Path) -> Optional[dict]:
    """Find and normalize mod metadata from avmod.json, vision_record.json, or other sidecar jsons."""
    # 1. Standard avmod.json
    p = root / "avmod.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    # 2. Legacy / alternate vision_record.json
    vr = root / "vision_record.json"
    if vr.is_file():
        try:
            rec = json.loads(vr.read_text(encoding="utf-8"))
            if isinstance(rec, dict):
                return {
                    "format": FORMAT,
                    "made_with": "vision_record",
                    "name": rec.get("name") or root.stem,
                    "record": rec,
                }
        except Exception:
            pass
    # 3. *.avmod.json
    for side in sorted(root.glob("*.avmod.json")):
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except Exception:
            pass
    # 4. Any json with outfit_info or new_outfits
    for jf in sorted(root.glob("*.json")):
        if jf.name in ("avmod.json", "vision_record.json", "manager.json"):
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                if "record" in d and isinstance(d["record"], dict):
                    return d
                if "outfit_info" in d or "new_outfits" in d:
                    return {
                        "format": FORMAT,
                        "made_with": "detected_record",
                        "name": d.get("name") or root.stem,
                        "record": d,
                    }
        except Exception:
            pass
    return None


def inspect_source(src: Path) -> dict:
    """{name, metadata, archive} for a shared zip/folder without installing it."""
    src = Path(src)
    names = []
    tmp = None
    if src.is_dir():
        root = src
        names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    else:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        with zipfile.ZipFile(src) as zf:
            for n in zf.namelist():
                if n.startswith("/") or ".." in Path(n).parts:
                    raise ShareError(f"unsafe path in the zip: {n}")
            zf.extractall(root)
        names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    tiger = next(iter(sorted(root.glob("bigfile._mod.*.000.000.tiger"))), None)
    if tiger is None:
        tiger = next(iter(sorted(root.rglob("bigfile._mod.*.000.000.tiger"))), None)
    name = None
    if tiger is not None:
        name = tiger.name[len("bigfile._mod."):-len(".000.000.tiger")]
    meta = _find_metadata(root)
    if meta is None and tiger is not None and tiger.parent != root:
        meta = _find_metadata(tiger.parent)
    metadata = meta is not None
    if not metadata and tiger is not None:
        metadata = (_meta_from_archive(tiger) is not None) or (_recover_meta(tiger) is not None)
    if meta is not None and meta.get("name"):
        name = meta["name"]
    out = {"name": name or src.stem, "metadata": bool(metadata), "archive": tiger is not None}
    if tmp is not None:
        tmp.cleanup()
    return out


def install(game_dir: Path, src: Path, fs=None) -> List[str]:
    """Install a shared ``.avmod.zip`` (or an unpacked folder of one)."""
    G = Path(game_dir)
    src = Path(src)
    with tempfile.TemporaryDirectory() as td:
        T = Path(td)
        if src.is_dir():
            T = src
        else:
            with zipfile.ZipFile(src) as zf:
                for n in zf.namelist():
                    if n.startswith("/") or ".." in Path(n).parts:
                        raise ShareError(f"unsafe path in the zip: {n}")
                zf.extractall(T)
        meta = _find_metadata(T)
        candidate = next(iter(sorted(T.glob("bigfile._mod.*.000.000.tiger"))), None)
        if candidate is None:
            nested = next(iter(sorted(T.rglob("bigfile._mod.*.000.000.tiger"))), None)
            if nested is not None:
                T = nested.parent
                candidate = nested
                if meta is None:
                    meta = _find_metadata(T)
        if meta is None and candidate is not None:
            rec = _meta_from_archive(candidate)
            if rec:
                name = candidate.name[len("bigfile._mod."):-len(".000.000.tiger")]
                meta = {"format": FORMAT, "made_with": "avtool (embedded)", "name": name, "record": rec}
            else:
                rec = _recover_meta(candidate, fs)
                if rec:
                    name = rec["name"]
                    meta = {"format": FORMAT, "made_with": "avtool (recovered)", "name": name, "record": rec}
                    log.info("%s: auto-recovered mod metadata from archive", name)
        if meta is None:
            m = candidate.name[len("bigfile._mod."):-len(".000.000.tiger")] if candidate else None
            meta = {"format": FORMAT, "name": m or src.stem, "record": {"name": m or src.stem, "archive": True,
                                                                        "outfit_info": {}, "new_outfits": []}}
            log.warning("%s: installing with fallback metadata", meta["name"])
        if meta.get("format", 0) > FORMAT:
            raise ShareError("this mod was shared with a newer avtool; update avtool")
        name = meta["name"]
        rec = meta.get("record") or {}
        block = rec.get("new_weapons")
        if block:
            bad = weapons.check_block(block, T)
            if bad:
                raise ShareError(f"{name}: weapon data is not valid: " + "; ".join(bad[:6]))
        if name in (MG.MERGED, weapons.weaponbuild.NAME):
            raise ShareError("that name is reserved")
        lines = []
        tiger_file = T / f"bigfile._mod.{name}.000.000.tiger"
        nfo_file = T / f"bigfile._mod.{name}.000.000.nfo"
        if tiger_file.is_file() and not nfo_file.is_file():
            nfo_file.write_text(f"_mod.{name} bap 0 package 12 chunk 0 version 8 required 1 bigfile 1 dlcindex 12 mount 0 unmount 1\ncustom mod:{name}\n")
        have_archive = tiger_file.is_file()
        if have_archive:
            pkg = modbuild.pick_package(G, name)
            rl = _Relinker(G, name, rec.get("uses_mods") or {})
            lines += modbuild.renumber(tiger_file, T / "_renumbered", pkg, name, G, relink=rl)[2]
            if rl.missing:
                raise ShareError(rl.missing_message())
            if rl.done:
                lines.append(rl.summary())
            from .packager import installed_new_ids
            from ..archive.tiger import TigerSet
            from ..archive import cdrm
            from ..archive.drm import Manifest
            theirs = installed_new_ids(G, name)
            # a mod built on another one (a Spider-Man outfit on ps4_spiderman) replaces some of that mod's
            # resources under their own ids on purpose: only ids of mods it does not build on are a clash
            base = set(rl.by_mod)
            s = TigerSet(T / "_renumbered" / f"bigfile._mod.{name}.000.000.nfo", None)
            clash, replaced = set(), {}
            for row in range(len(s.records)):
                data = cdrm.maybe_decompress(s.read_record(row))
                if not Manifest.looks_like(data):       # whole-file record (e.g. legacy avmod.json)
                    continue
                m = Manifest.parse(data)
                for i, l in zip(m.ids, m.locs):
                    if l.archive == pkg and (i.res_type, i.res_id) in theirs:
                        owner = theirs[(i.res_type, i.res_id)]
                        if owner in base:
                            replaced.setdefault(owner, set()).add((i.res_type, i.res_id))
                        else:
                            clash.add(f"{i.res_type}:{i.res_id} ({owner})")
            s.close()
            for owner, ids in replaced.items():
                lines.append(f"replaces {len(ids)} resource(s) of {owner} (same ids, on purpose)")
            if clash:
                raise ShareError(f"{name} adds resource ids another installed mod already uses: "
                                 f"{', '.join(sorted(clash)[:6])}; disable that mod or ask for a rebuild")
        # Everything below is undone if any step fails (a half install -- archive copied and registered but no
        # merged outfit info -- crashed the game on load until the mod was removed).
        undo = _Undo(G, name)
        if fs is not None and hasattr(fs, "close_fallback_mods"):
            fs.close_fallback_mods()          # release open handles on installed mod archives before replacing one
        try:
            if have_archive:
                for suf in (".tiger", ".nfo", ".nfo.disabled"):
                    undo.keep(G / f"bigfile._mod.{name}.000.000{suf}")
                for suf in (".tiger", ".nfo"):
                    f = G / f"bigfile._mod.{name}.000.000{suf}"
                    try:
                        shutil.copyfile(T / "_renumbered" / f.name, f)
                    except PermissionError:
                        raise ShareError("cannot write into the game folder: the game is probably running; close it")
                dis = G / f"bigfile._mod.{name}.000.000.nfo.disabled"
                if dis.exists():
                    MG.clear_disabled(G, name)
                lines.append(f"installed {name} as archive {pkg}")
            undo.keep_text(MG.registry(G) / f"{name}.json")
            undo.keep_text(MG.registry(G) / "manager.json")
            if block:
                for rel, src_file in weapons.icon_files(block, T):
                    dst = weapons.store_dir(G, name) / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    undo.keep(dst)
                    shutil.copyfile(src_file, dst)
            MG.register(G, name, rec.get("outfit_info") or {}, None, archive=have_archive,
                        new_outfits=rec.get("new_outfits") or [], new_weapons=block)
            if fs is not None:
                fs.fallback_skip = {name}        # hero DRMs only in mods (Spider-Man): never read them from this mod
            try:
                lines += MG.apply(G, fs)
            except MG.ManagerError as x:
                from ..archive.vfs import GameFS
                check = (fs or GameFS(str(G), include_mods=False)).verify()
                raise ShareError(str(x) + ("\n" + "\n".join(check) if check else ""))
        except BaseException:
            undo.rollback()
            raise
        undo.commit()
    return lines


class _Relinker:
    """Re-points a shared mod's resources that live in ANOTHER mod (e.g. Spider-Man's, only in ps4_spiderman) at
    this PC's copy of that mod.  Locations store the other mod's dlcindex and byte offsets, both of which differ
    between PCs (dlcindex 20 on the author's, 15 here; another build of the mod moves the offsets), so the
    resource is looked up by its identity in the local mod and its location / sizes are taken from there."""

    def __init__(self, game_dir: Path, name: str, uses: dict):
        self.G, self.name = Path(game_dir), name
        self.uses = {int(k): v for k, v in (uses or {}).items()}     # author's dlcindex -> mod name
        self._idx: dict = {}                                         # mod name -> {key: (ident, loc)}
        self.done = 0
        self.missing: dict = {}                                      # mod name (or "?") -> count
        self.by_mod: dict = {}

    def _index(self, mod: str) -> dict:
        got = self._idx.get(mod)
        if got is not None:
            return got
        from ..archive.tiger import TigerSet
        from ..archive import cdrm
        from ..archive.drm import Manifest
        out: dict = {}
        nfo = self.G / f"bigfile._mod.{mod}.000.000.nfo"
        if nfo.is_file():
            try:
                s = TigerSet(nfo, None)
                for row in range(len(s.records)):
                    try:
                        d = cdrm.maybe_decompress(s.read_record(row))
                    except Exception:
                        continue
                    if not Manifest.looks_like(d):
                        continue
                    m = Manifest.parse(d)
                    for i, l in zip(m.ids, m.locs):
                        if l.archive == s.dlcindex:
                            out.setdefault(("tag", i.name_hash, l.chunk), (i, l))
                            out.setdefault(("id", i.res_type, i.res_id, l.chunk), (i, l))
                s.close()
            except Exception as x:
                log.warning("cannot read mod %s: %s", mod, x)
        self._idx[mod] = out
        return out

    def _candidates(self, archive: int) -> list:
        if archive in self.uses:
            return [self.uses[archive]]
        mods = sorted(n.name[len("bigfile._mod."):-len(".000.000.nfo")]
                      for n in self.G.glob("bigfile._mod.*.000.000.nfo"))      # enabled mods only
        return [m for m in mods if m not in (self.name, "avtool_outfit_info", "avtool_weapons")]

    def __call__(self, ident, loc) -> None:
        for mod in self._candidates(loc.archive):
            idx = self._index(mod)
            hit = idx.get(("tag", ident.name_hash, loc.chunk)) or idx.get(("id", ident.res_type, ident.res_id, loc.chunk))
            if hit is None:
                continue
            li, ll = hit
            loc.archive, loc.sub_part, loc.offset, loc.size, loc.decomp_offset = \
                ll.archive, ll.sub_part, ll.offset, ll.size, ll.decomp_offset
            ident.body_size, ident.sub_and_refsize, ident.name_hash = li.body_size, li.sub_and_refsize, li.name_hash
            self.done += 1
            self.by_mod[mod] = self.by_mod.get(mod, 0) + 1
            return
        who = self.uses.get(loc.archive, f"dlcindex {loc.archive}")
        self.missing[who] = self.missing.get(who, 0) + 1

    def summary(self) -> str:
        return "re-pointed resources of other installed mods: " + ", ".join(f"{n} from {m}" for m, n in self.by_mod.items())

    def missing_message(self) -> str:
        parts = []
        for who, n in self.missing.items():
            if who.startswith("dlcindex"):
                parts.append(f"{n} resource(s) from another mod ({who} on the author's PC) not found in any enabled mod")
            else:
                parts.append(f"{n} resource(s) of the mod '{who}', which is not installed/enabled here (or is a "
                             f"different version without them)")
        return (f"{self.name} uses resources of other mods: " + "; ".join(parts) +
                ". Nothing was installed; install/enable that mod and try again.")


class _Undo:
    """Files an install changes in the game folder, restored if the install fails."""

    def __init__(self, game_dir: Path, name: str):
        self.G, self.name = Path(game_dir), name
        self.moved: List[tuple] = []          # (original path, backup path or None if it did not exist)
        self.texts: List[tuple] = []          # (path, previous text or None)
        self.copied: set = set()              # originals backed up by copying (still in place)

    def keep(self, p: Path) -> None:
        if p.exists():
            b = p.with_name(p.name + ".avtool_undo")
            if b.exists():
                b.unlink()
            try:
                p.rename(b)
            except OSError:
                # Windows refuses to rename a file another handle has open (sharing violation, e.g. the game or
                # another VISION window reading that mod); a copy works and the file is then overwritten in place
                shutil.copyfile(p, b)
                self.copied.add(p)
            self.moved.append((p, b))
        else:
            self.moved.append((p, None))

    def keep_text(self, p: Path) -> None:
        self.texts.append((p, p.read_text() if p.is_file() else None))

    def rollback(self) -> None:
        for p, old in reversed(self.texts):
            try:
                if old is None:
                    p.unlink(missing_ok=True)
                else:
                    p.write_text(old)
            except OSError as x:
                log.warning("could not restore %s: %s", p, x)
        for p, b in reversed(self.moved):
            try:
                if b is not None and p in self.copied:
                    shutil.copyfile(b, p)          # overwrite in place (the original could not be moved aside)
                    b.unlink()
                    continue
                if p.exists():
                    p.unlink()
                if b is not None:
                    b.rename(p)
            except OSError as x:
                log.warning("could not restore %s: %s", p, x)
        log.warning("install of %s failed: the game folder was restored", self.name)

    def commit(self) -> None:
        for _p, b in self.moved:
            if b is not None:
                try:
                    b.unlink()
                except OSError:
                    pass
