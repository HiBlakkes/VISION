"""Skeleton catalogue + resolver: which skeleton does a mesh use?

Skeletons are not in the charactermesh DRMs.  They live in the hero/puppet/costume DRMs
(av1_ui_puppet_<hero>, dbi_<hero>_<outfit>_costume, playable_base, enm_*, ...).  The
bundled ``data/skeleton_catalog.json`` lists all 1,067 distinct skeletons (2,024 copies)
found by scanning every manifest of base/update1/update2 (2026-10-19); rebuild it with
``python -m avtool skeletons --rescan``.

Choice for a mesh with N bones (palette uses bones < U):
  candidates: skeletons with >= U bones; rank by (bones != N, hero-name match, |bones - N|),
  then load the best few and keep the one the vertices sit on best (vertex_fit).
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..formats.skeleton import SKELETON_DTP_SUBTYPE, Skeleton, parse_skeleton, vertex_fit
from .drm import Manifest, SUB_MAIN
from .vfs import Entry, GameFS

log = logging.getLogger(__name__)
from ..core import paths as _paths
CATALOG = _paths.data_file("skeleton_catalog.json")
DTP = 7
MAX_FIT_CANDIDATES = 10
HERO_ALIASES = {"kamala": ["kamala", "msmarvel"], "captain": ["captain", "cap_", "steve"],
                "widow": ["widow", "natasha"], "ironman": ["ironman", "tony"], "hulk": ["hulk", "banner"],
                "thor": ["thor"], "hawkeye": ["hawkeye", "clint"], "kate": ["kate", "bishop"],
                "panther": ["panther", "tchalla"], "jane": ["jane", "foster", "mightythor"],
                "winter": ["winter", "bucky"], "spider": ["spider", "peter"]}


GENERIC_TOKENS = {"costume", "hair", "cloth", "body", "default", "puppet", "ambient", "base", "crowd", "male",
                  "female", "shirt", "cape", "skirt", "simple", "head", "legs", "torso", "version"}


def hero_slot(drm_name: str) -> str:
    """'charactermesh__dbi_katebishop_hawkingbird_costume__...' -> 'dbi_katebishop_hawkingbird_costume'."""
    base = drm_name.replace("/", "\\").split("\\")[-1].lower()
    m = re.match(r"charactermesh__([a-z0-9_]+?)__", base)
    return m.group(1) if m else ""


def hero_tokens(drm_name: str) -> List[str]:
    base = drm_name.replace("/", "\\").split("\\")[-1].lower()
    m = re.match(r"charactermesh__([a-z0-9_]+?)__", base)
    word = m.group(1) if m else base.split(".")[0]
    toks = {t for t in re.split(r"[_\W]+", word) if len(t) >= 4} - GENERIC_TOKENS
    for key, al in HERO_ALIASES.items():
        if any(key in t or t in key for t in toks):
            toks |= set(al)
    return sorted(toks)


class SkeletonResolver:
    def __init__(self, fs: GameFS, catalog: Path = CATALOG):
        self.fs = fs
        self.entries: List[dict] = []
        if catalog.is_file():
            self.entries = json.loads(catalog.read_text())["skeletons"]
        else:
            log.warning("no skeleton catalogue at %s; run `python -m avtool skeletons --rescan`", catalog)
        self._cache: Dict[str, Skeleton] = {}
        self._choice: Dict[Tuple[str, int, int], Tuple[Optional[Skeleton], dict]] = {}

    # -- loading -------------------------------------------------------------
    def load(self, entry: dict) -> Optional[Skeleton]:
        key = entry["content"]
        if key in self._cache:
            return self._cache[key]
        for src in entry["sources"]:
            s = next((x for x in self.fs.sets.values() if x.label == src["set"]), None)
            if s is None:
                continue
            h = int(src["drm_hash"], 16)
            rows = [r for r in s.rows_for_hash(h) if int(s.records["sub_part"][r]) & 0x3F == SUB_MAIN]
            if not rows:
                continue
            e = Entry(s, rows[0], h, src["drm"], not src["drm"].startswith("__"), SUB_MAIN,
                      int(s.records["size"][rows[0]]))
            try:
                m = Manifest.parse(self.fs.read_entry(e))
                r = next(r for r in self.fs.resources(m)
                         if r.ident.res_type == DTP and r.ident.res_id == src["res_id"])
                sk = parse_skeleton(src["res_id"], self.fs.read_resource(r), r.ident.ref_size,
                                    f"{src['drm']} ({src['set']})")
            except Exception as x:  # try the next copy
                log.debug("skeleton %s from %s: %s", src["res_id"], src["drm"], x)
                continue
            self._cache[key] = sk
            return sk
        return None

    # -- choosing --------------------------------------------------------------
    def for_model(self, nesh, drm_name: str) -> Tuple[Optional[Skeleton], dict]:
        n_model = len(nesh.bone_ids)
        used = [int(x) for m in nesh.meshes for x in m.bone_palette]
        need = (max(used) + 1) if used else 0
        key = (drm_name, n_model, need)
        if key in self._choice:
            return self._choice[key]
        if need == 0:
            return None, {"reason": "mesh is not skinned"}
        toks = hero_tokens(drm_name)

        slot = hero_slot(drm_name)

        def own_drm(e):     # the mesh's hero slot IS a DRM (dbi_ costume, puppet base) holding its rig
            return bool(slot) and any(s["drm"].lower().endswith("\\" + slot + ".drm") for s in e["sources"])

        def named_match(e):
            return own_drm(e) or any(t in s["drm"].lower() for s in e["sources"] for t in toks)

        # Candidates: skeletons that cover the mesh, plus slightly smaller ones (outfits can add
        # runtime bones the catalogued skeleton lacks; those become placeholder joints).
        cands = [e for e in self.entries if e["bones"] >= 0.8 * need or (named_match(e) and e["bones"] >= 0.5 * need)]
        cands.sort(key=lambda e: (not own_drm(e), not named_match(e), e["bones"] < need, e["bones"] != n_model,
                                  abs(e["bones"] - n_model)))
        best, best_info, best_score = None, {"reason": "no catalogued skeleton is close in size"}, None
        t0 = time.time()
        seen_gids = set()
        checked = 0
        evaluated = []
        for e in cands:
            if checked >= MAX_FIT_CANDIDATES:
                break
            if e["gid_hash"] in seen_gids and e["bones"] == (best.n if best else -1):
                continue                                # same bone set as one already tried
            sk = self.load(e)
            if sk is None:
                continue
            checked += 1
            seen_gids.add(e["gid_hash"])
            fit = vertex_fit(sk, nesh)
            med = fit["median_cm"] if fit["median_cm"] is not None else 1e9
            # Fit dominates; runtime-only bones (cloth/hair dynamics) cost a little; the hero's own
            # rig (by name) is preferred because a foreign rig orders its bones differently.
            score = (med + 60.0 * fit["weight_on_missing_bones"] + (0 if named_match(e) else 10)
                     - (5 if own_drm(e) else 0))
            info = {"skeleton_res_id": sk.res_id, "bones": sk.n, "model_bones": n_model, "used_bones": need,
                    "source": sk.source, "hero_name_match": named_match(e), "fit": fit,
                    "placeholder_bones": max(0, n_model - sk.n), "score": round(score, 2)}
            evaluated.append((score, named_match(e), med, sk, info))
            if best_score is None or score < best_score:
                best, best_info, best_score = sk, info, score
            if sk.n == n_model and named_match(e) and med < 20 and fit["weight_on_missing_bones"] == 0:
                break                                   # exact count + right hero + good fit: done
        # The hero's own rig wins whenever one fits reasonably: a foreign rig can fit the
        # vertices about as well while ordering (and naming) its bones differently.
        own = [x for x in evaluated if x[1] and x[2] < 25]
        if own:
            _, _, _, best, best_info = min(own, key=lambda x: x[0])
        if best is not None:
            best_info["candidates_checked"] = checked
            best_info["seconds"] = round(time.time() - t0, 2)
            if best_info["fit"]["median_cm"] is not None and best_info["fit"]["median_cm"] > 40:
                log.warning("%s: best skeleton fits poorly (median %.0f cm)", drm_name, best_info["fit"]["median_cm"])
        self._choice[key] = (best, best_info)
        return best, best_info

    # -- catalogue rebuild ------------------------------------------------------
    @staticmethod
    def rescan(fs: GameFS, out: Optional[Path] = None, progress: Optional[Callable[[int, int, str], None]] = None) -> int:
        out = out or (_paths.writable_data_file("skeleton_catalog.json") if _paths.FROZEN else CATALOG)
        import hashlib
        found: Dict[int, dict] = {}
        sets = [s for s in fs.search_order() if not s.label.startswith("_mod")]
        total = sum(len(s.records) for s in sets)
        done = 0
        for s in sets:
            for e in fs.entries(s, include_locales=False):
                done += 1
                if progress and done % 5000 == 0:
                    progress(done, total, s.label)
                if (e.named and not e.name.lower().endswith(".drm")) or e.size > 4 << 20:
                    continue
                try:
                    data = fs.read_entry(e)
                    if not Manifest.looks_like(data):
                        continue
                    m = Manifest.parse(data)
                except Exception:
                    continue
                for r in fs.resources(m):
                    i = r.ident
                    if i.res_type == DTP and i.sub_type == SKELETON_DTP_SUBTYPE and i.res_id not in found:
                        try:
                            sk = parse_skeleton(i.res_id, fs.read_resource(r), i.ref_size)
                        except Exception:
                            continue
                        content = hashlib.sha1(sk.world.astype("<f4").tobytes() + sk.global_ids.astype("<i4").tobytes()).hexdigest()[:12]
                        found[i.res_id] = {"content": content, "bones": sk.n, "flags": sk.flags,
                                           "gid_hash": hashlib.sha1(sk.global_ids.astype("<i4").tobytes()).hexdigest()[:12],
                                           "height_cm": round(float(sk.positions[:, 2].max()), 1) if sk.n else 0,
                                           "src": {"res_id": i.res_id, "set": s.label, "drm_hash": f"{e.hash:016X}", "drm": e.name}}
        groups: Dict[str, dict] = {}
        for v in found.values():
            g = groups.setdefault(v["content"], {k: v[k] for k in ("content", "bones", "flags", "gid_hash", "height_cm")}
                                  | {"sources": [], "copies": 0})
            g["copies"] += 1
            if len(g["sources"]) < 6:
                g["sources"].append(v["src"])
        entries = sorted(groups.values(), key=lambda e: -e["bones"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"version": 1, "generated": time.strftime("%Y-%m-%d"), "skeletons": entries},
                                  separators=(",", ":")))
        return len(entries)


GLOBAL_HEROES = ("ironman", "thor", "captain_america", "black_widow", "kamala_khan", "hulk",
                 "hawkeye", "kate_bishop", "black_panther", "jane_foster", "winter_soldier")


def _reference_body(fs: GameFS, hero: str) -> Optional[str]:
    """A named body mesh DRM for a hero, e.g. charactermesh__thor__default__body__body__default."""
    pre = f"pcx64-w\\charactermesh__{hero}__"
    names = sorted(n for n in fs.names.names.values() if n.lower().startswith(pre) and "__body__body__" in n.lower())
    names.sort(key=lambda n: (not n.lower().endswith("__default.drm"), len(n)))
    return names[0] if names else None


def global_skeleton(resolver: SkeletonResolver, heroes=GLOBAL_HEROES):
    """Union of the skeletons the heroes' body meshes use, keyed by global bone id.

    The first hero (in ``heroes`` order) that defines an id supplies its bind pose and parent,
    so the core comes from Iron Man's (male) rig.  Returns (Skeleton, provenance per bone)."""
    from ..formats.model import is_model_header, load_model
    fs = resolver.fs
    gids, world, parents_gid, prov = [], [], [], []
    seen = {}
    for hero in heroes:
        name = _reference_body(fs, hero)
        e = fs.resolve(name) if name else None
        if e is None:
            log.info("global skeleton: no named body mesh for %s", hero)
            continue
        try:
            assets = fs.assets(fs.manifest(e), e.name)
            sib = {(x.res_type, x.res_id): x for x in assets}
            hdr = next(x for x in assets if x.res_type == 12 and is_model_header(x))
            sk, info = resolver.for_model(load_model(hdr, sib).nesh, e.name)
        except Exception as x:
            log.warning("global skeleton: %s: %s", hero, x)
            continue
        if sk is None:
            continue
        log.info("global skeleton: %s -> %s (%d bones)", hero, sk.source, sk.n)
        for i in range(sk.n):
            g = int(sk.global_ids[i])
            if g < 0 or g in seen:
                continue
            p = int(sk.parents[i])
            seen[g] = len(gids)
            gids.append(g); world.append(sk.world[i])
            parents_gid.append(int(sk.global_ids[p]) if p >= 0 else -1)
            prov.append(hero)
    n = len(gids)
    parents = np.array([seen.get(pg, -1) for pg in parents_gid], np.int64)
    # parents must precede children: order by depth
    depth = np.zeros(n, np.int64)
    for i in range(n):
        p, d = parents[i], 0
        while p >= 0 and d < 512:
            p, d = parents[p], d + 1
        depth[i] = d
    order = np.argsort(depth, kind="stable")
    remap = {int(o): k for k, o in enumerate(order)}
    W = np.array(world)[order]
    P = np.array([remap[int(parents[o])] if parents[o] >= 0 else -1 for o in order])
    G = np.array(gids)[order]
    local = np.array([W[k, 3, :3] - (W[P[k], 3, :3] if P[k] >= 0 else 0) for k in range(n)])
    sk = Skeleton(-1, W, local, P, G, 0, "global (union of hero base skeletons by global bone id)")
    return sk, [prov[int(o)] for o in order]
