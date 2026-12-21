"""Mod Workshop: build mod packages without editing mod.json by hand.

    python -m avtool.gui.modder [game_dir] [mod_folder]

Left: the ASSETS this mod includes --
  Models     an outfit's model, replaced by one glTF (its objects are the submeshes; shape keys
             make an animated face; number prefixes on object names set the order)
  Materials  new materials (a copy of a game material) and edits of existing ones
  Textures   new textures and replacements of existing ones
Right: the editor of the selected asset.  Changed materials/textures always get new ids and only
the outfit they belong to is repointed, so nothing else in the game changes.

Texture slots show the shader's own register name and a role name; parameters are the material's
float4 values by position (cN.xyzw -- the game stores no names for them), with the role traced
from the shader.  Everything is saved to the mod folder's mod.json (avtool pack format).
"""
from __future__ import annotations

import json
import re
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSettings, QSize, Qt, QThreadPool
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QListView, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton, QSplitter, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .workers import QtLogBridge, Worker
from .viewport3d import CharacterPreviewPanel
from ..core.paths import find_game_dir
from ..formats.model import Nesh
import numpy as np

log = logging.getLogger("avtool.gui.modder")
DEFAULT_GAME = str(find_game_dir() or "")
KEEP = "(keep)"


def pil_to_pixmap(img) -> QPixmap:
    img = img.convert("RGBA")
    q = QImage(img.tobytes("raw", "RGBA"), img.width, img.height, QImage.Format_RGBA8888)
    return QPixmap.fromImage(q.copy())


def ro(text) -> QTableWidgetItem:
    it = QTableWidgetItem("" if text is None else str(text))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def short(drm: str) -> str:
    n = drm.split("\\")[-1].replace(".drm", "")
    return n[len("charactermesh__"):] if n.startswith("charactermesh__") else n


# =============================================================================== shader presets
PRESET_MATERIALS = [
    {
        "label": "PBR Standard (Superhero Suit / Cloth)",
        "id": 4073970,
        "drm": "pcx64-w\\charactermesh__spiderman__laundry_day_03__body__body__default.drm",
        "description": "Clean standard PBR shader. Uses Diffuse (BC1_SRGB), Normal (BC5), and Surface/Roughness (BC4) slots. Ideal for general suit meshes, cloth, and gear."
    },
    {
        "label": "Iron Man Metallic Armor (Flake / Anisotropic)",
        "id": 2331154,
        "drm": "pcx64-w\\charactermesh__ironman__markiviconic__body__body__default.drm",
        "description": "Procedural specular flake and metallic plate shader. Multipliers at cb3+0x50 control metallic flake reflectivity. Perfect for high-tech armors, metallic finishes, and robotic surfaces."
    },
    {
        "label": "Skin / Face (Subsurface Scattering)",
        "id": 2664202,
        "drm": "pcx64-w\\charactermesh__tony_stark__default__body__body__default.drm",
        "description": "Multi-layer subsurface skin shader. Uses dual base color/normal/surface layers plus scatter curvature masks. Constant buffers control epidermal and subdermal scattering tint."
    },
    {
        "label": "Captain America Cel-Shade (Comic Toon)",
        "id": 3903172,
        "drm": "pcx64-w\\charactermesh__captain_america__celshade_o26__body__body__default.drm",
        "description": "Stylized comic cel-shader. Features stepped lighting toon ramp texture (R8) with diffuse and shadow tone maps. Used for cell-shaded comic styles."
    },
    {
        "label": "Captain America Cel-Outline (Ink Hull)",
        "id": 4007605,
        "drm": "pcx64-w\\charactermesh__captain_america__celshade_o26__body__body__default.drm",
        "description": "Unlit inverted hull outline shader. Pairs with Cel-Shade for drawn black comic ink borders. Renders unlit base color with inverted normal silhouette expansion."
    },
    {
        "label": "Glass / Sunglasses / Visor (Transparent Transmission)",
        "id": 3895059,
        "drm": "pcx64-w\\charactermesh__dbi_captain_sunglasses__sunglasses_on__body__body__default.drm",
        "description": "Alpha blended glass transmission shader. Opacity / transmission controlled by cb3+0x00.w (default 0.35); reflection/specular tint controlled by cb3+0x30."
    },
    {
        "label": "Fabric Micro-Weave (Multi-Detail & Mask Arrays)",
        "id": 4073841,
        "drm": "pcx64-w\\charactermesh__spiderman__classic_01__body__body__default.drm",
        "description": "Multi-layer fabric shader. Blends micro-weave textures, tiling normals, and composite material masks for hyper-detailed superhero fabrics."
    },
    {
        "label": "Solid Opaque / Prop (Rigid Metallic/Plastic)",
        "id": 2259814,
        "drm": "pcx64-w\\charactermesh__black_widow__default__body__body__default.drm",
        "description": "Standard rigid opaque PBR prop shader with NO subsurface scattering. Uses Base Color (BC1), Normal (BC5), and Surface/Roughness (BC1) maps. Ideal for weapons, accessories, holsters, armor plates, and rigid props."
    }
]


# =============================================================================== dialogs
class TexturePicker(QDialog):
    """Pick an existing texture, one of the mod's new/replaced textures, or make a new one
    from an image with live full-resolution preview and properties.
    """

    def __init__(self, w: "ModWorkshop", drm: str, current: Optional[int], new_names: List[str],
                 allow_new: bool = True, title: str = "Choose texture"):
        super().__init__(w)
        self.setWindowTitle(title)
        self.resize(960, 620)
        self.w, self.drm, self.current = w, drm, current
        self.choice = None
        self._pix: Dict[object, QPixmap] = {}
        self._items: Dict[object, QListWidgetItem] = {}
        self._info: Dict[object, dict] = {}

        v = QVBoxLayout(self)

        # Top Filter Bar & New Texture Button
        top = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("filter: id, name, format, or resolution (e.g. BC1, 2048, 4096, diffuse)")
        self.filter.textChanged.connect(self._apply)
        top.addWidget(self.filter, 1)
        if allow_new:
            b = QPushButton("New texture from image...")
            b.clicked.connect(self._new_from_image)
            top.addWidget(b)
        v.addLayout(top)

        # Split Layout: Left List, Right Large Preview & Details
        body = QHBoxLayout()
        self.list = QListWidget()
        self.list.setIconSize(QSize(64, 64))
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.currentItemChanged.connect(lambda cur, _p: self._show_preview(cur))
        self.list.itemDoubleClicked.connect(lambda it: self._pick(it))
        body.addWidget(self.list, 1)

        # Right Preview & Details Panel
        side = QVBoxLayout()
        side.setSpacing(6)
        side.setContentsMargins(8, 0, 0, 0)

        f_bold = QFont()
        f_bold.setBold(True)
        lbl_head = QLabel("Texture Preview & Details")
        lbl_head.setFont(f_bold)
        side.addWidget(lbl_head)

        self.preview_box = QLabel("Select a texture")
        self.preview_box.setAlignment(Qt.AlignCenter)
        self.preview_box.setFixedSize(280, 280)
        self.preview_box.setStyleSheet("background-color: #16181d; border: 1px solid #333945; border-radius: 4px;")
        self.preview_box.setWordWrap(True)
        side.addWidget(self.preview_box)

        self.prop_name = QLabel("Name / ID: -")
        self.prop_name.setWordWrap(True)
        self.prop_name.setFont(f_bold)
        side.addWidget(self.prop_name)

        self.prop_fmt = QLabel("Format: -")
        side.addWidget(self.prop_fmt)

        self.prop_size = QLabel("Resolution: -")
        side.addWidget(self.prop_size)

        self.prop_source = QLabel("Source / File: -")
        self.prop_source.setWordWrap(True)
        self.prop_source.setStyleSheet("color: #8c94a0;")
        side.addWidget(self.prop_source)

        side.addStretch(1)
        body.addLayout(side)
        v.addLayout(body, 1)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(lambda: self._pick(self.list.currentItem()))
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

        self._populate(new_names)

    def _populate(self, new_names: List[str]):
        t = self.w.tspec(self.drm)
        f_custom = QFont()
        f_custom.setBold(True)

        # 1. New custom textures defined in this mod
        custom_textures = t.get("new_textures", [])
        seen_names = set()
        for nt in custom_textures:
            nm = nt.get("name")
            if not nm:
                continue
            seen_names.add(nm)
            fpath = nt.get("file", "")
            p = self.w.abs_path(fpath)
            dim_str = ""
            pm = None
            if p and p.is_file():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    dim_str = f"{pm.width()}x{pm.height()}"
                    self._pix[nm] = pm

            it = QListWidgetItem(f"[Custom Texture] {nm}   ({dim_str or 'image'})   file: {Path(fpath).name}")
            it.setData(Qt.UserRole, nm)
            it.setFont(f_custom)
            it.setForeground(QBrush(QColor(60, 210, 225)))
            if pm and not pm.isNull():
                it.setIcon(QIcon(pm.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            self.list.addItem(it)
            self._items[nm] = it
            self._info[nm] = {
                "name": f"Custom Texture '{nm}'",
                "format": "Imported Image (PNG/TGA/DDS)",
                "size": dim_str or "Pending build encoding",
                "source": str(p) if p else fpath
            }

        # Any extra new_names passed that weren't in custom_textures
        for nm in new_names:
            if nm not in seen_names:
                it = QListWidgetItem(f"[Custom Texture] {nm}")
                it.setData(Qt.UserRole, nm)
                it.setFont(f_custom)
                it.setForeground(QBrush(QColor(60, 210, 225)))
                self.list.addItem(it)
                self._items[nm] = it
                self._info[nm] = {"name": f"Custom Texture '{nm}'", "format": "New texture", "size": "-", "source": "Mod spec"}

        # 2. Replaced textures in this mod
        for rt in t.get("replace", []):
            if rt.get("type") == "texture":
                rid = int(rt["id"])
                fpath = rt.get("file", "")
                p = self.w.abs_path(fpath)
                pm = None
                dim_str = ""
                if p and p.is_file():
                    pm = QPixmap(str(p))
                    if not pm.isNull():
                        dim_str = f"{pm.width()}x{pm.height()}"
                        self._pix[rid] = pm

                it = QListWidgetItem(f"[Replaced Texture] {rid}   ({dim_str or 'custom'})   file: {Path(fpath).name}")
                it.setData(Qt.UserRole, rid)
                it.setFont(f_custom)
                it.setForeground(QBrush(QColor(100, 220, 140)))
                if pm and not pm.isNull():
                    it.setIcon(QIcon(pm.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
                self.list.addItem(it)
                self._items[rid] = it
                self._info[rid] = {
                    "name": f"Replaced Texture {rid}",
                    "format": "Custom Replacement Image",
                    "size": dim_str or "Encoded on build",
                    "source": str(p) if p else fpath
                }

        # 3. Game textures from outfit
        o = self.w.outfits.get(self.drm)
        tex = o.textures if o else {}
        for tid, info in sorted(tex.items()):
            if tid in self._items:
                continue
            fmt = info.get("format", "")
            sz = info.get("size", "")
            it = QListWidgetItem(f"Texture {tid}   {fmt}   {sz}")
            it.setData(Qt.UserRole, tid)
            if tid == self.current:
                it.setBackground(QBrush(QColor(50, 75, 120)))
                f_cur = QFont()
                f_cur.setBold(True)
                it.setFont(f_cur)
            self.list.addItem(it)
            self._items[tid] = it
            self._info[tid] = {
                "name": f"Texture {tid}",
                "format": fmt or "Game texture",
                "size": sz or "-",
                "source": info.get("drm", self.drm)
            }

        # Request thumbnails for game textures
        self.w.load_thumbs(self.drm, list(tex), self._thumb)

        if self.list.count():
            # If current texture is in list, select it
            cur_item = self._items.get(self.current)
            if cur_item:
                self.list.setCurrentItem(cur_item)
            else:
                self.list.setCurrentRow(0)

    def _thumb(self, tid, pix):
        it = self._items.get(tid)
        if it is not None and pix is not None and not pix.isNull():
            self._pix[tid] = pix
            it.setIcon(QIcon(pix.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
            # If currently selected item is this texture, update preview
            cur = self.list.currentItem()
            if cur is not None and cur.data(Qt.UserRole) == tid:
                self._show_preview(cur)

    def _show_preview(self, it):
        if it is None:
            self.preview_box.setPixmap(QPixmap())
            self.preview_box.setText("Select a texture")
            self.prop_name.setText("Name / ID: -")
            self.prop_fmt.setText("Format: -")
            self.prop_size.setText("Resolution: -")
            self.prop_source.setText("Source / File: -")
            return

        key = it.data(Qt.UserRole)
        info = self._info.get(key, {})
        self.prop_name.setText(f"Name / ID: {info.get('name', key)}")
        self.prop_fmt.setText(f"Format: {info.get('format', '-')}")
        self.prop_size.setText(f"Resolution: {info.get('size', '-')}")
        self.prop_source.setText(f"Source / File: {info.get('source', '-')}")

        pix = self._pix.get(key)
        if pix is not None and not pix.isNull():
            self.preview_box.setPixmap(pix.scaled(280, 280, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.preview_box.setText("")
        else:
            self.preview_box.setPixmap(QPixmap())
            self.preview_box.setText("Loading preview..." if isinstance(key, int) else "No image preview available")

    def _apply(self, text):
        t = text.strip().lower()
        for i in range(self.list.count()):
            it = self.list.item(i)
            key = it.data(Qt.UserRole)
            info = self._info.get(key, {})
            searchable = f"{it.text()} {info.get('name', '')} {info.get('format', '')} {info.get('size', '')} {info.get('source', '')}".lower()
            it.setHidden(bool(t) and t not in searchable)

    def _pick(self, it):
        if it is None:
            return
        self.choice = it.data(Qt.UserRole)
        self.accept()

    def _new_from_image(self):
        f, _ = QFileDialog.getOpenFileName(self, "Image for the new texture", str(self.w.mod_dir or ""),
                                           "Images (*.png *.tga *.jpg *.jpeg *.dds)")
        if not f:
            return
        name, ok = QInputDialog.getText(self, "New texture", "Name for the new texture:", text=Path(f).stem.lower())
        if not ok or not name:
            return
        like_id = int(self.current) if self.current is not None else 0
        self.w.add_new_texture(self.drm, {"name": name, "file": self.w.rel(f), "like": like_id})
        self.choice = name
        self.accept()


class _TextListModel(QAbstractListModel):
    """Flat text list for a QListView: huge lists (every DRM name) never become widget items.

    Filtering happens here, over a precomputed lower-case copy, because a QSortFilterProxyModel
    asks the Python model about every row and takes seconds on the game's ~400k DRM names."""
    def __init__(self, rows: List[str], bold: List[str] = (), parent=None):
        super().__init__(parent)
        self._all = rows
        self._rows = rows
        self._bold = set(bold)
        self._font = QFont(); self._font.setBold(True)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        text = self._rows[index.row()]
        if role == Qt.DisplayRole:
            return text
        if role == Qt.FontRole and text in self._bold:
            return self._font
        return None

    def set_filter(self, text: str):
        t = text.strip()
        if not t:
            rows = self._all
        else:
            rx = re.compile(re.escape(t), re.IGNORECASE)
            rows = [r for r in self._all if rx.search(r)]
        if rows is self._rows:
            return
        self.beginResetModel(); self._rows = rows; self.endResetModel()


def pick_from_list(parent, title: str, label: str, items: List[str], first: List[str] = ()) -> Optional[str]:
    dlg = QDialog(parent); dlg.setWindowTitle(title); dlg.resize(720, 520)
    v = QVBoxLayout(dlg); v.addWidget(QLabel(label))
    flt = QLineEdit(); flt.setPlaceholderText("filter"); v.addWidget(flt)
    head = list(first)
    seen = set(head)
    rows = head + [x for x in items if x not in seen]
    model = _TextListModel(rows, head, dlg)
    view = QListView(); view.setUniformItemSizes(True); view.setLayoutMode(QListView.Batched)
    view.setModel(model)
    v.addWidget(view, 1)

    def apply_filter(text):
        model.set_filter(text)
        if model.rowCount():
            view.setCurrentIndex(model.index(0, 0))

    flt.textChanged.connect(apply_filter)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); v.addWidget(bb)
    dlg.choice = None

    def pick():
        idx = view.currentIndex()
        if not idx.isValid() and model.rowCount():
            idx = model.index(0, 0)
        if idx.isValid():
            dlg.choice = idx.data()
            dlg.accept()

    bb.accepted.connect(pick); bb.rejected.connect(dlg.reject)
    view.doubleClicked.connect(lambda _: pick())
    if model.rowCount():
        view.setCurrentIndex(model.index(0, 0))
    return dlg.choice if dlg.exec() else None


def base_color_texture(infos) -> Optional[int]:
    """Texture id of the material's base-color slot (shader-traced role), or its nearest color slot."""
    if not infos:
        return None
    passes = sorted(infos, key=lambda p: (len(p.slots), len(p.params)), reverse=True)
    for role in ("base_color", "color", "secondary", "wear_color"):
        for pi in passes:
            for s in sorted(pi.slots, key=lambda s: s.slot):
                if s.role == role and isinstance(s.texture_id, int):
                    return s.texture_id
    return None


class MaterialPicker(QDialog):
    """Pick a material; each row previews the material's base-color texture."""

    def __init__(self, w: "ModWorkshop", o, drm: str, title: str, items: List[str], other: str = "",
                 show_presets: bool = True):
        super().__init__(w)
        self.setWindowTitle(title)
        self.resize(880, 580)
        self.w, self.drm, self.choice = w, drm, None
        self._pix: Dict[int, QPixmap] = {}
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Select a Material (Curated Shader Presets first, then outfit slots):"))
        flt = QLineEdit(); flt.setPlaceholderText("filter: preset name, id, slot or outfit")
        v.addWidget(flt)
        body = QHBoxLayout()
        self.list = QListWidget(); self.list.setIconSize(QSize(64, 64))
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        body.addWidget(self.list, 1)
        side = QVBoxLayout()
        side.addWidget(QLabel("Base color / Details"))
        self.preview = QLabel("select a material")
        self.preview.setAlignment(Qt.AlignCenter); self.preview.setFixedSize(256, 256)
        self.preview.setWordWrap(True)
        side.addWidget(self.preview)
        self.desc_label = QLabel("")
        self.desc_label.setWordWrap(True)
        self.desc_label.setFixedWidth(256)
        side.addWidget(self.desc_label)
        side.addStretch(1)
        body.addLayout(side)
        v.addLayout(body, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); v.addWidget(bb)
        self._items: Dict[int, QListWidgetItem] = {}
        self._desc: Dict[int, str] = {}
        preset_font = QFont(); preset_font.setBold(True)
        if show_presets:
            for p in PRESET_MATERIALS:
                pid = p["id"]
                ptext = f"[Preset] {p['label']}   (id {pid})"
                it = QListWidgetItem(ptext)
                it.setData(Qt.UserRole, pid)
                it.setFont(preset_font)
                it.setForeground(QBrush(QColor(80, 180, 240)))
                self._items[pid] = it
                self._desc[pid] = p["description"]
                self.list.addItem(it)
        if other:
            it = QListWidgetItem(other); it.setData(Qt.UserRole, other); self.list.addItem(it)
        for text in items:
            mid = int(text.split()[0])
            if mid not in self._items:
                it = QListWidgetItem(text); it.setData(Qt.UserRole, mid)
                self._items[mid] = it
                self.list.addItem(it)
        flt.textChanged.connect(self._filter)
        self.list.currentItemChanged.connect(lambda cur, _p: self._show(cur))
        self.list.itemDoubleClicked.connect(lambda _: self._accept())
        bb.accepted.connect(self._accept); bb.rejected.connect(self.reject)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._load_previews()

    def _filter(self, text):
        t = text.strip().lower()
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())

    def _accept(self):
        it = self.list.currentItem()
        if it is None:
            return
        self.choice = it.data(Qt.UserRole)
        self.accept()

    def _show(self, it):
        mid = it.data(Qt.UserRole) if it is not None else None
        desc = self._desc.get(mid, "")
        self.desc_label.setText(desc)
        pix = self._pix.get(mid) if isinstance(mid, int) else None
        if pix is None:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("no base-color preview" if isinstance(mid, int) else "select a material")
        else:
            self.preview.setPixmap(pix.scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _load_previews(self):
        ids = list(self._items)
        if not ids:
            return
        drms = self.w.search_drms(self.drm)
        # Also include DRM paths of preset materials so their previews load immediately
        preset_drms = [p["drm"] for p in PRESET_MATERIALS if p.get("drm")]
        for pd in preset_drms:
            if pd not in drms:
                drms.append(pd)

        def work(worker=None):
            out = {}
            for mid in ids:
                try:
                    _mat, infos, _d = self.w.ws.material(drms, mid)
                    tid = base_color_texture(infos)
                    out[mid] = self.w.ws.thumbnail(drms, tid, 192) if tid is not None else None
                except Exception:
                    out[mid] = None
            return out

        def done(res):
            for mid, img in res.items():
                if img is None:
                    continue
                pix = pil_to_pixmap(img)
                self._pix[mid] = pix
                it = self._items.get(mid)
                if it is not None:
                    it.setIcon(QIcon(pix))
            self._show(self.list.currentItem())

        self.w.run(work, on_result=done)


def _type_id(t) -> int:
    """A resource type from mod.json (int, numeric string or a name like "sound")."""
    from ..modding.packager import TYPES
    if isinstance(t, int):
        return t
    s = str(t or "").strip().lower()
    return int(s) if s.isdigit() else TYPES.get(s, 0)


def _type_label(t) -> str:
    from ..archive.drm import RES_TYPES
    rt = _type_id(t)
    return RES_TYPES.get(rt, f"type {rt}").lower() if rt else str(t)


def file_replace_dialog(parent, fs, drms):
    """Pick what to replace: a resource (type/id) inside a DRM, or a whole game file (a record such
    as a .mul voice line, which has no manifest), and the file on disk that replaces it."""
    from ..modding.packager import TYPES
    from ..archive.drm import RES_TYPES
    from ..formats import fsb5
    dlg = QDialog(parent)
    dlg.setWindowTitle("Replace a game file")
    dlg.resize(780, 580)
    dlg.value = None
    v = QVBoxLayout(dlg)
    tabs = QTabWidget(); v.addWidget(tabs, 1)

    # ---- a resource inside a DRM
    rw = QWidget(); rf = QFormLayout(rw)
    drm = QComboBox(); drm.setEditable(True); drm.addItems(drms or [])
    if drm.count():
        drm.setCurrentIndex(0)
    rf.addRow("DRM (outfit, stream layer, ...)", drm)
    types = QComboBox()
    names = ["Animation", "Sound"] + [RES_TYPES[k].replace(" ", "").title() for k in (7, 8, 9, 10, 11, 12, 13)]
    types.addItems(names + ["All types"])
    rf.addRow("Resource type", types)
    lst = QListWidget(); lst.setAlternatingRowColors(True); rf.addRow(lst)
    rinfo = QLabel(""); rinfo.setWordWrap(True); rf.addRow("", rinfo)
    tabs.addTab(rw, "A resource in a DRM")

    # ---- a whole game file or DRM
    fw = QWidget(); ff = QFormLayout(fw)
    path = QLineEdit()
    path.setPlaceholderText(r"pcx64-w\Audio\Streams\vo\...\line.mul or pcx64-w\...\asset.drm")
    ff.addRow("Game file or DRM path", path)
    finfo = QLabel(""); finfo.setWordWrap(True); ff.addRow("", finfo)
    tabs.addTab(fw, "A whole game file or DRM")

    row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
    fe = QLineEdit(); h.addWidget(fe)
    b = QPushButton("..."); b.setMaximumWidth(32); h.addWidget(b)
    v.addWidget(QLabel("Your file (as the game will see it)")); v.addWidget(row)
    status = QLabel(""); status.setWordWrap(True); v.addWidget(status)
    boxes = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); v.addWidget(boxes)

    def cur_type():
        tn = types.currentText()
        return None if tn == "All types" else TYPES.get(tn.lower())

    def load_res():
        lst.clear(); rinfo.setText("")
        name = drm.currentText().strip()
        if not name or fs is None:
            return
        try:
            from ..modding import api
            e = api.active_entry(fs, name)
            m = fs.manifest(e)
        except Exception as ex:
            rinfo.setText(f"cannot read that DRM: {ex}")
            return
        want = cur_type(); counts = {}
        for a in fs.assets(m, e.name):
            counts[a.res_type] = counts.get(a.res_type, 0) + 1
            if want is not None and a.res_type != want:
                continue
            skel = a.res_type == 7 and a.parts and a.parts[0].sub_type == 105
            it = QListWidgetItem(f"{'Skeleton (DTP)' if skel else a.type_name} {a.res_id}   ({a.size:,} bytes)")
            it.setData(Qt.UserRole, (a.res_type, a.res_id))
            lst.addItem(it)
        rinfo.setText(f"{e.name}: " + ", ".join(f"{RES_TYPES.get(t, t)} {n}" for t, n in sorted(counts.items())))
        upd()

    def check_path():
        p = path.text().strip()
        if not p:
            finfo.setText(""); return
        e = None
        if fs is not None:
            try:
                e = fs.resolve(p)
            except Exception:
                e = None
        finfo.setText(f"found: {e.name} in set {e.set.label} ({e.size:,} bytes)" if e else
                      "not in the archives -- it is written under this name's hash anyway; check the spelling")

    def upd():
        f = fe.text().strip()
        if not f or not Path(f).is_file():
            status.setText("Choose the file that replaces it."); return
        n = Path(f).stat().st_size
        txt = f"{Path(f).name}: {n:,} bytes"
        it = lst.currentItem()
        if tabs.currentIndex() == 0 and it is not None and it.data(Qt.UserRole)[0] == 6 and n < (8 << 20):
            data = Path(f).read_bytes(); bad = fsb5.validate(data)
            txt += f" -- {bad}" if bad else " -- OK: " + (fsb5.describe(data) or "FSB5 bank")
        status.setText(txt)

    def browse():
        f, _ = QFileDialog.getOpenFileName(dlg, "Replacement file", str(getattr(parent, "mod_dir", "") or ""),
                                           "All files (*)")
        if f:
            fe.setText(f); upd()

    def accept():
        f = fe.text().strip()
        if not f or not Path(f).is_file():
            QMessageBox.warning(dlg, "Replace a game file", "Choose the file that replaces it."); return
        if tabs.currentIndex() == 0:
            name = drm.currentText().strip()
            it = lst.currentItem()
            if not name:
                QMessageBox.warning(dlg, "Replace a game file", "Choose the DRM first."); return
            if it is None:
                QMessageBox.warning(dlg, "Replace a game file", "Pick a resource in the list."); return
            rt, rid = it.data(Qt.UserRole)
            dlg.value = {"kind": "resource", "drm": name, "type": rt, "id": rid, "file": f}
        else:
            p = path.text().strip()
            if not p:
                QMessageBox.warning(dlg, "Replace a game file", "Type the game file path."); return
            is_drm = p.lower().endswith(".drm") or f.lower().endswith(".drm")
            dlg.value = {"kind": "file", "path": p, "file": f, "allow_drm": is_drm}
        dlg.accept()

    b.clicked.connect(browse)
    boxes.accepted.connect(accept); boxes.rejected.connect(dlg.reject)
    drm.currentTextChanged.connect(lambda *_: load_res())
    types.currentTextChanged.connect(lambda *_: load_res())
    lst.itemSelectionChanged.connect(upd)
    tabs.currentChanged.connect(lambda *_: upd())
    path.textChanged.connect(lambda *_: check_path())
    fe.textChanged.connect(lambda *_: upd())
    load_res()
    return dlg


# =============================================================================== main window
class ModWorkshop(QMainWindow):
    def __init__(self, game_dir: str = DEFAULT_GAME, mod_dir: Optional[str] = None, fs=None):
        super().__init__()
        from .. import BUILD
        self.setWindowTitle(f"VISION Mod Workshop  (build {BUILD})")
        self.resize(1180, 720)
        self.game_dir = game_dir
        self.pool = QThreadPool(self); self.pool.setMaxThreadCount(1)     # archive readers share file handles
        self._jobs = []
        self.fs, self.ws = fs, None
        self.mod_dir: Optional[Path] = None
        self.spec: dict = {"name": "", "targets": {}}
        self.outfits: Dict[str, object] = {}
        self.sel: Optional[dict] = None             # {"kind", "drm", "list", "index"}
        self.mat_view = None
        self._thumb_cache: Dict[tuple, Optional[QPixmap]] = {}
        self._tinfo: Dict[str, Dict[int, dict]] = {}
        self._filling = False
        self._src_cache: Dict[tuple, List[str]] = {}
        self._current_3d_drm = None
        self._build_ui()
        self.bridge = QtLogBridge()
        self.bridge.signal.message.connect(lambda t, lv: self.log_line(t))
        logging.getLogger().addHandler(self.bridge)
        def _on_fs_ready(_):
            self.log_line(f"game: {self.game_dir}")
            self.update_3d_preview_for_outfit()
        self.run(self._open_fs, on_result=_on_fs_ready, busy="opening game archives")
        if mod_dir:
            self.open_mod(mod_dir)

    # ------------------------------------------------------------------ plumbing
    def _open_fs(self, worker=None):
        if self.fs is None:
            from ..archive.vfs import GameFS
            self.fs = GameFS(self.game_dir, include_mods=True)
        from ..modding.workspace import Workspace
        self.ws = Workspace(self.fs)
        return True

    def run(self, fn, *args, on_result=None, busy: str = "", **kw):
        w = Worker(fn, *args, **kw)
        if on_result:
            w.signals.result.connect(on_result)
        w.signals.error.connect(lambda e: self.log_line(f"ERROR: {e}"))
        w.signals.finished.connect(lambda: self._jobs.remove(w) if w in self._jobs else None)
        self._jobs.append(w)
        if busy:
            self.log_line(busy + "...")
        self.pool.start(w)
        return w

    def log_line(self, text: str):
        self.log.appendPlainText(text)

    def tspec(self, drm: Optional[str] = None) -> dict:
        drm = drm or (self.sel or {}).get("drm")
        return self.spec["targets"].setdefault(drm, {}) if drm else {}

    def search_drms(self, drm: str) -> List[str]:
        """Where this outfit's materials/textures can come from: the outfit, its "search" list and
        the outfits its glTF files were exported from."""
        t = self.spec["targets"].get(drm, {})
        out = [drm] + list(t.get("search", []))
        md = t.get("model") or {}
        from ..modding.gltf_in import source_drms
        for f in [md.get("glb", "")] + list(md.get("also", [])):
            p = self.abs_path(f)
            if p and p.is_file():
                key = (str(p), p.stat().st_mtime)
                if key not in self._src_cache:
                    self._src_cache[key] = source_drms(p)
                out += self._src_cache[key]
        return list(dict.fromkeys(out))

    def ensure_outfit(self, drm: str, then: Callable = lambda o: None):
        if drm in self.outfits:
            self.update_3d_preview_for_outfit(drm)
            then(self.outfits[drm]); return
        t = self.spec["targets"].get(drm, {})          # looking at an outfit does not make it a target
        srch = self.search_drms(drm)[1:]
        tiger = self.built_tiger()
        replaced = bool(t.get("model"))
        def load(worker=None):
            o = self.ws.outfit_from_build(tiger, drm, srch) if (tiger and replaced) else None
            return o or self.ws.outfit(drm, srch)
        def done(o):
            self.outfits[drm] = o
            src = "the mod's last build" if getattr(o, "from_build", False) else \
                ("the game - build once to see the model from your glTF" if replaced else "the game")
            self.log_line(f"{short(drm)}: model {o.model_data_id} from {src}: {len(o.materials)} material slots, "
                          f"{len(o.parts)} parts, {len(o.textures)} textures available")
            self.update_3d_preview_for_outfit(drm)
            then(o)
        self.run(load, on_result=done, busy=f"reading {short(drm)}")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        tb = self.addToolBar("mod")
        def act(text, fn, tip=""):
            a = QAction(text, self); a.triggered.connect(fn); a.setToolTip(tip or text); tb.addAction(a); return a
        act("New mod...", self.new_mod, "create a mod folder with a mod.json")
        act("Open mod...", self.ask_open_mod, "open a mod folder (its mod.json)")
        act("Save", self.save, "write mod.json")
        tb.addSeparator()
        act("Build", lambda: self.build(False), "build the mod archive into <mod>/build")
        act("Build && Install", lambda: self.build(True), "build and copy it into the game folder")
        act("Share mod...", self.share_mod, "Package into <mod>.avmod.zip ready for sharing / Nexus Mods")
        act("Mod Manager...", self.open_manager, "turn installed mods on/off; merges their outfit info")
        tb.addSeparator()
        self.act_3d = act("3D Preview", self.toggle_3d_preview, "Toggle the live 3D character viewport")
        self.act_3d.setCheckable(True)
        self.act_3d.setChecked(False)            # off by default (performance); the toolbar button turns it on
        tb.addSeparator()
        tb.addWidget(QLabel(" Mod name: "))
        self.name_edit = QLineEdit(); self.name_edit.setMaximumWidth(220)
        self.name_edit.textEdited.connect(lambda t: self.spec.__setitem__("name", t))
        tb.addWidget(self.name_edit)
        self.mod_label = QLabel("  (no mod folder)"); tb.addWidget(self.mod_label)

        split = QSplitter(Qt.Vertical)
        top = QSplitter(Qt.Horizontal)
        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(4, 4, 4, 4)
        left.setMinimumWidth(180)
        lv.addWidget(QLabel("Assets in this mod"))
        self.tree = QTreeWidget(); self.tree.setHeaderLabels(["Asset", "Outfit / Path"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(True)
        self.tree.currentItemChanged.connect(lambda cur, _p: self.select_item(cur))
        lv.addWidget(self.tree)
        for text, fn in (("New outfit...", self.add_new_outfit),
                         ("New weapon...", self.add_new_weapon),
                         ("Create or Replace Asset...", self.add_replace_asset_or_file),
                         ("Remove", self.remove_asset)):
            b = QPushButton(text); b.clicked.connect(fn); lv.addWidget(b)
        top.addWidget(left)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._empty_panel())
        self.stack.addWidget(self._model_panel())
        self.stack.addWidget(self._material_panel())
        self.stack.addWidget(self._texture_panel())
        self.stack.addWidget(self._outfit_panel())
        self.stack.addWidget(self._newoutfit_panel())
        self.stack.addWidget(self._file_panel())
        top.addWidget(self.stack)
        self.char_preview = CharacterPreviewPanel()
        self.char_preview.closeRequested.connect(self.toggle_3d_preview)
        top.addWidget(self.char_preview)
        self.char_preview.hide()
        top.setCollapsible(0, False)
        top.setCollapsible(1, False)
        top.setCollapsible(2, True)
        top.setStretchFactor(0, 0)
        top.setStretchFactor(1, 1)
        top.setStretchFactor(2, 1)
        top.setSizes([240, 480, 420])
        split.addWidget(top)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(5000)
        split.addWidget(self.log)
        split.setSizes([540, 160])
        self.setCentralWidget(split)

    def toggle_3d_preview(self):
        vis = self.char_preview.isHidden()
        self.char_preview.setVisible(vis)
        if hasattr(self, "act_3d"):
            self.act_3d.setChecked(vis)
        if vis:
            self.update_3d_preview_for_outfit()

    def update_3d_preview_for_outfit(self, drm: Optional[str] = None):
        if not hasattr(self, "char_preview") or self.char_preview.isHidden():
            return

        # 1. Resolve target DRM
        if not drm:
            if self.sel and self.sel.get("drm"):
                drm = self.sel.get("drm")
            # If selected outfit target has no model or if previewing a new outfit, find the target with the model
            if not drm or (drm in self.spec.get("targets", {}) and not self.spec["targets"][drm].get("model")):
                for td, tv in self.spec.get("targets", {}).items():
                    if tv.get("model"):
                        drm = td
                        break
            if not drm and self.sel and self.sel.get("kind") == "newoutfit":
                no = self.cur_new_outfit()
                if no:
                    drm = self.new_outfit_mesh(no)
                    if not drm:
                        key = no.get("key", "")
                        for td in self.spec.get("targets", {}):
                            if key and key in td:
                                drm = td
                                break
        if not drm:
            targets = list(self.spec.get("targets", {}).keys())
            if targets:
                # Prefer target that has a model replacement
                drm = next((td for td in targets if self.spec["targets"][td].get("model")), targets[0])

        if not drm:
            return

        t = self.tspec(drm)
        new_mats = {x["name"]: x for x in t.get("new_materials", [])}
        edit_mats = t.get("edit_materials", {})

        # 2. Check for glTF / GLB model replacement
        glb_spec = (t.get("model") or {}).get("glb")
        if glb_spec:
            p = self.abs_path(glb_spec)
            if p and p.is_file():
                current_src = f"glb:{p}"
                if getattr(self, "_current_3d_src", None) != current_src:
                    self.char_preview.set_gltf(p, t.get("model"), short(drm))
                    self._current_3d_src = current_src
                    self._current_3d_drm = drm
                    self._load_components(drm)
            else:
                log.warning("Specified glTF model not found: %s", glb_spec)
        else:
            # 3. Vanilla game character model from NESH
            current_src = f"drm:{drm}"
            o = self.outfits.get(drm)
            if o and getattr(o, "model_data_id", None):
                if getattr(self, "_current_3d_src", None) != current_src:
                    try:
                        search = [drm] + list(self.search_drms(drm))
                        a, _ = self.ws.find(search, 12, o.model_data_id)
                        if a and a.parts:
                            nesh = Nesh.parse(a.parts[0].load())
                            self.char_preview.set_character(nesh, short(drm))
                            self._current_3d_src = current_src
                            self._current_3d_drm = drm
                            self._load_components(drm)
                    except Exception as e:
                        log.warning("Could not load 3D mesh for %s: %s", drm, e)
            elif self.fs:
                # Trigger async load of outfit if not yet in cache
                self.ensure_outfit(drm)

        active_scene = getattr(self.char_preview.viewport, "_scene", None)
        if active_scene is None:
            return

        vp = self.char_preview.viewport
        search_list = [drm] + list(self.search_drms(drm))

        def apply_material_to_slot(slot_idx, cur_mat, fallback_mat_id=None, extra=None):
            """Give one slot the material's real shaders, constants and textures (plus the mod's edits)."""
            copy_of = cur_mat.get("copy_of") if isinstance(cur_mat, dict) else fallback_mat_id
            shader_mat_id = copy_of if copy_of else fallback_mat_id
            if self.ws is None or not shader_mat_id:
                vp.set_slot_exact_material(slot_idx, None)
                return
            try:
                ov = {}
                if isinstance(cur_mat, dict):
                    for tk, tv in (cur_mat.get("textures") or {}).items():
                        if isinstance(tv, str):
                            nt = next((n for n in t.get("new_textures", []) if n.get("name") == tv), None)
                            tp = self.abs_path(nt.get("file", "")) if nt else None
                            if tp and tp.is_file():
                                ov[tk] = str(tp)
                        elif isinstance(tv, int):
                            ov[tk] = tv
                params = (cur_mat or {}).get("params") if isinstance(cur_mat, dict) else None
                vp.set_slot_exact_material(slot_idx, self._preview_spec(list(extra or []) + search_list, int(shader_mat_id),
                                                                        params, ov))
            except Exception as ex:
                log.warning("Accurate preview unavailable for slot %d (mat %s): %s", slot_idx, shader_mat_id, ex)
                vp.set_slot_exact_material(slot_idx, None)

        # 4. Apply slot tints, textures, and Foundation Engine PBR parameters
        from .viewport3d import COMPONENT_SLOT_BASE
        all_refs = getattr(active_scene, "slot_materials", None) or {}
        comp_refs = {s: m for s, m in all_refs.items() if s >= COMPONENT_SLOT_BASE}
        main_refs = {s: m for s, m in all_refs.items() if s < COMPONENT_SLOT_BASE}
        for slot_id, mid in comp_refs.items():           # native components (hair ...): their own game materials
            apply_material_to_slot(slot_id, edit_mats.get(str(mid)), mid,
                                   extra=(getattr(active_scene, "slot_search", {}) or {}).get(slot_id))
        if main_refs:
            # Model loaded from glTF with slot_materials mapping
            cur_model_mats = (t.get("model") or {}).get("materials", {})
            prim_keys_map = getattr(active_scene, "slot_prim_keys", {})
            for slot_id, orig_mat_ref in main_refs.items():
                mat_ref = orig_mat_ref
                # Check for dynamic override from model.materials
                p_keys = prim_keys_map.get(slot_id, [])
                for pk in p_keys:
                    if pk in cur_model_mats:
                        mat_ref = cur_model_mats[pk]
                        break

                cur_mat = None
                fallback_id = None
                if isinstance(mat_ref, str):
                    cur_mat = new_mats.get(mat_ref)
                elif isinstance(mat_ref, int):
                    cur_mat = edit_mats.get(str(mat_ref))
                    fallback_id = mat_ref
                apply_material_to_slot(slot_id, cur_mat, fallback_id)
        else:
            # Vanilla outfit material slots
            o = self.outfits.get(drm)
            if o and o.materials:
                for slot_idx, mat_id in enumerate(o.materials):
                    over_mat_name = t.get("materials", {}).get(str(slot_idx))
                    cur_mat = new_mats.get(over_mat_name) if over_mat_name else edit_mats.get(str(mat_id))
                    apply_material_to_slot(slot_idx, cur_mat, mat_id)

    def _load_components(self, drm: str):
        """Add the outfit's native components (separate game objects such as Kate's long hair) to the 3D preview,
        as the game shows them with this outfit.  Runs in the background; the preview updates when done."""
        if self.fs is None or self.ws is None:
            return
        from ..modding import api, manager as MG, newoutfits as NO
        from .viewport3d import merge_components, scene_from_character
        no = next((x for x in (self.spec.get("new_outfits") or []) if self.new_outfit_mesh(x) == drm), None)
        cache = MG.registry(Path(self.game_dir)) / "hero_puppets.json"
        fs = self.fs

        def work(worker=None):
            out = []
            for name in NO.preview_components(fs, drm, no, cache):
                try:
                    e = fs.resolve(name)
                    m = fs.manifest(e)
                    asset, _n, _h = api.find_model(fs, m, e.name)
                    mids = list(api.find_model.material_ids or [])
                    out.append((name, scene_from_character(Nesh.parse(asset.parts[0].load())), mids))
                except Exception as x:
                    log.warning("native component %s not shown: %s", name, x)
            return out

        def done(comps):
            vp = self.char_preview.viewport
            sc = getattr(vp, "_scene", None)
            if not comps or sc is None or sc.components or getattr(self, "_current_3d_drm", None) != drm:
                return
            vp.swap_scene(merge_components(sc, comps))
            self.log_line(f"{short(drm)}: preview shows native component(s) {', '.join(n for n, _s, _m in comps)}")
            self.update_3d_preview_for_outfit(drm)
        self.run(work, on_result=done)

    def _preview_spec(self, search, mat_id, params, ov):
        """MP.build_spec, remembered per (material, parameters, texture files): rebuilding decodes textures and
        makes new pixel arrays, which the renderer would upload to the GPU all over again."""
        import json, os
        from ..modding import material_preview as MP
        sig = []
        for k, v in sorted(ov.items()):
            if isinstance(v, str):
                try:
                    st = os.stat(v)
                    sig.append((k, v, st.st_size, st.st_mtime_ns))
                except OSError:
                    sig.append((k, v, 0, 0))
            else:
                sig.append((k, v))
        key = (tuple(search), int(mat_id), json.dumps(params or {}, sort_keys=True, default=str), tuple(sig))
        cache = self.__dict__.setdefault("_spec_cache", {})
        sp = cache.get(key)
        if sp is None:
            sp = MP.build_spec(self.ws, list(search), int(mat_id), params, ov)
            if len(cache) >= 40:
                cache.pop(next(iter(cache)))
            cache[key] = sp
        return sp

    def _empty_panel(self):
        w = QWidget(); v = QVBoxLayout(w)
        lbl_emp = QLabel("VISION Mod Workshop\n\n"
                         "Choose an action on the left:\n\n"
                         "  New outfit...             Create an extra costume slot in a hero's wardrobe\n"
                         "                            (own card, own glTF model, submesh materials).\n\n"
                         "  Create or Replace Asset...  Add an asset or modify an existing one:\n"
                         "                            - Outfit, weapon or prop models (.glb / .gltf)\n"
                         "                            - Audio streams (.mul), voice lines, sound banks\n"
                         "                            - Textures and materials\n\n"
                         "Use 'Build' to compile into the mod's build folder, 'Build & Install' to test in-game,\n"
                         "and 'Share mod...' to create a shareable .avmod.zip.")
        lbl_emp.setWordWrap(True)
        v.addWidget(lbl_emp)
        v.addStretch(1)
        return w

    # ---- model panel
    def _model_panel(self):
        w = QWidget(); v = QVBoxLayout(w)
        self.model_title = QLabel(); f = QFont(); f.setBold(True); self.model_title.setFont(f); v.addWidget(self.model_title)
        form = QFormLayout()
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        self.glb_edit = QLineEdit(); self.glb_edit.editingFinished.connect(self._model_changed); h.addWidget(self.glb_edit)
        b = QPushButton("..."); b.setMaximumWidth(32); b.clicked.connect(self._browse_glb); h.addWidget(b)
        form.addRow("glTF (whole model)", row)
        self.search_edit = QLineEdit(); self.search_edit.setPlaceholderText(
            "optional: other outfits to take materials from (the glTF's own source outfit is found automatically)")
        self.search_edit.editingFinished.connect(self._model_changed)
        form.addRow("Extra source outfits", self.search_edit)
        self.shadow_check = QCheckBox("Generate shadows from this model")
        self.shadow_check.setToolTip("Off: the model casts no shadow (the base outfit's shadow meshes are removed;\n"
                                     "their shape no longer matches and they put dark blotches on your model).\n"
                                     "On: build shadow meshes from your glTF.")
        self.shadow_check.toggled.connect(self._model_changed)
        form.addRow("Shadows", self.shadow_check)
        v.addLayout(form)
        tabs = QTabWidget(); v.addWidget(tabs, 1)
        # -- your glTF: every submesh and the material it gets
        g = QWidget(); gv = QVBoxLayout(g)
        lbl_g = QLabel("The submeshes in your glTF and the material each one uses in the game. Pick a material "
                       "for any submesh (a material of this outfit, or one of the mod's new materials).")
        lbl_g.setWordWrap(True)
        gv.addWidget(lbl_g)
        self.sub_table = QTableWidget(0, 7)
        self.sub_table.setHorizontalHeaderLabels(["Object", "Part", "LOD", "Triangles", "Shape keys", "glTF material", "Material in game"])
        self.sub_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sub_table.horizontalHeader().setStretchLastSection(True)
        self.sub_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        gv.addWidget(self.sub_table, 1)
        hb = QHBoxLayout()
        b = QPushButton("New material for the selected submeshes..."); b.clicked.connect(self._new_material_for_rows); hb.addWidget(b)
        b = QPushButton("Reload glTF"); b.clicked.connect(lambda: self.fill_submeshes()); hb.addWidget(b)
        hb.addStretch(1)
        self.sub_note = QLabel(); hb.addWidget(self.sub_note)
        gv.addLayout(hb)
        tabs.addTab(g, "Your glTF")
        # -- the last build (advanced): the game model's slots and parts
        bw = QWidget(); bv = QVBoxLayout(bw)
        lbl_b = QLabel("The model as the mod's LAST BUILD made it (build to refresh). Swap a slot's material, or "
                       "move one built part to another material.")
        lbl_b.setWordWrap(True)
        bv.addWidget(lbl_b)
        self.slot_table = QTableWidget(0, 4)
        self.slot_table.setHorizontalHeaderLabels(["Slot", "Material", "Parts using it", "Use instead"])
        self.slot_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.slot_table.horizontalHeader().setStretchLastSection(True)
        bv.addWidget(self.slot_table, 1)
        self.part_table = QTableWidget(0, 8)
        self.part_table.setHorizontalHeaderLabels(["Mesh", "Part", "LOD", "Triangles", "Kind", "Slot", "Material", "Move to"])
        self.part_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.part_table.horizontalHeader().setStretchLastSection(True)
        bv.addWidget(self.part_table, 2)
        tabs.addTab(bw, "Last build (advanced)")
        self.model_tabs = tabs
        return w

    def _browse_glb(self):
        f, _ = QFileDialog.getOpenFileName(self, "glTF of the whole model", str(self.mod_dir or ""), "glTF (*.glb *.gltf)")
        if f:
            self.glb_edit.setText(self.rel(f)); self._model_changed()

    def _model_changed(self):
        if self._filling or not self.sel or self.sel["kind"] != "model":
            return
        t = self.tspec()
        md = t.setdefault("model", {})
        md["glb"] = self.glb_edit.text().strip()
        if self.shadow_check.isChecked():
            md["shadows"] = "generate"
        elif md.get("shadows") == "generate":
            md.pop("shadows", None)
        srch = [x.strip() for x in self.search_edit.text().split(",") if x.strip()]
        if srch:
            t["search"] = srch
        else:
            t.pop("search", None)
        self.outfits.pop(self.sel["drm"], None)
        self.refresh_tree(keep=True)
        self.fill_submeshes()
        self.update_3d_preview_for_outfit()

    def fill_model(self):
        t = self.tspec(); drm = self.sel["drm"]
        self._filling = True
        self.model_title.setText(f"Model of {short(drm)}")
        self.glb_edit.setText((t.get("model") or {}).get("glb", ""))
        self.search_edit.setText(", ".join(t.get("search", [])))
        self.shadow_check.setChecked((t.get("model") or {}).get("shadows") == "generate")
        self._filling = False
        self.slot_table.setRowCount(0); self.part_table.setRowCount(0)
        self.sub_table.setRowCount(0)
        def both(o):
            if self.sel and self.sel["drm"] == drm:
                self.fill_submeshes(); self.fill_slots()
        self.ensure_outfit(drm, both)

    # ---- the glTF's submeshes and their materials
    def _sub_choices(self, o, t) -> List[str]:
        out = [f"new: {m['name']}" for m in t.get("new_materials", [])]
        here = {m["name"] for m in t.get("new_materials", [])}
        for drm, t2 in self.spec["targets"].items():          # the mod's materials of its other outfits
            for m in t2.get("new_materials", []):
                if m["name"] not in here:
                    here.add(m["name"])
                    out.append(f"new: {m['name']}   (from {short(drm)}; copied to this outfit)")
        out += [f"{m}   (slot {s})" for s, m in enumerate(dict.fromkeys(o.materials))] if o else []
        out += [str(m) for m in sorted(o.all_materials) if m not in o.materials] if o else []
        return out

    def fill_submeshes(self):
        from ..modding.gltf_in import describe
        t = self.tspec(); md = t.get("model") or {}
        o = self.outfits.get(self.sel["drm"])
        self._filling = True
        self.sub_table.setRowCount(0)
        rows = []
        for f in [md.get("glb", "")] + list(md.get("also", [])):
            p = self.abs_path(f)
            if not p or not p.is_file():
                continue
            try:
                rows += [dict(r, file=p.name) for r in describe(p)]
            except Exception as x:
                self.log_line(f"cannot read {p.name}: {x}")
        mats = md.get("materials") or {}
        choices = self._sub_choices(o, t)
        missing = 0
        for r in rows:
            i = self.sub_table.rowCount(); self.sub_table.insertRow(i)
            many = r["prims_in_object"] > 1
            key = f"{r['object']}#{r['prim']}" if many else r["object"]
            for c, val in enumerate([r["object"], r["prim"] + 1 if many else "", "" if r["lod"] is None else r["lod"],
                                     r["tris"], r["shape_keys"] or "", r["material"] or "(none)"]):
                self.sub_table.setItem(i, c, ro(val))
            self.sub_table.item(i, 0).setData(Qt.UserRole, key)
            cb = QComboBox(); cb.setEditable(True)
            first = f"(glTF: {r['material']})" if r["material"] else "(choose a material)"
            cb.addItems([first] + choices)
            cur = mats.get(key, mats.get(r["object"]) if not many else mats.get(key))
            if cur not in (None, ""):
                txt = next((c for c in choices if c.split()[0] == str(cur) or c.split("   (from ")[0] == f"new: {cur}"), str(cur))
                cb.setCurrentText(txt)
            elif not r["material"]:
                missing += 1
            cb.currentTextChanged.connect(lambda txt, key=key: self._submesh_material(key, txt))
            self.sub_table.setCellWidget(i, 6, cb)
        self.sub_note.setText(f"{missing} submesh(es) still need a material" if missing else
                              (f"{len(rows)} submesh(es)" if rows else "no glTF chosen"))
        self._filling = False

    def _submesh_material(self, key, text):
        if self._filling:
            return
        md = self.tspec().setdefault("model", {})
        mats = md.setdefault("materials", {})
        text = text.strip()
        if not text or text.startswith("("):
            mats.pop(key, None)
        elif text.startswith("new: "):
            nm = text[5:].split("   (from ")[0].strip()
            t = self.tspec()
            if not any(m["name"] == nm for m in t.get("new_materials", [])):
                src = next((m for t2 in self.spec["targets"].values() for m in t2.get("new_materials", [])
                            if m["name"] == nm), None)
                if src is not None:            # materials are built per outfit: bring a copy of its definition
                    t.setdefault("new_materials", []).append(json.loads(json.dumps(src)))
                    for nt in (x for t2 in self.spec["targets"].values() for x in t2.get("new_textures", [])):
                        if nt["name"] in [str(v) for v in (src.get("textures") or {}).values()] and \
                                not any(x["name"] == nt["name"] for x in t.get("new_textures", [])):
                            t.setdefault("new_textures", []).append(dict(nt))
                    self.log_line(f"copied new material '{nm}' to {short(self.sel['drm'])} (materials are built per outfit)")
                    self.refresh_tree(keep=True)
            mats[key] = nm
        else:
            tok = text.split()[0]
            mats[key] = int(tok) if tok.isdigit() else tok
        if not mats:
            md.pop("materials", None)
        missing = sum(1 for i in range(self.sub_table.rowCount())
                      if self.sub_table.item(i, 5).text() == "(none)" and
                      not (md.get("materials") or {}).get(self.sub_table.item(i, 0).data(Qt.UserRole)))
        self.sub_note.setText(f"{missing} submesh(es) still need a material" if missing else "every submesh has a material")
        self.update_3d_preview_for_outfit()

    def _new_material_for_rows(self):
        rows = sorted({i.row() for i in self.sub_table.selectedIndexes()})
        if not rows:
            QMessageBox.information(self, "New material", "Select one or more submeshes first.")
            return
        drm = self.sel["drm"]; o = self.outfits.get(drm)
        if o is None:
            return
        self._pick_material_any(o, "New material: start from a copy of",
                                lambda tpl: self._new_material_rows_done(drm, rows, tpl))

    def _new_material_rows_done(self, drm, rows, tpl):
        first = self.sub_table.item(rows[0], 0).data(Qt.UserRole)
        # Check if preset to provide a clean default name and add search DRM
        for p in PRESET_MATERIALS:
            if p["id"] == tpl:
                pdrm = p.get("drm")
                if pdrm:
                    s_list = self.tspec(drm).setdefault("search", [])
                    if pdrm not in s_list:
                        s_list.append(pdrm)
                        self.log_line(f"added {short(pdrm)} to search DRMs for preset {p['label']}")
                break
        name, ok = QInputDialog.getText(self, "New material", "Name of the new material:",
                                        text=re.sub(r"[^A-Za-z0-9_]+", "_", first.split("#")[0]).strip("_").lower() + "_mat")
        if not ok or not name:
            return
        t = self.tspec(drm)
        lst = t.setdefault("new_materials", [])
        if not any(m["name"] == name for m in lst):
            lst.append({"name": name, "copy_of": tpl, "textures": {}, "params": {}})
        mats = t.setdefault("model", {}).setdefault("materials", {})
        for r in rows:
            mats[self.sub_table.item(r, 0).data(Qt.UserRole)] = name
        self.log_line(f"new material '{name}' (copy of {tpl}) for {len(rows)} submesh(es); edit it under Materials")
        self.refresh_tree(keep=True)
        self.fill_submeshes()

    def _material_choices(self, o, t) -> List[str]:
        out = [KEEP] + [f"new: {m['name']}" for m in t.get("new_materials", [])]
        out += [str(m) for m in dict.fromkeys(o.materials)]
        out += [str(m) for m in sorted(o.all_materials) if m not in o.materials]
        return out

    @staticmethod
    def _choice_text(v) -> str:
        if v is None:
            return KEEP
        return str(v) if isinstance(v, int) or str(v).isdigit() else f"new: {v}"

    def fill_slots(self):
        drm = self.sel["drm"]; o = self.outfits.get(drm); t = self.tspec(drm)
        self._filling = True
        self.slot_table.setRowCount(0); self.part_table.setRowCount(0)
        if not o:
            self._filling = False
            return
        choices = self._material_choices(o, t)
        swaps = {str(k): v for k, v in (t.get("materials") or {}).items()}
        users = {}
        for p in o.parts:
            users.setdefault(p.slot, []).append(p)
        for s, mid in enumerate(o.materials):
            r = self.slot_table.rowCount(); self.slot_table.insertRow(r)
            self.slot_table.setItem(r, 0, ro(s)); self.slot_table.setItem(r, 1, ro(mid))
            us = users.get(s, [])
            self.slot_table.setItem(r, 2, ro(f"{len(us)} part(s), LODs {sorted({p.lod for p in us})}" if us else "-"))
            cb = QComboBox(); cb.addItems(choices); cb.setCurrentText(self._choice_text(swaps.get(str(mid))))
            cb.currentTextChanged.connect(lambda txt, mid=mid: self._swap_changed(mid, txt))
            self.slot_table.setCellWidget(r, 3, cb)
        ps = {str(k): v for k, v in (t.get("part_slots") or {}).items()}
        slot_choices = [KEEP] + [f"slot {s} ({m})" for s, m in enumerate(o.materials)] + \
                       [f"new: {m['name']}" for m in t.get("new_materials", [])]
        for p in o.parts:
            r = self.part_table.rowCount(); self.part_table.insertRow(r)
            kind = "face" if p.face else ("shadow" if p.shadow else "")
            for c, val in enumerate([p.mesh, p.part, p.lod, p.primitives, kind, p.slot, p.material]):
                self.part_table.setItem(r, c, ro(val))
            cb = QComboBox(); cb.addItems(slot_choices)
            cur = ps.get(f"{p.mesh}:{p.part}")
            if cur is not None:
                cb.setCurrentText(f"slot {cur} ({o.materials[cur]})" if isinstance(cur, int) and cur < len(o.materials)
                                  else self._choice_text(cur))
            cb.currentTextChanged.connect(lambda txt, k=f"{p.mesh}:{p.part}": self._part_changed(k, txt))
            self.part_table.setCellWidget(r, 7, cb)
        self._filling = False

    def _swap_changed(self, mid, text):
        if self._filling:
            return
        t = self.tspec(); sw = t.setdefault("materials", {})
        if text == KEEP:
            sw.pop(str(mid), None)
        else:
            sw[str(mid)] = text[5:] if text.startswith("new: ") else int(text.split()[0])
        if not sw:
            t.pop("materials")

    def _part_changed(self, key, text):
        if self._filling:
            return
        t = self.tspec(); ps = t.setdefault("part_slots", {})
        if text == KEEP:
            ps.pop(key, None)
        elif text.startswith("slot "):
            ps[key] = int(text.split()[1])
        else:
            ps[key] = text[5:]
        if not ps:
            t.pop("part_slots")

    # ---- material panel
    def _material_panel(self):
        w = QWidget(); rv = QVBoxLayout(w)
        top = QHBoxLayout()
        self.mat_title = QLabel(); f = QFont(); f.setBold(True); self.mat_title.setFont(f)
        top.addWidget(self.mat_title, 1)
        top.addWidget(QLabel("Pass:"))
        self.pass_box = QComboBox(); self.pass_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.pass_box.currentIndexChanged.connect(self.fill_material)
        top.addWidget(self.pass_box)
        rv.addLayout(top)
        sp = QSplitter(Qt.Vertical)
        self.tex_table = QTableWidget(0, 8)
        self.tex_table.setHorizontalHeaderLabels(["", "Reg", "Slot Role / Purpose", "Texture", "Format", "Size", "Tiling", "Shader Name / Register"])
        self.tex_table.setIconSize(QSize(48, 48)); self.tex_table.verticalHeader().setDefaultSectionSize(52)
        self.tex_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tex_table.horizontalHeader().setStretchLastSection(True)
        self.tex_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tex_table.cellDoubleClicked.connect(lambda r, c: self.change_texture(r))
        sp.addWidget(self.tex_table)
        pw = QWidget(); pv = QVBoxLayout(pw); pv.setContentsMargins(0, 0, 0, 0)
        hb = QHBoxLayout()
        b = QPushButton("Change texture..."); b.clicked.connect(lambda: self.change_texture(self.tex_table.currentRow())); hb.addWidget(b)
        b = QPushButton("Reset texture"); b.clicked.connect(lambda: self.reset_texture(self.tex_table.currentRow())); hb.addWidget(b)
        b = QPushButton("Shader guide..."); b.clicked.connect(self.show_shader_guide); hb.addWidget(b)
        hb.addStretch(1)
        hb.addWidget(QLabel("Parameters: edit the Values column (comma separated); bold = changed."))
        pv.addLayout(hb)
        self.par_table = QTableWidget(0, 4)
        self.par_table.setHorizontalHeaderLabels(["Position", "Parameter / Role", "Values", "Exact Shader Function"])
        self.par_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.par_table.horizontalHeader().setStretchLastSection(True)
        self.par_table.itemChanged.connect(self._param_edited)
        pv.addWidget(self.par_table)
        sp.addWidget(pw)
        sp.setSizes([440, 380])
        rv.addWidget(sp)
        return w

    def cur_mat(self) -> Optional[dict]:
        s = self.sel
        if not s or s["kind"] != "material":
            return None
        lst = self.tspec(s["drm"]).get(s["list"], [])
        return lst[s["index"]] if 0 <= s["index"] < len(lst) else None

    @staticmethod
    def mat_template(m: dict) -> int:
        return int(m.get("copy_of", m.get("id")))

    def fill_material_view(self):
        m = self.cur_mat()
        self.mat_view = None
        self.tex_table.setRowCount(0); self.par_table.setRowCount(0)
        self.pass_box.blockSignals(True); self.pass_box.clear(); self.pass_box.blockSignals(False)
        if m is None:
            return
        tpl = self.mat_template(m)
        what = f"new material '{m['name']}' (copy of {tpl})" if "copy_of" in m else f"material {tpl} (edited)"
        self.mat_title.setText(f"{what}  -  {short(self.sel['drm'])}")
        drms = self.search_drms(self.sel["drm"])
        sel = dict(self.sel)
        def work(worker=None):
            return self.ws.material(drms, tpl)
        def done(res):
            if self.sel != sel:
                return
            self.mat_view = res
            infos = res[1]
            self.pass_box.blockSignals(True)
            self.pass_box.clear()
            for pi in infos:
                self.pass_box.addItem(f"pass {pi.index}: {len(pi.slots)} textures, {len(pi.params)} params", pi.index)
            if infos:
                main = max(infos, key=lambda p: (len(p.slots), len(p.params)))
                self.pass_box.setCurrentIndex(infos.index(main))
            self.pass_box.blockSignals(False)
            self.fill_material()
        self.ensure_outfit(self.sel["drm"], lambda o: self.run(work, on_result=done, busy=f"reading material {tpl} and its shaders"))

    def cur_pass(self):
        if not self.mat_view:
            return None
        k = self.pass_box.currentData()
        return next((p for p in self.mat_view[1] if p.index == k), None)

    def fill_material(self, *_):
        pi, m = self.cur_pass(), self.cur_mat()
        self._filling = True
        self.tex_table.setRowCount(0); self.par_table.setRowCount(0)
        if pi is None or m is None:
            self._filling = False
            return
        bold = QFont(); bold.setBold(True)
        tex = m.get("textures", {})
        o = self.outfits.get(self.sel["drm"])
        need = []
        for s in sorted(pi.slots, key=lambda s: s.slot):
            r = self.tex_table.rowCount(); self.tex_table.insertRow(r)
            over = tex.get(s.name, tex.get(s.shader_name))
            shown = over if over is not None else s.texture_id
            info = (o.textures.get(shown) if isinstance(shown, int) and o else None) or {}
            if isinstance(shown, str):
                info = {"format": "(new)", "size": next((n.get("file", "") for n in self.tspec().get("new_textures", [])
                                                         if n["name"] == shown), "")}
            self.tex_table.setItem(r, 0, ro(""))
            fmt_str = str(info.get("format", ""))
            sz_str = str(info.get("size", ""))
            
            # Specific slot role and definition
            slot_label = s.specific_role if s.specific_role else s.name
            for c, val in enumerate([f"t{s.slot}", slot_label, shown, fmt_str, sz_str,
                                     f"{s.tiling:g}", s.shader_name], 1):
                it = ro(val)
                if over is not None and c in (2, 3):
                    it.setFont(bold)
                self.tex_table.setItem(r, c, it)
            self.tex_table.item(r, 2).setToolTip(f"Register: t{s.slot}\nRole: {slot_label}\nInternal name: {s.name}\nShader name: {s.shader_name}\nGraph node: {s.node_path}")
            self.tex_table.item(r, 7).setToolTip(s.node_path)
            if isinstance(shown, int):
                rt = next((x for x in self.tspec().get("replace", []) if x.get("type") == "texture" and x.get("id") == shown), None)
                if rt:
                    p = self.abs_path(rt.get("file", ""))
                    if p and p.is_file():
                        pm = QPixmap(str(p))
                        if not pm.isNull():
                            self._put_icon(self.tex_table, r, pm.scaled(32, 32, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                need.append((r, shown))
            elif isinstance(shown, str):
                nt = next((n for n in self.tspec().get("new_textures", []) if n.get("name") == shown), None)
                if nt:
                    p = self.abs_path(nt.get("file", ""))
                    if p and p.is_file():
                        pm = QPixmap(str(p))
                        if not pm.isNull():
                            self._put_icon(self.tex_table, r, pm.scaled(32, 32, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        for r, tid in need:
            self.load_thumbs(self.sel["drm"], [tid], lambda t, pix, r=r: self._put_tex(r, t, pix))
        params = m.get("params", {})
        for p in pi.params:
            r = self.par_table.rowCount(); self.par_table.insertRow(r)
            key = f"pass{pi.index}.c{p.element}.{p.comps}"
            cur = params.get(key, params.get(p.name, params.get(getattr(p, "raw_name", ""))))
            self.par_table.setItem(r, 0, ro(f"c{p.element}.{p.comps}"))
            self.par_table.setItem(r, 1, ro(p.name))
            v = QTableWidgetItem(", ".join(f"{x:g}" for x in (cur if cur is not None else p.values)))
            v.setData(Qt.UserRole, (key, p.values, p.name))
            if cur is not None:
                v.setFont(bold)
            self.par_table.setItem(r, 2, v)
            how_desc = p.description if p.description else p.how
            self.par_table.setItem(r, 3, ro(how_desc))
            self.par_table.item(r, 1).setToolTip(f"Parameter: {p.name}\nRegister: pass{pi.index}.c{p.element}.{p.comps}\nFunction: {how_desc}")
            self.par_table.item(r, 3).setToolTip(f"Traced Bytecode Operation:\n{p.how}")
        self._filling = False

    def _put_tex(self, row, tid, pix):
        """Thumbnail, and format/size for a texture that is not in this outfit (another outfit's)."""
        self._put_icon(self.tex_table, row, pix)
        info = self._tinfo.get((self.sel or {}).get("drm"), {}).get(tid) or {}
        for c, k in ((4, "format"), (5, "size")):
            it = self.tex_table.item(row, c)
            if it is not None and not it.text() and info.get(k):
                it.setText(str(info[k]))
        if info.get("from") and self.tex_table.item(row, 3) is not None:
            self.tex_table.item(row, 3).setToolTip(f"from {short(info['from'])}")

    @staticmethod
    def _put_icon(table, row, pix):
        if pix is not None and table.item(row, 0) is not None:
            table.item(row, 0).setIcon(QIcon(pix))

    def load_thumbs(self, drm: str, ids, callback):
        drms = self.search_drms(drm)
        key = lambda i: (drm, i)
        for i in ids:
            if key(i) in self._thumb_cache:
                callback(i, self._thumb_cache[key(i)])
        todo = [i for i in ids if key(i) not in self._thumb_cache]
        if not todo:
            return
        infos = self._tinfo.setdefault(drm, {})
        def work(worker=None):
            out = {}
            for i in todo:
                try:
                    out[i] = self.ws.thumbnail(drms, i, 96)   # finds textures of other outfits too
                except Exception:
                    out[i] = None
                try:
                    infos[i] = self.ws.texture_info_of(drms, i)
                except Exception:
                    infos[i] = {}
            return out
        def done(res):
            for i, img in res.items():
                pix = pil_to_pixmap(img) if img is not None else None
                self._thumb_cache[key(i)] = pix
                callback(i, pix)
        self.run(work, on_result=done)

    def change_texture(self, row: int):
        pi, m = self.cur_pass(), self.cur_mat()
        if pi is None or m is None or row < 0:
            return
        s = sorted(pi.slots, key=lambda s: s.slot)[row]
        names = [n["name"] for n in self.tspec().get("new_textures", [])]
        dlg = TexturePicker(self, self.sel["drm"], s.texture_id, names)
        if dlg.exec() and dlg.choice is not None:
            tx = m.setdefault("textures", {})
            if dlg.choice == s.texture_id:
                tx.pop(s.name, None)
            else:
                tx[s.name] = dlg.choice if isinstance(dlg.choice, str) else int(dlg.choice)
            self.fill_material(); self.refresh_tree(keep=True)
            self.update_3d_preview_for_outfit()

    def reset_texture(self, row: int):
        pi, m = self.cur_pass(), self.cur_mat()
        if pi is None or m is None or row < 0:
            return
        s = sorted(pi.slots, key=lambda s: s.slot)[row]
        m.get("textures", {}).pop(s.name, None); m.get("textures", {}).pop(s.shader_name, None)
        self.fill_material()
        self.update_3d_preview_for_outfit()

    def _param_edited(self, item: QTableWidgetItem):
        if self._filling or item.column() != 2:
            return
        m = self.cur_mat()
        key, orig, pname = item.data(Qt.UserRole)
        try:
            vals = [float(x) for x in item.text().replace(";", ",").split(",") if x.strip()]
        except ValueError:
            self.log_line(f"not numbers: {item.text()}"); self.fill_material(); return
        if len(vals) != len(orig):
            self.log_line(f"{key}: {len(orig)} value(s) expected"); self.fill_material(); return
        ps = m.setdefault("params", {})
        ps.pop(pname, None)                     # one key per value: the table edits by position
        if all(abs(a - b) < 1e-9 for a, b in zip(vals, orig)):
            ps.pop(key, None)
        else:
            ps[key] = vals
        self.fill_material()
        self.update_3d_preview_for_outfit()

    # ---- texture panel
    def _texture_panel(self):
        w = QWidget(); v = QVBoxLayout(w)
        self.tex_title = QLabel(); f = QFont(); f.setBold(True); self.tex_title.setFont(f); v.addWidget(self.tex_title)
        form = QFormLayout()
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        self.img_edit = QLineEdit(); self.img_edit.editingFinished.connect(self._texture_changed); h.addWidget(self.img_edit)
        b = QPushButton("..."); b.setMaximumWidth(32); b.clicked.connect(self._browse_image); h.addWidget(b)
        form.addRow("Image", row)
        self.tex_name = QLineEdit(); self.tex_name.editingFinished.connect(self._texture_changed)
        form.addRow("Name (new texture)", self.tex_name)
        self.tex_ref = QLabel(); form.addRow("Format / size from", self.tex_ref)
        v.addLayout(form)
        pics = QHBoxLayout()
        self.pic_old = QLabel(); self.pic_old.setFixedSize(256, 256); self.pic_old.setAlignment(Qt.AlignCenter)
        self.pic_new = QLabel(); self.pic_new.setFixedSize(256, 256); self.pic_new.setAlignment(Qt.AlignCenter)
        for lbl, pic in (("game texture", self.pic_old), ("your image", self.pic_new)):
            c = QVBoxLayout(); c.addWidget(QLabel(lbl)); c.addWidget(pic); pics.addLayout(c)
        pics.addStretch(1)
        v.addLayout(pics)
        self.tex_note = QLabel(); self.tex_note.setWordWrap(True); v.addWidget(self.tex_note)
        v.addStretch(1)
        return w

    def cur_tex(self) -> Optional[dict]:
        s = self.sel
        if not s or s["kind"] != "texture":
            return None
        lst = self.tspec(s["drm"]).get(s["list"], [])
        return lst[s["index"]] if 0 <= s["index"] < len(lst) else None

    def fill_texture(self):
        x = self.cur_tex()
        if x is None:
            return
        self._filling = True
        repl = self.sel["list"] == "replace"
        ref_id = int(x["id"] if repl else x["like"])
        self.tex_title.setText((f"Texture {ref_id} replaced" if repl else f"New texture '{x['name']}'") +
                               f"  -  {short(self.sel['drm'])}")
        self.img_edit.setText(x.get("file", ""))
        self.tex_name.setText("" if repl else x.get("name", "")); self.tex_name.setEnabled(not repl)
        self.tex_ref.setText(f"texture {ref_id}")
        self.tex_note.setText("The image is encoded in the format and size of the game texture (resized if needed). "
                              + ("Every material of this outfit that uses the old texture is copied and repointed to "
                                 "the new one; other outfits keep the original." if repl else
                                 "Use it in a material's texture slot (Materials -> Change texture)."))
        self._filling = False
        self.pic_old.clear(); self.pic_new.clear()
        self.load_thumbs(self.sel["drm"], [ref_id], lambda i, pix: self.pic_old.setPixmap(
            pix.scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation)) if pix else None)
        p = self.abs_path(x.get("file", ""))
        if p and p.is_file():
            pm = QPixmap(str(p))
            if not pm.isNull():
                self.pic_new.setPixmap(pm.scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _browse_image(self):
        f, _ = QFileDialog.getOpenFileName(self, "Image", str(self.mod_dir or ""), "Images (*.png *.tga *.jpg *.jpeg *.dds)")
        if f:
            self.img_edit.setText(self.rel(f)); self._texture_changed()

    def _texture_changed(self):
        x = self.cur_tex()
        if self._filling or x is None:
            return
        x["file"] = self.img_edit.text().strip()
        if self.sel["list"] == "new_textures" and self.tex_name.text().strip():
            x["name"] = self.tex_name.text().strip()
        self.fill_texture(); self.refresh_tree(keep=True)

    # ------------------------------------------------------------------ asset list
    def refresh_tree(self, keep: bool = False, select: Optional[dict] = None):
        want = select or (dict(self.sel) if keep and self.sel else None)
        self.tree.blockSignals(True)
        self.tree.clear()
        grp_outfits = QTreeWidgetItem(self.tree, ["New Outfits"])
        grp_replaces = QTreeWidgetItem(self.tree, ["Asset & File Replacements"])
        target_item = None

        new_outfit_meshes = {}
        for i, no in enumerate(self.spec.get("new_outfits") or []):
            mesh = self.new_outfit_mesh(no) or ""
            if mesh:
                new_outfit_meshes[mesh] = (no, i)
            it = QTreeWidgetItem(grp_outfits, [f"'{no.get('name') or no.get('key')}' ({no.get('base', '?')})",
                                                short(mesh)])
            d = {"kind": "newoutfit", "drm": None, "list": "new_outfits", "index": i}
            it.setData(0, Qt.UserRole, d)
            if want and want.get("kind") == "newoutfit" and want.get("index") == i:
                target_item = it

        for key, v in (self.spec.get("outfit_info") or {}).items():
            what = ", ".join(f for f in ("name", "description", "obtained", "rarity", "icon") if v.get(f)) or "nothing yet"
            it = QTreeWidgetItem(grp_replaces, [f"Outfit info: {key}", what])
            d = {"kind": "outfit", "drm": None, "list": key, "index": 0}
            it.setData(0, Qt.UserRole, d)
            if want and want.get("kind") == "outfit" and want.get("list") == key:
                target_item = it

        for drm, t in self.spec["targets"].items():
            parent_grp = grp_outfits if drm in new_outfit_meshes else grp_replaces
            def add(text, kind, lst=None, idx=0):
                nonlocal target_item
                it = QTreeWidgetItem(parent_grp, [text, short(drm)])
                d = {"kind": kind, "drm": drm, "list": lst, "index": idx}
                it.setData(0, Qt.UserRole, d)
                it.setToolTip(0, drm); it.setToolTip(1, drm)
                if want and all(want.get(k) == d.get(k) for k in ("kind", "drm", "list", "index")):
                    target_item = it
            if t.get("model"):
                add(f"Model <- {Path(t['model'].get('glb', '') or '(no glTF)').name}", "model")
            for i, m in enumerate(t.get("edit_materials", [])):
                add(f"Edit material {m['id']}", "material", "edit_materials", i)
            for i, m in enumerate(t.get("new_materials", [])):
                add(f"New material '{m['name']}'", "material", "new_materials", i)
            for i, x in enumerate(t.get("replace", [])):
                if str(x.get("type")) in ("texture", "5"):
                    add(f"Texture {x['id']} <- {Path(x.get('file', '')).name}", "texture", "replace", i)
                else:
                    add(f"File {x['id']} <- {Path(x.get('file', '')).name}", "file", "replace", i)
            for i, x in enumerate(t.get("new_textures", [])):
                add(f"New texture '{x['name']}'", "texture", "new_textures", i)

        for i, x in enumerate(self.spec.get("files") or []):
            path = str(x.get("path", ""))
            is_drm = path.lower().endswith(".drm")
            prefix = "DRM" if is_drm else "File"
            it = QTreeWidgetItem(grp_replaces, [f"{prefix}: {Path(path).name} <- {Path(x.get('file', '')).name}",
                                               str(Path(path).parent)])
            d = {"kind": "file", "drm": None, "list": "files", "index": i}
            it.setData(0, Qt.UserRole, d); it.setToolTip(0, path); it.setToolTip(1, path)
            if want and all(want.get(k) == d.get(k) for k in ("kind", "drm", "list", "index")):
                target_item = it

        grp_outfits.setExpanded(True)
        grp_outfits.setText(0, f"New Outfits ({grp_outfits.childCount()})")
        grp_replaces.setExpanded(True)
        grp_replaces.setText(0, f"Asset & File Replacements ({grp_replaces.childCount()})")
        if target_item is not None and keep and not select:
            # the panel already shows this asset (the refresh came from an edit in it): reselect
            # quietly -- refilling it would reset the text box being typed in (cursor to the start)
            self.tree.setCurrentItem(target_item)
            self.sel = target_item.data(0, Qt.UserRole)
            self.tree.blockSignals(False)
            return
        self.tree.blockSignals(False)
        if target_item is not None:
            self.tree.setCurrentItem(target_item)
        elif not keep:
            self.select_item(None)

    def select_item(self, it):
        d = it.data(0, Qt.UserRole) if it is not None else None
        self.sel = d
        if not d:
            self.stack.setCurrentIndex(0); return
        if d["kind"] == "outfit":
            self.stack.setCurrentIndex(4); self.fill_outfit()
        elif d["kind"] == "newoutfit":
            self.stack.setCurrentIndex(5); self.fill_new_outfit()
        elif d["kind"] == "file":
            self.stack.setCurrentIndex(6); self.fill_file()
        elif d["kind"] == "model":
            self.stack.setCurrentIndex(1); self.fill_model()
        elif d["kind"] == "material":
            self.stack.setCurrentIndex(2); self.fill_material_view()
        else:
            self.stack.setCurrentIndex(3); self.fill_texture()
        self.update_3d_preview_for_outfit()

    def ensure_mod(self) -> bool:
        if self.mod_dir:
            return True
        if QMessageBox.question(self, "No Mod Open",
                                "No mod folder is open.\n\nCreate a new mod now?") == QMessageBox.Yes:
            self.new_mod()
            return bool(self.mod_dir)
        return False

    def share_mod(self):
        if not self.ensure_mod():
            return
        self.save()
        out_dir = QFileDialog.getExistingDirectory(self, "Where to save the shared mod zip",
                                                   str(Path.home() / "Desktop"))
        if not out_dir:
            return
        from ..modding import share as SH
        name = self.spec.get("name") or self.mod_dir.name
        def work(worker=None):
            return SH.export(Path(self.game_dir), name, Path(out_dir), self.fs, self.mod_dir)
        def done(lines):
            for l in lines:
                self.log_line(l)
            QMessageBox.information(self, "Share mod",
                                    f"Shared mod package created:\n\n{out_dir}\\{name}.avmod.zip\n\n"
                                    "This zip contains avmod.json and the archive, ready for Nexus Mods or other players.")
        self.run(work, on_result=done, busy=f"sharing {name}")

    def show_shader_guide(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Marvel's Avengers Shader & Material Reference Guide")
        dlg.resize(960, 720)
        v = QVBoxLayout(dlg)
        
        info = QPlainTextEdit()
        info.setReadOnly(True)
        guide_text = (
            "MARVEL'S AVENGERS (FOUNDATION ENGINE v22) SHADER GUIDE\n"
            "=======================================================================\n\n"
            "1. CURATED SHADER PRESETS (Directly selectable in 'Create a new material')\n"
            "-----------------------------------------------------------------------\n"
            "• PBR Standard (Superhero Suit / Cloth) [ID: 4073970, PS 320831]\n"
            "  - Source: Spider-Man Laundry Day (charactermesh__spiderman__laundry_day_03...)\n"
            "  - Texture Slots:\n"
            "      t4 : Layer 1 Base Albedo (Primary suit cloth diffuse - e.g. red fabric, BC1_SRGB)\n"
            "      t7 : Layer 2 Base Albedo (Secondary pattern diffuse - e.g. blue fabric, BC1_SRGB)\n"
            "      t8 : Macro Tangent Normal Map (High-res anatomy & sculpt: muscles, major seams, BC5)\n"
            "      t13: Micro-Detail Normal 1 (Fabric weave micro-texture, tiling by c11, BC5)\n"
            "      t15: Micro-Detail Normal 2 (Secondary seam/stitch micro-texture, tiling by c9, BC5)\n"
            "      t1 : Layer 1 Roughness Map (Primary cloth surface micro-roughness, BC4)\n"
            "      t6 : Layer 2 Roughness / Cavity Map (Secondary pattern gloss & crevice occlusion, BC4)\n"
            "      t10: Layer Blend Composite Mask (RGBA array: R=Layer1, G=Layer2, B=Layer3, A=Wear, BC3)\n"
            "      t17: Edge Wear / Scuff Mask (Fabric abrasions and edge scuffs, BC4)\n"
            "  - Key Parameters (Pass 4):\n"
            "      c0.xyz : Layer 1 Diffuse Tint (RGB multiplier for primary suit cloth)\n"
            "      c1.xyz : Layer 2 Diffuse Tint (RGB multiplier for secondary suit pattern)\n"
            "      c2.xyz : Layer 3 Diffuse Tint (RGB multiplier for emblem and logo accents)\n"
            "      c3.y   : Layer 2 Roughness Scale (Shininess of secondary cloth)\n"
            "      c4.y   : Layer 1 Roughness Scale (Shininess of primary cloth)\n"
            "      c9.xy  : Detail Normal 2 UV Tiling Rate (Stitch pattern scale across suit, default 15.0)\n"
            "      c11.xy : Detail Normal 1 UV Tiling Rate (Fabric weave density across suit, default 30.0)\n"
            "      c14.w  : Detail Normal 1 Relief Depth (Weave bump intensity)\n"
            "      c16.y  : Detail Normal 2 Relief Depth (Stitch bump intensity)\n"
            "  - Usage: General superhero suits, cloth, leathers, equipment, and environment props.\n\n"
            "• Iron Man Metallic Flake Armor [ID: 2331154, PS 234582]\n"
            "  - Source: Iron Man Mark IV Iconic (charactermesh__ironman__markiviconic...)\n"
            "  - Texture Slots:\n"
            "      t0 : Metallic Base Coat Albedo (Car-paint finish diffuse - hot-rod red/gold, BC1_SRGB)\n"
            "      t1 : Metallic Specular Reflectance & Roughness (Clearcoat gloss & metallicity, BC1)\n"
            "      t2 : Tangent Surface Normal Map (Panel bevels, bolt recesses, panel lines, BC5)\n"
            "      t3 : Material BRDF LUT (4x4 Engine Specular Lookup)\n"
            "  - Key Parameters (Pass 4):\n"
            "      c0.xyz : Armor Base Color Tint (RGB color multiplier for metallic car-paint)\n"
            "      c1.xy  : Armor Surface UV Tiling Rate (Scales albedo, roughness, and normals, default 8.0)\n"
            "      c3.z   : Clearcoat Specular Reflection Brightness (Direct environmental reflection intensity)\n"
            "      c4.y   : Metallic Flake Sparkle UV Tiling Rate (Density of micro-flake sparkles)\n"
            "      c5.x   : Metallic Flake Sparkle Multiplier (Glitter/flake intensity under direct light)\n"
            "      c5.y   : Clearcoat Surface Roughness Scale (Mirror chrome vs satin/matte metal)\n"
            "      c5.z   : Specular Highlight Color Balance (Dielectric clearcoat vs colored metal reflection)\n"
            "      c7.y   : Anisotropic Highlight Exponent (Elongation of light reflection across curved plates)\n"
            "  - Usage: High-tech armor plates, metallic car finishes, chrome, robot shells.\n\n"
            "• Skin / Face Multi-Layer SSS [ID: 2664202, PS 229474]\n"
            "  - Source: Tony Stark Default (charactermesh__tony_stark__default...)\n"
            "  - Texture Slots:\n"
            "      t0 : Epidermal Outer Skin Albedo (Dermis face tone, freckles, stubble, BC1_SRGB)\n"
            "      t4 : Epidermal Skin Pore Normal Map (Micro-pores & fine creases, BC5)\n"
            "      t3 : Epidermal Micro-Gloss / Roughness Map (Forehead, cheek, lip highlights, BC4)\n"
            "      t12: Subdermal Blood Hemoglobin Albedo (Deep vascular layer for red SSS glow, BC1_SRGB)\n"
            "      t7 : Subdermal Deep Tissue Normal Map (Subcutaneous contours, BC5)\n"
            "      t2 : Subdermal Scatter Radius Depth Map (Light penetration depth, BC4)\n"
            "      t8 : Macro Tangent Facial Normal Map (High-res face sculpt: wrinkles, folds, BC5)\n"
            "      t10: Epidermal-to-Subdermal Blend Mask (R=Dermis, G=Subdermal, B=Radius, A=Cartilage, BC3)\n"
            "      t14: Facial Curvature Translucency Depth Mask (Ears, nostrils, thin cartilage, BC4)\n"
            "  - Key Parameters (Pass 4):\n"
            "      c0.xyz : Subdermal Blood Scatter Tint (Deep vascular hemoglobin red scatter)\n"
            "      c1.xyz : Facial Hair / Stubble Color Tint (Beard, mustache, eyebrow stubble color)\n"
            "      c2.xyz : Lip / Mucosa Tone Color Tint (Lip redness and oral mucosal tones)\n"
            "      c3.xyz : Epidermal Outer Skin Tint (Adjusts skin tone, ethnicity, and complexion)\n"
            "      c7.xy  : Skin Pore Normal UV Tiling Rate (Pore density across face, default 10.0)\n"
            "      c9.z   : Epidermal Scattering Radius (Light penetration distance into outer skin)\n"
            "      c10.x  : Subdermal Blood Transmission Depth (Red backlight transmission through ears/nose)\n"
            "      c16.w  : Lip Moisture Wetness Multiplier (High specular mirror reflection on wet lips)\n"
            "  - Usage: Realistic human faces, hands, skin, and biological tissue.\n\n"
            "• Captain America Cel-Shade (Comic Toon) [ID: 3903172, PS 312260]\n"
            "  - Source: Captain America Cel-Shaded (charactermesh__captain_america__celshade_o26...)\n"
            "  - Texture Slots:\n"
            "      t0 : Base Comic Diffuse Albedo (Flat cartoon / comic lit tone, BC1_SRGB)\n"
            "      t1 : Stepped Comic Toon Lighting Ramp (1D stepped transfer function for N*L lighting, R8)\n"
            "      t4 : Shadow Tone Diffuse Map (Dark comic ink shadow tone, BC1_SRGB)\n"
            "      t6 : Halftone Comic Dot Pattern (Screen-tone halftone dot raster for shadow penumbra, BC1)\n"
            "      t2 : Cel Shading Tangent Normal Map (Surface normal direction for light cutoffs, BC5)\n"
            "      t3 : Base Comic Line / Accent Layer (Accent seams & comic inking, BC1_SRGB)\n"
            "  - Key Parameters (Pass 3):\n"
            "      c0.xyz : Base Comic Color Tint (Color multiplier for lit comic cel areas)\n"
            "      c3.xyz : Shadow Tone Tint Multiplier (Color multiplier applied to comic shadows)\n"
            "      c4.xyz : Shadow Tone Tint Offset (Color offset shifted into dark shadow crevices)\n"
            "      c8.xyz : Comic Toon Step Lighting Thresholds (Angle where bright tone cuts into shadow)\n"
            "      c8.w   : Halftone Screen Tone Dot Blend (Visibility of halftone raster dots inside shadows)\n"
            "      c10.xy : Halftone Screen Tone Dot UV Tiling (Frequency and size of halftone dots)\n"
            "  - Usage: Comic-book art style, animated or stylized superhero figures.\n\n"
            "• Captain America Cel-Outline (Ink Hull) [ID: 4007605, PS 312318]\n"
            "  - Source: Captain America Cel-Shaded (charactermesh__captain_america__celshade_o26...)\n"
            "  - Texture Slots:\n"
            "      t1 : Inverted-Hull Silhouette Normal Expander (Vertex extrusion normal map, BC5)\n"
            "      t2 : Solid Ink Border Albedo (Pure black comic drawing ink color, BC1_SRGB)\n"
            "      t3 : Outline Color Accent Map (Colored outline line art diffuse, BC1_SRGB)\n"
            "      t4 : Line Width Modulation Mask (Modulates line thickness along creases, R8)\n"
            "  - Key Parameters (Pass 3):\n"
            "      c0.xyz : Outline Ink Color ([0,0,0]=pure black ink, [1,1,1]=white outline, [1,0,0]=red)\n"
            "      c0.w   : Outline Line Opacity (1.0 = solid opaque ink, 0.0 = completely hidden)\n"
            "      c6.xyzw: Silhouette Edge Detection Sensitivity (Angle threshold for triggering lines)\n"
            "      c7.w   : Outline Thickness Scale Factor (Overall width/thickness of drawn comic ink lines)\n"
            "      c12.z  : Distance Outline Scaling Factor (Maintains consistent line width with camera distance)\n"
            "  - Usage: Hard comic outlines around characters and meshes.\n\n"
            "• Glass / Sunglasses / Visor [ID: 3895059, PS 310762]\n"
            "  - Source: Captain America Sunglasses (charactermesh__dbi_captain_sunglasses...)\n"
            "  - Texture Slots:\n"
            "      t12: Glass Transmission Tint Albedo (Transparent lens glass tint - smoked/amber/blue, BC1)\n"
            "      t14: Secondary Lens Gradient Tint Map (Top-to-bottom sunglasses gradient tint, BC1)\n"
            "      t19: Lens Transmission / Opacity Mask (Alpha mask separating glass from solid frame, BC3)\n"
            "      t22: Macro Glass Surface Normal Map (Lens curvature & frame bevels, BC5)\n"
            "      t0 : Frame Micro-Normal Map (Brushed metal / mold plastic normal on frame & arms, BC5)\n"
            "      t1 : Lens Surface Specular Gloss Map (Mirror polish reflectance on glass face, BC4)\n"
            "  - Key Parameters (Pass 4):\n"
            "      c0.xyz : Lens Glass Base Color Tint (RGB color multiplier for transparent lens transmission)\n"
            "      c1.xyz : Lens Frame Material Tint (RGB color multiplier for frame and arms)\n"
            "      c3.xyz : Secondary Tint / Gradient Lens Color (Lower gradient tint for sunglasses)\n"
            "      c14.xy : Specular Reflection Glossiness (Sharpness of mirror reflection on glass)\n"
            "      c18.z  : Lens Specular Reflection Intensity (Mirror highlight brightness on front glass face)\n"
            "      c22.x  : Glass Refraction Index of Refraction (Fresnel edge reflection exponent)\n"
            "      c26.z  : Lens Alpha Transparency / Transmission Factor (0.1 = clear, 0.5 = medium, 0.9 = dark)\n"
            "  - Usage: Helmet visors, sunglasses, cockpit glass, holographic projectors.\n\n"
            "• Fabric Micro-Weave [ID: 4073841, PS 320900]\n"
            "  - Source: Spider-Man Classic Suit (charactermesh__spiderman__classic_01...)\n"
            "  - Texture Slots:\n"
            "      t0 : Layer 1 Base Albedo (Classic Red Suit Fabric Diffuse, BC1_SRGB)\n"
            "      t15: Layer 2 Base Albedo (Classic Blue Suit Fabric Diffuse, BC1_SRGB)\n"
            "      t17: Layer 3 Base Albedo (Black Webbing & Chest Spider Symbol Diffuse, BC1_SRGB)\n"
            "      t18: Layer 4 Base Albedo (Back Spider Emblem & Accent Trim Diffuse, BC1_SRGB)\n"
            "      t19: Multi-Layer Composite Blend Mask (Channel array separating red, blue, web, crest, BC3)\n"
            "      t8 : Macro Tangent Normal Map (Muscular anatomy & suit sculpt, BC5)\n"
            "      t4 : Micro-Weave Detail Normal 1 (Dense cross-stitch micro-weave, BC5)\n"
            "      t6 : Micro-Weave Detail Normal 2 (Honeycomb / secondary weave pattern, BC5)\n"
            "      t2 : Web Line Relief Normal Map (Raised 3D web lines & spider crest bevel, BC5)\n"
            "  - Key Parameters (Pass 4):\n"
            "      c0.xyz : Layer 1 Diffuse Tint (Classic red suit fabric albedo tint)\n"
            "      c1.xyz : Layer 2 Diffuse Tint (Classic blue suit fabric albedo tint)\n"
            "      c2.xyz : Layer 3 Diffuse Tint (Black webbing and chest spider emblem tint)\n"
            "      c3.xyz : Layer 4 Diffuse Tint (Back spider symbol and accent trim tint)\n"
            "      c7.xy  : Micro-Weave 1 UV Tiling Rate (Weave density, default 30.0x30.0)\n"
            "      c8.xy  : Micro-Weave 2 UV Tiling Rate (Secondary weave density, default 32.0x32.0)\n"
            "      c9.xy  : Web Line Relief UV Tiling Rate (Raised 3D web line normal scale, default 6.0x6.0)\n"
            "      c14.z  : Micro-Weave 1 Relief Depth (Bump depth of cross-stitch weave)\n"
            "      c15.w  : Micro-Weave 2 Relief Depth (Bump depth of honeycomb weave)\n"
            "      c19.z  : Raised Web Line Bump Depth (3D height and bevel intensity of raised webbing)\n"
            "  - Usage: Intricate spandex, woven superhero suits, detailed tactical gear.\n\n"
            "• Solid Opaque / Prop (Rigid Metallic/Plastic) [ID: 2259814, PS 290851 & 290852]\n"
            "  - Source: Black Widow Default (charactermesh__black_widow__default...)\n"
            "  - Texture Slots:\n"
            "      t1 (Pass 3) / t0 (Pass 4): Base Diffuse / Albedo Map (Rigid prop surface color, BC1)\n"
            "      t2 (Pass 3) / t1 (Pass 4): Tangent Surface Normal Map (Prop sculpt, grooves & bevels, BC5)\n"
            "      t3 (Pass 3) / t2 (Pass 4): Specular / Roughness Response Map (Surface gloss & reflectivity, BC1)\n"
            "      t0 (Pass 3): Ambient Occlusion / Cavity Mask (Crevice contact shadows, BC4)\n"
            "      t4 (Pass 3): Prop Accent Diffuse Tint Map (Accent colors, BC1_SRGB)\n"
            "  - Key Parameters:\n"
            "      Pass 4 c0.xyzw: PBR Dielectric Fresnel [IOR=1.33, F0=0.05, Roughness=0.4, Specular=0.208]\n"
            "      Pass 4 c1.xyzw: Clearcoat & Metalness [Gloss=1.0, Exponent=0.757, Metal=0.0, AO=1.0]\n"
            "      Pass 3 c1.xyz : Prop Diffuse Color Tint (RGB multiplier for prop diffuse map)\n"
            "  - Usage: Firearms, weapons, holsters, armor plates, belts, rigid gear, and non-biological props.\n\n"
            "=======================================================================\n"
            "2. TEXTURE FORMATS & ENGINE MAPPING\n"
            "-----------------------------------------------------------------------\n"
            "• Diffuse / Albedo: BC1_SRGB (or BC7 for high quality 4K textures).\n"
            "• Normal Maps: BC5 (Two-channel compressed tangent-space normals).\n"
            "    Red = X (+Right), Green = Y (+Up). Blue (Z) is computed via sqrt(1 - x^2 - y^2).\n"
            "• Surface / Roughness: BC4 (Single-channel).\n"
            "    White (1.0) = fully rough / diffuse. Black (0.0) = mirror smooth / glossy.\n"
            "• Mask Arrays: BC1 / BC3 / BC4 / BC7.\n"
            "    Packs roughness, metallic, ambient occlusion, or layer blend masks."
        )
        info.setPlainText(guide_text)
        v.addWidget(info)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.exec()

    def add_replace_asset_or_file(self):
        if not self.ensure_mod():
            return
        items = [
            "Create a new material from a Preset (PBR, Iron Man, Skin, Cel-Shade, Glass...)",
            "Create a new material from an existing outfit / game asset",
            "Replace outfit model (glTF)",
            "Replace weapon or prop model (glTF)",
            "Import DRM (.drm) - replace game DRM or add new DRM",
            "Replace a game file or audio stream (.mul, sound bank)",
            "Replace an outfit texture from an image",
            "Edit an existing material (textures & parameters)"
        ]
        dlg = QDialog(self); dlg.setWindowTitle("Create or Replace Asset"); dlg.resize(560, 320)
        v = QVBoxLayout(dlg); v.addWidget(QLabel("Choose what kind of game asset to create or replace:"))
        lst = QListWidget()
        for it in items:
            lst.addItem(it)
        lst.setCurrentRow(0)
        v.addWidget(lst)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() != QDialog.Accepted or not lst.currentItem():
            return
        row = lst.currentRow()
        if row == 0:
            self.add_preset_material()
        elif row == 1:
            self.add_new_material()
        elif row in (2, 3):
            self.add_model()
        elif row == 4:
            self.add_import_drm()
        elif row == 5:
            self.add_replace_file()
        elif row == 6:
            self.add_replace_texture()
        elif row == 7:
            self.add_edit_material()

    def add_import_drm(self):
        if not self.ensure_mod():
            return
        from ..modding.workspace import drm_names
        dlg = QDialog(self)
        dlg.setWindowTitle("Import DRM File")
        dlg.resize(650, 320)
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel("Import a DRM file directly into the mod archive.\n"
                           "You can replace an existing game DRM or add a new DRM under a game path."))

        mode_box = QGroupBox("Target in Game")
        mv = QVBoxLayout(mode_box)
        rb_replace = QRadioButton("Replace an existing game DRM")
        rb_add = QRadioButton("Add a new DRM (custom path)")
        rb_replace.setChecked(True)
        mv.addWidget(rb_replace)

        f_replace = QWidget(); rf = QHBoxLayout(f_replace); rf.setContentsMargins(20, 0, 0, 0)
        drm_combo = QComboBox()
        drm_combo.setEditable(True)
        drms = sorted(drm_names(self.fs, prefix=None)) if self.fs else []
        drm_combo.addItems(drms)
        rf.addWidget(QLabel("Existing DRM:")); rf.addWidget(drm_combo, 1)
        mv.addWidget(f_replace)

        mv.addWidget(rb_add)
        f_add = QWidget(); af = QHBoxLayout(f_add); af.setContentsMargins(20, 0, 0, 0)
        custom_path = QLineEdit()
        custom_path.setPlaceholderText(r"pcx64-w\my_custom_drm.drm")
        af.addWidget(QLabel("New DRM path:")); af.addWidget(custom_path, 1)
        mv.addWidget(f_add)
        v.addWidget(mode_box)

        def sync_mode():
            is_rep = rb_replace.isChecked()
            drm_combo.setEnabled(is_rep)
            custom_path.setEnabled(not is_rep)
        rb_replace.toggled.connect(lambda *_: sync_mode())
        sync_mode()

        fv = QWidget(); fh = QHBoxLayout(fv); fh.setContentsMargins(0, 0, 0, 0)
        file_edit = QLineEdit()
        b_browse = QPushButton("Browse...")
        fh.addWidget(QLabel("DRM file on disk:")); fh.addWidget(file_edit, 1); fh.addWidget(b_browse)
        v.addWidget(fv)

        cb_compress = QCheckBox("Compress with CDRM (recommended)")
        cb_compress.setChecked(True)
        v.addWidget(cb_compress)

        def browse():
            f, _ = QFileDialog.getOpenFileName(dlg, "Choose DRM File", str(self.mod_dir or ""),
                                               "DRM files (*.drm);;All files (*)")
            if f:
                file_edit.setText(f)
                chosen_p = Path(f)
                if rb_add.isChecked():
                    if not custom_path.text().strip():
                        custom_path.setText(f"pcx64-w\\{chosen_p.name}")
                elif rb_replace.isChecked():
                    m = [d for d in drms if Path(d).name.lower() == chosen_p.name.lower()]
                    if m:
                        drm_combo.setCurrentText(m[0])
        b_browse.clicked.connect(browse)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        v.addWidget(bb)

        if dlg.exec() != QDialog.Accepted:
            return

        local_file = file_edit.text().strip()
        if not local_file or not Path(local_file).is_file():
            QMessageBox.warning(self, "Import DRM", "Please choose a valid DRM file on disk.")
            return

        if rb_replace.isChecked():
            target_drm = drm_combo.currentText().strip()
            if not target_drm:
                QMessageBox.warning(self, "Import DRM", "Please choose or type the existing DRM to replace.")
                return
        else:
            target_drm = custom_path.text().strip()
            if not target_drm:
                target_drm = f"pcx64-w\\{Path(local_file).name}"

        if not target_drm.lower().endswith(".drm"):
            target_drm += ".drm"
        if "\\" not in target_drm and "/" not in target_drm:
            target_drm = f"pcx64-w\\{target_drm}"

        lst = self.spec.setdefault("files", [])
        ent = {
            "path": target_drm,
            "file": self.rel(local_file),
            "allow_drm": True,
            "compress": cb_compress.isChecked()
        }
        idx = len(lst)
        for i, x in enumerate(lst):
            if str(x.get("path", "")).lower() == target_drm.lower():
                lst[i] = ent
                idx = i
                break
        else:
            lst.append(ent)
        self.refresh_tree(select={"kind": "file", "drm": None, "list": "files", "index": idx})
        self.log_line(f"Imported DRM {target_drm} <- {Path(local_file).name}")

    def choose_outfit(self, title: str) -> Optional[str]:
        from ..modding.workspace import drm_names
        mine = [m for m in (self.new_outfit_mesh(no) for no in self.spec.get("new_outfits") or []) if m]
        return pick_from_list(self, title, "Asset (bold = this mod's new outfits and assets it already changes):",
                              drm_names(self.fs, prefix=None) if self.fs else [], mine + [d for d in self.spec["targets"] if d not in mine])

    def _with_outfit(self, title: str, then: Callable):
        drm = self.choose_outfit(title)
        if drm:
            self.tspec(drm)
            self.ensure_outfit(drm, lambda o: then(drm, o))

    def add_model(self):
        def go(drm, o):
            f, _ = QFileDialog.getOpenFileName(self, f"glTF of the whole model of {short(drm)}", str(self.mod_dir or ""),
                                               "glTF (*.glb *.gltf)")
            if not f:
                return
            self.tspec(drm)["model"] = {"glb": self.rel(f)}
            self.refresh_tree(select={"kind": "model", "drm": drm, "list": None, "index": 0})
        self._with_outfit("Replace the model of...", go)

    OTHER = "(a material from another outfit...)"

    def _pick_material_any(self, o, title: str, then: Callable[[int], None]) -> None:
        """Pick a material of outfit ``o``, or of any other outfit (that outfit is only read; it does
        not become a target of the mod)."""
        items = [f"{mid}   slot {s}" for s, mid in enumerate(o.materials)] + \
                [f"{mid}   ({short(d)})" for mid, d in sorted(o.all_materials.items()) if mid not in o.materials]
        dlg = MaterialPicker(self, o, o.drm, title, items, self.OTHER)
        if not dlg.exec() or dlg.choice is None:
            return
        r = dlg.choice
        if r != self.OTHER:
            then(int(r)); return
        other = self.choose_outfit("Copy a material from which outfit?")
        if not other:
            return
        def got(o2):
            mid = self._pick_material(o2, f"{title} ({short(other)})")
            if mid is not None:
                self.log_line(f"material {mid} comes from {short(other)}; the build finds it there by itself")
                then(mid)
        self.ensure_outfit(other, got)

    def _pick_material(self, o, title) -> Optional[int]:
        items = [f"{mid}   slot {s}" for s, mid in enumerate(o.materials)] + \
                [f"{mid}   ({short(d)})" for mid, d in sorted(o.all_materials.items()) if mid not in o.materials]
        r = pick_from_list(self, title, "Material (the outfit's own slots first):", items)
        return int(r.split()[0]) if r else None

    def add_edit_material(self):
        def go(drm, o):
            mid = self._pick_material(o, "Edit material")
            if mid is None:
                return
            lst = self.tspec(drm).setdefault("edit_materials", [])
            if not any(int(x["id"]) == mid for x in lst):
                lst.append({"id": mid, "textures": {}, "params": {}})
            idx = next(i for i, x in enumerate(lst) if int(x["id"]) == mid)
            self.refresh_tree(select={"kind": "material", "drm": drm, "list": "edit_materials", "index": idx})
        self._with_outfit("Edit a material of...", go)

    def _target_outfit_for_new_material(self) -> Optional[str]:
        """Get the outfit to attach a new material to, without asking if unambiguous."""
        # 1. If an asset/material is currently selected, use its outfit
        if self.sel and self.sel.get("drm"):
            return self.sel["drm"]
        # 2. If the mod only has one target outfit, use it automatically
        targets = list(self.spec.get("targets", {}).keys())
        if len(targets) == 1:
            return targets[0]
        # 3. If there are multiple target outfits in the mod, let the user pick among those
        if len(targets) > 1:
            return pick_from_list(self, "Outfit for New Material", "Which outfit in this mod will use this material?", targets)
        # 4. If the mod has no outfits yet, prompt the user to choose an outfit
        return self.choose_outfit("Outfit for New Material")

    def add_preset_material(self):
        if not self.ensure_mod():
            return
        # Pick the preset first! No outfit prompt upfront.
        dlg = QDialog(self)
        dlg.setWindowTitle("Choose a Curated Shader Preset")
        dlg.resize(780, 480)
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel("Select a curated shader preset to create a new material:"))
        
        p_list = QListWidget()
        for p in PRESET_MATERIALS:
            p_list.addItem(f"{p['label']}   [ID: {p['id']}]\n  {p['description']}")
        p_list.setCurrentRow(0)
        v.addWidget(p_list, 1)
        
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        
        if dlg.exec() != QDialog.Accepted or p_list.currentRow() < 0:
            return
        chosen = PRESET_MATERIALS[p_list.currentRow()]
        tpl = chosen["id"]
        default_name = chosen["label"].split()[0].lower() + "_mat"
        
        name, ok = QInputDialog.getText(self, "New Material Name",
                                        f"Name for {chosen['label']} (match your Blender mesh material):",
                                        text=default_name)
        if not ok or not name:
            return

        drm = self._target_outfit_for_new_material()
        if not drm:
            return
        
        pdrm = chosen.get("drm")
        if pdrm:
            s_list = self.tspec(drm).setdefault("search", [])
            if pdrm not in s_list:
                s_list.append(pdrm)
                self.log_line(f"added {short(pdrm)} to search DRMs for preset {chosen['label']}")
        
        lst = self.tspec(drm).setdefault("new_materials", [])
        lst.append({"name": name, "copy_of": tpl, "textures": {}, "params": {}})
        self.log_line(f"created new preset material '{name}' (copy of {tpl} from {chosen['label']})")
        self.refresh_tree(select={"kind": "material", "drm": drm, "list": "new_materials", "index": len(lst) - 1})

    def add_new_material(self):
        if not self.ensure_mod():
            return
        def go(drm, o):
            def made(tpl):
                # Suggest descriptive default name if preset
                default_name = f"mat_{tpl}"
                for p in PRESET_MATERIALS:
                    if p["id"] == tpl:
                        short_pname = p["label"].split()[0].lower() + "_mat"
                        default_name = short_pname
                        # Also automatically add the preset's source DRM to search if not already present
                        pdrm = p.get("drm")
                        if pdrm:
                            s_list = self.tspec(drm).setdefault("search", [])
                            if pdrm not in s_list:
                                s_list.append(pdrm)
                                self.log_line(f"added {short(pdrm)} to search DRMs for preset {p['label']}")
                        break
                name, ok = QInputDialog.getText(self, "New material", "Name (use it as the Blender material name):",
                                                text=default_name)
                if not ok or not name:
                    return
                lst = self.tspec(drm).setdefault("new_materials", [])
                lst.append({"name": name, "copy_of": tpl, "textures": {}, "params": {}})
                self.refresh_tree(select={"kind": "material", "drm": drm, "list": "new_materials", "index": len(lst) - 1})
            self._pick_material_any(o, "New material: copy of", made)
        self._with_outfit("New material for which outfit (the one whose model uses it)?", go)

    def add_replace_texture(self):
        def go(drm, o):
            dlg = TexturePicker(self, drm, None, [], allow_new=False, title="Texture to replace")
            if not dlg.exec() or not isinstance(dlg.choice, int):
                return
            f, _ = QFileDialog.getOpenFileName(self, f"Image replacing texture {dlg.choice}", str(self.mod_dir or ""),
                                               "Images (*.png *.tga *.jpg *.jpeg *.dds)")
            if not f:
                return
            lst = self.tspec(drm).setdefault("replace", [])
            lst.append({"type": "texture", "id": int(dlg.choice), "file": self.rel(f)})
            self.refresh_tree(select={"kind": "texture", "drm": drm, "list": "replace", "index": len(lst) - 1})
        self._with_outfit("Replace a texture of...", go)

    def add_new_texture(self):
        def go(drm, o):
            dlg = TexturePicker(self, drm, None, [], allow_new=False, title="New texture: take format and size from")
            if not dlg.exec() or not isinstance(dlg.choice, int):
                return
            f, _ = QFileDialog.getOpenFileName(self, "Image for the new texture", str(self.mod_dir or ""),
                                               "Images (*.png *.tga *.jpg *.jpeg *.dds)")
            if not f:
                return
            name, ok = QInputDialog.getText(self, "New texture", "Name:", text=Path(f).stem.lower())
            if not ok or not name:
                return
            idx = self.add_new_texture(drm, {"name": name, "file": self.rel(f), "like": int(dlg.choice)})
            self.refresh_tree(select={"kind": "texture", "drm": drm, "list": "new_textures", "index": idx})
        self._with_outfit("New texture for...", go)

    def add_new_texture(self, drm: str, entry: dict) -> int:
        """Add a new texture; one with the same name is replaced (two would get one id)."""
        lst = self.tspec(drm).setdefault("new_textures", [])
        for i, x in enumerate(lst):
            if x.get("name") == entry["name"]:
                lst[i] = entry
                self.log_line(f"new texture '{entry['name']}' replaced (now {Path(entry['file']).name}, "
                              f"format of {entry['like']})")
                return i
        lst.append(entry)
        return len(lst) - 1

    # ---- file replacement panel (animations, sounds, whole game files)
    def _file_panel(self):
        w = QWidget(); v = QVBoxLayout(w)
        self.file_title = QLabel(); f = QFont(); f.setBold(True); self.file_title.setFont(f); v.addWidget(self.file_title)
        form = QFormLayout()
        self.file_target = QLabel(); self.file_target.setWordWrap(True)
        self.file_target.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("Game file", self.file_target)
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        self.file_edit = QLineEdit(); self.file_edit.editingFinished.connect(self._file_changed); h.addWidget(self.file_edit)
        b = QPushButton("..."); b.setMaximumWidth(32); b.clicked.connect(self._browse_file); h.addWidget(b)
        form.addRow("Your file", row)
        v.addLayout(form)
        self.file_status = QLabel(); self.file_status.setWordWrap(True); v.addWidget(self.file_status)
        self.file_note = QLabel(); self.file_note.setWordWrap(True); v.addWidget(self.file_note)
        v.addStretch(1)
        return w

    def cur_file(self) -> Optional[dict]:
        s = self.sel
        if not s or s.get("kind") != "file":
            return None
        lst = (self.spec.get("files") or []) if s["list"] == "files" else self.tspec(s["drm"]).get("replace", [])
        return lst[s["index"]] if 0 <= s["index"] < len(lst) else None

    def fill_file(self):
        x = self.cur_file(); s = self.sel
        if x is None or not s:
            return
        self._filling = True
        if s["list"] == "files":
            path = str(x.get("path", ""))
            is_drm = path.lower().endswith(".drm")
            if is_drm:
                self.file_title.setText(f"DRM package imported  -  {Path(path).name}")
                self.file_target.setText(path)
                self.file_note.setText("This DRM package will be included in the mod archive to replace or add "
                                       "the game DRM.")
            else:
                self.file_title.setText(f"Whole game file replaced  -  {Path(path).name}")
                self.file_target.setText(path)
                self.file_note.setText("The game's own record is replaced as a whole (e.g. a .mul voice line): the engine "
                                       "finds it by name, and nothing else in the archives changes. The content must "
                                       "still be something the game can play.")
        else:
            rt = _type_id(x.get("type"))
            self.file_title.setText(f"{_type_label(rt).capitalize()} {x['id']} replaced  -  {short(s['drm'])}")
            self.file_target.setText(f"{_type_label(rt)} {x['id']} in {s['drm']}")
            if rt == 6:
                self.file_note.setText("Must be an FSB5 sound bank, wrapped the way the game's sounds are (20 bytes, "
                                       "then 'FSB5'). Export a sound with avtool (raw) to start from one.")
            elif rt == 2:
                self.file_note.setText("A .glb animation (export the clip as GLB, edit it in Blender keeping the bone "
                                       "names, export GLB at 30 fps), or an edited raw animation file.")
            elif rt == 7:
                self.file_note.setText("For a skeleton: a .glb with the bones in their new rest positions (export the "
                                       "skeleton as GLB, move bones in Blender's edit mode, keep the names). Other "
                                       "DTP files are replaced byte for byte.")
            else:
                self.file_note.setText("Replaces the resource payload byte for byte. Export the original first so "
                                       "sizes and any relocation table stay consistent.")
        self.file_edit.setText(x.get("file", ""))
        self._filling = False
        self._file_status()

    def _file_status(self):
        x = self.cur_file()
        if x is None:
            self.file_status.setText("")
            return
        p = self.abs_path(x.get("file", ""))
        if p is None or not p.is_file():
            self.file_status.setText("The file is not there yet.")
            return
        n = p.stat().st_size
        txt = f"{p.name}: {n:,} bytes"
        if p.name.lower().endswith(".drm"):
            txt += " -- DRM package"
        elif self.sel and self.sel.get("list") != "files" and _type_id(x.get("type")) == 6 and n < (8 << 20):
            from ..formats import fsb5
            data = p.read_bytes()
            bad = fsb5.validate(data)
            txt += f" -- {bad}" if bad else " -- OK: " + (fsb5.describe(data) or "FSB5 bank")
        self.file_status.setText(txt)

    def _browse_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Replacement file", str(self.mod_dir or ""), "All files (*)")
        if f:
            self.file_edit.setText(self.rel(f)); self._file_changed()

    def _file_changed(self):
        x = self.cur_file()
        if self._filling or x is None:
            return
        x["file"] = self.file_edit.text().strip()
        self._file_status()
        self.refresh_tree(keep=True)

    def add_replace_file(self):
        if not self.fs:
            self.log_line("open the game folder first")
            return
        drms = list(self.spec.get("targets") or {})
        drms += [m for m in (self.new_outfit_mesh(no) for no in self.spec.get("new_outfits") or []) if m]
        dlg = file_replace_dialog(self, self.fs, drms)
        if not dlg.exec() or not dlg.value:
            return
        v = dlg.value
        if v["kind"] == "resource":
            drm = v["drm"]
            lst = self.tspec(drm).setdefault("replace", [])
            lst.append({"type": v["type"], "id": int(v["id"]), "file": self.rel(v["file"])})
            self.refresh_tree(select={"kind": "file", "drm": drm, "list": "replace", "index": len(lst) - 1})
        else:
            lst = self.spec.setdefault("files", [])
            ent = {"path": v["path"], "file": self.rel(v["file"])}
            if v.get("allow_drm") or str(v["path"]).lower().endswith(".drm"):
                ent["allow_drm"] = True
            idx = len(lst)
            for i, x in enumerate(lst):
                if str(x.get("path", "")).lower() == v["path"].lower():
                    lst[i] = ent; idx = i; break
            else:
                lst.append(ent)
            self.refresh_tree(select={"kind": "file", "drm": None, "list": "files", "index": idx})

    def remove_asset(self):
        s = self.sel
        if not s:
            return
        if s["kind"] == "newoutfit":
            lst = self.spec.get("new_outfits") or []
            if 0 <= s["index"] < len(lst):
                lst.pop(s["index"])
            if not lst:
                self.spec.pop("new_outfits", None)
            self.sel = None
            self.refresh_tree()
            return
        if s["kind"] == "outfit":
            (self.spec.get("outfit_info") or {}).pop(s["list"], None)
            self.sel = None
            self.refresh_tree()
            return
        if s["kind"] == "file" and s["list"] == "files":
            lst = self.spec.get("files") or []
            if 0 <= s["index"] < len(lst):
                lst.pop(s["index"])
            if not lst:
                self.spec.pop("files", None)
            self.sel = None
            self.refresh_tree()
            return
        t = self.tspec(s["drm"])
        if s["kind"] == "model":
            t.pop("model", None); t.pop("part_slots", None)
        else:
            t[s["list"]].pop(s["index"])
        if not any(t.get(k) for k in ("model", "new_materials", "edit_materials", "new_textures", "replace",
                                      "materials", "part_slots")):
            self.spec["targets"].pop(s["drm"], None)
        self.sel = None
        self.refresh_tree()
        self.update_3d_preview_for_outfit()

    # ------------------------------------------------------------------ mod folder
    def rel(self, f: str) -> str:
        if self.mod_dir:
            try:
                return str(Path(f).resolve().relative_to(self.mod_dir.resolve()))
            except ValueError:
                return str(Path(f))
        return f

    def abs_path(self, f: str) -> Optional[Path]:
        if not f:
            return None
        p = Path(f)
        return p if p.is_absolute() or not self.mod_dir else self.mod_dir / p

    def built_tiger(self) -> Optional[Path]:
        if not self.mod_dir:
            return None
        p = self.mod_dir / "build" / f"bigfile._mod.{self.spec.get('name', '')}.000.000.tiger"
        return p if p.is_file() else None

    def new_mod(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for the new mod (empty or new)", str(Path(self.game_dir) / "mods"))
        if not d:
            return
        name, ok = QInputDialog.getText(self, "New mod", "Mod name (lower-case letters, digits, _):",
                                        text=Path(d).name.lower().replace(" ", "_"))
        if not ok or not name:
            return
        self.mod_dir = Path(d)
        self.spec = {"name": name, "targets": {}}
        self.outfits.clear()
        self.save(); self._show_mod()

    def ask_open_mod(self):
        d = QFileDialog.getExistingDirectory(self, "Mod folder (with mod.json)", str(Path(self.game_dir) / "mods"))
        if d:
            self.open_mod(d)

    def open_mod(self, d):
        p = Path(d) / "mod.json"
        if not p.is_file():
            QMessageBox.warning(self, "Open mod", f"No mod.json in {d}")
            return
        self.mod_dir = Path(d)
        self.spec = json.loads(p.read_text())
        self.spec.setdefault("targets", {})
        self.outfits.clear()
        self._show_mod()

    def _show_mod(self):
        for no in self.spec.get("new_outfits") or []:
            self.resolve_new_outfit(no, lambda sp: self.refresh_tree(keep=True))
        self.name_edit.setText(self.spec.get("name", ""))
        self.mod_label.setText(f"  {self.mod_dir}")
        self.sel = None
        self.refresh_tree()
        self.update_3d_preview_for_outfit()
        old = [k for k, t in self.spec["targets"].items() if t.get("face_edit") or t.get("face_replace")]
        self.log_line(f"mod: {self.mod_dir} ({len(self.spec['targets'])} outfit(s))" +
                      (f"; {len(old)} outfit(s) use the older face_edit/face_replace entries (still built as before)"
                       if old else ""))

    def save(self) -> bool:
        if not self.mod_dir:
            d = QFileDialog.getExistingDirectory(self, "Mod folder to save into", str(Path(self.game_dir) / "mods"))
            if not d:
                return False
            self.mod_dir = Path(d)
        self.spec["name"] = self.name_edit.text().strip() or self.spec.get("name") or self.mod_dir.name.lower()
        clean = {k: v for k, v in self.spec.items() if k not in ("name", "targets", "outfit_info", "new_outfits")}
        if self.spec.get("new_outfits"):
            clean["new_outfits"] = [{k: v for k, v in no.items() if v not in (None, "", {})}
                                    for no in self.spec["new_outfits"]]
        clean.update({"name": self.spec["name"], "targets": {}})
        oi = {k: {f: x for f, x in v.items() if x not in (None, "") and not f.startswith("_")}
              for k, v in (self.spec.get("outfit_info") or {}).items()}
        if oi:
            clean["outfit_info"] = oi
        for k, t in self.spec["targets"].items():
            t2 = {a: b for a, b in t.items() if b not in ({}, [], None, "")}
            for key in ("new_materials", "edit_materials"):
                for nm in t2.get(key, []):
                    for sub in ("textures", "params"):
                        if not nm.get(sub):
                            nm.pop(sub, None)
            if t2:
                clean["targets"][k] = t2
        (self.mod_dir / "mod.json").write_text(json.dumps(clean, indent=2))
        self.log_line(f"saved {self.mod_dir / 'mod.json'}")
        self.mod_label.setText(f"  {self.mod_dir}")
        return True

    # ------------------------------------------------------------------ new outfits
    def _newoutfit_panel(self):
        from ..modding.catalog import RARITY
        w = QWidget(); v = QVBoxLayout(w)
        self.no_title = QLabel(); f = QFont(); f.setBold(True); self.no_title.setFont(f); v.addWidget(self.no_title)
        lbl_an = QLabel("An extra costume slot for the hero: its own card in the wardrobe and its own model file. "
                        "It starts as a copy of the base outfit (model, materials, colours). If the mod is "
                        "removed while it is equipped, the game falls back to the hero's default outfit.")
        lbl_an.setWordWrap(True)
        v.addWidget(lbl_an)
        form = QFormLayout()
        self.no_key = QLineEdit(); self.no_key.setReadOnly(True)
        form.addRow("Key (fixed: saves remember it)", self.no_key)
        self.no_base = QLabel(); form.addRow("Copy of", self.no_base)
        self.no_name = QLineEdit(); self.no_name.textEdited.connect(self._new_outfit_changed); form.addRow("Name", self.no_name)
        self.no_desc = QPlainTextEdit(); self.no_desc.setMaximumHeight(100)
        self.no_desc.textChanged.connect(self._new_outfit_changed); form.addRow("Description", self.no_desc)
        self.no_rarity = QComboBox(); self.no_rarity.addItems([KEEP] + list(RARITY))
        self.no_rarity.currentTextChanged.connect(self._new_outfit_changed); form.addRow("Rarity", self.no_rarity)
        self.no_comp = QListWidget(); self.no_comp.setMaximumHeight(84)
        self.no_comp.setToolTip("The donor's separate objects (Hulk's torn shirt, a hair piece). Check the ones this "
                                "outfit keeps; an object that is not listed never spawns with the outfit.")
        self.no_comp.itemChanged.connect(self._components_changed)
        form.addRow("Native components", self.no_comp)
        self.no_comp_note = QLabel(); self.no_comp_note.setWordWrap(True)
        form.addRow("", self.no_comp_note)
        self.no_mesh = QLineEdit(); self.no_mesh.setReadOnly(True); form.addRow("Its model file", self.no_mesh)
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        self.no_icon = QLineEdit(); self.no_icon.setPlaceholderText("(the base outfit's icon)")
        self.no_icon.editingFinished.connect(self._new_outfit_changed); h.addWidget(self.no_icon)
        b = QPushButton("..."); b.setMaximumWidth(32); b.clicked.connect(self._browse_new_icon); h.addWidget(b)
        form.addRow("Icon image", row)
        v.addLayout(form)
        lbl_ic = QLabel("The icon is used for the square card (256x256) and the tall card (256x512): it is scaled to "
                        "fill each and the middle is kept. PNG with transparency works.")
        lbl_ic.setWordWrap(True)
        v.addWidget(lbl_ic)
        lbl_nc = QLabel("Native components are the donor outfit's separate objects (a torn shirt, a hair piece): "
                        "the game only shows them when the outfit's own row in the hero's binding table lists "
                        "them, which is what these checkboxes write. Leave the stock hair out when the mod has "
                        "hair of its own.")
        lbl_nc.setWordWrap(True)
        v.addWidget(lbl_nc)
        hb = QHBoxLayout()
        b = QPushButton("Give it a model (glTF)..."); b.clicked.connect(self._new_outfit_model); hb.addWidget(b)
        b = QPushButton("Save the base outfit's icons as PNG..."); b.clicked.connect(self._export_base_icons); hb.addWidget(b)
        hb.addStretch(1)
        v.addLayout(hb)
        self.no_warn = QLabel(); self.no_warn.setStyleSheet("color: #d0503c"); self.no_warn.setWordWrap(True)
        v.addWidget(self.no_warn)
        v.addStretch(1)
        return w

    def new_outfit_mesh(self, no: dict) -> Optional[str]:
        """The mesh DRM name of a new outfit (known once resolved; resolving reads the game)."""
        r = getattr(self, "_no_resolved", {}).get((self.spec.get("name"), no.get("key"), no.get("base")))
        return r.mesh if r else None

    def resolve_new_outfit(self, no: dict, then: Callable):
        from ..modding import api, manager as MG, newoutfits as NO
        self.__dict__.setdefault("_no_resolved", {})
        k = (self.spec.get("name"), no.get("key"), no.get("base"))
        if k in self._no_resolved:
            then(self._no_resolved[k]); return
        mod = self.spec.get("name") or "mod"
        gd = Path(self.game_dir)
        def go(cat):
            def work(worker=None):
                return NO.resolve(self.fs, mod, no, cat, MG.registry(gd) / "hero_puppets.json")
            def done(sp):
                self._no_resolved[k] = sp
                api.ALIASES[sp.mesh] = sp.base_mesh
                then(sp)
            self.run(work, on_result=done, busy="finding the hero's costume files (the first time per hero takes a minute)")
        self.load_catalog(go)

    def add_new_outfit(self):
        if not self.ensure_mod():
            return
        def go(cat):
            from ..modding.newoutfits import records
            outs = [it for it in cat.items if it.kind == "PlayerOutfit" and it.outfit is not None]
            od = cat.outfits
            rows, seen = [], set()
            for it in outs:
                key = od.cstr(od.s0.get(it.outfit)) if od is not None else None
                if key and key not in seen:
                    seen.add(key)
                    rows.append(f"{key}   |  {it.hero}  |  {it.name}")
            r = pick_from_list(self, "New outfit", "Start from a copy of (the outfit's model, materials and colours):", sorted(rows))
            if not r:
                return
            base = r.split()[0]
            name, ok = QInputDialog.getText(self, "New outfit", "Name shown on the card:", text="My Outfit")
            if not ok or not name:
                return
            key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "outfit"
            lst = self.spec.setdefault("new_outfits", [])
            used = {x.get("key") for x in lst}
            k2, n = key, 2
            while k2 in used:
                k2 = f"{key}_{n}"; n += 1
            lst.append({"key": k2, "base": base, "name": name, "rarity": "legendary"})
            self.refresh_tree(select={"kind": "newoutfit", "drm": None, "list": "new_outfits", "index": len(lst) - 1})
        self.load_catalog(go)

    WEAPON_BASES = {
        "Captain America shield": ("shield", "captain_america",
                                   "charactermesh__wp_shield_captain_america__default__shield__shield__default"),
        "Thor hammer (Jane Foster can use it too)": ("hammer", "thor",
                                                     "charactermesh__wp_hammer_thor__default__body__body__default"),
    }

    def add_new_weapon(self):
        """A brand-new shield or hammer design: a new mesh DRM (copy of the stock weapon) with your model,
        plus the catalogue entry the weapon selectors read.  Written into mod.json as new_weapon_meshes,
        a target for the mesh and new_weapons, so it can be edited like any other target afterwards."""
        if not self.ensure_mod():
            return
        from ..modding import weapons as WP, packager as PK, newoutfits as NO
        import shutil
        labels = list(self.WEAPON_BASES)
        r = pick_from_list(self, "New weapon", "What kind of weapon (the stock one it is copied from):", labels)
        if not r:
            return
        kind, hero, base = self.WEAPON_BASES[r]
        name, ok = QInputDialog.getText(self, "New weapon", "Name shown in the weapon selector:", text="My " + kind.title())
        if not ok or not name.strip():
            return
        glb, _ = QFileDialog.getOpenFileName(self, "Your model (.glb / .gltf) - cancel to add it later",
                                             str(self.mod_dir), "glTF (*.glb *.gltf)")
        icon, _ = QFileDialog.getOpenFileName(self, "Thumbnail for the selector (PNG, up to 256x256 and 256 KB)",
                                              str(self.mod_dir), "PNG (*.png)")
        if not icon:
            QMessageBox.information(self, "New weapon", "A thumbnail is needed: the selector lists every weapon with one.")
            return
        bad = WP.icon_problem(Path(icon))
        if bad:
            QMessageBox.warning(self, "New weapon", f"Thumbnail not usable: {bad}")
            return
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or kind
        used = {x.get("key") for x in self.spec.get("new_weapon_meshes") or []}
        k2, n = key, 2
        while k2 in used:
            k2 = f"{key}_{n}"; n += 1
        mod = NO._sanitize(re.sub(r"[^a-z0-9]+", "_", (self.name_edit.text() or self.mod_dir.name).lower()).strip("_") or "mod")
        mm = re.fullmatch(r"charactermesh__(.+?)__(.+?)__(.+)", base)
        mesh = f"charactermesh__{mm.group(1)}__{mod}_{k2}__{mm.group(3)}"
        (self.mod_dir / "weapon_icons").mkdir(exist_ok=True)
        shutil.copyfile(icon, self.mod_dir / "weapon_icons" / f"{k2}.png")
        tgt = self.spec["targets"].setdefault(mesh, {})
        if glb:
            shutil.copyfile(glb, self.mod_dir / Path(glb).name)
            tgt["model"] = {"glb": Path(glb).name}
        self.spec.setdefault("new_weapon_meshes", []).append({"key": k2, "base": base})
        route = {"part": "Shield" if kind == "shield" else "Body", "held": {"path": mesh}, "projectile": {"path": mesh}}
        block = self.spec.setdefault("new_weapons", {"schema_version": WP.SCHEMA, "entries": []})
        block["entries"].append({"key": k2, "kind": kind, "label": name.strip(), "icon": f"weapon_icons/{k2}.png",
                                 "routes": {hero: route}})
        self.refresh_tree(select={"kind": "model", "drm": mesh})
        self.log_line(f"new {kind} '{name.strip()}': mesh {mesh}" + ("" if glb else " (no model yet: use 'Create or Replace Asset' on that mesh to add one)"))
        if kind == "hammer":
            self.log_line("  the thrown hammer uses the same model; Jane Foster's hammer is the same design")
            block["entries"][-1]["routes"]["jane_foster"] = dict(route)

    def cur_new_outfit(self) -> Optional[dict]:
        s = self.sel
        if not s or s["kind"] != "newoutfit":
            return None
        lst = self.spec.get("new_outfits") or []
        return lst[s["index"]] if 0 <= s["index"] < len(lst) else None

    def _fill_components(self, no: dict, sp):
        from ..modding import manager as MG, newoutfits as NO
        key = (sp.mod, sp.key, sp.base)
        self.__dict__.setdefault("_no_comps", {})
        got = self._no_comps.get(key)
        if got is not None:
            self._show_components(no, got); return
        cache = MG.registry(Path(self.game_dir)) / "hero_puppets.json"
        def work(worker=None):
            return NO.donor_components(self.fs, sp, cache)
        def done(res):
            self._no_comps[key] = res
            if self.cur_new_outfit() is no:
                self._show_components(no, res)
        self.run(work, on_result=done, busy="reading the donor's native components")

    def _show_components(self, no: dict, res):
        from PySide6.QtWidgets import QListWidgetItem
        comps, donor = res
        rule = no.get("native_components") or {}
        inc = rule.get("include") or []
        inc = [inc] if isinstance(inc, str) else list(inc)
        exc = rule.get("exclude") or []
        exc = [exc] if isinstance(exc, str) else list(exc)
        every = bool(rule) and (not inc or "*" in inc)   # no field = none (as built); "*"/empty = all
        self._filling = True
        self.no_comp.clear()
        for name, cid in comps:
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, (name, cid))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            on = True if every else (name in inc or cid in inc)
            if name in exc or cid in exc:
                on = False
            it.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.no_comp.addItem(it)
        self._filling = False
        self.no_comp.setEnabled(bool(comps))
        self._component_note(no, donor, len(comps))

    def _components_changed(self, *_):
        no = self.cur_new_outfit()
        if self._filling or no is None:
            return
        picked = []
        for k in range(self.no_comp.count()):
            it = self.no_comp.item(k)
            if it.checkState() == Qt.Checked:
                name, cid = it.data(Qt.UserRole)
                picked.append(cid if str(name).startswith("object ") else name)
        if picked:
            no["native_components"] = {"include": picked}
        else:
            no.pop("native_components", None)
        self._component_note(no, None, self.no_comp.count())
        self.refresh_tree(keep=True)

    def _component_note(self, no: dict, donor: Optional[int], total: int):
        # absent field: nothing is inherited yet, exactly as the build does it
        if not total:
            self.no_comp_note.setText("This donor has no separate objects that the game binds to it, so there is "
                                      "nothing to inherit here.")
            return
        kept = sum(1 for k in range(self.no_comp.count()) if self.no_comp.item(k).checkState() == Qt.Checked)
        if not kept:
            self.no_comp_note.setText("Nothing checked: the new outfit spawns none of the donor's own objects.")
            return
        d = f" (donor costume #{donor})" if donor is not None else ""
        self.no_comp_note.setText(f"{kept} of the donor's {total} object(s){d} will spawn with this outfit.")

    def fill_new_outfit(self):
        no = self.cur_new_outfit()
        if no is None:
            return
        self._filling = True
        self.no_title.setText(f"New outfit: {no.get('name') or no.get('key')}")
        self.no_key.setText(no.get("key", ""))
        self.no_base.setText(no.get("base", ""))
        self.no_name.setText(no.get("name", ""))
        self.no_desc.setPlainText(no.get("description", ""))
        self.no_rarity.setCurrentText(no.get("rarity") or KEEP)
        self.no_icon.setText(no.get("icon", ""))
        self.no_mesh.setText(self.new_outfit_mesh(no) or "(working it out...)")
        self.no_warn.setText("")
        self._filling = False
        sel = dict(self.sel)
        def show(sp):
            if self.sel == sel:
                self.no_mesh.setText(sp.mesh)
                self._fill_components(no, sp)
                self.update_3d_preview_for_outfit()
        def fail(e):
            self.no_warn.setText(str(e))
        self.resolve_new_outfit(no, show)

    def _new_outfit_changed(self, *_):
        no = self.cur_new_outfit()
        if self._filling or no is None:
            return
        from ..formats import locstr
        for k, val in (("name", self.no_name.text().strip()), ("description", self.no_desc.toPlainText().strip()),
                       ("rarity", "" if self.no_rarity.currentText() == KEEP else self.no_rarity.currentText()),
                       ("icon", self.no_icon.text().strip())):
            if val:
                no[k] = val
            else:
                no.pop(k, None)
        bad = locstr.supported(self.no_name.text() + self.no_desc.toPlainText())
        self.no_warn.setText(f"Not supported in game text yet: {' '.join(bad)}" if bad else "")
        self.refresh_tree(keep=True)

    def _browse_new_icon(self):
        f, _ = QFileDialog.getOpenFileName(self, "Icon image", str(self.mod_dir or ""), "Images (*.png *.tga *.jpg *.jpeg)")
        if f:
            self.no_icon.setText(self.rel(f)); self._new_outfit_changed()

    def _save_icons(self, paths: List[str]):
        d = QFileDialog.getExistingDirectory(self, "Folder for the icon PNGs", str(self.mod_dir or ""))
        if not d:
            return
        from ..modding import icons as IC
        def work(worker=None):
            return IC.export(self.fs, paths, Path(d))
        self.run(work, on_result=lambda fs_: [self.log_line(f"saved {f}") for f in fs_] or
                 (not fs_ and self.log_line("no icon images found")), busy="saving icons")

    def _export_base_icons(self):
        no = self.cur_new_outfit()
        if no is not None:
            self.resolve_new_outfit(no, lambda sp: self._save_icons(sp.base_icons))

    def _export_item_icons(self):
        key = (self.sel or {}).get("list")
        def go(cat):
            from ..modding import icons as IC
            try:
                it = cat.find(key)
            except KeyError as x:
                self.log_line(str(x)); return
            paths = [p for _o, p in IC.image_slots(cat.table, it.offset, 0x1F8)]
            self._save_icons(list(dict.fromkeys(paths)))
        self.load_catalog(go)

    def _new_outfit_model(self):
        no = self.cur_new_outfit()
        if no is None:
            return
        def go(sp):
            f, _ = QFileDialog.getOpenFileName(self, f"glTF for '{sp.name}'", str(self.mod_dir or ""), "glTF (*.glb *.gltf)")
            if not f:
                return
            t = self.tspec(sp.mesh)
            t.setdefault("model", {})["glb"] = self.rel(f)
            if sp.base_mesh not in t.setdefault("search", []):
                t["search"].append(sp.base_mesh)
            self.outfits.pop(sp.mesh, None)
            self.refresh_tree(select={"kind": "model", "drm": sp.mesh, "list": None, "index": 0})
        self.resolve_new_outfit(no, go)

    # ------------------------------------------------------------------ outfit info
    def _outfit_panel(self):
        from ..modding.catalog import RARITY
        w = QWidget(); v = QVBoxLayout(w)
        self.oi_title = QLabel(); f = QFont(); f.setBold(True); self.oi_title.setFont(f); v.addWidget(self.oi_title)
        self.oi_now = QLabel(); self.oi_now.setWordWrap(True); v.addWidget(self.oi_now)
        form = QFormLayout()
        self.oi_name = QLineEdit(); self.oi_name.setPlaceholderText("(keep the game's name)")
        self.oi_name.textEdited.connect(self._outfit_changed)
        form.addRow("Name", self.oi_name)
        self.oi_desc = QPlainTextEdit(); self.oi_desc.setPlaceholderText("(keep the game's description)")
        self.oi_desc.setMaximumHeight(110); self.oi_desc.textChanged.connect(self._outfit_changed)
        form.addRow("Description", self.oi_desc)
        self.oi_obt = QLineEdit(); self.oi_obt.setPlaceholderText("(keep: e.g. 'Acquired through the online Marketplace.')")
        self.oi_obt.textEdited.connect(self._outfit_changed)
        form.addRow("How it's obtained", self.oi_obt)
        self.oi_rarity = QComboBox(); self.oi_rarity.addItems([KEEP] + list(RARITY))
        self.oi_rarity.currentTextChanged.connect(self._outfit_changed)
        form.addRow("Rarity", self.oi_rarity)
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0)
        self.oi_icon = QLineEdit(); self.oi_icon.setPlaceholderText("(keep the game's icon)")
        self.oi_icon.editingFinished.connect(self._outfit_changed); h.addWidget(self.oi_icon)
        b = QPushButton("..."); b.setMaximumWidth(32); b.clicked.connect(self._browse_icon); h.addWidget(b)
        form.addRow("Icon image", row)
        v.addLayout(form)
        b = QPushButton("Save the game's icons for this outfit as PNG..."); b.clicked.connect(self._export_item_icons)
        v.addWidget(b)
        self.oi_warn = QLabel(); self.oi_warn.setStyleSheet("color: #d0503c"); v.addWidget(self.oi_warn)
        lbl_note = QLabel("Name and description are shown in every language. Names, descriptions and rarities "
                          "of all enabled mods are merged by the Mod Manager when you install.")
        lbl_note.setWordWrap(True)
        v.addWidget(lbl_note)
        v.addStretch(1)
        return w

    def load_catalog(self, then: Callable):
        if getattr(self, "catalog", None) is not None:
            then(self.catalog); return
        from ..modding import catalog as CAT
        def work(worker=None):
            return CAT.load(self.fs)
        def done(c):
            self.catalog = c
            then(c)
        self.run(work, on_result=done, busy="reading the outfit catalog")

    def add_outfit_info(self):
        def go(cat):
            outs = [it for it in cat.items if it.kind == "PlayerOutfit"]
            rows = [f"{it.key}   |  {it.hero}  |  {it.rarity_name}  |  {it.name}" for it in outs]
            r = pick_from_list(self, "Outfit info", "Outfit (search by name, hero or key):", rows)
            if not r:
                return
            key = r.split()[0]
            self.spec.setdefault("outfit_info", {}).setdefault(key, {})
            self.refresh_tree(select={"kind": "outfit", "drm": None, "list": key, "index": 0})
        self.load_catalog(go)

    def cur_outfit(self) -> Optional[dict]:
        s = self.sel
        if not s or s["kind"] != "outfit":
            return None
        return (self.spec.get("outfit_info") or {}).get(s["list"])

    def fill_outfit(self):
        v = self.cur_outfit()
        if v is None:
            return
        key = self.sel["list"]
        self._filling = True
        self.oi_title.setText(f"Outfit info: {key}")
        self.oi_name.setText(v.get("name", ""))
        self.oi_desc.setPlainText(v.get("description", ""))
        self.oi_obt.setText(v.get("obtained", ""))
        self.oi_rarity.setCurrentText(v.get("rarity") or KEEP)
        self.oi_icon.setText(v.get("icon", ""))
        self._filling = False
        self.oi_now.setText("")
        def show(cat):
            if not self.sel or self.sel.get("list") != key:
                return
            try:
                it = cat.find(key)
            except KeyError as x:
                self.oi_now.setText(str(x)); return
            self.oi_now.setText(f"In the game: <b>{it.name}</b> ({it.rarity_name}, {it.hero})<br><i>{it.description}</i><br>{it.obtained}")
        self.load_catalog(show)
        self._outfit_check()

    def _outfit_check(self):
        from ..formats import locstr
        bad = locstr.supported(self.oi_name.text() + self.oi_desc.toPlainText() + self.oi_obt.text())
        self.oi_warn.setText(f"Not supported in game text yet: {' '.join(bad)}" if bad else "")

    def _outfit_changed(self, *_):
        v = self.cur_outfit()
        if self._filling or v is None:
            return
        for k, val in (("name", self.oi_name.text().strip()), ("description", self.oi_desc.toPlainText().strip()),
                       ("obtained", self.oi_obt.text().strip()),
                       ("icon", self.oi_icon.text().strip()),
                       ("rarity", "" if self.oi_rarity.currentText() == KEEP else self.oi_rarity.currentText())):
            if val:
                v[k] = val
            else:
                v.pop(k, None)
        self._outfit_check()
        self.refresh_tree(keep=True)

    def _browse_icon(self):
        f, _ = QFileDialog.getOpenFileName(self, "Icon image", str(self.mod_dir or ""), "Images (*.png *.tga *.jpg *.jpeg *.dds)")
        if f:
            self.oi_icon.setText(self.rel(f)); self._outfit_changed()

    def open_manager(self):
        from .manager import ModManager
        self._manager = ModManager(self.game_dir, self.fs)
        self._manager.show()

    def build(self, install: bool):
        if not self.save():
            return
        from ..modding.packager import pack
        md, gd = self.mod_dir, self.game_dir
        def work(worker=None):
            return pack(md, Path(gd), None, install, self.fs)
        def done(r):
            for l in r.lines:
                self.log_line(l)
            self.log_line("INSTALLED - start the game to try it" if r.installed else f"built {r.tiger}")
            self.outfits.clear()                 # slots/parts now come from the new build
            if self.sel:
                self.select_item(self.tree.currentItem())
        self.run(work, on_result=done, busy="building" + (" and installing" if install else ""))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from ..core import paths, log as logsetup
    logsetup.setup()
    f = paths.find_game_dir(argv[0] if argv else None)
    game = str(f) if f else DEFAULT_GAME
    from .keys import ensure_keys
    ensure_keys(None, game if f else None)
    w = ModWorkshop(game, argv[1] if len(argv) > 1 else None)
    w.show()
    import os
    if os.environ.get("AVTOOL_SMOKETEST"):          # build check: open, then quit
        from PySide6.QtCore import QTimer
        QTimer.singleShot(int(os.environ["AVTOOL_SMOKETEST"]), app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
