"""avtool GUI: archive browser + previews + (batch) export.

    python -m avtool.gui [game_dir]

Layout
  left    tree: tiger sets -> folders (lazy), 'All sets (engine view)', unpacked folders
  middle  top: entries of the selected folder (DRMs / files), filter box
          bottom: assets of the selected DRM (type filter)
  right   preview (texture image / rotatable 3D model / material JSON / hex) + info text
  bottom  log, progress bar with Cancel
"""
from __future__ import annotations

import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QSettings, QSortFilterProxyModel, Qt, QThreadPool, QTimer
from PySide6.QtGui import QAction, QImage, QPixmap, QStandardItem, QStandardItemModel, QTextCursor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDockWidget, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSplitter,
                               QStackedWidget, QTableView, QTreeView, QVBoxLayout, QWidget)

from ..archive.assets import LogicalAsset, Part
from ..archive.drm import SUB_MAIN
from ..archive.folderfs import FolderFS, FolderNode
from ..archive.vfs import Entry, GameFS
from ..core import log as logsetup
from ..export.batch import ExportOptions, ExportReport, drm_out_dir, export_assets
from .models import AssetModel, EntryModel, RowItem
from .preview import PreviewData, build_preview
from .mesh3d import ModelViewport
from .workers import QtLogBridge, Worker

log = logging.getLogger("avtool.gui")
ROLE_KIND = Qt.UserRole + 1
ROLE_DATA = Qt.UserRole + 2
ROLE_BUILT = Qt.UserRole + 3
ALL_FORMATS = ("raw", "dds", "png", "tga", "glb", "obj", "fbx", "json")
SEARCH_LIMIT = 50000


# ---------------------------------------------------------------------------- helpers
def _std_icon(name: str):
    """A Qt standard icon (emoji in item text crash Qt's colour-font path under Wine/Proton)."""
    from PySide6.QtWidgets import QApplication, QStyle
    return QApplication.style().standardIcon(getattr(QStyle.StandardPixmap, name))


def pil_to_pixmap(img) -> QPixmap:
    img = img.convert("RGBA")
    q = QImage(img.tobytes(), img.width, img.height, img.width * 4, QImage.Format_RGBA8888)
    return QPixmap.fromImage(q.copy())


def raw_entry_asset(fs: GameFS, e: Entry) -> List[LogicalAsset]:
    """Non-DRM records (.mul audio, .ids text ...) as one raw asset."""
    a = LogicalAsset(0, 0, e.set.label, label=e.name.split("\\")[-1])
    a.parts.append(Part(0, e.sub, -1, e.size, lambda: fs.read_entry(e), f"{e.set.label} record {e.row}"))
    return [a]


def load_entry(fs: GameFS, e: Entry) -> List[LogicalAsset]:
    """A DRM's assets; unnamed records that turn out not to be DRMs (audio, text) open raw."""
    if not e.named:
        data = fs.read_entry(e)
        from ..archive.drm import Manifest
        if not Manifest.looks_like(data):
            log.info("%s is not a DRM (starts %s); showing it as a raw file", e.name, data[:8].hex())
            return raw_entry_asset(fs, e)
        return fs.assets(Manifest.parse(data), e.name)
    return fs.assets(fs.manifest(e), e.name)


# Shortcuts shown at the top of the tree: (label, substring searched in the engine view)
SHORTCUTS = [("Character meshes (charactermesh__)", "charactermesh__"),
             ("Weapons / gear meshes (wp_)", "\\wp_")]


class ExportDialog(QDialog):
    def __init__(self, parent, settings: QSettings, title: str, kind: str = "assets"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.s = settings
        self.kind = kind
        lay = QFormLayout(self)
        self.out = QLineEdit(self.s.value("export/out", str(Path.home() / "vision_export")))
        b = QPushButton("Browse…")
        b.clicked.connect(self._browse)
        row = QHBoxLayout(); row.addWidget(self.out); row.addWidget(b)
        lay.addRow("Output folder", row)
        chosen = set(str(self.s.value("export/formats", "raw,dds,png,glb,json")).split(","))
        fbox = QHBoxLayout()
        self.checks = {}
        for f in ALL_FORMATS:
            c = QCheckBox(f.upper()); c.setChecked(f in chosen); self.checks[f] = c; fbox.addWidget(c)
        lay.addRow("Formats", fbox)
        self.lods = QLineEdit(self.s.value("export/lods", "all"))
        lay.addRow("Model LODs ('all' or 1,2)", self.lods)
        self.variants = QCheckBox("All texture variants (main + ultra)")
        self.variants.setChecked(self.s.value("export/variants", "true") == "true")
        lay.addRow("", self.variants)
        self.skel = QCheckBox("Attach the character skeleton to meshes (bind pose + hierarchy)")
        self.skel.setChecked(self.s.value("export/skeleton", "true") == "true")
        lay.addRow("", self.skel)
        self.jnames = QComboBox(); self.jnames.addItems(["local", "global"])
        self.jnames.setCurrentText(self.s.value("export/bone_names", "global"))
        self.jnames.setToolTip("global: g<global bone id>, the id shared by every character (matches exported "
                               "animations)\nlocal: bone_NNN")
        lay.addRow("Joint names", self.jnames)
        self.anims = QCheckBox("Convert animations to GLB (skeleton + motion; slow for thousands of clips)")
        self.anims.setChecked(self.s.value(f"export/anim_glb_{kind}", "true" if kind == "assets" else "false") == "true")
        lay.addRow("", self.anims)
        self.bones = QCheckBox("Include the Blender script that points bones at their children")
        self.bones.setChecked(self.s.value("export/bone_script", "true") == "true")
        self.bones.setToolTip("Writes vision_connect_bones.py beside the GLBs. In Blender: import the files, open "
                              "the script in the Scripting tab and press Run Script.")
        lay.addRow("", self.bones)
        self.noesis = QLineEdit(self.s.value("export/noesis", ""))
        self.noesis.setPlaceholderText("Noesis64.exe (only for FBX)")
        lay.addRow("Noesis", self.noesis)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out.text())
        if d:
            self.out.setText(d)

    def result_options(self):
        fm = [f for f, c in self.checks.items() if c.isChecked()]
        self.s.setValue("export/out", self.out.text()); self.s.setValue("export/formats", ",".join(fm))
        self.s.setValue("export/lods", self.lods.text()); self.s.setValue("export/noesis", self.noesis.text())
        self.s.setValue("export/variants", "true" if self.variants.isChecked() else "false")
        self.s.setValue("export/skeleton", "true" if self.skel.isChecked() else "false")
        self.s.setValue("export/bone_names", self.jnames.currentText())
        self.s.setValue("export/bone_script", "true" if self.bones.isChecked() else "false")
        self.s.setValue(f"export/anim_glb_{self.kind}", "true" if self.anims.isChecked() else "false")
        return Path(self.out.text()), ExportOptions(formats=fm, lods=self.lods.text().strip() or "all",
                                                    noesis=self.noesis.text().strip() or None,
                                                    all_variants=self.variants.isChecked(),
                                                    joint_names=self.jnames.currentText(),
                                                    anim_glb=self.anims.isChecked(),
                                                    bone_script=self.bones.isChecked()), self.skel.isChecked()


# ---------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, game_dir: Optional[str] = None):
        super().__init__()
        from .. import BUILD
        self.setWindowTitle(f"VISION Tools — Marvel's Avengers asset browser  (build {BUILD})")
        from PySide6.QtGui import QIcon
        ico_path = Path(__file__).resolve().parent.parent / "data" / "VISIONTools.ico"
        if ico_path.exists():
            self.setWindowIcon(QIcon(str(ico_path)))
        self.resize(1500, 900)
        self.settings = QSettings("VISION", "VISIONTools")
        self.pool = QThreadPool.globalInstance()
        self.fs: Optional[GameFS] = None
        self.resolver = None
        self.set_index: Dict[str, dict] = {}       # set label -> {"folders": {path: [RowItem]}, "children": {path: set}}
        self.current_rows: List[RowItem] = []
        self.current_assets: List[LogicalAsset] = []
        self.current_row: Optional[RowItem] = None
        self.job: Optional[Worker] = None
        self._workers: set = set()
        self._preview_target = None
        self._build_ui()
        self._wire_logging()
        from ..core.paths import find_game_dir, is_game_dir
        gd = game_dir or self.settings.value("game_dir", "")
        if not is_game_dir(gd) and not game_dir:
            f = find_game_dir()
            gd = str(f) if f else ""
        if gd:
            QTimer.singleShot(0, lambda: self.open_game(gd))

    # -- UI ------------------------------------------------------------------
    def _build_ui(self) -> None:
        tb = self.addToolBar("Main")
        tb.setMovable(False)

        def act(text, fn, tip=""):
            a = QAction(text, self); a.triggered.connect(fn); a.setToolTip(tip or text); tb.addAction(a); return a
        act("Open game folder…", self.ask_game)
        act("Open unpacked folder…", self.ask_folder, "Browse dumps from MA.DRM.Dumper / CDCE.Unpacker / avtool extract")
        act("Load name list…", self.ask_names)
        tb.addSeparator()
        act("Export selected assets…", self.export_selected_assets)
        act("Export selected DRMs…", self.export_selected_rows)
        act("Export all listed…", self.export_all_listed, "Batch-export every entry in the current list")
        tb.addSeparator()
        act("Mod Workshop…", self.open_workshop, "Build mod packages: meshes, material slots, materials, textures")
        tb.addSeparator()
        self.chk_locales = QCheckBox("Include locale variants")
        self.chk_locales.toggled.connect(lambda _: self._rebuild_tree_sets())
        tb.addWidget(self.chk_locales)
        self.chk_nomods = QCheckBox("Ignore mods")
        self.chk_nomods.setToolTip("Do not mount bigfile._mod.* archives (shows vanilla data only)")
        self.chk_nomods.setChecked(self.settings.value("ignore_mods", "false") == "true")
        self.chk_nomods.toggled.connect(self._toggle_mods)
        tb.addWidget(self.chk_nomods)

        # tree
        self.tree_model = QStandardItemModel()
        self.tree_model.setHorizontalHeaderLabels(["Archives / folders"])
        self.tree = QTreeView()
        self.tree.setModel(self.tree_model)
        self.tree.setUniformRowHeights(True)
        self.tree.expanded.connect(self._on_expand)
        self.tree.selectionModel().currentChanged.connect(self._on_tree_select)

        # entry list
        self.filter = QLineEdit(); self.filter.setPlaceholderText("Filter names (Enter = search the whole set)")
        self.filter_timer = QTimer(singleShot=True, interval=250)
        self.filter_timer.timeout.connect(self._apply_filter)
        self.filter.textChanged.connect(lambda _: self.filter_timer.start())
        self.filter.returnPressed.connect(self._search_set)
        self.entry_model = EntryModel()
        self.entry_proxy = QSortFilterProxyModel(); self.entry_proxy.setSourceModel(self.entry_model)
        self.entry_proxy.setFilterCaseSensitivity(Qt.CaseInsensitive); self.entry_proxy.setSortRole(Qt.UserRole)
        self.entries = self._table(self.entry_proxy)
        self.entries.selectionModel().currentChanged.connect(self._on_entry_select)
        self.entry_count = QLabel("")

        # asset list
        self.type_filter = QComboBox(); self.type_filter.addItems(["All types", "Texture", "Model", "Material",
                                                                   "ShaderLib", "DTP", "Animation", "Sound"])
        self.type_filter.currentTextChanged.connect(self._apply_type_filter)
        self.asset_model = AssetModel()
        self.asset_proxy = QSortFilterProxyModel(); self.asset_proxy.setSourceModel(self.asset_model)
        self.asset_proxy.setFilterKeyColumn(0); self.asset_proxy.setSortRole(Qt.UserRole)
        self.assets = self._table(self.asset_proxy)
        self.assets.selectionModel().currentChanged.connect(self._on_asset_select)
        self.asset_label = QLabel("")

        mid = QSplitter(Qt.Vertical)
        top = QWidget(); tl = QVBoxLayout(top); tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.filter); tl.addWidget(self.entries); tl.addWidget(self.entry_count)
        bot = QWidget(); bl = QVBoxLayout(bot); bl.setContentsMargins(0, 0, 0, 0)
        hl = QHBoxLayout(); hl.addWidget(self.asset_label, 1); hl.addWidget(self.type_filter); bl.addLayout(hl)
        bl.addWidget(self.assets)
        mid.addWidget(top); mid.addWidget(bot); mid.setSizes([450, 350])

        # preview
        self.image = QLabel("No preview"); self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(256, 256)
        sa = QScrollArea(); sa.setWidget(self.image); sa.setWidgetResizable(True)
        self.preview_area = sa
        self.viewport = ModelViewport()               # page 1: models, rotatable
        self.preview_pages = QStackedWidget()
        self.preview_pages.addWidget(sa); self.preview_pages.addWidget(self.viewport)
        self.info = QPlainTextEdit(); self.info.setReadOnly(True)
        self.info.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace;")
        right = QSplitter(Qt.Vertical); right.addWidget(self.preview_pages); right.addWidget(self.info)
        right.setSizes([520, 280])

        main = QSplitter(Qt.Horizontal)
        main.addWidget(self.tree); main.addWidget(mid); main.addWidget(right)
        main.setSizes([330, 620, 550])
        self.setCentralWidget(main)

        # log + status
        self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True); self.log_view.setMaximumBlockCount(5000)
        dock = QDockWidget("Log", self); dock.setWidget(self.log_view)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.progress = QProgressBar(); self.progress.setMaximumWidth(320); self.progress.hide()
        self.cancel_btn = QPushButton("Cancel"); self.cancel_btn.hide(); self.cancel_btn.clicked.connect(self._cancel)
        self.statusBar().addPermanentWidget(self.progress); self.statusBar().addPermanentWidget(self.cancel_btn)

    def _table(self, model) -> QTableView:
        t = QTableView(); t.setModel(model); t.setSortingEnabled(True)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.verticalHeader().hide(); t.verticalHeader().setDefaultSectionSize(20)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        return t

    def _wire_logging(self) -> None:
        logsetup.setup()
        self.bridge = QtLogBridge()
        logging.getLogger().addHandler(self.bridge)
        self.bridge.signal.message.connect(self._append_log)

    def _append_log(self, text: str, level: int) -> None:
        color = "#d33" if level >= logging.ERROR else ("#c80" if level >= logging.WARNING else "#888")
        self.log_view.appendHtml(f'<span style="color:{color}">{text.replace("<", "&lt;")}</span>')
        self.log_view.moveCursor(QTextCursor.End)

    # -- jobs ------------------------------------------------------------------
    def run(self, fn, *args, on_result=None, busy: str = "", **kw) -> Worker:
        w = Worker(fn, *args, **kw)
        if on_result:
            w.signals.result.connect(on_result)
        w.signals.error.connect(lambda msg: log.error(msg))
        if busy:
            self.statusBar().showMessage(busy)
            w.signals.finished.connect(lambda: self.statusBar().clearMessage())
        # keep the Python object (and its signal QObject) alive until queued signals are delivered
        self._workers.add(w)
        w.signals.finished.connect(lambda w=w: self._workers.discard(w))
        self.pool.start(w)
        return w

    def _start_job(self, w: Worker, label: str) -> None:
        self.job = w
        self.progress.setValue(0); self.progress.show(); self.cancel_btn.show()
        self.statusBar().showMessage(label)
        w.signals.progress.connect(self._on_progress)
        w.signals.finished.connect(self._job_done)

    def _on_progress(self, done: int, total: int, text: str) -> None:
        self.progress.setMaximum(max(total, 1)); self.progress.setValue(done)
        self.progress.setFormat(f"{done}/{total}  {text[:40]}")

    def _job_done(self) -> None:
        self.progress.hide(); self.cancel_btn.hide(); self.job = None; self.statusBar().clearMessage()

    def _cancel(self) -> None:
        if self.job:
            self.job.cancelled = True
            log.warning("cancelling after the current asset…")

    # -- opening -----------------------------------------------------------------
    def open_manager(self):
        from .manager import ModManager
        gd = self.settings.value("game_dir", "") or None
        if not gd:
            QMessageBox.information(self, "Mod Manager", "Open the game folder first.")
            return
        try:
            self._manager = ModManager(gd)            # reads the shipped sets itself (mods ignored)
            self._manager.show()
        except Exception as e:
            import traceback
            log.exception("Failed to open Mod Manager")
            QMessageBox.critical(self, "Mod Manager Error", f"Failed to open Mod Manager:\n\n{e}\n\n{traceback.format_exc()}")

    def open_workshop(self) -> None:
        from .modder import ModWorkshop
        gd = self.settings.value("game_dir", "") or None
        if not gd:
            QMessageBox.information(self, "Mod Workshop", "Open the game folder first.")
            return
        try:
            self._workshop = ModWorkshop(gd)          # its own archive view: the shipped sets, mods ignored
            self._workshop.show()
        except Exception as e:
            import traceback
            log.exception("Failed to open Mod Workshop")
            QMessageBox.critical(self, "Mod Workshop Error", f"Failed to open Mod Workshop:\n\n{e}\n\n{traceback.format_exc()}")

    def ask_game(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Marvel's Avengers game folder", self.settings.value("game_dir", ""))
        if d:
            self.open_game(d)

    def _toggle_mods(self, on: bool) -> None:
        self.settings.setValue("ignore_mods", "true" if on else "false")
        gd = self.settings.value("game_dir", "")
        if gd:
            self.open_game(gd)

    def open_game(self, d: str) -> None:
        include_mods = not self.chk_nomods.isChecked()
        from .keys import ensure_keys
        ensure_keys(self, d)

        def work(worker=None):
            fs = GameFS(d, include_mods=include_mods)
            from ..archive.skeletons import SkeletonResolver
            return fs, SkeletonResolver(fs)

        def done(res):
            fs, resolver = res
            from ..core.paths import remember_game_dir
            remember_game_dir(d)
            if self.fs:
                self.fs.close()
            self.fs = fs
            self.resolver = resolver
            self.set_index.clear()
            self.settings.setValue("game_dir", d)
            self._rebuild_tree_sets()
            for e in fs.errors:
                log.error(e)
            if not fs.sets:
                QMessageBox.warning(self, "No archives", f"No bigfile*.nfo sets could be mounted in\n{d}")
        log.info("opening %s", d)
        self.run(work, on_result=done, busy="Mounting archives…")

    def ask_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Unpacked folder", self.settings.value("folder_dir", ""))
        if d:
            self.settings.setValue("folder_dir", d)
            self.add_folder_root(d)

    def add_folder_root(self, d: str) -> None:
        ffs = FolderFS(d, self.fs)
        it = QStandardItem(f"{d}"); it.setIcon(_std_icon("SP_DirIcon"))
        it.setData("fsdir", ROLE_KIND); it.setData((ffs, Path(d)), ROLE_DATA)
        it.appendRow(QStandardItem("…"))
        self.tree_model.appendRow(it)

    def ask_names(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Name list (one path per line)", "", "Text (*.txt *.list);;All (*)")
        if f and self.fs:
            n = self.fs.names.load(f)
            log.info("added %d names; rebuilding the tree", n)
            self.set_index.clear(); self._rebuild_tree_sets()

    # -- tree ------------------------------------------------------------------------
    def _rebuild_tree_sets(self) -> None:
        # keep folder roots, replace set roots
        for r in reversed(range(self.tree_model.rowCount())):
            if self.tree_model.item(r).data(ROLE_KIND) in ("set", "merged", "query"):
                self.tree_model.removeRow(r)
        self.set_index.clear()
        if not self.fs:
            return
        rows = []
        for text, q in SHORTCUTS:
            qi = QStandardItem(text); qi.setIcon(_std_icon("SP_FileDialogContentsView")); qi.setData("query", ROLE_KIND); qi.setData(("*", q), ROLE_DATA)
            rows.append(qi)
        m = QStandardItem("All sets (engine view: highest version wins)"); m.setIcon(_std_icon("SP_DialogApplyButton"))
        m.setData("merged", ROLE_KIND); m.setData("*", ROLE_DATA); m.appendRow(QStandardItem("…"))
        rows.append(m)
        for s in self.fs.search_order():
            it = QStandardItem(f"{s.label}  ({len(s.records):,} records, v{s.nfo.version}, "
                               f"{'encrypted' if s.encrypted else 'plaintext'})")
            it.setIcon(_std_icon("SP_DriveHDIcon"))
            it.setData("set", ROLE_KIND); it.setData(s.label, ROLE_DATA); it.appendRow(QStandardItem("…"))
            rows.append(it)
        for i, it in enumerate(rows):
            self.tree_model.insertRow(i, it)

    def _ensure_index(self, label: str, then) -> None:
        if label in self.set_index:
            then(); return
        fs, loc = self.fs, self.chk_locales.isChecked()

        def work(worker=None):
            folders: Dict[str, List[RowItem]] = defaultdict(list)
            children: Dict[str, set] = defaultdict(set)
            sets = fs.search_order() if label == "*" else [s for s in fs.sets.values() if s.label == label]
            seen = set()
            for s in sets:
                for e in fs.entries(s, include_locales=loc):
                    if label == "*":
                        key = (e.hash, e.sub)
                        if key in seen:
                            continue
                        seen.add(key)
                    parts = e.name.split("\\")
                    folder = "\\".join(parts[:-1]) or "(root)"
                    for i in range(1, len(parts) - 1):
                        children["\\".join(parts[:i])].add("\\".join(parts[:i + 1]))
                    if len(parts) > 1:
                        children[""].add(parts[0])
                    is_drm = e.is_drm_name
                    folders[folder].append(RowItem(
                        e.name, e.size, "drm" if is_drm else "stream", s.label, f"{e.hash:016X}", e.locale_name,
                        (lambda e=e: load_entry(fs, e)) if is_drm else (lambda e=e: raw_entry_asset(fs, e)),
                        e))
            return {"folders": dict(folders), "children": {k: sorted(v) for k, v in children.items()}}

        def done(idx):
            self.set_index[label] = idx
            then()
        self.run(work, on_result=done, busy=f"Indexing {label}…")

    def _on_expand(self, index) -> None:
        it = self.tree_model.itemFromIndex(index)
        if it is None or it.data(ROLE_BUILT):
            return
        kind = it.data(ROLE_KIND)
        if kind in ("set", "merged"):
            label = it.data(ROLE_DATA)
            self._ensure_index(label, lambda: self._fill_folder(it, label, ""))
        elif kind == "folder":
            label, path = it.data(ROLE_DATA)
            self._fill_folder(it, label, path)
        elif kind == "fsdir":
            ffs, path = it.data(ROLE_DATA)
            it.removeRows(0, it.rowCount())
            try:
                for n in ffs.children(path):
                    if n.kind == "dir":
                        c = QStandardItem(f"{n.name}"); c.setIcon(_std_icon("SP_DirIcon")); c.setData("fsdir", ROLE_KIND)
                        c.setData((ffs, n.path), ROLE_DATA); c.appendRow(QStandardItem("…"))
                        it.appendRow(c)
            except OSError as e:
                log.error("%s: %s", path, e)
            it.setData(True, ROLE_BUILT)

    def _fill_folder(self, it: QStandardItem, label: str, path: str) -> None:
        idx = self.set_index[label]
        it.removeRows(0, it.rowCount())
        for child in idx["children"].get(path, []):
            n = len(idx["folders"].get(child, []))
            c = QStandardItem(f"{child.split(chr(92))[-1]}" + (f"  ({n:,})" if n else ""))
            c.setData("folder", ROLE_KIND); c.setData((label, child), ROLE_DATA)
            if idx["children"].get(child):
                c.appendRow(QStandardItem("…"))
            it.appendRow(c)
        if path == "" and "(root)" in idx["folders"]:
            c = QStandardItem(f"(no folder)  ({len(idx['folders']['(root)']):,})")
            c.setData("folder", ROLE_KIND); c.setData((label, "(root)"), ROLE_DATA)
            it.appendRow(c)
        it.setData(True, ROLE_BUILT)

    def _on_tree_select(self, cur, _prev) -> None:
        it = self.tree_model.itemFromIndex(cur)
        if it is None:
            return
        kind = it.data(ROLE_KIND)
        if kind == "folder":
            label, path = it.data(ROLE_DATA)
            self._show_rows(self.set_index[label]["folders"].get(path, []), f"{label}: {path}")
        elif kind in ("set", "merged"):
            self.tree.expand(cur)
        elif kind == "query":
            label, q = it.data(ROLE_DATA)

            def show():
                hits = sorted((r for rows in self.set_index[label]["folders"].values() for r in rows
                               if q in r.name.lower() and r.kind == "drm"), key=lambda r: r.short.lower())
                self._show_rows(hits, it.text())
                self.type_filter.setCurrentText("Model")
            self._ensure_index(label, show)
        elif kind == "fsdir":
            ffs, path = it.data(ROLE_DATA)
            self._show_rows(self._folder_rows(ffs, path), str(path))

    def _folder_rows(self, ffs: FolderFS, path: Path) -> List[RowItem]:
        rows = []
        try:
            for n in ffs.children(path):
                if n.kind == "dir":
                    continue
                size = n.path.stat().st_size if n.path.is_file() else 0
                rows.append(RowItem(str(n.path), size, n.kind, str(path), load=lambda n=n: ffs.assets(n), payload=n))
        except OSError as e:
            log.error("%s: %s", path, e)
        return rows

    # -- entry list --------------------------------------------------------------------
    def _show_rows(self, rows: List[RowItem], where: str) -> None:
        self.current_rows = rows
        self.entry_model.set_rows(rows)
        self.entries.setColumnWidth(0, 420)
        self._apply_filter()
        self.entry_count.setText(f"{len(rows):,} entries in {where}")

    def _apply_filter(self) -> None:
        self.entry_proxy.setFilterKeyColumn(0)
        self.entry_proxy.setFilterFixedString(self.filter.text())

    def _search_set(self) -> None:
        """Enter in the filter box: search every name of the selected set (or all sets)."""
        q = self.filter.text().strip().lower()
        it = self.tree_model.itemFromIndex(self.tree.currentIndex())
        if not q or it is None or it.data(ROLE_KIND) not in ("set", "merged", "folder"):
            return
        label = it.data(ROLE_DATA) if it.data(ROLE_KIND) != "folder" else it.data(ROLE_DATA)[0]

        def show():
            hits = [r for rows in self.set_index[label]["folders"].values() for r in rows if q in r.name.lower()]
            if len(hits) > SEARCH_LIMIT:
                log.warning("%d matches; showing the first %d", len(hits), SEARCH_LIMIT)
            self.filter.blockSignals(True); self.filter.clear(); self.filter.blockSignals(False)
            self._show_rows(hits[:SEARCH_LIMIT], f"search '{q}' in {label}")
        self._ensure_index(label, show)

    def _on_entry_select(self, cur, _prev) -> None:
        if not cur.isValid():
            return
        r = self.entry_model.rows[self.entry_proxy.mapToSource(cur).row()]
        self.current_row = r
        if r.load is None:
            return
        self.asset_label.setText(f"Loading {r.short}…")

        def work(worker=None):
            return r, r.load()

        def done(res):
            row, assets = res
            if row is not self.current_row:
                return                       # user moved on
            self.current_assets = assets
            self.asset_model.set_assets(assets)
            self._apply_type_filter(self.type_filter.currentText())
            kinds = defaultdict(int)
            for a in assets:
                kinds[a.type_name] += 1
            self.asset_label.setText(f"{row.short}: {len(assets)} assets  " +
                                     "  ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
        self.run(work, on_result=done)

    def _apply_type_filter(self, text: str) -> None:
        self.asset_proxy.setFilterFixedString("" if text == "All types" else text)

    # -- preview ------------------------------------------------------------------------
    def _on_asset_select(self, cur, _prev) -> None:
        if not cur.isValid():
            return
        a = self.asset_model.assets[self.asset_proxy.mapToSource(cur).row()]
        siblings = {(x.res_type, x.res_id): x for x in self.current_assets if not x.label}
        self.info.setPlainText(f"Loading preview of {a.key}…")
        self._preview_target = a

        def done(p: PreviewData):
            if self._preview_target is not a:
                return
            self.info.setPlainText(p.text)
            if p.scene is not None:
                self._pixmap = None
                self.viewport.set_scene(p.scene)
                self.preview_pages.setCurrentWidget(self.viewport)
                return
            self.viewport.set_scene(None)
            self.preview_pages.setCurrentWidget(self.preview_area)
            if p.image is not None:
                self._pixmap = pil_to_pixmap(p.image)
                self._fit_preview()
            else:
                self._pixmap = None
                self.image.setPixmap(QPixmap()); self.image.setText("No image preview")
        w = self.run(build_preview, a, siblings, self.resolver, on_result=done, busy=f"Preview {a.key}…")
        w.signals.error.connect(lambda msg, a=a: self._preview_target is a and
                                self.info.setPlainText(f"{a.describe()}\n\npreview failed: {msg}"))

    def _fit_preview(self) -> None:
        pm = getattr(self, "_pixmap", None)
        if pm is None:
            return
        vp = self.preview_area.viewport().size()
        w, h = max(vp.width() - 4, 64), max(vp.height() - 4, 64)
        if pm.width() <= w and pm.height() <= h:
            self.image.setPixmap(pm)                                # 1:1 when it fits
        else:
            self.image.setPixmap(pm.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, ev) -> None:  # keep the preview fitted to its panel
        super().resizeEvent(ev)
        self._fit_preview()

    # -- export ------------------------------------------------------------------------
    def _dialog(self, title: str, kind: str = "assets"):
        dlg = ExportDialog(self, self.settings, title, kind)
        if dlg.exec() != QDialog.Accepted:
            return None, None
        out, opt, want_skel = dlg.result_options()
        if want_skel and self.resolver is not None:
            opt.skeleton_for = self.resolver.for_model
        opt.resolver = self.resolver
        return out, opt

    def _selected(self, view: QTableView, proxy) -> List[int]:
        return sorted({proxy.mapToSource(i).row() for i in view.selectionModel().selectedRows()})

    def export_selected_assets(self) -> None:
        rows = self._selected(self.assets, self.asset_proxy)
        if not rows:
            QMessageBox.information(self, "Export", "Select one or more assets first."); return
        out, opt = self._dialog(f"Export {len(rows)} asset(s)")
        if out is None:
            return
        sel = [self.asset_model.assets[r] for r in rows]
        allassets = list(self.current_assets)
        dest = drm_out_dir(out, self.current_row.name if self.current_row else "export")

        def work(worker=None):
            return export_assets(allassets, dest, opt, progress=worker.report,
                                 cancelled=lambda: worker.cancelled, selection=sel)
        w = self.run(work, on_result=lambda rep: self._report(rep, dest))
        self._start_job(w, f"Exporting {len(sel)} assets…")

    def export_selected_rows(self) -> None:
        rows = [self.entry_model.rows[r] for r in self._selected(self.entries, self.entry_proxy)]
        self._export_rows(rows)

    def export_all_listed(self) -> None:
        rows = [self.entry_model.rows[self.entry_proxy.mapToSource(self.entry_proxy.index(i, 0)).row()]
                for i in range(self.entry_proxy.rowCount())]
        if len(rows) > 200 and QMessageBox.question(self, "Batch export", f"Export all {len(rows):,} listed entries?") \
                != QMessageBox.Yes:
            return
        self._export_rows(rows)

    def _export_rows(self, rows: List[RowItem]) -> None:
        rows = [r for r in rows if r.load is not None]
        if not rows:
            QMessageBox.information(self, "Export", "Select one or more entries first."); return
        out, opt = self._dialog(f"Export {len(rows)} entr{'y' if len(rows) == 1 else 'ies'}", "entries")
        if out is None:
            return

        def work(worker=None):
            total = ExportReport()
            for k, r in enumerate(rows):
                if worker.cancelled:
                    total.errors.append("cancelled"); break
                worker.report(k, len(rows), r.short)
                try:
                    assets = r.load()
                except Exception as e:  # noqa: BLE001
                    total.failed += 1; total.errors.append(f"{r.name}: {e}"); log.error("%s: %s", r.name, e)
                    continue
                total.add(export_assets(assets, drm_out_dir(out, r.name), opt,
                                        cancelled=lambda: worker.cancelled))
            worker.report(len(rows), len(rows), "done")
            return total
        w = self.run(work, on_result=lambda rep: self._report(rep, out))
        self._start_job(w, f"Exporting {len(rows)} entries…")

    def _report(self, rep: ExportReport, where: Path) -> None:
        msg = f"Export finished: {rep.ok} assets, {rep.files} files, {rep.failed} failed -> {where}"
        (log.warning if rep.failed else log.info)(msg)
        for e in rep.errors[:50]:
            log.error(e)
        self.statusBar().showMessage(msg, 15000)


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("VISION Tools")
    from PySide6.QtGui import QIcon
    ico_path = Path(__file__).resolve().parent.parent / "data" / "VISIONTools.ico"
    if ico_path.exists():
        app.setWindowIcon(QIcon(str(ico_path)))
    w = MainWindow(argv[1] if len(argv) > 1 else None)
    w.show()
    import os
    if os.environ.get("AVTOOL_SMOKETEST"):          # build check: open, then quit
        from PySide6.QtCore import QTimer
        QTimer.singleShot(int(os.environ["AVTOOL_SMOKETEST"]), app.quit)
    return app.exec()
