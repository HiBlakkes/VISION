"""Mod Manager: turn installed mods on and off, set their order, merge their outfit info,
and manage ScriptHook (.asi) script mods in the mods folder.

    python -m avtool.gui.manager [game_dir]

Every installed archive mod is listed (``bigfile._mod.<name>`` in the game folder).  Ticking a mod renames
its .nfo (the game only loads mods with a plain .nfo).  Outfit names, descriptions and rarities of
all ticked avtool mods are merged into one archive (avtool_outfit_info) whenever something
changes -- later mods in the list win where two change the same outfit.

ScriptHook (.asi) mods in the game's ``mods`` folder are displayed in their own list, where ticking
or unticking dynamically toggles them between .asi and .asi.disabled.
"""
from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QBrush, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit,
                               QVBoxLayout, QWidget)

from .workers import QtLogBridge, Worker
from ..core.paths import find_game_dir

log = logging.getLogger("avtool.gui.manager")
DEFAULT_GAME = str(find_game_dir() or "")


def ro(text) -> QTableWidgetItem:
    it = QTableWidgetItem("" if text is None else str(text))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def list_asi_mods(game_dir: Path) -> List[dict]:
    mods_dir = Path(game_dir) / "mods"
    if not mods_dir.is_dir():
        return []
    out = []
    for p in sorted(mods_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith(".asi"):
            rel = str(p.relative_to(mods_dir))
            out.append({
                "path": p,
                "name": p.name,
                "rel": rel,
                "enabled": True,
                "size": p.stat().st_size
            })
        elif low.endswith(".asi.disabled"):
            clean_name = p.name[:-9]
            rel = str(p.relative_to(mods_dir))[:-9]
            out.append({
                "path": p,
                "name": clean_name,
                "rel": rel,
                "enabled": False,
                "size": p.stat().st_size
            })
    return out


def toggle_asi_mod(item: dict, enable: bool) -> Path:
    p = Path(item["path"])
    if enable:
        if p.name.lower().endswith(".disabled"):
            target = p.with_name(p.name[:-9])
            if target.exists():
                raise FileExistsError(f"A file named '{target.name}' already exists in that folder.")
            p.rename(target)
            item["path"] = target
            item["enabled"] = True
            return target
    else:
        if not p.name.lower().endswith(".disabled"):
            target = p.with_name(p.name + ".disabled")
            if target.exists():
                raise FileExistsError(f"A file named '{target.name}' already exists in that folder.")
            p.rename(target)
            item["path"] = target
            item["enabled"] = False
            return target
    return p


class ModManager(QMainWindow):
    COLS = ["On", "Mod", "Made with", "Outfit info", "Conflicts", "Replaces"]
    ASI_COLS = ["On", "Script Mod (.asi)", "Status", "Size", "File Path"]

    def __init__(self, game_dir: str = DEFAULT_GAME, fs=None):
        super().__init__()
        from .. import BUILD
        self.setWindowTitle(f"VISION Mod Manager  (build {BUILD})")
        from PySide6.QtGui import QIcon
        ico_path = Path(__file__).resolve().parent.parent / "data" / "VISIONModManager.ico"
        if ico_path.exists():
            self.setWindowIcon(QIcon(str(ico_path)))
        self.resize(1250, 780)
        self.game_dir = Path(game_dir)
        self.fs = fs
        self.mods = []
        self.asi_mods = []
        self.pool = QThreadPool(self); self.pool.setMaxThreadCount(1)
        self._jobs = []
        self._filling = False
        self._filling_asi = False
        from PySide6.QtCore import QTimer
        self._reorder_timer = QTimer(self)
        self._reorder_timer.setSingleShot(True)
        self._reorder_timer.timeout.connect(self.apply)

        w = QWidget(); v = QVBoxLayout(w)

        self.tabs = QTabWidget()

        # ---- Tab 1: Game Archive Mods (.tiger)
        tab_archive = QWidget(); av = QVBoxLayout(tab_archive)
        av.addWidget(QLabel("Tick the mods the game should load. Outfit names, descriptions and rarities of the "
                            "ticked mods are merged automatically; lower in the list wins when two mods change "
                            "the same outfit."))

        arch_split = QSplitter(Qt.Vertical)
        arch_top = QWidget(); atv = QVBoxLayout(arch_top); atv.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        QShortcut(QKeySequence.Delete, self.table, activated=self.delete_selected, context=Qt.WidgetShortcut)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._toggled)
        self.table.currentCellChanged.connect(lambda r, c, pr, pc: self.show_details(r))
        atv.addWidget(self.table)
        hb = QHBoxLayout()
        for text, fn in (("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1)),
                         ("Merge outfit info now", self.apply),
                         ("Install mod (zip)...", self.install_shared),
                         ("Install mod (folder)...", self.install_folder),
                         ("Export for sharing...", self.export_mod),
                         ("Delete selected...", self.delete_selected),
                         ("Refresh", self.refresh)):
            b = QPushButton(text); b.clicked.connect(fn); hb.addWidget(b)
        hb.addStretch(1)
        atv.addLayout(hb)
        arch_split.addWidget(arch_top)

        arch_bot = QWidget(); abv = QVBoxLayout(arch_bot); abv.setContentsMargins(0, 0, 0, 0)
        abv.addWidget(QLabel("Selected Mod Outfit Info:"))
        self.details = QTableWidget(0, 4)
        self.details.setHorizontalHeaderLabels(["Outfit", "Name", "Rarity", "Description / icon"])
        self.details.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.details.horizontalHeader().setStretchLastSection(True)
        abv.addWidget(self.details)
        arch_split.addWidget(arch_bot)
        arch_split.setSizes([340, 160])
        av.addWidget(arch_split)
        self.tabs.addTab(tab_archive, "Archive Mods (.tiger)")

        # ---- Tab 2: ScriptHook Mods (.asi)
        tab_asi = QWidget(); asv = QVBoxLayout(tab_asi)
        asv.addWidget(QLabel("Tick an ASI script mod to enable (.asi), or untick to disable (.asi.disabled).\n"
                             "Script mods are read from your game's 'mods' folder by AvengersScriptHook."))
        self.asi_loader_label = QLabel("")
        asv.addWidget(self.asi_loader_label)

        self.asi_table = QTableWidget(0, len(self.ASI_COLS))
        self.asi_table.setHorizontalHeaderLabels(self.ASI_COLS)
        self.asi_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.asi_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        QShortcut(QKeySequence.Delete, self.asi_table, activated=self.delete_selected_asi, context=Qt.WidgetShortcut)
        self.asi_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.asi_table.horizontalHeader().setStretchLastSection(True)
        self.asi_table.itemChanged.connect(self._asi_toggled)
        asv.addWidget(self.asi_table)

        as_hb = QHBoxLayout()
        for text, fn in (("Enable all", lambda: self.set_all_asi(True)),
                         ("Disable all", lambda: self.set_all_asi(False)),
                         ("Install .asi mod...", self.install_asi_mod),
                         ("Delete selected...", self.delete_selected_asi),
                         ("Open mods folder", self.open_mods_folder),
                         ("Refresh", self.refresh_asi)):
            b = QPushButton(text); b.clicked.connect(fn); as_hb.addWidget(b)
        as_hb.addStretch(1)
        asv.addLayout(as_hb)
        self.tabs.addTab(tab_asi, "ScriptHook Mods (.asi)")

        # Split between tabs and log
        main_split = QSplitter(Qt.Vertical)
        main_split.addWidget(self.tabs)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            "QTextEdit { background-color: #16181c; color: #dcdcdc; "
            "font-family: 'Consolas', 'Courier New', monospace; font-size: 13px; line-height: 1.4; padding: 6px; }"
        )
        main_split.addWidget(self.log)
        main_split.setSizes([580, 140])
        v.addWidget(main_split)
        self.setCentralWidget(w)

        self.bridge = QtLogBridge()
        self.bridge.signal.message.connect(lambda t, lv: self.append_log(t, lv))
        logging.getLogger().addHandler(self.bridge)
        self.run(self._open_fs, on_result=lambda _: self.refresh(), busy="opening game archives")

    def append_log(self, text: str, levelno: int = logging.INFO):
        import html
        t = str(text)
        low = t.lower()
        if "installed" in low or "success" in low or "added" in low:
            # Highlight installed / success messages in prominent green
            msg = f"<span style='color: #38ef7d; font-weight: bold; font-size: 14px;'>✔ {html.escape(t)}</span>"
        elif "enabled" in low and "disabled" not in low:
            msg = f"<span style='color: #4cd964; font-weight: bold;'>[+] {html.escape(t)}</span>"
        elif "disabled" in low:
            msg = f"<span style='color: #ff9f43; font-weight: bold;'>[-] {html.escape(t)}</span>"
        elif "warning" in low or levelno == logging.WARNING:
            msg = f"<span style='color: #f1c40f; font-weight: bold;'>⚠ {html.escape(t)}</span>"
        elif "error" in low or levelno >= logging.ERROR or "fail" in low:
            msg = f"<span style='color: #ff5252; font-weight: bold; font-size: 14px;'>✖ {html.escape(t)}</span>"
        elif "merging" in low or "opening" in low or "busy" in low:
            msg = f"<span style='color: #54a0ff; font-weight: bold;'>ℹ {html.escape(t)}</span>"
        else:
            msg = f"<span style='color: #c8d6e5;'>{html.escape(t)}</span>"
        self.log.append(msg)

    # ------------------------------------------------------------------ plumbing
    def _open_fs(self, worker=None):
        if self.fs is None:
            from ..archive.vfs import GameFS
            self.fs = GameFS(str(self.game_dir), include_mods=False)
            self.fs_problems = self.fs.verify()      # logged as errors (shown in the log pane)
        return True

    def run(self, fn, *args, on_result=None, on_error=None, busy: str = "", **kw):
        w = Worker(fn, *args, **kw)
        if on_result:
            w.signals.result.connect(on_result)
        def failed(e):
            self.append_log(f"ERROR: {e}", logging.ERROR)
            if on_error:
                on_error(e)
        w.signals.error.connect(failed)
        w.signals.finished.connect(lambda: self._jobs.remove(w) if w in self._jobs else None)
        self._jobs.append(w)
        if busy:
            self.append_log(busy + "...", logging.INFO)
        self.pool.start(w)
        return w

    # ------------------------------------------------------------------ table
    def refresh(self):
        from ..modding import manager as MG
        self.mods = MG.list_mods(self.game_dir, self.fs.names if self.fs else None)
        if not getattr(self, "_gate_said", False):
            self._gate_said = True
            gw = MG.gate_warning(self.game_dir)
            if gw:
                self.append_log(gw, logging.WARNING)
        owners = {}
        for mi in self.mods:
            if mi.enabled:
                for o in mi.overrides:
                    owners.setdefault(o, []).append(mi.name)
        self._filling = True
        self.table.setRowCount(0)
        for mi in self.mods:
            r = self.table.rowCount(); self.table.insertRow(r)
            on = QTableWidgetItem(); on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            on.setCheckState(Qt.Checked if mi.enabled else Qt.Unchecked)
            on.setData(Qt.UserRole, mi.name)
            self.table.setItem(r, 0, on)
            name_item = ro(mi.name)
            if mi.enabled:
                font = name_item.font()
                font.setBold(True)
                name_item.setFont(font)
                name_item.setForeground(QBrush(QColor(46, 204, 113))) # Green
            self.table.setItem(r, 1, name_item)
            self.table.setItem(r, 2, ro("VISION" if mi.avtool else "other / older build"))
            self.table.setItem(r, 3, ro(f"{len(mi.outfit_info)} outfit(s)" if mi.outfit_info else ""))
            short = [o.split("\\")[-1].replace(".drm", "") for o in mi.overrides]
            it = ro(f"{len(short)} file(s): " + ", ".join(short[:3]) + (" ..." if len(short) > 3 else "") if short else "")
            it.setToolTip("\n".join(mi.overrides))
            self.table.setItem(r, 5, it)
            clash = sorted({n for o in mi.overrides for n in owners.get(o, []) if n != mi.name}) if mi.enabled else []
            c = ro(("same files as " + ", ".join(clash)) if clash else "")
            if clash:
                c.setForeground(QBrush(QColor(220, 80, 60)))
                c.setToolTip("These enabled mods replace the same game file; only one of them is used by the game.")
            self.table.setItem(r, 4, c)
            if not mi.enabled:
                for col in range(1, len(self.COLS)):
                    self.table.item(r, col).setForeground(QBrush(QColor(130, 130, 130)))
        self._filling = False
        active_cnt = sum(1 for m in self.mods if m.enabled)
        self.tabs.setTabText(0, f"Archive Mods (.tiger)  [{active_cnt}/{len(self.mods)} active]")
        self.refresh_asi()

    def refresh_asi(self):
        hook_path = self.game_dir / "AvengersScriptHook.dll"
        has_hook = hook_path.is_file()
        hook_text = "ScriptHook loader: AvengersScriptHook.dll detected" if has_hook else \
            "ScriptHook loader: not found in game folder (AvengersScriptHook.dll)"
        color = "#2ecc71" if has_hook else "#e67e22"
        self.asi_loader_label.setText(f"<span style='color: {color}; font-weight: bold;'>● {hook_text}</span>")

        self.asi_mods = list_asi_mods(self.game_dir)
        self._filling_asi = True
        self.asi_table.setRowCount(0)
        for i, mod in enumerate(self.asi_mods):
            r = self.asi_table.rowCount(); self.asi_table.insertRow(r)
            on = QTableWidgetItem()
            on.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            on.setCheckState(Qt.Checked if mod["enabled"] else Qt.Unchecked)
            on.setData(Qt.UserRole, i)
            self.asi_table.setItem(r, 0, on)

            name_item = ro(mod["name"])
            if mod["enabled"]:
                font = name_item.font()
                font.setBold(True)
                name_item.setFont(font)
                name_item.setForeground(QBrush(QColor(46, 204, 113)))
            else:
                name_item.setForeground(QBrush(QColor(130, 130, 130)))
            self.asi_table.setItem(r, 1, name_item)

            st = "Enabled (.asi)" if mod["enabled"] else "Disabled (.asi.disabled)"
            st_item = ro(st)
            st_item.setForeground(QBrush(QColor(46, 204, 113) if mod["enabled"] else QColor(130, 130, 130)))
            self.asi_table.setItem(r, 2, st_item)

            sz = mod["size"]
            sz_str = f"{sz / (1024*1024):.1f} MB" if sz >= (1024*1024) else f"{sz / 1024:.1f} KB"
            self.asi_table.setItem(r, 3, ro(sz_str))
            self.asi_table.setItem(r, 4, ro(mod["rel"]))
        self._filling_asi = False

        active_cnt = sum(1 for m in self.asi_mods if m["enabled"])
        self.tabs.setTabText(1, f"ScriptHook Mods (.asi)  [{active_cnt}/{len(self.asi_mods)} active]")

    def _asi_toggled(self, item: QTableWidgetItem):
        if self._filling_asi or item.column() != 0:
            return
        idx = item.data(Qt.UserRole)
        if idx is None or not (0 <= idx < len(self.asi_mods)):
            return
        mod = self.asi_mods[idx]
        on = item.checkState() == Qt.Checked
        if on == mod["enabled"]:
            return
        try:
            old_name = mod["path"].name
            new_path = toggle_asi_mod(mod, on)
            self.append_log(f"{'enabled' if on else 'disabled'} script mod: {old_name} -> {new_path.name}")
        except Exception as ex:
            QMessageBox.warning(self, "ScriptHook Mod Error", f"Cannot rename {mod['name']}: {ex}")
            self.append_log(f"error renaming {mod['name']}: {ex}", logging.ERROR)
        self.refresh_asi()

    def set_all_asi(self, enable: bool):
        changed = 0
        for mod in list(self.asi_mods):
            if mod["enabled"] != enable:
                try:
                    toggle_asi_mod(mod, enable)
                    changed += 1
                except Exception as ex:
                    self.append_log(f"error toggling {mod['name']}: {ex}", logging.ERROR)
        if changed:
            self.append_log(f"{'enabled' if enable else 'disabled'} {changed} scripthook mod(s)")
        self.refresh_asi()

    def install_asi_mod(self):
        f, _ = QFileDialog.getOpenFileName(self, "Install ScriptHook Mod", "",
                                           "ScriptHook Mods (*.asi *.dll);;All files (*)")
        if not f:
            return
        mods_dir = self.game_dir / "mods"
        mods_dir.mkdir(parents=True, exist_ok=True)
        dest = mods_dir / Path(f).name
        try:
            shutil.copyfile(f, dest)
            self.append_log(f"installed script mod: {Path(f).name} into mods folder")
        except Exception as ex:
            QMessageBox.critical(self, "Install Error", f"Cannot copy file: {ex}")
            self.append_log(f"error installing {Path(f).name}: {ex}", logging.ERROR)
        self.refresh_asi()

    def delete_selected_asi(self):
        rows = sorted({idx.row() for idx in self.asi_table.selectionModel().selectedRows()})
        mods = [self.asi_mods[r] for r in rows if 0 <= r < len(self.asi_mods)]
        if not mods:
            QMessageBox.information(self, "Mod Manager", "Select one or more script mods to delete first.")
            return
        names = [m["path"].name for m in mods]
        preview = "\n".join(names[:10])
        if len(names) > 10:
            preview += f"\n... and {len(names) - 10} more"
        reply = QMessageBox.question(
            self,
            "Delete ScriptHook Mods",
            f"Permanently delete {len(mods)} script mod(s)?\n\n{preview}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        deleted = 0
        for mod in mods:
            try:
                mod["path"].unlink()
                deleted += 1
                self.append_log(f"deleted script mod: {mod['path'].name}")
            except Exception as ex:
                QMessageBox.warning(self, "ScriptHook Mod Error", f"Cannot delete {mod['name']}: {ex}")
                self.append_log(f"error deleting {mod['name']}: {ex}", logging.ERROR)
        if deleted:
            self.append_log(f"deleted {deleted} script mod(s)")
        self.refresh_asi()

    def open_mods_folder(self):
        mods_dir = self.game_dir / "mods"
        mods_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            import os
            os.startfile(str(mods_dir))
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(mods_dir)])

    def show_details(self, row: int):
        self.details.setRowCount(0)
        if not 0 <= row < len(self.mods):
            return
        for key, v in self.mods[row].outfit_info.items():
            r = self.details.rowCount(); self.details.insertRow(r)
            was = v.get("was", {})
            self.details.setItem(r, 0, ro(f"{key} ({was.get('name', '')})"))
            self.details.setItem(r, 1, ro(v.get("name", "")))
            self.details.setItem(r, 2, ro(v.get("rarity", "")))
            extra = v.get("description", "")
            if v.get("icon"):
                extra = (extra + "  " if extra else "") + f"[icon: {Path(v['icon']).name}]"
            self.details.setItem(r, 3, ro(extra))

    def _toggled(self, item: QTableWidgetItem):
        if self._filling or item.column() != 0:
            return
        from ..modding import manager as MG
        name = item.data(Qt.UserRole)
        on = item.checkState() == Qt.Checked
        try:
            MG.set_enabled(self.game_dir, name, on)
        except MG.ManagerError as x:
            QMessageBox.warning(self, "Mod Manager", str(x))
        self.append_log(f"{'enabled' if on else 'disabled'} {name}")
        self.refresh()
        self.apply()

    def move(self, d: int):
        from ..modding import manager as MG
        r = self.table.currentRow()
        if not 0 <= r < len(self.mods) or not 0 <= r + d < len(self.mods):
            return
        names = [m.name for m in self.mods]
        names[r], names[r + d] = names[r + d], names[r]
        MG.set_order(self.game_dir, names)
        self.refresh()
        self.table.selectRow(r + d)
        self.append_log("Mod order changed; merging outfit info in 3 seconds...", logging.INFO)
        self._reorder_timer.start(3000)

    def apply(self):
        if hasattr(self, "_reorder_timer"):
            self._reorder_timer.stop()
        from ..modding import manager as MG
        gd = self.game_dir
        def work(worker=None):
            return MG.apply(gd, None)
        def done(lines):
            for l in lines:
                self.append_log(l)
            self.refresh()
        self.run(work, on_result=done, busy="merging outfit info")

    def delete_selected(self):
        from ..modding import manager as MG
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        mods = [self.mods[r] for r in rows if 0 <= r < len(self.mods)]
        if not mods:
            QMessageBox.information(self, "Mod Manager", "Select one or more mods to delete first.")
            return
        names = [m.name for m in mods]
        preview = "\n".join(names[:10])
        if len(names) > 10:
            preview += f"\n... and {len(names) - 10} more"
        reply = QMessageBox.question(
            self,
            "Delete Mods",
            f"Permanently delete {len(mods)} mod(s) and their archive files?\n\n{preview}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        deleted = 0
        had_enabled = False
        for mi in mods:
            try:
                MG.delete_mod(self.game_dir, mi.name)
                deleted += 1
                if mi.enabled:
                    had_enabled = True
                self.append_log(f"deleted {mi.name}")
            except MG.ManagerError as ex:
                QMessageBox.warning(self, "Mod Manager", str(ex))
                self.append_log(f"error deleting {mi.name}: {ex}", logging.ERROR)
            except Exception as ex:
                QMessageBox.warning(self, "Mod Manager", f"Cannot delete {mi.name}: {ex}")
                self.append_log(f"error deleting {mi.name}: {ex}", logging.ERROR)
        if deleted:
            self.append_log(f"deleted {deleted} mod(s)")
        self.refresh()
        if had_enabled:
            self.apply()

    def export_mod(self):
        from ..modding import share as SH
        r = self.table.currentRow()
        if not 0 <= r < len(self.mods):
            QMessageBox.information(self, "Mod Manager", "Select the mod to share first.")
            return
        mi = self.mods[r]
        if not mi.avtool:
            QMessageBox.information(self, "VISION Mod Manager", f"{mi.name} was not made with VISION Tools.")
            return
        out = QFileDialog.getExistingDirectory(self, f"Folder for {mi.name}.avmod.zip",
                                               str(self.game_dir / "mods"))
        if not out:
            return
        gd = self.game_dir
        def work(worker=None):
            return SH.export(gd, mi.name, Path(out), self.fs)
        self.run(work, on_result=lambda lines: [self.append_log(l) for l in lines],
                 busy=f"exporting {mi.name}")

    def install_shared(self):
        from ..modding import share as SH
        f, _ = QFileDialog.getOpenFileName(self, "Install shared mod", str(self.game_dir / "mods"),
                                           "VISION / avtool mods (*.avmod.zip *.zip)")
        if not f:
            return
        gd = self.game_dir
        def work(worker=None):
            return SH.install(gd, Path(f), self.fs)
        def done(lines):
            for l in lines:
                self.append_log(l)
            self.refresh()
        self.run(work, on_result=done, busy=f"installing {Path(f).name}",
                 on_error=lambda e: QMessageBox.critical(self, "Install failed", e))

    def install_folder(self):
        from ..modding import share as SH
        f = QFileDialog.getExistingDirectory(self, "Install mod from folder", str(self.game_dir / "mods"))
        if not f:
            return
        gd = self.game_dir
        def work(worker=None):
            return SH.install(gd, Path(f), self.fs)
        def done(lines):
            for l in lines:
                self.append_log(l)
            self.refresh()
        self.run(work, on_result=done, busy=f"installing {Path(f).name}",
                 on_error=lambda e: QMessageBox.critical(self, "Install failed", e))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("VISION Mod Manager")
    from PySide6.QtGui import QIcon
    ico_path = Path(__file__).resolve().parent.parent / "data" / "VISIONModManager.ico"
    if ico_path.exists():
        app.setWindowIcon(QIcon(str(ico_path)))
    from ..core import log as logsetup
    logsetup.setup()
    from ..core import paths
    gd = paths.find_game_dir(argv[0] if argv else None)
    if gd is None:
        d = QFileDialog.getExistingDirectory(None, "Marvel's Avengers game folder (with bigfile.000.nfo)")
        if not d or not paths.is_game_dir(d):
            QMessageBox.critical(None, "VISION Mod Manager", "That is not the Marvel's Avengers game folder "
                                 "(it has no bigfile.000.nfo).")
            return 1
        gd = Path(d)
    paths.remember_game_dir(gd)
    from .keys import ensure_keys
    ensure_keys(None, str(gd))
    w = ModManager(str(gd))
    w.show()
    import os
    if os.environ.get("AVTOOL_SMOKETEST"):          # build check: open, then quit
        from PySide6.QtCore import QTimer
        QTimer.singleShot(int(os.environ["AVTOOL_SMOKETEST"]), app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
