"""Qt item models: entry list (DRMs / files) and asset list."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from ..archive.assets import LogicalAsset


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024
    return str(n)


@dataclass
class RowItem:
    """One line in the entry list.  ``load`` returns the item's LogicalAssets (worker thread)."""
    name: str
    size: int
    kind: str                    # 'drm', 'stream', 'dir', 'drm_dir', 'drm_file', 'file'
    origin: str                  # set label or folder
    hash: str = ""
    locale: str = ""
    load: Optional[Callable[[], List[LogicalAsset]]] = None
    payload: Any = None

    @property
    def short(self) -> str:
        return self.name.replace("/", "\\").split("\\")[-1]


class EntryModel(QAbstractTableModel):
    COLS = ("Name", "Size", "Kind", "Source", "Hash", "Locale")

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[RowItem] = []

    def set_rows(self, rows: List[RowItem]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.COLS)

    def headerData(self, s, o, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and o == Qt.Horizontal:
            return self.COLS[s]
        return None

    def data(self, idx, role=Qt.DisplayRole):
        if not idx.isValid():
            return None
        r = self.rows[idx.row()]
        c = idx.column()
        if role == Qt.DisplayRole:
            return (r.short, human(r.size) if r.size else "", r.kind, r.origin, r.hash, r.locale)[c]
        if role == Qt.ToolTipRole:
            return r.name
        if role == Qt.UserRole:          # sort key
            return (r.short.lower(), r.size, r.kind, r.origin, r.hash, r.locale)[c]
        return None


class AssetModel(QAbstractTableModel):
    COLS = ("Type", "ID / file", "Parts", "Size", "Details")

    def __init__(self) -> None:
        super().__init__()
        self.assets: List[LogicalAsset] = []

    def set_assets(self, assets: List[LogicalAsset]) -> None:
        self.beginResetModel()
        self.assets = assets
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.assets)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.COLS)

    def headerData(self, s, o, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and o == Qt.Horizontal:
            return self.COLS[s]
        return None

    def data(self, idx, role=Qt.DisplayRole):
        if not idx.isValid():
            return None
        a = self.assets[idx.row()]
        c = idx.column()
        if role == Qt.DisplayRole:
            if c == 0:
                return a.type_name + (" (header)" if a.res_type == 12 and a.parts[0].sub_type == 26 else "")
            if c == 1:
                return a.label or str(a.res_id)
            if c == 2:
                return str(len(a.parts))
            if c == 3:
                return human(a.size)
            if c == 4:
                return ", ".join(f"c{p.chunk}" + ("" if p.sub == 0x3F else f"/s{p.sub:02X}") for p in a.parts)
        if role == Qt.UserRole:
            return (a.type_name, a.label or a.res_id, len(a.parts), a.size, "")[c]
        if role == Qt.ToolTipRole:
            return "\n".join(p.source for p in a.parts)
        return None
