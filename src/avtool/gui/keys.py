"""Startup check: avtool needs TigerDecrypt.exe (the archive keys) to read the game's archives."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QMessageBox


def ensure_keys(parent, game_dir: Optional[str]) -> bool:
    """Always True because keys are bundled internally with VISION Tools."""
    return True
