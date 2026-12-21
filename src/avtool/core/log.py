"""Logging: console + rotating vision.log next to the tool."""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from .paths import app_dir
LOG_FILE = app_dir() / "vision.log"


class CleanLogFilter(logging.Filter):
    """Filters out internal low-level technical noise to keep logs clean and readable."""
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        # Filter internal identity tags spam during mod building
        if "identity tags shared by different resources" in msg:
            return False
        # Filter internal sub-archive fallback notices
        if "legacy mod layout: undeclared sub-archive entry" in msg:
            return False
        return True


def setup(verbose: bool = False) -> None:
    root = logging.getLogger()
    if getattr(root, "_vision_configured", False):
        return
    root.setLevel(logging.INFO if not verbose else logging.DEBUG)
    import sys
    if sys.stderr is not None:                 # a windowed exe has no console
        con = logging.StreamHandler()
        con.setLevel(logging.DEBUG if verbose else logging.INFO)
        con.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
        con.addFilter(CleanLogFilter())
        root.addHandler(con)
    try:
        fh = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=4 << 20, backupCount=2, encoding="utf-8")
        fh.setLevel(logging.INFO if not verbose else logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        fh.addFilter(CleanLogFilter())
        root.addHandler(fh)
    except OSError:
        pass  # read-only install dir: console only
    root._vision_configured = True
    from .. import BUILD
    logging.getLogger("VISION").info("VISION Tools build %s", BUILD)
