"""Background jobs for the GUI (QThreadPool) and a logging -> Qt bridge."""
from __future__ import annotations

import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal, Slot


class WorkerSignals(QObject):
    result = Signal(object)
    error = Signal(str)
    progress = Signal(int, int, str)
    finished = Signal()


class Worker(QRunnable):
    """Runs ``fn(*args, worker=self, **kw)``; ``fn`` may call ``worker.report(...)``
    and poll ``worker.cancelled``."""

    def __init__(self, fn: Callable[..., Any], *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw
        self.signals = WorkerSignals()
        self.cancelled = False
        self.setAutoDelete(False)   # the owner keeps a reference until `finished`

    def report(self, done: int, total: int, text: str = "") -> None:
        self.signals.progress.emit(done, total, text)

    @Slot()
    def run(self) -> None:
        try:
            r = self.fn(*self.args, worker=self, **self.kw)
        except Exception as e:  # noqa: BLE001 - surface every failure in the log
            logging.getLogger("avtool.gui").debug(traceback.format_exc())
            self.signals.error.emit(f"{type(e).__name__}: {e}")
        else:
            self.signals.result.emit(r)
        finally:
            self.signals.finished.emit()


class _LogSignal(QObject):
    message = Signal(str, int)


class QtLogBridge(logging.Handler):
    """logging.Handler that forwards records to a Qt signal (``bridge.signal.message``)."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.signal = _LogSignal()
        self.setFormatter(logging.Formatter("%(levelname)s  %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.signal.message.emit(self.format(record), record.levelno)
        except RuntimeError:
            pass  # widget already gone during shutdown
