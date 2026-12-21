"""Low-RAM streaming I/O and optional C-DLL acceleration for .tiger archives."""
from __future__ import annotations

import ctypes
import mmap
import os
from contextlib import contextmanager
from typing import Iterator

_DLL_PATH = os.path.join(os.path.dirname(__file__), "avcore.dll")
_avcore = None
if os.path.isfile(_DLL_PATH):
    try:
        _avcore = ctypes.CDLL(_DLL_PATH)
        _avcore.tiger_xor_sector.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        _avcore.tiger_xor_sector.restype = None
    except OSError:
        _avcore = None


def has_native_accel() -> bool:
    return _avcore is not None


@contextmanager
def mmap_readonly(path: str) -> Iterator[mmap.mmap]:
    """Open a large archive with OS-level paging instead of buffering in RAM."""
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            yield mm
