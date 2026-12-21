#!/bin/sh
# Build the portable Windows folder (avtool.exe, "avtool Mod Manager.exe", avtool-cli.exe) on Linux
# with Wine and a Windows CPython (python-build-standalone, x86_64-pc-windows-msvc, install_only).
#   WINPY=/path/to/python  (the folder with python.exe)   sh build_windows.sh
# On Windows itself:  python -m pip install -r requirements-win.txt  &&  pyinstaller --noconfirm avtool.spec
set -e
cd "$(dirname "$0")"
pip download -q -d wheels --platform win_amd64 --python-version 3.12 --only-binary=:all: \
    -r requirements-win.txt pefile pywin32-ctypes altgraph packaging setuptools pyinstaller-hooks-contrib
wine "$WINPY/python.exe" -m pip install -q --no-index --find-links wheels -r requirements-win.txt
# PyInstaller's helper processes need a terminal under Wine
script -qec "wine \"$WINPY/python.exe\" -m PyInstaller --noconfirm --distpath ../dist --workpath ../build avtool.spec" /dev/null
