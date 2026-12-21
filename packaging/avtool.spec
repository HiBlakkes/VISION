# PyInstaller spec: one portable folder with avtool.exe, "avtool Mod Manager.exe" and avtool-cli.exe
# sharing one _internal folder.   pyinstaller --noconfirm avtool.spec
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
hidden = collect_submodules("avtool", filter=lambda n: "_selftest" not in n) + ["etcpak", "scipy.spatial", "scipy.sparse.csgraph"]
datas = [(os.path.join(ROOT, "avtool", "data"), "avtool/data"), (os.path.join(ROOT, "avtool", "README.md"), "avtool")]
datas += collect_data_files("archspec")          # etcpak asks archspec for the CPU type (needs its json)
excl = ["tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtQuick",
        "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtPdf"]

def an(script):
    return Analysis([os.path.join(SPECPATH, script)], pathex=[ROOT], datas=datas, hiddenimports=hidden,
                    excludes=excl, noarchive=False)

a1, a2, a3 = an("run_avtool.py"), an("run_manager.py"), an("run_cli.py")

def exe(a, name, console):
    pyz = PYZ(a.pure)
    return EXE(pyz, a.scripts, [], exclude_binaries=True, name=name, console=console, upx=False,
               icon=os.path.join(SPECPATH, "avtool.ico") if os.path.exists(os.path.join(SPECPATH, "avtool.ico")) else None)

e1 = exe(a1, "avtool", False)
e2 = exe(a2, "avtool Mod Manager", False)
e3 = exe(a3, "avtool-cli", True)
coll = COLLECT(e1, e2, e3, a1.binaries, a1.datas, a2.binaries, a2.datas, a3.binaries, a3.datas,
               upx=False, name="avtool")
