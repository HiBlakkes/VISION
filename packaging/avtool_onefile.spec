# PyInstaller spec: single-file exes (nothing else to ship).
#   avtool.exe, "avtool Mod Manager.exe", avtool-cli.exe -- each one complete on its own.
# A one-file exe unpacks itself to %TEMP%\_MEI... at start (a few seconds) and removes it on exit.
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
hidden = collect_submodules("avtool", filter=lambda n: "_selftest" not in n) + [
    "etcpak", "scipy.spatial", "scipy.sparse.csgraph", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets"
]
datas = [(os.path.join(ROOT, "avtool", "data"), "avtool/data"), (os.path.join(ROOT, "avtool", "README.md"), "avtool")]
datas += collect_data_files("archspec")          # etcpak asks archspec for the CPU type (needs its json)
excl = ["tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtNetwork", "PySide6.QtSvg", "PySide6.QtWebEngineCore",
        "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtPdf"]
# files avtool never uses: software OpenGL fallback, Qt translations, network/TLS plugins
DROP = ("opengl32sw.dll", "qt6network.dll", "qt6svg.dll", "\\translations\\", "/translations/",
        "\\tls\\", "/tls/", "networkinformation", "qsvgicon", "qsvg.dll", "qtnetwork.pyd")


def keep(toc):
    return [e for e in toc if not any(d in e[0].lower() or d in str(e[1]).lower() for d in DROP)]


def build(script, name, console):
    a = Analysis([os.path.join(SPECPATH, script)], pathex=[ROOT], datas=datas, hiddenimports=hidden,
                 excludes=excl, noarchive=False)
    pyz = PYZ(a.pure)
    ico = os.path.join(SPECPATH, "avtool.ico")
    return EXE(pyz, a.scripts, keep(a.binaries), keep(a.datas), [], name=name, console=console, upx=False,
               runtime_tmpdir=None, icon=ico if os.path.exists(ico) else None)


build("run_avtool.py", "avtool", False)
build("run_manager.py", "avtool Mod Manager", False)
build("run_cli.py", "avtool-cli", True)
