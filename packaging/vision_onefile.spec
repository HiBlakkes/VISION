# PyInstaller spec: single-file exes for VISION Tools and VISION Mod Manager
#   "VISION Tools.exe", "VISION Mod Manager.exe", "avtool-cli.exe"
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
SRC = os.path.join(ROOT, "src")
ASSETS = os.path.join(ROOT, "assets")

hidden = collect_submodules("avtool", filter=lambda n: "_selftest" not in n) + [
    "etcpak", "scipy.spatial", "scipy.sparse.csgraph", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets"
] + collect_submodules("moderngl") + collect_submodules("glcontext")   # game-accurate viewport (headless OpenGL)
datas = [
    (os.path.join(SRC, "avtool", "data"), "avtool/data"),
    (os.path.join(SRC, "avtool", "README.md"), "avtool"),
]
datas += collect_data_files("archspec")

excl = [
    "tkinter", "matplotlib", "IPython", "pytest", "PySide6.QtNetwork", "PySide6.QtSvg",
    "PySide6.QtWebEngineCore", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtPdf"
]

DROP = (
    "opengl32sw.dll", "qt6network.dll", "qt6svg.dll", "\\translations\\", "/translations/",
    "\\tls\\", "/tls/", "networkinformation", "qsvgicon", "qsvg.dll", "qtnetwork.pyd"
)


def keep(toc):
    return [e for e in toc if not any(d in e[0].lower() or d in str(e[1]).lower() for d in DROP)]


def build(script, name, console, icon_name=None):
    a = Analysis(
        [os.path.join(SPECPATH, script)],
        pathex=[SRC],
        datas=datas,
        hiddenimports=hidden,
        excludes=excl,
        noarchive=False
    )
    pyz = PYZ(a.pure)
    ico = os.path.join(ASSETS, icon_name) if icon_name else None
    return EXE(
        pyz,
        a.scripts,
        keep(a.binaries),
        keep(a.datas),
        [],
        name=name,
        console=console,
        upx=False,
        runtime_tmpdir=None,
        icon=ico if (ico and os.path.exists(ico)) else None
    )


build("run_avtool.py", "VISION Tools", False, "VISIONTools.ico")
build("run_manager.py", "VISION Mod Manager", False, "VISIONModManager.ico")
