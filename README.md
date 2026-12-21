# VISION (`avtool`)

Asset browser, extractor, and modding toolkit for *Marvel's Avengers* (PC).

Reads encrypted `.tiger` archives directly, browses asset sets (`base`, `update1`, `update2`, `mods`), previews textures, models, and materials, and exports/imports assets (DDS/PNG/TGA, glTF/OBJ/FBX, JSON).

## Project Layout

```text
VISION/
├── src/avtool/       # Core Python package (archive, core, data, formats, gui, modding, cli.py)
├── assets/           # Application icons
├── packaging/        # PyInstaller specs, entrypoints, and requirements-win.txt
├── scripts/          # Windows PyInstaller helper scripts
├── pyproject.toml    # Python package metadata and CLI/GUI entrypoints
├── LICENSE           # All Rights Reserved (source-available)
└── README.md
```

For detailed CLI and GUI usage, see [src/avtool/README.md](src/avtool/README.md).

## Running from Source

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[gui]"

# CLI
avtool --help

# GUI
avtool-gui
```

## Building Windows Executables

On Windows (with PyInstaller and PySide6 installed):

```bat
scripts\rebuild_vision.bat
```

## License

All Rights Reserved. See [LICENSE](LICENSE). Source code is published for viewing and pull-request contributions to this repository; redistribution of copies or standalone builds is not permitted without permission.

This restriction is in place to keep everyone on a single, unified version of VISION so the standard for mods stays consistent and doesn't fragment across competing builds. If you want to fix a bug or add a feature, please open a pull request here.
