# -*- mode: python ; coding: utf-8 -*-
"""Especificacion de PyInstaller para Mining Dispatch (Windows).

Uso:
    python -m PyInstaller --noconfirm --clean MiningDispatch.spec

Genera una carpeta ``dist/MiningDispatch/`` con el .exe y sus dependencias.
Los modelos, pesos, cfg y .env se copian junto al .exe desde
``scripts/build_windows.ps1``.
"""
import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve()
sys.path.insert(0, str(ROOT))

# En algunas instalaciones de Python (p. ej. Laragon) Tcl/Tk no esta en una
# ruta que tkinter encuentre por si solo. PyInstaller necesita poder crear un
# objeto Tcl para empaquetar los datos de Tk; le indicamos donde estan.
for env_name, subdir in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
    if env_name in os.environ:
        continue
    for base in (Path(sys.base_prefix) / "tcl", Path(sys.base_prefix) / "lib"):
        candidate = base / subdir
        if candidate.is_dir():
            os.environ[env_name] = str(candidate)
            break

datas = [
    (str(ROOT / "logo.ico"), "."),
    (str(ROOT / "logo.png"), "."),
    (str(ROOT / "cfg" / "botsort_mining.yaml"), "cfg"),
]
binaries = []
hiddenimports = [
    "sqlalchemy.dialects.sqlite",
    "pydantic_settings",
    "torchvision",
    "torchvision.models",
    "torchvision.transforms",
    "torchvision.ops",
    "torch.nn",
    "torch.optim",
    "torch.utils.data",
    "PIL._tkinter_finder",
]

# Modulos propios (src.*) y recursos de reportlab (fuentes).
hiddenimports += collect_submodules("src")
datas += collect_data_files("reportlab")

# Ultralytics carga trackers/modelos de forma dinamica: incluir todo.
d, b, h = collect_all("ultralytics")
datas += d
binaries += b
hiddenimports += h

# Qt / PySide6 (frontend). Se excluyen WebEngine y Pdf para reducir tamaño.
d, b, h = collect_all("PySide6")
datas += [x for x in d if "webengine" not in str(x[0]).lower()
          and "pdf" not in str(x[0]).lower()]
binaries += [x for x in b if "webengine" not in str(x[0]).lower()
             and "pdf" not in str(x[0]).lower()]
hiddenimports += [m for m in h if "WebEngine" not in m and "Pdf" not in m]

# Backends de inferencia y OCR solo si estan instalados en el entorno de build.
for pkg in ("onnxruntime", "openvino", "easyocr"):
    if importlib.util.find_spec(pkg) is not None:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h

excludes = [
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "hypothesis",
    "tensorflow",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "wx",
]
# Si no se empaqueta OCR, se pueden quitar sus dependencias pesadas.
if importlib.util.find_spec("easyocr") is None:
    excludes += ["matplotlib", "pandas", "seaborn"]

a = Analysis(
    [str(ROOT / "run_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MiningDispatch",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "logo.ico"),
    version=str(ROOT / "packaging" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MiningDispatch",
)
