"""
Punto de entrada para la version empaquetada (PyInstaller).

En desarrollo se sigue usando ``python app.py``. Este archivo se usa como
script de arranque del ejecutable de Windows: fija el directorio de trabajo en
la carpeta del .exe para que ``models/``, ``cfg/``, ``data/`` y ``.env`` se
encuentren junto al programa, crea las carpetas de datos y registra errores.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


def app_dir() -> Path:
    """Carpeta base de la aplicacion (junto al .exe si esta empaquetada)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _redirect_output(root: Path) -> None:
    """En modo ventana (console=False) redirige stdout/stderr a un log."""
    if not getattr(sys, "frozen", False):
        return
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log = open(root / "mining_dispatch.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def prepare_runtime() -> Path:
    """Prepara CWD, rutas y variables de entorno antes de importar la UI."""
    root = app_dir()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    for rel in ("data/videos", "data/output", "data/reports"):
        (root / rel).mkdir(parents=True, exist_ok=True)

    # Evita que Ultralytics intente instalar paquetes con pip dentro del .exe.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    # Evita el error de OpenMP al convivir torch/opencv en el mismo proceso.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("APP_ROOT", str(root))

    _redirect_output(root)
    return root


def _show_startup_error(root: Path, exc: BaseException) -> None:
    detalle = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        (root / "error.log").write_text(detalle, encoding="utf-8")
    except OSError:
        pass
    try:
        import tkinter as tk
        from tkinter import messagebox

        raiz = tk.Tk()
        raiz.withdraw()
        messagebox.showerror(
            "Mining Dispatch",
            "No se pudo iniciar la aplicacion.\n\n"
            f"Detalle guardado en:\n{root / 'error.log'}\n\n"
            + detalle[-1200:],
        )
        raiz.destroy()
    except Exception:
        pass


def main() -> None:
    root = prepare_runtime()
    try:
        from src.ui.app import main as ui_main

        ui_main()
    except BaseException as exc:
        _show_startup_error(root, exc)
        raise


if __name__ == "__main__":
    main()
