"""
Punto de entrada de la aplicacion de escritorio DISPATCH (Qt/PySide6).

Uso:
    python app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _preparar_entorno() -> None:
    """Asegura CWD y variables de entorno antes de importar Qt/pipeline."""
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main() -> None:
    _preparar_entorno()

    # Importar PySide6 despues de fijar rutas
    from PySide6.QtWidgets import QApplication

    from src.ui.context import AppContext
    from src.ui.main_window import MainWindow
    from src.ui.theme import apply_theme

    app = QApplication(sys.argv)
    app.setApplicationName("DISPATCH")
    app.setOrganizationName("MiningDispatch")
    apply_theme(app)

    ctx = AppContext()
    win = MainWindow(ctx)
    win.show()

    try:
        sys.exit(app.exec())
    finally:
        ctx.shutdown()


if __name__ == "__main__":
    main()
