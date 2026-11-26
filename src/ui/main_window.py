"""Ventana principal DISPATCH: sidebar + header + paginas apiladas."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.ui.context import AppContext
from src.ui.theme import C
from src.ui.widgets import IconWidget

# Paginas (import perezoso para no cargar cv2/torch al inicio si no hace falta)
PAGES = [
    ("dashboard",  "Dashboard",       "dashboard"),
    ("topologia",  "Mapa topológico", "map"),
    ("analizador", "Analizar videos", "video"),
    ("historial",  "Historial",       "history"),
    ("reportes",   "Reportes",        "report"),
    ("eventos",    "Eventos",         "events"),
    ("config",     "Configuración",   "settings"),
]


def _icono_app() -> str | None:
    if getattr(sys, "frozen", False):
        bases = [Path(sys.executable).resolve().parent]
    else:
        bases = [Path(__file__).resolve().parents[2]]
    for base in bases:
        for name in ("logo.ico", "logo.png"):
            p = base / name
            if p.exists():
                return str(p)
    return None


class NavButton(QPushButton):
    """Boton del sidebar con icono + etiqueta."""

    def __init__(self, key: str, texto: str, icono: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setStyleSheet(f"""
            QPushButton {{
                background: transparent; border: none; border-radius: 8px;
                color: {C.TEXT_DIM}; text-align: left; padding: 0 14px;
                font-size: 13px; font-weight: 500;
            }}
            QPushButton:hover {{ background: {C.PANEL_ALT}; color: {C.TEXT}; }}
            QPushButton:checked {{
                background: {C.ACCENT_DIM}; color: {C.ACCENT};
                border-left: 3px solid {C.ACCENT};
            }}
        """)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 10, 0)
        lay.setSpacing(12)
        self._icon = IconWidget(icono, 17, C.TEXT_DIM, self)
        lay.addWidget(self._icon)
        lbl = QLabel(texto)
        lbl.setStyleSheet(f"color: inherit; background: transparent;")
        lay.addWidget(lbl, 1)
        self._lbl = lbl

    def set_active(self, active: bool) -> None:
        self.setChecked(active)
        self._icon.set_color(C.ACCENT if active else C.TEXT_DIM)
        self._lbl.setStyleSheet(
            f"color: {C.ACCENT if active else C.TEXT_DIM}; background: transparent;"
            + ("font-weight: 600;" if active else "")
        )


class MainWindow(QMainWindow):
    """Ventana principal con navegacion interna por QStackedWidget."""

    def __init__(self, ctx: AppContext | None = None) -> None:
        super().__init__()
        self.ctx = ctx or AppContext()
        self.setWindowTitle("DISPATCH — Análisis de Video Minero con IA")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)

        icono = _icono_app()
        if icono:
            self.setWindowIcon(QIcon(icono))

        self._pages: dict[str, QWidget] = {}
        self._nav_buttons: dict[str, NavButton] = {}

        self._build_ui()
        self._build_pages()
        self.navigate("dashboard")

    # ── Construcción ───────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_header())

        self.stack = QStackedWidget()
        right.addWidget(self.stack, 1)
        right_w = QWidget()
        right_w.setLayout(right)
        root.addWidget(right_w, 1)

    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setFixedWidth(220)
        side.setStyleSheet(f"""
            QFrame {{ background-color: {C.PANEL}; border-right: 1px solid {C.BORDER}; }}
        """)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 12)
        lay.setSpacing(2)

        # Logo
        logo = QFrame()
        logo.setFixedHeight(64)
        logo.setStyleSheet("background: transparent;")
        ll = QHBoxLayout(logo)
        ll.setContentsMargins(18, 0, 0, 0)
        ll.setSpacing(10)
        mark = QLabel("▲")
        mark.setStyleSheet(f"color: {C.ACCENT}; font-size: 18px;")
        ll.addWidget(mark)
        t1 = QLabel("DISPATCH")
        t1.setStyleSheet(f"color: {C.TEXT}; font-size: 15px; font-weight: 800; letter-spacing: 2px;")
        ll.addWidget(t1)
        ll.addStretch(1)
        lay.addWidget(logo)

        lay.addSpacing(8)
        lbl_nav = QLabel("NAVEGACIÓN")
        lbl_nav.setStyleSheet(
            f"color: {C.TEXT_FAINT}; font-size: 10px; font-weight: 700;"
            f" letter-spacing: 1.5px; padding: 0 18px;"
        )
        lay.addWidget(lbl_nav)
        lay.addSpacing(4)

        for key, texto, icono in PAGES:
            btn = NavButton(key, texto, icono)
            btn.clicked.connect(lambda _c, k=key: self.navigate(k))
            self._nav_buttons[key] = btn
            lay.addWidget(btn)

        lay.addStretch(1)

        # Estado del sistema abajo
        foot = QFrame()
        foot.setStyleSheet("background: transparent;")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(18, 0, 18, 0)
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {C.OK}; font-size: 10px;")
        dot.setObjectName("status_dot")
        fl.addWidget(dot)
        self._lbl_sys = QLabel("Sistema operativo")
        self._lbl_sys.setObjectName("dim")
        self._lbl_sys.setStyleSheet(f"color: {C.TEXT_DIM}; font-size: 11px;")
        fl.addWidget(self._lbl_sys)
        fl.addStretch(1)
        lay.addWidget(foot)
        return side

    def _build_header(self) -> QWidget:
        hdr = QFrame()
        hdr.setFixedHeight(58)
        hdr.setStyleSheet(
            f"QFrame {{ background-color: {C.PANEL}; border-bottom: 1px solid {C.BORDER}; }}"
        )
        lay = QHBoxLayout(hdr)
        lay.setContentsMargins(22, 0, 22, 0)
        lay.setSpacing(16)

        self.lbl_module = QLabel("Dashboard")
        self.lbl_module.setObjectName("title")
        self.lbl_module.setStyleSheet("font-size: 17px; font-weight: 700;")
        lay.addWidget(self.lbl_module)

        lay.addStretch(1)

        # Perfil
        prof = QFrame()
        prof.setStyleSheet(
            f"QFrame {{ background: {C.PANEL_ALT}; border-radius: 18px; }}"
        )
        prof.setFixedSize(150, 38)
        pl = QHBoxLayout(prof)
        pl.setContentsMargins(8, 4, 12, 4)
        pl.setSpacing(8)
        avatar = QLabel("DA")
        avatar.setFixedSize(30, 30)
        avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        avatar.setStyleSheet(
            f"background: {C.ACCENT}; color: #111318; border-radius: 15px;"
            f" font-weight: 700; font-size: 12px;"
        )
        pl.addWidget(avatar)
        uname = QLabel("Operador")
        uname.setStyleSheet(f"color: {C.TEXT_DIM}; font-size: 12px;")
        pl.addWidget(uname, 1)
        lay.addWidget(prof)

        return hdr

    # ── Páginas ────────────────────────────────────────────────────────────────
    def _build_pages(self) -> None:
        from src.ui.pages import (
            AnalyzerPage,
            DashboardPage,
            EventsPage,
            HistoryPage,
            ReportsPage,
            SettingsPage,
            TopologyPage,
        )

        builders = {
            "dashboard": lambda: DashboardPage(self.ctx, self),
            "topologia": lambda: TopologyPage(self.ctx, self),
            "analizador": lambda: AnalyzerPage(self.ctx, self),
            "historial": lambda: HistoryPage(self.ctx, self),
            "reportes": lambda: ReportsPage(self.ctx, self),
            "eventos": lambda: EventsPage(self.ctx, self),
            "config": lambda: SettingsPage(self.ctx, self),
        }
        titles = {k: t for k, t, _ in PAGES}

        for key, _t, _i in PAGES:
            page = builders[key]()
            page.navigate_requested.connect(self.navigate)
            self._pages[key] = page
            self.stack.addWidget(page)

        self._titles = titles

    # ── Navegación ─────────────────────────────────────────────────────────────
    def navigate(self, key: str) -> None:
        if key not in self._pages:
            return
        for k, btn in self._nav_buttons.items():
            btn.set_active(k == key)
        self.lbl_module.setText(self._titles.get(key, key))
        self.stack.setCurrentWidget(self._pages[key])
        page = self._pages[key]
        if hasattr(page, "on_show"):
            page.on_show()

    def closeEvent(self, e) -> None:  # noqa: N802
        self.ctx.shutdown()
        super().closeEvent(e)
