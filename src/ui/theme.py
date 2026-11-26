"""
Tema visual DISPATCH — interfaz inspirada en SCADA industrial.

Paleta:
  fondo   #111318   panel   #191D24   acento  #8B5CF6 (morado)
  critico #FF4D4D   alto    #FF8C32   medio   #FFC53D   info  #4D9FFF   ok  #3DDC84
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication


class C:
    BG          = "#111318"
    PANEL       = "#191D24"
    PANEL_ALT   = "#21262F"
    PANEL_HOVER = "#2A303B"
    BORDER      = "#2E3540"
    BORDER_STRONG = "#3A4250"
    TEXT        = "#E8EAED"
    TEXT_DIM    = "#9AA3AF"
    TEXT_FAINT  = "#6B7480"

    ACCENT      = "#8B5CF6"
    ACCENT_HOVER = "#A78BFA"
    ACCENT_DIM  = "#4A3573"

    CRITICAL    = "#FF4D4D"
    HIGH        = "#FF8C32"
    MEDIUM      = "#FFC53D"
    INFO        = "#4D9FFF"
    OK          = "#3DDC84"
    MUTED       = "#8A93A3"


def _hex(h: str) -> QColor:
    return QColor(h)


def apply_theme(app: QApplication) -> None:
    """Aplica el tema oscuro global a toda la aplicacion."""
    app.setStyle("Fusion")

    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, _hex(C.BG))
    p.setColor(QPalette.ColorRole.WindowText, _hex(C.TEXT))
    p.setColor(QPalette.ColorRole.Base, _hex(C.PANEL))
    p.setColor(QPalette.ColorRole.AlternateBase, _hex(C.PANEL_ALT))
    p.setColor(QPalette.ColorRole.Text, _hex(C.TEXT))
    p.setColor(QPalette.ColorRole.Button, _hex(C.PANEL_ALT))
    p.setColor(QPalette.ColorRole.ButtonText, _hex(C.TEXT))
    p.setColor(QPalette.ColorRole.Highlight, _hex(C.ACCENT))
    p.setColor(QPalette.ColorRole.HighlightedText, _hex("#111318"))
    p.setColor(QPalette.ColorRole.ToolTipBase, _hex(C.PANEL_ALT))
    p.setColor(QPalette.ColorRole.ToolTipText, _hex(C.TEXT))
    p.setColor(QPalette.ColorRole.PlaceholderText, _hex(C.TEXT_FAINT))
    app.setPalette(p)

    app.setStyleSheet(f"""
        QMainWindow, QWidget {{
            background-color: {C.BG};
            color: {C.TEXT};
            font-family: "Segoe UI", "Inter", sans-serif;
            font-size: 13px;
        }}
        QToolTip {{
            background-color: {C.PANEL_ALT};
            color: {C.TEXT};
            border: 1px solid {C.BORDER};
            padding: 4px 8px;
        }}
        QPushButton {{
            background-color: {C.PANEL_ALT};
            color: {C.TEXT};
            border: 1px solid {C.BORDER};
            border-radius: 6px;
            padding: 7px 16px;
        }}
        QPushButton:hover {{ background-color: {C.PANEL_HOVER}; border-color: {C.BORDER_STRONG}; }}
        QPushButton:pressed {{ background-color: {C.ACCENT_DIM}; }}
        QPushButton:disabled {{ color: {C.TEXT_FAINT}; background-color: {C.PANEL}; }}

        QPushButton#primary {{
            background-color: {C.ACCENT};
            color: #111318;
            border: none;
            font-weight: 600;
        }}
        QPushButton#primary:hover {{ background-color: {C.ACCENT_HOVER}; }}
        QPushButton#primary:pressed {{ background-color: {C.ACCENT}; }}
        QPushButton#primary:disabled {{ background-color: {C.ACCENT_DIM}; color: {C.TEXT_FAINT}; }}

        QPushButton#danger {{
            background-color: transparent;
            color: {C.CRITICAL};
            border: 1px solid {C.CRITICAL};
        }}
        QPushButton#danger:hover {{ background-color: #3A1D1D; }}

        QPushButton#ghost {{
            background-color: transparent;
            border: 1px solid {C.BORDER};
            color: {C.TEXT_DIM};
        }}
        QPushButton#ghost:hover {{ color: {C.TEXT}; border-color: {C.BORDER_STRONG}; }}

        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit, QTextEdit {{
            background-color: {C.PANEL};
            color: {C.TEXT};
            border: 1px solid {C.BORDER};
            border-radius: 6px;
            padding: 6px 10px;
            selection-background-color: {C.ACCENT};
        }}
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QTextEdit:focus {{
            border: 1px solid {C.ACCENT};
        }}
        QComboBox::drop-down {{ border: none; width: 24px; }}
        QComboBox QAbstractItemView {{
            background-color: {C.PANEL_ALT};
            color: {C.TEXT};
            border: 1px solid {C.BORDER};
            selection-background-color: {C.ACCENT_DIM};
            selection-color: {C.TEXT};
        }}

        QTableWidget, QTableView {{
            background-color: {C.PANEL};
            alternate-background-color: {C.PANEL_ALT};
            gridline-color: {C.BORDER};
            border: 1px solid {C.BORDER};
            border-radius: 8px;
            selection-background-color: {C.ACCENT_DIM};
            selection-color: {C.TEXT};
        }}
        QTableWidget::item {{ padding: 6px; }}
        QHeaderView::section {{
            background-color: {C.PANEL_ALT};
            color: {C.TEXT_DIM};
            border: none;
            border-bottom: 1px solid {C.BORDER};
            padding: 8px;
            font-weight: 600;
            font-size: 11px;
            text-transform: uppercase;
        }}

        QTabWidget::pane {{
            border: 1px solid {C.BORDER};
            border-radius: 8px;
            background-color: {C.PANEL};
        }}
        QTabBar::tab {{
            background-color: transparent;
            color: {C.TEXT_DIM};
            padding: 8px 18px;
            border: none;
            border-bottom: 2px solid transparent;
        }}
        QTabBar::tab:selected {{ color: {C.ACCENT}; border-bottom: 2px solid {C.ACCENT}; }}
        QTabBar::tab:hover {{ color: {C.TEXT}; }}

        QSlider::groove:horizontal {{
            height: 6px; background: {C.PANEL_ALT}; border-radius: 3px;
        }}
        QSlider::handle:horizontal {{
            width: 14px; height: 14px; margin: -5px 0;
            background: {C.ACCENT}; border-radius: 7px;
        }}
        QSlider::sub-page:horizontal {{ background: {C.ACCENT_DIM}; border-radius: 3px; }}

        QScrollBar:vertical {{
            background: transparent; width: 10px; margin: 2px;
        }}
        QScrollBar::handle:vertical {{
            background: {C.BORDER_STRONG}; border-radius: 5px; min-height: 30px;
        }}
        QScrollBar::handle:vertical:hover {{ background: {C.TEXT_FAINT}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{
            background: transparent; height: 10px; margin: 2px;
        }}
        QScrollBar::handle:horizontal {{
            background: {C.BORDER_STRONG}; border-radius: 5px; min-width: 30px;
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

        QProgressBar {{
            background-color: {C.PANEL_ALT};
            border: none;
            border-radius: 4px;
            height: 10px;
            text-align: center;
            color: {C.TEXT_DIM};
            font-size: 10px;
        }}
        QProgressBar::chunk {{
            background-color: {C.ACCENT};
            border-radius: 4px;
        }}
        QCheckBox {{ spacing: 8px; }}
        QCheckBox::indicator {{
            width: 16px; height: 16px; border-radius: 4px;
            border: 1px solid {C.BORDER_STRONG};
            background-color: {C.PANEL};
        }}
        QCheckBox::indicator:checked {{ background-color: {C.ACCENT}; border-color: {C.ACCENT}; }}

        QListWidget, QTreeWidget {{
            background-color: {C.PANEL};
            border: 1px solid {C.BORDER};
            border-radius: 8px;
            color: {C.TEXT};
        }}
        QListWidget::item:selected, QTreeWidget::item:selected {{
            background-color: {C.ACCENT_DIM}; color: {C.TEXT};
        }}

        QGroupBox {{
            border: 1px solid {C.BORDER};
            border-radius: 8px;
            margin-top: 14px;
            padding-top: 10px;
            font-weight: 600;
            color: {C.TEXT_DIM};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 8px;
            color: {C.TEXT_DIM};
        }}

        QFrame#card {{
            background-color: {C.PANEL};
            border: 1px solid {C.BORDER};
            border-radius: 10px;
        }}
        QFrame#cardHover {{
            background-color: {C.PANEL};
            border: 1px solid {C.BORDER_STRONG};
            border-radius: 10px;
        }}

        QScrollArea {{ border: none; background: transparent; }}
        QScrollArea > QWidget > QWidget {{ background: transparent; }}

        QLabel#title {{ font-size: 20px; font-weight: 700; color: {C.TEXT}; }}
        QLabel#subtitle {{ font-size: 12px; color: {C.TEXT_DIM}; }}
        QLabel#dim {{ color: {C.TEXT_DIM}; }}
        QLabel#faint {{ color: {C.TEXT_FAINT}; }}
        QLabel#accent {{ color: {C.ACCENT}; font-weight: 600; }}
        QLabel#ok {{ color: {C.OK}; }}
        QLabel#warn {{ color: {C.MEDIUM}; }}
        QLabel#crit {{ color: {C.CRITICAL}; }}
        QLabel#info {{ color: {C.INFO}; }}
    """)


def font(size: int = 13, bold: bool = False) -> QFont:
    f = QFont("Segoe UI", size)
    f.setBold(bold)
    return f
