"""Componentes reutilizables del tema DISPATCH."""
from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.theme import C


# ── Iconos vectoriales simples (pictogramas industriales) ─────────────────────

ICONS: dict[str, list[str]] = {
    "dashboard": ["M4 4h7v7H4z", "M13 4h7v7h-7z", "M4 13h7v7H4z", "M13 13h7v7h-7z"],
    "map":       ["M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2z", "M9 4v14", "M15 6v14"],
    "video":     ["M4 6h11a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2z", "M17 10l5-3v10l-5-3"],
    "history":   ["M12 8v4l3 2", "M3.05 11a9 9 0 1 1 .5 4", "M3 4v7h7"],
    "report":    ["M6 2h9l5 5v13a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2z", "M14 2v6h6", "M9 13h6", "M9 17h6"],
    "events":    ["M12 9v4", "M12 17h.01", "M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"],
    "settings":  ["M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", "M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"],
    "search":   ["M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16z", "M21 21l-4.35-4.35"],
    "bell":     ["M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9", "M13.7 21a2 2 0 0 1-3.4 0"],
    "user":     ["M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2", "M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z"],
    "play":     ["M6 4l14 8-14 8V4z"],
    "pause":    ["M6 4h4v16H6z", "M14 4h4v16h-4z"],
    "stop":     ["M6 6h12v12H6z"],
    "upload":   ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "M17 8l-5-5-5 5", "M12 3v12"],
    "download": ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "M7 10l5 5 5-5", "M12 15V3"],
    "plus":     ["M12 5v14", "M5 12h14"],
    "trash":    ["M3 6h18", "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6", "M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"],
    "edit":     ["M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"],
    "check":    ["M20 6 9 17l-5-5"],
    "alert":    ["M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z", "M12 9v4", "M12 17h.01"],
    "info":     ["M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z", "M12 16v-4", "M12 8h.01"],
    "clock":    ["M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z", "M12 6v6l4 2"],
    "camera":   ["M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z", "M12 13a4 4 0 1 0 0-8 4 4 0 0 0 0 8z"],
}


class IconWidget(QWidget):
    """Icono vectorial estilo Lucide renderizado con QSvgRenderer."""

    def __init__(self, name: str, size: int = 18, color: str = C.TEXT_DIM,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name = name
        self._size = size
        self._color = color
        self.setFixedSize(size, size)
        self._svg = self._build_svg()
        self._renderer = QSvgRenderer(self._svg.encode("utf-8")) if self._svg else None

    def set_color(self, color: str) -> None:
        self._color = color
        self._svg = self._build_svg()
        self._renderer = QSvgRenderer(self._svg.encode("utf-8")) if self._svg else None
        self.update()

    def _build_svg(self) -> str:
        paths = ICONS.get(self._name)
        if not paths:
            return ""
        d = " ".join(paths)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            f'fill="none" stroke="{self._color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{d}"/></svg>'
        )

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._renderer and self._renderer.isValid():
            self._renderer.render(p, self.rect())
        p.end()


def icon_button(name: str, tooltip: str = "", color: str | None = None,
                size: int = 30, parent=None) -> QPushButton:
    """QPushButton con solo icono (sin texto) renderizado desde ICONS."""
    btn = QPushButton(parent)
    btn.setFixedSize(size, size)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    paths = ICONS.get(name)
    col = color or C.TEXT_DIM
    if paths:
        d = " ".join(paths)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            f'fill="none" stroke="{col}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{d}"/></svg>'
        )
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        ren = QSvgRenderer(svg.encode("utf-8"))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ren.render(p, pm.rect())
        p.end()
        btn.setIcon(QIcon(pm))
    return btn


# ── Badges de estado ───────────────────────────────────────────────────────────

ESTADO_COLORES = {
    "pendiente":      (C.MUTED, "PENDIENTE"),
    "en_cola":        (C.INFO, "EN COLA"),
    "procesando":     (C.ACCENT, "PROCESANDO"),
    "completado":     (C.OK, "COMPLETADO"),
    "error":          (C.CRITICAL, "ERROR"),
    "cancelado":      (C.MEDIUM, "CANCELADO"),
    "generando_video": (C.INFO, "GENERANDO VIDEO"),
    "revision":       (C.MEDIUM, "REVISIÓN"),
}

CRITICIDAD_COLORES = {
    "CRITICO":     C.CRITICAL,
    "ALTO":        C.HIGH,
    "MEDIO":       C.MEDIUM,
    "INFORMATIVO": C.INFO,
}


class Badge(QLabel):
    """Etiqueta tipo chip con color semantico."""

    def __init__(self, text: str = "", color: str = C.MUTED, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(22)
        self.set_text(text, color)

    @staticmethod
    def _alpha(hex_color: str, a: int = 255) -> str:
        c = QColor(hex_color)
        return f"rgba({c.red()},{c.green()},{c.blue()},{a})"

    def set_text(self, text: str, color: str | None = None) -> None:
        if color:
            self.setStyleSheet(
                f"background-color: {self._alpha(color, 38)}; color: {color};"
                f" border: 1px solid {self._alpha(color, 120)}; border-radius: 11px;"
                f" padding: 0 10px; font-size: 10px; font-weight: 700;"
            )
        self.setText(text.upper())


def estado_badge(estado: str) -> Badge:
    color, _ = ESTADO_COLORES.get(estado.lower(), (C.MUTED, estado.upper()))
    return Badge(estado.replace("_", " "), color)


def criticidad_badge(nivel: str) -> Badge:
    return Badge(nivel, CRITICIDAD_COLORES.get(nivel.upper(), C.MUTED))


# ── Tarjetas y secciones ───────────────────────────────────────────────────────

class Card(QFrame):
    """Panel con borde discreto."""

    def __init__(self, parent=None, object_name: str = "card") -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setStyleSheet(
            f"QFrame#{object_name} {{ background-color: {C.PANEL};"
            f" border: 1px solid {C.BORDER}; border-radius: 10px; }}"
        )


class SectionTitle(QLabel):
    def __init__(self, text: str, parent=None) -> None:
        super().__init__(text.upper(), parent)
        self.setObjectName("subtitle")
        self.setStyleSheet(
            f"font-size: 11px; font-weight: 700; color: {C.TEXT_DIM};"
            f" letter-spacing: 1px;"
        )


class StatCard(Card):
    """Metrica KPI con icono, valor y etiqueta."""

    def __init__(self, titulo: str, valor: str = "0", icono: str = "info",
                 color: str = C.ACCENT, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(IconWidget(icono, 20, color))
        top.addStretch(1)
        lay.addLayout(top)

        self.valor_lbl = QLabel(valor)
        self.valor_lbl.setStyleSheet(
            f"font-size: 26px; font-weight: 700; color: {C.TEXT};"
        )
        lay.addWidget(self.valor_lbl)

        sub = QLabel(titulo.upper())
        sub.setObjectName("subtitle")
        lay.addWidget(sub)

    def set_value(self, valor: str) -> None:
        self.valor_lbl.setText(valor)


class EmptyState(QWidget):
    """Mensaje de estado vacio centrado."""

    def __init__(self, texto: str, icono: str = "info", parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(12)
        lay.addWidget(IconWidget(icono, 40, C.TEXT_FAINT), 0, Qt.AlignmentFlag.AlignHCenter)
        lbl = QLabel(texto)
        lbl.setObjectName("subtitle")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl)


# ── Grafico de barras simple (sin dependencias externas) ──────────────────────

class BarChart(QWidget):
    """Grafico de barras horizontal pintado con QPainter."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._series: list[tuple[str, float, str]] = []  # (label, valor, color)
        self.setMinimumHeight(140)

    def set_data(self, series: list[tuple[str, float, str]]) -> None:
        self._series = series
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(C.PANEL))
        if not self._series:
            p.setPen(QColor(C.TEXT_FAINT))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Sin datos")
            return

        max_v = max(v for _, v, _ in self._series) or 1.0
        n = len(self._series)
        row_h = (h - 20) / n
        bar_max_w = w * 0.62
        label_w = w * 0.30

        for i, (label, val, color) in enumerate(self._series):
            y = 12 + i * row_h
            p.setPen(QColor(C.TEXT_DIM))
            p.drawText(4, int(y + row_h / 2 + 4), label[:22])
            bw = max(4, int(bar_max_w * val / max_v)) if max_v else 0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color))
            p.drawRoundedRect(int(label_w), int(y + 4), bw,
                              max(8, int(row_h) - 12), 4, 4)
            p.setPen(QColor(C.TEXT_DIM))
            p.drawText(int(label_w + bw + 8), int(y + row_h / 2 + 4),
                       f"{val:g}")
        p.end()
