"""Configuración — parámetros del pipeline y rutas, persistidos en .env."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.config import load_config
from src.ui.context import AppContext
from src.ui.theme import C
from src.ui.widgets import Card, SectionTitle

# Campos editables -> (atributo Settings, tipo, etiqueta, ayuda)
CAMPOS = [
    ("model_path",          "str",   "Modelo YOLO (.pt)",        "models/best.pt"),
    ("confidence_threshold","float", "Umbral de confianza",      "0.0 – 1.0"),
    ("track_skip",          "int",   "Track skip (frames)",      "Procesar 1 de cada N"),
    ("track_imgsz",         "int",   "Tamaño de inferencia",     "128–1024 px"),
    ("frames_ausencia",     "int",   "Frames de ausencia",       "Antes de 'desaparición'"),
    ("display_width",       "int",   "Ancho de visualización",   "px (0 = sin escalar)"),
    ("videos_dir",          "str",   "Carpeta de videos",        "data/videos"),
    ("output_dir",          "str",   "Carpeta de salida",        "data/output"),
    ("reports_dir",         "str",   "Carpeta de reportes",      "data/reports"),
]


class SettingsPage(QWidget):
    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._build()
        self._cargar()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        t = QLabel("CONFIGURACIÓN")
        t.setObjectName("title")
        root.addWidget(t)
        s = QLabel("Parámetros del pipeline de análisis. Se guardan en el archivo .env")
        s.setObjectName("dim")
        root.addWidget(s)

        scroll_content = QWidget()
        lay = QVBoxLayout(scroll_content)
        lay.setSpacing(14)

        # ── Detección ────────────────────────────────────────────────────────
        c1 = Card()
        c1l = QVBoxLayout(c1)
        c1l.setContentsMargins(16, 14, 16, 14)
        c1l.setSpacing(10)
        c1l.addWidget(SectionTitle("Detección y rendimiento"))
        self._form = QFormLayout()
        self._form.setSpacing(10)
        self._widgets: dict[str, QWidget] = {}
        for attr, tipo, etiqueta, ayuda in CAMPOS[:6]:
            w = self._mk_widget(attr, tipo)
            self._widgets[attr] = w
            lbl = QLabel(f"{etiqueta}  ")
            lbl.setToolTip(ayuda)
            lbl.setObjectName("dim")
            self._form.addRow(lbl, w)
        c1l.addLayout(self._form)
        lay.addWidget(c1)

        # ── Opciones ─────────────────────────────────────────────────────────
        c2 = Card()
        c2l = QVBoxLayout(c2)
        c2l.setContentsMargins(16, 14, 16, 14)
        c2l.setSpacing(10)
        c2l.addWidget(SectionTitle("Módulos opcionales"))
        self.chk_ocr = QCheckBox("OCR de flota (lee números de equipo en el video)")
        self.chk_clasif = QCheckBox("Clasificador de estado LSTM")
        self.chk_cpu = QCheckBox("Forzar CPU (ignorar GPU)")
        c2l.addWidget(self.chk_ocr)
        c2l.addWidget(self.chk_clasif)
        c2l.addWidget(self.chk_cpu)
        lay.addWidget(c2)

        # ── Rutas ────────────────────────────────────────────────────────────
        c3 = Card()
        c3l = QVBoxLayout(c3)
        c3l.setContentsMargins(16, 14, 16, 14)
        c3l.setSpacing(10)
        c3l.addWidget(SectionTitle("Rutas de datos"))
        self._form2 = QFormLayout()
        self._form2.setSpacing(10)
        for attr, tipo, etiqueta, ayuda in CAMPOS[6:]:
            w = self._mk_widget(attr, tipo, con_browse=True)
            self._widgets[attr] = w
            lbl = QLabel(etiqueta)
            lbl.setToolTip(ayuda)
            self._form2.addRow(lbl, w)
        c3l.addLayout(self._form2)
        lay.addWidget(c3)

        # ── Botones ──────────────────────────────────────────────────────────
        btns = QHBoxLayout()
        btns.addStretch(1)
        b_save = QPushButton("Guardar configuración")
        b_save.setObjectName("primary")
        b_save.clicked.connect(self._guardar)
        btns.addWidget(b_save)
        b_reset = QPushButton("Recargar")
        b_reset.setObjectName("ghost")
        b_reset.clicked.connect(self._cargar)
        btns.addWidget(b_reset)
        lay.addLayout(btns)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(scroll_content)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll, 1)

    def _mk_widget(self, attr: str, tipo: str, con_browse: bool = False):
        from PySide6.QtWidgets import QLineEdit
        if tipo == "int":
            w = QSpinBox()
            w.setRange(0, 100000)
        elif tipo == "float":
            w = QDoubleSpinBox()
            w.setRange(0.0, 1.0)
            w.setSingleStep(0.05)
            w.setDecimals(2)
        else:
            w = QLineEdit()
        if con_browse and isinstance(w, QLineEdit):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(w, 1)
            b = QPushButton("…")
            b.setFixedWidth(36)
            b.clicked.connect(lambda _c, ww=w: self._browse(ww))
            row.addWidget(b)
            wrap = QWidget()
            wrap.setLayout(row)
            return wrap
        return w

    def _browse(self, line: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta")
        if d:
            line.setText(d)

    @staticmethod
    def _valor_widget(w: QWidget) -> QWidget:
        """Devuelve el widget que contiene el valor editable.

        Los campos con botón "…" se envuelven en un QWidget con un QLineEdit
        dentro; los demás (QLineEdit, QSpinBox, QDoubleSpinBox) se usan tal cual.
        """
        if isinstance(w, (QLineEdit, QAbstractSpinBox)):
            return w
        inner = w.findChild(QLineEdit)
        return inner if inner is not None else w

    def _cargar(self) -> None:
        cfg = load_config()
        for attr, _t, _e, _a in CAMPOS:
            w = self._widgets.get(attr)
            if w is None:
                continue
            w = self._valor_widget(w)
            val = getattr(cfg, attr, None)
            if val is None:
                continue
            if isinstance(w, QDoubleSpinBox):
                w.setValue(float(val))
            elif isinstance(w, QSpinBox):
                w.setValue(int(val))
            elif isinstance(w, QLineEdit):
                w.setText(str(val))
        self.chk_ocr.setChecked(cfg.ocr_habilitado)
        self.chk_clasif.setChecked(cfg.clasificador_habilitado)
        self.chk_cpu.setChecked(cfg.forzar_cpu)

    def _guardar(self) -> None:
        env_path = Path(".env")
        # Leer .env existente preservando comentarios
        lineas: dict[str, str] = {}
        comentarios: list[str] = []
        if env_path.exists():
            for ln in env_path.read_text(encoding="utf-8").splitlines():
                if "=" in ln and not ln.strip().startswith("#"):
                    k, _, v = ln.partition("=")
                    lineas[k.strip()] = v.strip()
                else:
                    comentarios.append(ln)

        # Actualizar campos
        for attr, tipo, _e, _a in CAMPOS:
            w = self._widgets.get(attr)
            if w is None:
                continue
            w = self._valor_widget(w)
            if isinstance(w, QDoubleSpinBox):
                val = w.value()
            elif isinstance(w, QSpinBox):
                val = w.value()
            elif isinstance(w, QLineEdit):
                val = w.text().strip()
            else:
                continue
            env_key = attr.upper()
            lineas[env_key] = str(val)

        lineas["OCR_HABILITADO"] = "true" if self.chk_ocr.isChecked() else "false"
        lineas["CLASIFICADOR_HABILITADO"] = "true" if self.chk_clasif.isChecked() else "false"
        lineas["FORZAR_CPU"] = "true" if self.chk_cpu.isChecked() else "false"

        try:
            with open(env_path, "w", encoding="utf-8") as f:
                for ln in comentarios:
                    f.write(ln + "\n")
                for k, v in lineas.items():
                    f.write(f"{k}={v}\n")
            load_config.cache_clear()
            QMessageBox.information(
                self, "Guardado",
                "Configuración guardada en .env.\n"
                "Algunos cambios requieren reiniciar la aplicación."
            )
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo guardar .env:\n{e}")
