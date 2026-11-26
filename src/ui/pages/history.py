"""
Historial de videos — biblioteca visual estilo YouTube.

Cuadrícula de tarjetas con miniatura, nombre, duración, fecha, nodo,
estado del análisis, eventos y maquinaria detectada. Búsqueda, filtros,
ordenamiento y alternancia grid/lista. Doble clic abre el reporte y el botón
Eliminar borra el video del historial junto con sus resultados y reportes.
"""
from __future__ import annotations

import os
from datetime import datetime

import cv2
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database.db import get_session
from src.database.models import VideoJob
from src.database.models_topology import TopologiaMapa, TopologiaNodo
from src.ui.context import AppContext
from src.ui.job_detail import JobDetailDialog
from src.ui.theme import C
from src.ui.widgets import Badge, Card, estado_badge

THUMB_DIR = "data/thumbnails"


class _ThumbSignals(QObject):
    ready = Signal(int, str)   # job_id, ruta_archivo_jpg
    failed = Signal(int)


class ThumbTask(QRunnable):
    """Genera una miniatura JPEG del frame central del video (cache en disco)."""

    def __init__(self, job_id: int, video_path: str, signals: _ThumbSignals) -> None:
        super().__init__()
        self.job_id = job_id
        self.video_path = video_path
        self._signals = signals

    def run(self) -> None:
        try:
            os.makedirs(THUMB_DIR, exist_ok=True)
            out = os.path.join(THUMB_DIR, f"job_{self.job_id}.jpg")
            if os.path.exists(out):
                self._signals.ready.emit(self.job_id, out)
                return
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self._signals.failed.emit(self.job_id)
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                # Reintentar desde el inicio
                cap = cv2.VideoCapture(self.video_path)
                ok, frame = cap.read()
                cap.release()
            if not ok or frame is None:
                self._signals.failed.emit(self.job_id)
                return
            h, w = frame.shape[:2]
            nw = 320
            nh = max(1, int(h * nw / w)) if w else 180
            thumb = cv2.resize(frame, (nw, nh))
            cv2.imwrite(out, thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self._signals.ready.emit(self.job_id, out)
        except Exception:
            self._signals.failed.emit(self.job_id)


class VideoCard(Card):
    """Tarjeta de video estilo YouTube."""

    clicked = Signal(int)
    delete_requested = Signal(int)

    def __init__(self, job: dict, parent=None) -> None:
        super().__init__(parent, "cardHover")
        self.job_id = job["id"]
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(250)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 10)
        lay.setSpacing(6)

        # Miniatura
        self.thumb = QLabel("Cargando...")
        self.thumb.setFixedSize(234, 132)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setStyleSheet(
            f"background: #0A0B0E; border-radius: 6px; color: {C.TEXT_FAINT};"
        )
        lay.addWidget(self.thumb)

        # Nombre
        self.lbl_nombre = QLabel(job["nombre"])
        self.lbl_nombre.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.lbl_nombre.setWordWrap(True)
        self.lbl_nombre.setMaximumHeight(34)
        lay.addWidget(self.lbl_nombre)

        # Meta
        meta = QLabel(f"{self._fmt_dur(job.get('duracion_seg'))}  ·  "
                      f"{self._fmt_fecha(job.get('creado_en'))}")
        meta.setObjectName("faint")
        meta.setStyleSheet("font-size: 11px;")
        lay.addWidget(meta)

        nodo = job.get("nodo_nombre") or "—"
        self.lbl_nodo = QLabel(f"◈ {nodo}")
        self.lbl_nodo.setStyleSheet(f"color: {C.INFO}; font-size: 11px;")
        lay.addWidget(self.lbl_nodo)

        # Badges
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(estado_badge(job["estado"]))
        ev = job.get("total_eventos")
        maq = job.get("total_unicos")
        if ev is not None:
            b = Badge(f"{ev} eventos", C.INFO)
            b.setFixedWidth(90)
            row.addWidget(b)
        if maq is not None:
            b2 = Badge(f"{maq} maq.", C.OK)
            b2.setFixedWidth(80)
            row.addWidget(b2)
        row.addStretch(1)
        lay.addLayout(row)

        # Acciones
        b_del = QPushButton("Eliminar")
        b_del.setObjectName("danger")
        b_del.setFixedHeight(26)
        b_del.setCursor(Qt.CursorShape.PointingHandCursor)
        b_del.setToolTip("Eliminar este video del historial")
        b_del.clicked.connect(lambda: self.delete_requested.emit(self.job_id))
        lay.addWidget(b_del)

        # Miniatura async
        self._job = job
        self._signals = _ThumbSignals()
        self._signals.ready.connect(self._on_thumb)
        self._signals.failed.connect(self._on_thumb_failed)
        self._cargar_thumb()

    def _cargar_thumb(self) -> None:
        ruta = self._job.get("ruta_original") or ""
        if not ruta or not os.path.exists(ruta):
            self.thumb.setText("Sin miniatura")
            return
        t = ThumbTask(self.job_id, ruta, self._signals)
        QThreadPool.globalInstance().start(t)

    def _on_thumb(self, job_id: int, path: str) -> None:
        if job_id == self.job_id:
            self._set_pix(path)

    def _on_thumb_failed(self, job_id: int) -> None:
        if job_id == self.job_id:
            self.thumb.setText("Sin miniatura")

    def _set_pix(self, path: str) -> None:
        pm = QPixmap(path)
        if not pm.isNull():
            self.thumb.setPixmap(pm.scaled(
                self.thumb.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.clicked.emit(self.job_id)
        super().mousePressEvent(e)

    @staticmethod
    def _fmt_dur(seg) -> str:
        if not seg:
            return "—"
        s = int(seg)
        return f"{s//60}:{s%60:02d}" if s < 3600 else f"{s//3600}:{s%3600//60:02d}:{s%60:02d}"

    @staticmethod
    def _fmt_fecha(iso) -> str:
        if not iso:
            return "—"
        try:
            return datetime.fromisoformat(str(iso)[:19]).strftime("%d/%m/%Y")
        except Exception:
            return str(iso)[:10]


class _VideoMapaCard(Card):
    """Tarjeta elegante de un video dentro del análisis de un mapa."""

    open_requested = Signal(int)

    def __init__(self, d: dict, parent=None) -> None:
        super().__init__(parent)
        self.job_id = d["id"]
        self.setFixedWidth(255)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(7)

        # Miniatura con badge de zona superpuesto
        thumb_wrap = QFrame()
        thumb_wrap.setFixedSize(233, 124)
        thumb_wrap.setStyleSheet(
            f"background: #0A0B0E; border: 1px solid {C.BORDER};"
            " border-radius: 8px;")
        thumb_lay = QVBoxLayout(thumb_wrap)
        thumb_lay.setContentsMargins(0, 0, 0, 0)
        self.thumb = QLabel("Cargando...")
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setStyleSheet(f"color: {C.TEXT_FAINT}; border: none;")
        thumb_lay.addWidget(self.thumb)

        zona = QLabel(f"◈ {d['nodo']}", thumb_wrap)
        zona.setStyleSheet(
            f"position: absolute; color: {C.ACCENT}; background: rgba(17,19,24,220);"
            " font-size: 10px; font-weight: 700; padding: 2px 8px;"
            " border-radius: 8px;")
        zona.move(8, 8)
        zona.raise_()
        lay.addWidget(thumb_wrap)

        # Nombre + estado
        fila = QHBoxLayout()
        self.lbl_nombre = QLabel(d["nombre"])
        self.lbl_nombre.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.lbl_nombre.setWordWrap(True)
        self.lbl_nombre.setMaximumHeight(32)
        fila.addWidget(self.lbl_nombre, 1)
        fila.addWidget(estado_badge(d["estado"]))
        lay.addLayout(fila)

        meta = QLabel(
            f"{VideoCard._fmt_dur(d['duracion'])}  ·  "
            f"{d['eventos'] if d['eventos'] is not None else '—'} eventos  ·  "
            f"{d['maq'] if d['maq'] is not None else '—'} maq.")
        meta.setObjectName("faint")
        meta.setStyleSheet("font-size: 11px;")
        lay.addWidget(meta)

        b = QPushButton("Abrir análisis  →")
        b.setObjectName("primary")
        b.setFixedHeight(28)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda: self.open_requested.emit(self.job_id))
        lay.addWidget(b)

        # Miniatura async
        ruta = d.get("ruta") or ""
        if ruta and os.path.exists(ruta):
            sig = _ThumbSignals()
            sig.ready.connect(self._on_thumb)
            sig.failed.connect(lambda _jid: self.thumb.setText("Sin miniatura"))
            QThreadPool.globalInstance().start(ThumbTask(self.job_id, ruta, sig))
        else:
            self.thumb.setText("Sin miniatura")

    def _on_thumb(self, job_id: int, path: str) -> None:
        pm = QPixmap(path)
        if not pm.isNull():
            self.thumb.setPixmap(pm.scaled(
                self.thumb.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            ))


class _MapaDialog(QDialog):
    """Diálogo elegante con todos los videos analizados de un mapa."""

    def __init__(self, ctx: AppContext, mapa_id: int, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.mapa_id = mapa_id
        self._dialogs: list = []
        self.setWindowTitle("Análisis del mapa")
        self.resize(980, 620)
        self.setMinimumSize(720, 480)
        self.setStyleSheet(f"QDialog {{ background-color: {C.BG}; }}")
        self._build()
        self._cargar()

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        # Encabezado con sello de mapa
        hdr = QVBoxLayout()
        hdr.setSpacing(2)
        sello = QLabel("◈  ANÁLISIS TOPOLÓGICO")
        sello.setStyleSheet(
            f"color: {C.ACCENT}; font-size: 10px; font-weight: 800;"
            " letter-spacing: 2px;")
        hdr.addWidget(sello)
        self.lbl_titulo = QLabel("")
        self.lbl_titulo.setObjectName("title")
        hdr.addWidget(self.lbl_titulo)
        self.lbl_sub = QLabel("")
        self.lbl_sub.setObjectName("dim")
        hdr.addWidget(self.lbl_sub)
        lay.addLayout(hdr)

        # Scroll con grid de tarjetas
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(14)
        self.grid_layout.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.scroll.setWidget(self.grid_widget)
        lay.addWidget(self.scroll, 1)

    def _cargar(self) -> None:
        try:
            with get_session() as s:
                mapa = s.get(TopologiaMapa, self.mapa_id)
                nodos = {n.id: n for n in s.query(TopologiaNodo).all()}
                ids = [n.id for n in nodos.values() if n.mapa_id == self.mapa_id]
                jobs = (
                    s.query(VideoJob)
                    .filter(VideoJob.nodo_id.in_(ids))
                    .order_by(VideoJob.id.asc())
                    .all()
                ) if ids else []
                datos = [{
                    "id": j.id, "nombre": j.nombre_original,
                    "estado": j.estado, "duracion": j.duracion_seg,
                    "eventos": j.total_eventos, "maq": j.total_unicos,
                    "nodo": nodos.get(j.nodo_id).nombre if j.nodo_id in nodos else "—",
                    "ruta": j.ruta_original,
                } for j in jobs]
                nombre_mapa = mapa.nombre if mapa else f"#{self.mapa_id}"
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo cargar:\n{e}")
            return

        self.lbl_titulo.setText(nombre_mapa)
        total_ev = sum(d["eventos"] or 0 for d in datos)
        self.lbl_sub.setText(
            f"{len(datos)} video(s) analizados en {len(ids)} zona(s)  ·  "
            f"{total_ev} eventos en total")

        while self.grid_layout.count():
            it = self.grid_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        cols = max(1, self.scroll.viewport().width() // 285)
        for i, d in enumerate(datos):
            card = _VideoMapaCard(d, self.grid_widget)
            card.open_requested.connect(self._abrir)
            self.grid_layout.addWidget(card, i // cols, i % cols)

    def _abrir(self, job_id: int) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()


class MapaCard(Card):
    """Tarjeta de un análisis topológico: agrupa los videos de un mapa."""

    clicked = Signal(int)          # mapa_id
    delete_requested = Signal(int) # mapa_id

    def __init__(self, mapa_id: int, nombre: str, jobs: list[dict], parent=None) -> None:
        super().__init__(parent, "cardHover")
        self.mapa_id = mapa_id
        self.job_ids = [j["id"] for j in jobs]
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(250)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 10)
        lay.setSpacing(6)

        # Miniatura del primer video
        self.thumb = QLabel("Cargando...")
        self.thumb.setFixedSize(234, 132)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setStyleSheet(
            f"background: #0A0B0E; border-radius: 6px; color: {C.TEXT_FAINT};")
        lay.addWidget(self.thumb)

        # Sello de mapa
        sello = QLabel("◈ MAPA TOPOLÓGICO")
        sello.setStyleSheet(
            f"color: {C.ACCENT}; font-size: 9px; font-weight: 800;"
            " letter-spacing: 1.5px;")
        lay.addWidget(sello)

        self.lbl_nombre = QLabel(nombre)
        self.lbl_nombre.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.lbl_nombre.setWordWrap(True)
        self.lbl_nombre.setMaximumHeight(34)
        lay.addWidget(self.lbl_nombre)

        n = len(jobs)
        total_ev = sum(j.get("total_eventos") or 0 for j in jobs)
        meta = QLabel(f"{n} video(s) analizados  ·  {total_ev} eventos")
        meta.setObjectName("faint")
        meta.setStyleSheet("font-size: 11px;")
        lay.addWidget(meta)

        # Estado agregado
        estados = {j["estado"] for j in jobs}
        if len(estados) == 1:
            b_est = estado_badge(estados.pop())
        else:
            b_est = Badge("mixto", C.MEDIUM)
        row = QHBoxLayout()
        row.addWidget(b_est)
        row.addStretch(1)
        lay.addLayout(row)

        b_del = QPushButton("Eliminar análisis")
        b_del.setObjectName("danger")
        b_del.setFixedHeight(26)
        b_del.setCursor(Qt.CursorShape.PointingHandCursor)
        b_del.setToolTip("Eliminar todos los videos de este análisis")
        b_del.clicked.connect(lambda: self.delete_requested.emit(self.mapa_id))
        lay.addWidget(b_del)

        # Miniatura del primer job
        primero = jobs[0] if jobs else {}
        ruta = primero.get("ruta_original") or ""
        if ruta and os.path.exists(ruta):
            sig = _ThumbSignals()
            sig.ready.connect(self._on_thumb)
            sig.failed.connect(lambda _jid: self.thumb.setText("Sin miniatura"))
            QThreadPool.globalInstance().start(
                ThumbTask(primero["id"], ruta, sig))
        else:
            self.thumb.setText("Sin miniatura")

    def _on_thumb(self, job_id: int, path: str) -> None:
        pm = QPixmap(path)
        if not pm.isNull():
            self.thumb.setPixmap(pm.scaled(
                self.thumb.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.clicked.emit(self.mapa_id)
        super().mousePressEvent(e)


class HistoryPage(QWidget):
    """Página de historial con grid de videos."""

    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._dialogs: list[JobDetailDialog] = []
        self._cards: list[VideoCard] = []
        self._modo_grid = True
        self._ultimos_datos: list[dict] = []
        self._ultimos_items: list[dict] = []
        self._build()

        self._poll = QTimer(self)
        self._poll.timeout.connect(self.refresh)
        self._poll.start(10000)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        t = QLabel("HISTORIAL DE VIDEOS")
        t.setObjectName("title")
        root.addWidget(t)

        # Controles
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.ed_busq = QLineEdit()
        self.ed_busq.setPlaceholderText("Buscar por nombre...")
        self.ed_busq.setFixedWidth(260)
        self.ed_busq.textChanged.connect(self.refresh)
        bar.addWidget(self.ed_busq)

        bar.addWidget(QLabel("Estado:"))
        self.cmb_estado = QComboBox()
        self.cmb_estado.addItems(
            ["Todos", "pendiente", "procesando", "completado", "error", "cancelado"]
        )
        self.cmb_estado.currentTextChanged.connect(self.refresh)
        bar.addWidget(self.cmb_estado)

        bar.addWidget(QLabel("Ordenar:"))
        self.cmb_orden = QComboBox()
        self.cmb_orden.addItems(["Más recientes", "Más antiguos", "Nombre", "Más eventos"])
        self.cmb_orden.currentTextChanged.connect(self.refresh)
        bar.addWidget(self.cmb_orden)

        bar.addStretch(1)
        self.btn_grid = QPushButton("▦")
        self.btn_grid.setFixedSize(34, 34)
        self.btn_grid.setCheckable(True)
        self.btn_grid.setChecked(True)
        self.btn_grid.clicked.connect(lambda: self._set_modo(True))
        bar.addWidget(self.btn_grid)
        self.btn_list = QPushButton("☰")
        self.btn_list.setFixedSize(34, 34)
        self.btn_list.setCheckable(True)
        self.btn_list.clicked.connect(lambda: self._set_modo(False))
        bar.addWidget(self.btn_list)
        b_ref = QPushButton("Actualizar")
        b_ref.setObjectName("ghost")
        b_ref.clicked.connect(self.refresh)
        bar.addWidget(b_ref)
        root.addLayout(bar)

        # Contenedor scroll
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(14)
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        self.list_widget = QTableWidget(0, 8)
        self.list_widget.setHorizontalHeaderLabels(
            ["Video", "Duración", "Fecha", "Zona", "Estado", "Eventos", "Maquinaria", "Acciones"]
        )
        self.list_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.list_widget.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        self.list_widget.setColumnWidth(7, 100)
        self.list_widget.verticalHeader().setVisible(False)
        self.list_widget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.cellDoubleClicked.connect(self._abrir_fila)
        self.list_widget.setVisible(False)

        wrap = QWidget()
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.addWidget(self.grid_widget)
        wl.addWidget(self.list_widget)
        self.scroll.setWidget(wrap)
        root.addWidget(self.scroll, 1)

        self._empty = QLabel("No hay videos registrados todavía.\nAnaliza un video desde el módulo Analizar videos.")
        self._empty.setObjectName("dim")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setVisible(False)
        root.addWidget(self._empty)

    # ── Vista ──────────────────────────────────────────────────────────────────
    def _set_modo(self, grid: bool) -> None:
        self._modo_grid = grid
        self.btn_grid.setChecked(grid)
        self.btn_list.setChecked(not grid)
        self.grid_widget.setVisible(grid)
        self.list_widget.setVisible(not grid)

    def set_busqueda(self, texto: str) -> None:
        self.ed_busq.setText(texto)

    # ── Datos ──────────────────────────────────────────────────────────────────
    def refresh(self) -> None:
        busq = self.ed_busq.text().strip().lower()
        estado = self.cmb_estado.currentText()
        orden = self.cmb_orden.currentText()

        try:
            with get_session() as s:
                q = s.query(VideoJob)
                if estado != "Todos":
                    q = q.filter(VideoJob.estado == estado)
                jobs = q.all()

                nodos_rows = s.query(TopologiaNodo).all()
                nodos = {n.id: n.nombre for n in nodos_rows}
                nodo_mapa = {n.id: n.mapa_id for n in nodos_rows}
                mapas = {m.id: m.nombre for m in s.query(TopologiaMapa).all()}

                datos = []
                for j in jobs:
                    mid = nodo_mapa.get(j.nodo_id)
                    d = {
                        "id": j.id,
                        "nombre": j.nombre_original,
                        "estado": j.estado,
                        "duracion_seg": j.duracion_seg,
                        "creado_en": j.creado_en,
                        "nodo_id": j.nodo_id,
                        "nodo_nombre": nodos.get(j.nodo_id),
                        "mapa_id": mid,
                        "mapa_nombre": mapas.get(mid),
                        "total_eventos": j.total_eventos,
                        "total_unicos": j.total_unicos,
                        "ruta_original": j.ruta_original,
                    }
                    if busq and busq not in d["nombre"].lower() \
                            and busq not in (d["mapa_nombre"] or "").lower():
                        continue
                    datos.append(d)

                if orden == "Más recientes":
                    datos.sort(key=lambda d: d["id"], reverse=True)
                elif orden == "Más antiguos":
                    datos.sort(key=lambda d: d["id"])
                elif orden == "Nombre":
                    datos.sort(key=lambda d: (d.get("mapa_nombre") or d["nombre"]).lower())
                elif orden == "Más eventos":
                    datos.sort(key=lambda d: d.get("total_eventos") or 0, reverse=True)
        except Exception as e:
            print(f"[HISTORIAL] Error: {e}")
            return

        # Agrupar: todos los videos de un mismo mapa = una sola tarjeta
        por_mapa: dict[int, list[dict]] = {}
        for d in datos:
            if d.get("mapa_id"):
                por_mapa.setdefault(d["mapa_id"], []).append(d)
        items = []
        vistos = set()
        for d in datos:
            mid = d.get("mapa_id")
            if not mid:
                items.append({"tipo": "job", "job": d})
            elif mid not in vistos:
                vistos.add(mid)
                items.append({
                    "tipo": "mapa", "mapa_id": mid,
                    "mapa_nombre": d.get("mapa_nombre") or f"Mapa #{mid}",
                    "jobs": por_mapa[mid],
                })

        self._ultimos_datos = datos
        self._ultimos_items = items
        self._empty.setVisible(not datos)
        self._render_grid(items)
        self._render_list(datos)

    def _render_grid(self, items: list[dict]) -> None:
        # Limpiar
        while self.grid_layout.count():
            it = self.grid_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._cards.clear()

        cols = max(1, self.scroll.viewport().width() // 280)
        for i, it in enumerate(items):
            if it["tipo"] == "mapa":
                card = MapaCard(it["mapa_id"], it["mapa_nombre"], it["jobs"])
                card.clicked.connect(self._abrir_mapa)
                card.delete_requested.connect(self._eliminar_mapa)
            else:
                card = VideoCard(it["job"])
                card.clicked.connect(self._abrir_job)
                card.delete_requested.connect(self._eliminar_job)
            self._cards.append(card)
            self.grid_layout.addWidget(card, i // cols, i % cols)

    def _render_list(self, datos: list[dict]) -> None:
        self.list_widget.setRowCount(len(datos))
        for i, d in enumerate(datos):
            vals = [
                d["nombre"],
                VideoCard._fmt_dur(d.get("duracion_seg")),
                VideoCard._fmt_fecha(d.get("creado_en")),
                d.get("nodo_nombre") or "—",
                d["estado"],
                str(d.get("total_eventos") if d.get("total_eventos") is not None else "—"),
                str(d.get("total_unicos") if d.get("total_unicos") is not None else "—"),
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                if j == 0:
                    item.setData(Qt.ItemDataRole.UserRole, d["id"])
                self.list_widget.setItem(i, j, item)

            aw = QWidget()
            al = QHBoxLayout(aw)
            al.setContentsMargins(4, 2, 4, 2)
            b_del = QPushButton("Eliminar")
            b_del.setObjectName("danger")
            b_del.setFixedHeight(26)
            b_del.clicked.connect(lambda _c, jid=d["id"]: self._eliminar_job(jid))
            al.addWidget(b_del)
            self.list_widget.setCellWidget(i, 7, aw)

    def _abrir_job(self, job_id: int) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()

    def _abrir_mapa(self, mapa_id: int) -> None:
        dlg = _MapaDialog(self.ctx, mapa_id, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _eliminar_mapa(self, mapa_id: int) -> None:
        jobs = [it for it in self._ultimos_items
                if it["tipo"] == "mapa" and it["mapa_id"] == mapa_id]
        if not jobs:
            return
        n = len(jobs[0]["jobs"])
        r = QMessageBox.question(
            self, "Eliminar análisis del mapa",
            f"Se eliminarán los {n} análisis de video de este mapa,\n"
            "con sus resultados y reportes.\n¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        for j in jobs[0]["jobs"]:
            jid = j["id"]
            try:
                self.ctx.gestor.eliminar_job(jid)
            except Exception as e:
                print(f"[HISTORIAL] Error eliminando job {jid}: {e}")
            try:
                thumb = os.path.join(THUMB_DIR, f"job_{jid}.jpg")
                if os.path.exists(thumb):
                    os.remove(thumb)
            except OSError:
                pass
        self.refresh()

    def _eliminar_job(self, job_id: int) -> None:
        r = QMessageBox.question(
            self, "Eliminar del historial",
            "Se eliminará el video, sus resultados y reportes asociados.\n¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            self.ctx.gestor.eliminar_job(job_id)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo eliminar:\n{e}")
            return
        # Limpiar la miniatura en cache
        try:
            thumb = os.path.join(THUMB_DIR, f"job_{job_id}.jpg")
            if os.path.exists(thumb):
                os.remove(thumb)
        except OSError:
            pass
        self.refresh()

    def _abrir_fila(self, row: int, _col: int) -> None:
        item = self.list_widget.item(row, 0)
        if item:
            jid = item.data(Qt.ItemDataRole.UserRole)
            if jid:
                self._abrir_job(jid)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if self._modo_grid:
            self._render_grid(self._ultimos_items)

    def on_show(self) -> None:
        self.refresh()
