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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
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
from src.ui.widgets import Badge, Card, estado_badge, icon_button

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
        b_del = icon_button("trash", "Eliminar este video del historial")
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


class _CornerContainer(QWidget):
    """Contenedor que mantiene un widget anclado en la esquina inferior derecha."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.scroll_area = None
        self.corner_widget = None

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self) -> None:
        if self.scroll_area is not None:
            self.scroll_area.setGeometry(self.rect())
        if self.corner_widget is not None and self.corner_widget.isVisible():
            m = 12
            self.corner_widget.move(
                self.width() - self.corner_widget.width() - m,
                self.height() - self.corner_widget.height() - m)
            self.corner_widget.raise_()


class _VideoAnalisisBlock(Card):
    """Bloque de un video del análisis de mapa: datos + reproductor."""

    open_requested = Signal(int)

    def __init__(self, d: dict, parent=None) -> None:
        super().__init__(parent)
        self.job_id = d["id"]
        self.setMaximumWidth(760)
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        # Encabezado
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self.lbl_nombre = QLabel(d["nombre"])
        self.lbl_nombre.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.lbl_nombre.setWordWrap(True)
        hdr.addWidget(self.lbl_nombre, 1)
        hdr.addWidget(estado_badge(d["estado"]))
        b_det = QPushButton("Detalle completo →")
        b_det.setObjectName("ghost")
        b_det.setFixedHeight(26)
        b_det.clicked.connect(lambda: self.open_requested.emit(self.job_id))
        hdr.addWidget(b_det)
        lay.addLayout(hdr)

        meta = QLabel(
            f"◈ {d['nodo']}   ·   {VideoCard._fmt_dur(d['duracion'])}   ·   "
            f"{d['eventos'] if d['eventos'] is not None else '—'} eventos   ·   "
            f"{d['maq'] if d['maq'] is not None else '—'} maquinaria")
        meta.setObjectName("faint")
        meta.setStyleSheet("font-size: 11px;")
        lay.addWidget(meta)

        # Reproductor con alternancia anotado / original
        from src.ui.video_player import VideoPlayerWidget
        self.player = VideoPlayerWidget(self)
        self.player.setMinimumHeight(300)
        lay.addWidget(self.player, 1)

        rutas = QHBoxLayout()
        rutas.setSpacing(8)
        self._ruta_anotado = d.get("salida") or ""
        self._ruta_original = d.get("ruta") or ""
        self._modo = "anotado"
        b_an = QPushButton("Video anotado")
        b_an.setObjectName("ghost")
        b_an.setCheckable(True)
        b_an.setChecked(True)
        b_an.setFixedHeight(24)
        b_an.clicked.connect(lambda: self._cargar_fuente("anotado", b_an, b_or))
        rutas.addWidget(b_an)
        b_or = QPushButton("Video original")
        b_or.setObjectName("ghost")
        b_or.setCheckable(True)
        b_or.setFixedHeight(24)
        b_or.clicked.connect(lambda: self._cargar_fuente("original", b_an, b_or))
        rutas.addWidget(b_or)
        rutas.addStretch(1)
        self.lbl_fuente = QLabel("")
        self.lbl_fuente.setObjectName("faint")
        self.lbl_fuente.setStyleSheet("font-size: 11px;")
        rutas.addWidget(self.lbl_fuente)
        lay.addLayout(rutas)

        self._cargar_fuente("anotado", b_an, b_or)

    def _cargar_fuente(self, modo: str, b_an, b_or) -> None:
        b_an.setChecked(modo == "anotado")
        b_or.setChecked(modo == "original")
        self._modo = modo
        ruta = self._ruta_anotado if modo == "anotado" else self._ruta_original
        if not ruta or not os.path.exists(ruta):
            alt = self._ruta_original if modo == "anotado" else self._ruta_anotado
            if alt and os.path.exists(alt):
                ruta = alt
            else:
                self.player.screen.setText("Video no disponible")
                self.lbl_fuente.setText("sin archivo")
                return
        self.player.load(ruta)
        self.lbl_fuente.setText(os.path.basename(ruta))


class _MapaDialog(QDialog):
    """Análisis unificado del mapa: Resumen, Monitoreo y Análisis visual."""

    def __init__(self, ctx: AppContext, mapa_id: int, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.mapa_id = mapa_id
        self._dialogs: list = []
        self._jobs: list[dict] = []
        self._job_ids: list[int] = []
        self.setWindowTitle("Análisis del mapa")
        self.resize(1240, 780)
        self.setMinimumSize(900, 600)
        self.setStyleSheet(f"QDialog {{ background-color: {C.BG}; }}")

        self._timer = QTimer(self)
        self._timer.setInterval(3000)
        self._timer.timeout.connect(self._refrescar_monitoreo)

        self._build()
        self._cargar()

    # ── Estructura ────────────────────────────────────────────────────────────
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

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

        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_resumen(), "Resumen")
        self.tabs.addTab(self._tab_monitoreo(), "Monitoreo")
        self.tabs.addTab(self._tab_analisis(), "Análisis")
        self.tabs.currentChanged.connect(self._on_tab_cambiada)
        lay.addWidget(self.tabs, 1)

    def _stat_card(self, titulo: str, valor: str, color: str) -> QFrame:
        f = QFrame()
        f.setObjectName("statcard")
        f.setStyleSheet(
            f"background-color: {C.PANEL};"
            f" border: 1px solid {C.BORDER}; border-radius: 10px;")
        vl = QVBoxLayout(f)
        vl.setContentsMargins(14, 10, 14, 10)
        vl.setSpacing(2)
        tl = QLabel(titulo.upper())
        tl.setStyleSheet(
            f"color: {C.TEXT_FAINT}; font-size: 9px; font-weight: 800;"
            " letter-spacing: 1px;")
        vl.addWidget(tl)
        vl_w = QLabel(valor)
        vl_w.setStyleSheet(
            f"color: {color}; font-size: 20px; font-weight: 800;")
        vl.addWidget(vl_w)
        return f

    def _tab_resumen(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(12)

        self.scroll_res = QScrollArea()
        self.scroll_res.setWidgetResizable(True)
        self.scroll_res.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setSpacing(12)

        # Tarjetas de métricas agregadas
        self.cards_row = QHBoxLayout()
        self.cards_row.setSpacing(10)
        il.addLayout(self.cards_row)

        # Eventos IA consolidados
        ev_card = Card()
        ev_l = QVBoxLayout(ev_card)
        ev_l.setContentsMargins(14, 12, 14, 12)
        t = QLabel("EVENTOS INTELIGENTES DEL ANÁLISIS")
        t.setStyleSheet(
            f"color: {C.TEXT_DIM}; font-size: 10px; font-weight: 800;"
            " letter-spacing: 1.5px;")
        ev_l.addWidget(t)
        self.tab_ev = QTableWidget(0, 5)
        self.tab_ev.setHorizontalHeaderLabels(
            ["Video", "Criticidad", "Evento", "Maquinaria", "Tiempo"])
        self.tab_ev.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tab_ev.verticalHeader().setVisible(False)
        self.tab_ev.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_ev.setAlternatingRowColors(True)
        ev_l.addWidget(self.tab_ev, 1)
        il.addWidget(ev_card, 1)

        self.scroll_res.setWidget(inner)
        lay.addWidget(self.scroll_res, 1)
        return w

    def _tab_monitoreo(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        card = Card()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        t = QLabel("ESTADO DE LOS VIDEOS DEL ANÁLISIS")
        t.setStyleSheet(
            f"color: {C.TEXT_DIM}; font-size: 10px; font-weight: 800;"
            " letter-spacing: 1.5px;")
        cl.addWidget(t)
        self.tab_mon = QTableWidget(0, 5)
        self.tab_mon.setHorizontalHeaderLabels(
            ["Video", "Zona", "Estado", "Progreso", "Detecciones"])
        self.tab_mon.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tab_mon.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tab_mon.setColumnWidth(3, 120)
        self.tab_mon.verticalHeader().setVisible(False)
        self.tab_mon.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_mon.setAlternatingRowColors(True)
        cl.addWidget(self.tab_mon, 1)
        lay.addWidget(card, 1)
        return w

    def _tab_analisis(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 8, 0, 0)
        root.setSpacing(8)

        # Barra superior: título + toggle del mapa
        top = QHBoxLayout()
        top.setSpacing(10)
        t = QLabel("VIDEOS DEL ANÁLISIS")
        t.setStyleSheet(
            f"color: {C.TEXT_DIM}; font-size: 10px; font-weight: 800;"
            " letter-spacing: 1.5px;")
        top.addWidget(t)
        top.addStretch(1)
        self.btn_mapa_vis = QPushButton("▦ Mapa")
        self.btn_mapa_vis.setCheckable(True)
        self.btn_mapa_vis.setChecked(True)
        self.btn_mapa_vis.setFixedHeight(26)
        self.btn_mapa_vis.toggled.connect(self._toggle_mapa_flotante)
        top.addWidget(self.btn_mapa_vis)
        root.addLayout(top)

        # Contenedor: scroll de videos + mapa flotante en esquina
        self._analisis_cont = _CornerContainer()
        root.addWidget(self._analisis_cont, 1)

        self.scroll = QScrollArea(self._analisis_cont)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.videos_widget = QWidget()
        self.videos_grid = QGridLayout(self.videos_widget)
        self.videos_grid.setSpacing(14)
        self.videos_grid.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.videos_grid.setContentsMargins(4, 4, 4, 4)
        self.scroll.setWidget(self.videos_widget)
        self.scroll.setGeometry(0, 0, 10, 10)
        self._analisis_cont.scroll_area = self.scroll

        # ── Mapa flotante (esquina inferior derecha) ──
        self._map_frame = QFrame(self._analisis_cont)
        self._map_frame.setFixedSize(400, 290)
        self._map_frame.setStyleSheet(
            f"background-color: rgba(25,29,36,245);"
            f" border: 1px solid {C.ACCENT_DIM}; border-radius: 12px;")
        ml = QVBoxLayout(self._map_frame)
        ml.setContentsMargins(10, 8, 10, 10)
        ml.setSpacing(5)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedSize(28, 26)
        self.btn_play.setEnabled(False)
        self.btn_play.setToolTip("Reproducir análisis en vivo")
        self.btn_play.clicked.connect(self._toggle_anim)
        bar.addWidget(self.btn_play)
        self.lbl_tiempo = QLabel("")
        self.lbl_tiempo.setObjectName("dim")
        self.lbl_tiempo.setStyleSheet("font-size: 10px;")
        bar.addWidget(self.lbl_tiempo, 1)
        hint = QLabel("◉ MAPA EN VIVO")
        hint.setStyleSheet(
            f"color: {C.ACCENT}; font-size: 9px; font-weight: 800;"
            " letter-spacing: 1px;")
        bar.addWidget(hint)
        ml.addLayout(bar)

        from src.ui.pages.topology import TopoScene, TopoView
        self._scene = TopoScene()
        self._view = TopoView(self._scene)
        ml.addWidget(self._view, 1)
        self._anim = None
        self._anim_zonas: list = []
        self._map_frame.raise_()
        self._analisis_cont.corner_widget = self._map_frame
        return w

    def _toggle_mapa_flotante(self, visible: bool) -> None:
        self._map_frame.setVisible(visible)
        self._analisis_cont._relayout()

    def _on_tab_cambiada(self, idx: int) -> None:
        # Al entrar a Análisis, el mapa arranca en vivo si hay datos
        if idx == 2 and getattr(self, "_anim", None) is not None \
                and self._anim_zonas and not self._anim.is_running():
            self._anim.sync_to(0.0)
            self._anim.iniciar()
            self.btn_play.setText("■")

    # ── Carga de datos ────────────────────────────────────────────────────────
    def _cargar(self) -> None:
        from src.database.db_topology import RepositorioTopologia
        from src.database.models_dispatch import (
            EventoInteligente, VisitaZona,
        )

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
                self._job_ids = [j.id for j in jobs]

                root = os.path.abspath(os.path.join(
                    os.path.dirname(__file__), "..", "..", ".."))

                def _abs(p):
                    if not p:
                        return ""
                    return p if os.path.isabs(p) else os.path.join(root, p)

                self._jobs = [{
                    "id": j.id, "nombre": j.nombre_original,
                    "estado": j.estado, "duracion": j.duracion_seg,
                    "eventos": j.total_eventos, "maq": j.total_unicos,
                    "nodo": nodos.get(j.nodo_id).nombre
                    if j.nodo_id in nodos else "—",
                    "ruta": _abs(j.ruta_original),
                    "salida": _abs(j.ruta_salida),
                    "nodo_id": j.nodo_id,
                } for j in jobs]
                nombre_mapa = mapa.nombre if mapa else f"#{self.mapa_id}"

                grafo = RepositorioTopologia(s).cargar_grafo(self.mapa_id)
                self._cargar_mapa(s, grafo, jobs)

                # Métricas agregadas para el resumen
                jids = self._job_ids
                if jids:
                    total_ev = s.query(EventoInteligente).filter(
                        EventoInteligente.job_id.in_(jids)).count()
                    visitas = s.query(VisitaZona).filter(
                        VisitaZona.job_id.in_(jids)).count()
                    equipos = s.query(VisitaZona.maquina_id).filter(
                        VisitaZona.job_id.in_(jids)).distinct().count()
                    prom = s.query(VisitaZona.duracion_seg).filter(
                        VisitaZona.job_id.in_(jids)).all()
                    prom_seg = (sum(p[0] for p in prom) / len(prom)
                                if prom else 0)
                    crit = {}
                    for e in s.query(EventoInteligente).filter(
                            EventoInteligente.job_id.in_(jids)).all():
                        crit[e.criticidad] = crit.get(e.criticidad, 0) + 1
                    eventos = [{
                        "job_id": e.job_id, "criticidad": e.criticidad,
                        "titulo": e.titulo, "maquina": e.maquina,
                        "ts_inicio": e.ts_inicio, "timestamp_txt": e.timestamp_txt,
                    } for e in s.query(EventoInteligente).filter(
                        EventoInteligente.job_id.in_(jids)
                    ).order_by(EventoInteligente.ts_inicio.asc()).all()]
                else:
                    total_ev = visitas = equipos = 0
                    prom_seg = 0
                    crit = {}
                    eventos = []
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo cargar:\n{e}")
            return

        self.lbl_titulo.setText(nombre_mapa)
        total_det = sum(d["eventos"] or 0 for d in self._jobs)
        self.lbl_sub.setText(
            f"{len(self._jobs)} video(s) analizados en {len(ids)} zona(s)  ·  "
            f"{total_det} eventos de detección  ·  {total_ev} eventos IA")

        self._llenar_resumen(ids, total_ev, visitas, equipos, prom_seg, crit,
                             eventos)
        self._refrescar_monitoreo()
        self._timer.start()

        # Bloques de video en la pestaña Análisis (columnas responsivas)
        while self.videos_grid.count():
            it = self.videos_grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        n = len(self._jobs)
        cols = 1 if n <= 1 else 2
        ancho = max(360, (self._analisis_cont.width() - 60) // cols - 20)
        for i, d in enumerate(self._jobs):
            bloque = _VideoAnalisisBlock(d, self.videos_widget)
            bloque.setMaximumWidth(ancho)
            bloque.open_requested.connect(self._abrir)
            self.videos_grid.addWidget(bloque, i // cols, i % cols)
        self.videos_grid.setColumnStretch(0, 1)
        if cols > 1:
            self.videos_grid.setColumnStretch(1, 1)
        self._analisis_cont._relayout()

    def _llenar_resumen(self, ids, total_ev, visitas, equipos, prom_seg,
                        crit, eventos) -> None:
        # Limpiar tarjetas previas
        while self.cards_row.count():
            it = self.cards_row.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        def _fmt_seg(s):
            s = int(s or 0)
            return f"{s//60}m {s%60:02d}s" if s < 3600 else \
                f"{s//3600}h {s%3600//60:02d}m"

        stats = [
            ("Videos analizados", str(len(self._jobs)), C.ACCENT),
            ("Zonas", str(len(ids)), C.INFO),
            ("Eventos IA", str(total_ev), C.MEDIUM),
            ("Visitas de equipos", str(visitas), C.OK),
            ("Equipos distintos", str(equipos), C.INFO),
            ("Estadía promedio", _fmt_seg(prom_seg), C.HIGH),
        ]
        for titulo, valor, color in stats:
            self.cards_row.addWidget(self._stat_card(titulo, valor, color))
        self.cards_row.addStretch(1)

        nombre_por_id = {j["id"]: j["nombre"] for j in self._jobs}
        self.tab_ev.setRowCount(len(eventos))
        for i, e in enumerate(eventos):
            vals = [
                nombre_por_id.get(e["job_id"], f"#{e['job_id']}"),
                e["criticidad"],
                e["titulo"],
                e["maquina"] or "—",
                e["timestamp_txt"] or _fmt_seg(e["ts_inicio"]),
            ]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if j == 1:
                    col = {"CRITICO": C.CRITICAL, "ALTO": C.HIGH,
                           "MEDIO": C.MEDIUM}.get(e["criticidad"], C.INFO)
                    from PySide6.QtGui import QColor
                    it.setForeground(QColor(col))
                self.tab_ev.setItem(i, j, it)

    # ── Monitoreo en vivo ─────────────────────────────────────────────────────
    def _refrescar_monitoreo(self) -> None:
        try:
            jobs = self.ctx.gestor.listar_jobs() or []
        except Exception:
            return
        por_id = {j["id"]: j for j in jobs if j["id"] in self._job_ids}
        self.tab_mon.setRowCount(len(self._job_ids))
        activos = False
        for i, jid in enumerate(self._job_ids):
            j = por_id.get(jid) or {}
            base = next((d for d in self._jobs if d["id"] == jid), {})
            estado = j.get("estado") or base.get("estado") or "—"
            prog = j.get("progreso") or 0
            det = j.get("total_detecciones")
            if det is None:
                det = base.get("eventos")
            if estado in ("pendiente", "procesando", "generando_video"):
                activos = True

            self.tab_mon.setItem(i, 0, QTableWidgetItem(
                base.get("nombre") or j.get("nombre") or f"#{jid}"))
            self.tab_mon.setItem(i, 1, QTableWidgetItem(base.get("nodo") or "—"))
            badge = estado_badge(estado)
            badge.setFixedWidth(110)
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(4, 0, 4, 0)
            hl.addWidget(badge)
            self.tab_mon.setCellWidget(i, 2, wrap)

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(prog))
            bar.setTextVisible(True)
            bar.setFormat(f"{int(prog)}%")
            bar.setFixedHeight(18)
            self.tab_mon.setCellWidget(i, 3, bar)

            self.tab_mon.setItem(i, 4, QTableWidgetItem(
                str(det) if det is not None else "—"))
        if not activos:
            self._timer.stop()

    # ── Mapa con conexiones y animación de toda la flota ─────────────────────
    def _cargar_mapa(self, s, grafo: dict, jobs: list) -> None:
        from PySide6.QtCore import QRectF
        from PySide6.QtWidgets import QGraphicsItem
        from src.ui.pages.topology import AristaItem, NodoItem
        from src.ui.topo_animation import MapAnimator

        scene = self._scene
        tiene_fondo = bool(grafo.get("fondo"))
        if tiene_fondo:
            scene.set_fondo(grafo["fondo"])
        else:
            scene.setSceneRect(QRectF(-2000, -2000, 4000, 4000))

        items: dict = {}
        nodos_grafo = grafo.get("nodos", {})
        iterable = (nodos_grafo.items() if isinstance(nodos_grafo, dict)
                    else enumerate(nodos_grafo))
        for nid, nd in iterable:
            it = NodoItem(dict(nd))
            it.setPos(float(nd.get("x", 0)), float(nd.get("y", 0)))
            it.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, False)
            it.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
            it.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            scene.addItem(it)
            scene.nodos[id(it)] = it
            items[nd.get("id")] = it

        for ad in grafo.get("aristas", []):
            o = items.get(ad.get("origen"))
            d = items.get(ad.get("destino"))
            if o and d:
                scene.addItem(AristaItem(o, d, ad))

        # Trayectorias de cada video, reproducidas en secuencia
        zonas: dict[int, list] = {}
        offset = 0.0
        for j in jobs:
            tracks = self._tracks_job(s, j, offset)
            if j.nodo_id in items and tracks:
                zonas.setdefault(j.nodo_id, []).extend(tracks)
            offset += max(float(j.duracion_seg or 0), 15.0)

        # Sin fondo: ajustar el lienzo al área real de las zonas
        if not tiene_fondo and items:
            rect = scene.itemsBoundingRect().adjusted(-140, -140, 140, 140)
            scene.setSceneRect(rect)

        self._anim_zonas = [(items[nid], ts) for nid, ts in zonas.items()]
        self._anim = MapAnimator(scene, self._anim_zonas, parent=self)
        self._anim.progreso.connect(self._on_progreso)
        self._anim.finished.connect(self._on_finished)

        self._view.resetTransform()
        self._view.fitInView(
            scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

        if self._anim_zonas:
            self.btn_play.setEnabled(True)
            total = sum(len(t.samples) for _, ts in self._anim_zonas for t in ts)
            self.lbl_tiempo.setText(f"{total} muestras de trayecto")
            self._anim.sync_to(0.0)
        else:
            self.lbl_tiempo.setText("Sin datos de movimiento")

    def _tracks_job(self, s, job: VideoJob, offset: float) -> list:
        """Trayectorias reales del job o sintéticas desde sus eventos."""
        from src.database.models import Evento
        from src.database.models_dispatch import TrayectoriaPunto
        from src.ui.topo_animation import (
            sintetizar_tracks, tracks_desde_puntos,
        )

        puntos = (
            s.query(TrayectoriaPunto)
            .filter(TrayectoriaPunto.job_id == job.id)
            .order_by(TrayectoriaPunto.frame.asc())
            .all()
        )
        if puntos:
            datos = [
                {"maquina_id": p.maquina_id, "tipo_maquina": p.tipo_maquina,
                 "frame": p.frame, "ts": p.ts, "x": p.x, "y": p.y}
                for p in puntos
            ]
            return tracks_desde_puntos(
                datos, offset=offset, job_tag=f"j{job.id}")

        eventos = (
            s.query(Evento)
            .filter(Evento.job_id == job.id,
                    Evento.tipo_evento_ciclo.in_(["aparicion", "desaparicion"]))
            .order_by(Evento.numero_fotograma.asc())
            .all()
        )
        datos = [
            {"tipo_maquina": e.tipo_maquina,
             "numero_fotograma": e.numero_fotograma,
             "tipo_evento_ciclo": e.tipo_evento_ciclo}
            for e in eventos
        ]
        fps = float(getattr(job, "fps_video", 0) or 30.0) or 30.0
        return sintetizar_tracks(datos, fps=fps, offset=offset,
                                 job_tag=f"j{job.id}")

    # ── Animación ─────────────────────────────────────────────────────────────
    def _toggle_anim(self) -> None:
        if self._anim is None:
            return
        if self._anim.is_running():
            self._anim.detener()
            self.btn_play.setText("▶")
            self.lbl_tiempo.setText("")
        else:
            self._anim.iniciar()
            self.btn_play.setText("■")

    def _on_progreso(self, t: float, dur: float) -> None:
        m, s = divmod(int(t), 60)
        dm, ds = divmod(int(dur), 60)
        self.lbl_tiempo.setText(f"{m:02d}:{s:02d} / {dm:02d}:{ds:02d}")

    def _on_finished(self) -> None:
        self.btn_play.setText("▶")
        total = sum(len(t.samples) for _, ts in self._anim_zonas for t in ts)
        self.lbl_tiempo.setText(f"{total} muestras")

    def _abrir(self, job_id: int) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def closeEvent(self, e) -> None:  # noqa: N802
        self._timer.stop()
        if getattr(self, "_anim", None) is not None:
            self._anim.detener()
        # Detener todos los reproductores de video de los bloques
        for i in range(self.videos_grid.count()):
            w = self.videos_grid.itemAt(i).widget()
            if w is not None and hasattr(w, "player"):
                try:
                    w.player.stop()
                except Exception:
                    pass
        super().closeEvent(e)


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
            b_del = icon_button("trash", "Eliminar análisis")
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
