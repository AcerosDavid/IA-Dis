"""
Dialogo de detalle de un analisis de video.

Pestanas: Resumen (metricas + detecciones + eventos IA + reportes) |
Monitoreo | Video Original | Analisis (video anotado + mapa).

Soporta `seek_seconds` para posicionar el reproductor en un timestamp
determinado (usado por el modulo de Eventos).
"""
from __future__ import annotations

import os
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsItem,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database.db import RepositorioDispatch, RepositorioEventos, RepositorioJobs, get_session
from src.ui.context import AppContext
from src.ui.theme import C
from src.ui.video_player import VideoPlayerWidget
from src.ui.widgets import Badge, Card, EmptyState, estado_badge, icon_button


ESTADOS_ACTIVOS = {"pendiente", "procesando", "generando_video"}

# Etapas del pipeline mostradas en Monitoreo
ETAPAS = [
    "Extracción de fotogramas",
    "Detección de objetos",
    "Clasificación de maquinaria",
    "Seguimiento de objetos",
    "Identificación de eventos",
    "Generación de reporte",
]


class JobDetailDialog(QDialog):
    """Vista detallada de un video analizado."""

    closed = Signal(int)  # job_id al cerrar

    def __init__(self, job_id: int, ctx: AppContext, parent=None,
                 seek_seconds: float | None = None) -> None:
        super().__init__(parent)
        self.job_id = job_id
        self.ctx = ctx
        self._seek_pending = seek_seconds
        self.setWindowTitle(f"Análisis #{job_id}")
        self.resize(1180, 760)
        self.setMinimumSize(980, 640)
        self.setStyleSheet(f"QDialog {{ background-color: {C.BG}; }}")

        self._job: dict | None = None
        self._cargar_job()

        self._build_ui()
        self._refrescar()

        # Polling de progreso mientras el job este activo
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._tick)
        self._poll.start(1000)

        # Aplicar seek pendiente tras cargar el player
        if self._seek_pending is not None:
            QTimer.singleShot(600, self._aplicar_seek)

    # ── Datos ──────────────────────────────────────────────────────────────────
    def _cargar_job(self) -> None:
        try:
            jobs = self.ctx.gestor.listar_jobs()
            self._job = next((j for j in jobs if j["id"] == self.job_id), None)
        except Exception:
            self._job = None

    def _nombre_nodo(self) -> str:
        if not self._job or not self._job.get("nodo_id"):
            return "—"
        try:
            from src.database.models_topology import TopologiaNodo
            with get_session() as s:
                n = s.get(TopologiaNodo, self._job["nodo_id"])
                return n.nombre if n else f"Nodo #{self._job['nodo_id']}"
        except Exception:
            return f"Zona #{self._job.get('nodo_id')}"

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        nombre = (self._job or {}).get("nombre", f"Job #{self.job_id}")
        self.lbl_nombre = QLabel(nombre)
        self.lbl_nombre.setStyleSheet(f"font-size: 17px; font-weight: 700; color: {C.TEXT};")
        hdr.addWidget(self.lbl_nombre)
        self.badge_estado = Badge("")
        hdr.addWidget(self.badge_estado)
        hdr.addStretch(1)
        self.lbl_nodo = QLabel(f"Zona: {self._nombre_nodo()}")
        self.lbl_nodo.setObjectName("dim")
        hdr.addWidget(self.lbl_nodo)
        root.addLayout(hdr)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._tab_resumen(), "Resumen")
        self.tabs.addTab(self._tab_monitoreo(), "Monitoreo")
        self._tab_video_original = self._tab_player("original")
        self.tabs.addTab(self._tab_video_original, "Video Original")
        self.tabs.addTab(self._tab_analisis(), "Análisis")

    # ── Pestañas ───────────────────────────────────────────────────────────────
    def _tab_resumen(self) -> QWidget:
        """Resumen unificado: métricas + detecciones + eventos IA + reportes."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(14)

        grid = QHBoxLayout()
        grid.setSpacing(12)
        self.cards: dict[str, QLabel] = {}
        campos = [
            ("Duración", "duracion"), ("Resolución", "resolucion"),
            ("Detecciones", "det"), ("Eventos", "ev"),
            ("Maquinaria", "maq"), ("Conf. prom.", "conf"),
            ("Tiempo análisis", "tiempo"), ("Fotogramas", "frames"),
        ]
        for titulo, key in campos:
            card = Card()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 10, 14, 10)
            lbl_t = QLabel(titulo.upper())
            lbl_t.setObjectName("subtitle")
            cl.addWidget(lbl_t)
            lbl_v = QLabel("—")
            lbl_v.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {C.TEXT};")
            cl.addWidget(lbl_v)
            self.cards[key] = lbl_v
            grid.addWidget(card)
        lay.addLayout(grid)

        # Descripción
        if (self._job or {}).get("descripcion"):
            d = QLabel(self._job["descripcion"])
            d.setWordWrap(True)
            d.setObjectName("dim")
            lay.addWidget(d)

        # ── Detecciones ──
        card_det = Card()
        dl = QVBoxLayout(card_det)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(8)
        dl.addWidget(self._mk_label("DETECCIONES", True))
        self.tab_det = QTableWidget(0, 6)
        self.tab_det.setHorizontalHeaderLabels(
            ["Timestamp", "Maquinaria", "Confianza", "Zona", "Frame", "Evento ciclo"]
        )
        self.tab_det.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab_det.verticalHeader().setVisible(False)
        self.tab_det.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_det.setAlternatingRowColors(True)
        self.tab_det.setMaximumHeight(220)
        dl.addWidget(self.tab_det)
        lay.addWidget(card_det)

        # ── Eventos IA ──
        card_ev = Card()
        el = QVBoxLayout(card_ev)
        el.setContentsMargins(14, 12, 14, 12)
        el.setSpacing(8)
        el.addWidget(self._mk_label("EVENTOS IA", True))
        hint = QLabel("Doble clic en un evento para ver el video en ese instante.")
        hint.setObjectName("faint")
        el.addWidget(hint)
        self.tab_ev = QTableWidget(0, 7)
        self.tab_ev.setHorizontalHeaderLabels(
            ["Criticidad", "Título", "Tipo", "Maquinaria", "Inicio", "Fin", "Duración"]
        )
        self.tab_ev.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab_ev.verticalHeader().setVisible(False)
        self.tab_ev.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_ev.setAlternatingRowColors(True)
        self.tab_ev.setMaximumHeight(220)
        self.tab_ev.cellDoubleClicked.connect(self._on_evento_doble_clic)
        el.addWidget(self.tab_ev)
        lay.addWidget(card_ev)

        # ── Reportes ──
        card_rep = Card()
        rl = QVBoxLayout(card_rep)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(self._mk_label("REPORTES DEL ANÁLISIS", True))
        top.addStretch(1)
        self.btn_pdf = QPushButton("Generar PDF")
        self.btn_pdf.setObjectName("primary")
        self.btn_pdf.clicked.connect(self._generar_pdf)
        top.addWidget(self.btn_pdf)
        rl.addLayout(top)
        self.tab_rep = QTableWidget(0, 5)
        self.tab_rep.setHorizontalHeaderLabels(
            ["Título", "Formato", "Fecha", "Archivo", ""])
        self.tab_rep.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab_rep.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tab_rep.setColumnWidth(4, 80)
        self.tab_rep.verticalHeader().setVisible(False)
        self.tab_rep.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_rep.setMaximumHeight(180)
        rl.addWidget(self.tab_rep)
        lay.addWidget(card_rep)

        lay.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _tab_monitoreo(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(14)

        # Progreso general
        self.lbl_prog_txt = QLabel("0%")
        self.lbl_prog_txt.setStyleSheet(f"color: {C.ACCENT}; font-weight: 700;")
        lay.addWidget(self.lbl_prog_txt)
        from PySide6.QtWidgets import QProgressBar
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)

        info = QHBoxLayout()
        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_frame.setObjectName("dim")
        info.addWidget(self.lbl_frame)
        self.lbl_fps = QLabel("FPS: —")
        self.lbl_fps.setObjectName("dim")
        info.addWidget(self.lbl_fps)
        self.lbl_activos = QLabel("Activos: —")
        self.lbl_activos.setObjectName("dim")
        info.addWidget(self.lbl_activos)
        info.addStretch(1)
        self.lbl_msg = QLabel("")
        self.lbl_msg.setObjectName("dim")
        info.addWidget(self.lbl_msg)
        lay.addLayout(info)

        # Etapas
        etapas_card = Card()
        el = QVBoxLayout(etapas_card)
        el.setContentsMargins(14, 12, 14, 12)
        el.setSpacing(8)
        el.addWidget(self._mk_label("ETAPAS DEL PIPELINE", True))
        self.etapa_labels: list[QLabel] = []
        for i, nombre in enumerate(ETAPAS):
            row = QHBoxLayout()
            dot = QLabel("○")
            dot.setStyleSheet(f"color: {C.TEXT_FAINT}; font-size: 14px;")
            dot.setFixedWidth(20)
            txt = QLabel(f"{i+1}. {nombre}")
            txt.setObjectName("dim")
            row.addWidget(dot)
            row.addWidget(txt)
            row.addStretch(1)
            el.addLayout(row)
            self.etapa_labels.append(dot)
        lay.addWidget(etapas_card)

        # Registro IA
        reg_card = Card()
        rl = QVBoxLayout(reg_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.addWidget(self._mk_label("REGISTRO DE ACTIVIDAD IA", True))
        self.tab_log = QTableWidget(0, 4)
        self.tab_log.setHorizontalHeaderLabels(["Hora", "Tipo", "Maquinaria", "Detalle"])
        self.tab_log.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab_log.verticalHeader().setVisible(False)
        self.tab_log.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        rl.addWidget(self.tab_log)
        lay.addWidget(reg_card, 1)

        return w

    def _tab_player(self, cual: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        player = VideoPlayerWidget(w)
        setattr(self, f"player_{cual}", player)
        lay.addWidget(player, 1)
        return w

    def _tab_analisis(self) -> QWidget:
        """Video anotado + mapa topológico de la zona, lado a lado."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.player_anotado = VideoPlayerWidget(w)
        self.player_anotado.position_changed.connect(self._on_video_pos)

        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.player_anotado)

        mapa_panel = self._mapa_panel()

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(pw)
        split.addWidget(mapa_panel)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([840, 300])
        split.setCollapsible(1, False)
        lay.addWidget(split)
        return w

    def _mapa_panel(self) -> QWidget:
        """Panel con el mapa topológico de la zona y su animación."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Barra de control
        bar = QFrame()
        bar.setStyleSheet(
            f"background-color: {C.PANEL}; border-bottom: 1px solid {C.BORDER};"
        )
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(10)
        self.btn_mapa_play = QPushButton("▶ Reproducir análisis")
        self.btn_mapa_play.setFixedHeight(28)
        self.btn_mapa_play.clicked.connect(self._toggle_mapa_anim)
        self.btn_mapa_play.setEnabled(False)
        bl.addWidget(self.btn_mapa_play)
        self.lbl_mapa_t = QLabel("")
        self.lbl_mapa_t.setObjectName("dim")
        bl.addWidget(self.lbl_mapa_t)
        bl.addStretch(1)
        hint = QLabel("Movimiento de la maquinaria dentro de la zona")
        hint.setObjectName("faint")
        bl.addWidget(hint)
        lay.addWidget(bar)

        from src.ui.pages.topology import TopoScene, TopoView
        self._mapa_scene = TopoScene()
        self._mapa_view = TopoView(self._mapa_scene)
        lay.addWidget(self._mapa_view, 1)

        self._anim = None
        self._anim_zonas: list = []
        return w

    def _mk_label(self, text: str, bold: bool = False) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet(
            f"color: {C.TEXT_DIM}; font-size: 11px; font-weight: 700; letter-spacing: 1px;"
        )
        return l

    # ── Refresh ────────────────────────────────────────────────────────────────
    def _refrescar(self) -> None:
        job = self._job or {}
        estado = job.get("estado", "")
        color, _ = {
            "pendiente": (C.MUTED, ""), "procesando": (C.ACCENT, ""),
            "generando_video": (C.INFO, ""), "completado": (C.OK, ""),
            "error": (C.CRITICAL, ""), "cancelado": (C.MEDIUM, ""),
        }.get(estado, (C.MUTED, ""))
        self.badge_estado.set_text(estado or "—", color)

        dur = job.get("duracion_seg") or 0
        dur_txt = f"{int(dur//3600):02d}:{int(dur%3600//60):02d}:{int(dur%60):02d}" if dur else "—"
        vals = {
            "duracion": dur_txt,
            "resolucion": job.get("resolucion") or "—",
            "det": str(job.get("total_detecciones") or 0),
            "ev": str(job.get("total_eventos") or 0),
            "maq": str(job.get("total_unicos") or 0),
            "conf": f"{job.get('confianza_promedio') or 0:.2f}",
            "tiempo": f"{job.get('tiempo_procesamiento') or 0:.1f}s",
            "frames": f"{job.get('frame_actual') or 0} / {job.get('total_frames') or 0}",
        }
        for k, lbl in self.cards.items():
            lbl.setText(vals[k])

        # Cargar videos en players (rutas pueden ser relativas al proyecto)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        def _abs(p):
            if not p:
                return ""
            return p if os.path.isabs(p) else os.path.join(root, p)
        if job.get("ruta_original"):
            self.player_original.load(_abs(job["ruta_original"]))
        if job.get("ruta_salida") and os.path.exists(_abs(job["ruta_salida"])):
            self.player_anotado.load(_abs(job["ruta_salida"]))
        else:
            self.player_anotado.screen.setText("Video anotado no disponible")

        self._cargar_detecciones()
        self._cargar_eventos_ia()
        self._cargar_reportes()
        self._cargar_mapa_job()

    # ── Mapa topológico del análisis ───────────────────────────────────────────
    def _cargar_mapa_job(self) -> None:
        if getattr(self, "_mapa_cargado", False):
            return
        self._mapa_cargado = True
        nodo_id = (self._job or {}).get("nodo_id")
        if not nodo_id:
            self.lbl_mapa_t.setText("Sin zona asociada a este análisis")
            return
        try:
            from src.database.db_topology import RepositorioTopologia
            from src.database.models import Evento, VideoJob
            from src.database.models_dispatch import TrayectoriaPunto
            from src.database.models_topology import TopologiaNodo
            from src.ui.pages.topology import AristaItem, NodoItem
            from src.ui.topo_animation import (
                MapAnimator, sintetizar_tracks, tracks_desde_puntos,
            )

            with get_session() as s:
                nodo = s.get(TopologiaNodo, nodo_id)
                if nodo is None:
                    self.lbl_mapa_t.setText("La zona ya no existe")
                    return
                grafo = RepositorioTopologia(s).cargar_grafo(nodo.mapa_id)
                job = s.get(VideoJob, self.job_id)
                fps = float(getattr(job, "fps_video", 0) or 30.0) or 30.0

                puntos = (
                    s.query(TrayectoriaPunto)
                    .filter(TrayectoriaPunto.job_id == self.job_id)
                    .order_by(TrayectoriaPunto.frame.asc())
                    .all()
                )
                if puntos:
                    datos = [
                        {"maquina_id": p.maquina_id,
                         "tipo_maquina": p.tipo_maquina,
                         "frame": p.frame, "ts": p.ts,
                         "x": p.x, "y": p.y}
                        for p in puntos
                    ]
                    tracks = tracks_desde_puntos(
                        datos, offset=0.0, job_tag=f"job{self.job_id}")
                else:
                    eventos = (
                        s.query(Evento)
                        .filter(Evento.job_id == self.job_id,
                                Evento.tipo_evento_ciclo.in_(
                                    ["aparicion", "desaparicion"]))
                        .order_by(Evento.numero_fotograma.asc())
                        .all()
                    )
                    datos = [
                        {"tipo_maquina": e.tipo_maquina,
                         "numero_fotograma": e.numero_fotograma,
                         "tipo_evento_ciclo": e.tipo_evento_ciclo}
                        for e in eventos
                    ]
                    tracks = sintetizar_tracks(
                        datos, fps=fps, offset=0.0,
                        job_tag=f"job{self.job_id}")

            scene = self._mapa_scene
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
                dd = items.get(ad.get("destino"))
                if o and dd:
                    scene.addItem(AristaItem(o, dd, ad))

            zona_item = items.get(nodo_id)
            self._anim_zonas = (
                [(zona_item, tracks)]
                if zona_item is not None and tracks else []
            )

            # Sin fondo: ajustar el lienzo al área real de las zonas
            if not tiene_fondo and items:
                scene.setSceneRect(
                    scene.itemsBoundingRect().adjusted(-140, -140, 140, 140))

            self._mapa_view.resetTransform()
            self._mapa_view.fitInView(
                scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

            if self._anim_zonas:
                self.btn_mapa_play.setEnabled(True)
                self.lbl_mapa_t.setText(
                    f"{sum(len(t.samples) for _, ts in self._anim_zonas for t in ts)} "
                    "muestras de trayecto")
                # Pre-render en t=0 para que el mapa ya muestre las máquinas
                self._on_video_pos(0.0)
            else:
                self.lbl_mapa_t.setText(
                    "Sin datos de movimiento para este análisis")
        except Exception as e:
            print(f"[JOB] Error cargando mapa: {e}")
            self.lbl_mapa_t.setText("No se pudo cargar el mapa")

    def _toggle_mapa_anim(self) -> None:
        if self._anim is not None:
            self._anim.detener()
            self._anim = None
            self.btn_mapa_play.setText("▶ Reproducir análisis")
            self.lbl_mapa_t.setText("")
            return
        if not self._anim_zonas:
            return
        from src.ui.topo_animation import MapAnimator
        self._anim = MapAnimator(self._mapa_scene, self._anim_zonas, parent=self)
        self._anim.progreso.connect(self._on_mapa_progreso)
        self._anim.finished.connect(self._on_mapa_finished)
        self._anim.iniciar()
        self.btn_mapa_play.setText("■ Detener")

    @staticmethod
    def _fmt_mmss(seg: float) -> str:
        seg = max(0, int(seg))
        return f"{seg // 60:02d}:{seg % 60:02d}"

    def _on_video_pos(self, t: float) -> None:
        """Sincroniza el mapa con la posición del video anotado."""
        if not self._anim_zonas:
            return
        if self._anim is None:
            from src.ui.topo_animation import MapAnimator
            self._anim = MapAnimator(
                self._mapa_scene, self._anim_zonas, parent=self)
            self._anim.progreso.connect(self._on_mapa_progreso)
            self._anim.finished.connect(self._on_mapa_finished)
        if self._anim.is_running():
            self._anim.pausar()
            self.btn_mapa_play.setText("▶ Reproducir análisis")
        self._anim.sync_to(t)

    def _on_mapa_progreso(self, t: float, dur: float) -> None:
        self.lbl_mapa_t.setText(
            f"⏱ {self._fmt_mmss(t)} / {self._fmt_mmss(dur)}")

    def _on_mapa_finished(self) -> None:
        self.btn_mapa_play.setText("▶ Reproducir análisis")
        self.lbl_mapa_t.setText("")

    def _cargar_detecciones(self) -> None:
        self.tab_det.setRowCount(0)
        try:
            with get_session() as s:
                evs = RepositorioEventos(s).obtener_recientes(500, job_id=self.job_id)
                rows = [(e.timestamp, e.tipo_maquina, e.confianza,
                         e.zona_nombre or "", e.numero_fotograma,
                         e.tipo_evento_ciclo or "") for e in evs]
        except Exception:
            rows = []
        self.tab_det.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                item = QTableWidgetItem(str(v))
                if j == 2 and isinstance(v, float):
                    item.setText(f"{v:.2f}")
                self.tab_det.setItem(i, j, item)

    def _cargar_eventos_ia(self) -> None:
        self.tab_ev.setRowCount(0)
        try:
            with get_session() as s:
                evs = RepositorioDispatch(s).listar_eventos(job_id=self.job_id)
                datos = [(e.criticidad, e.titulo, e.tipo, e.maquina or "",
                          e.timestamp_txt or self._fmt(e.ts_inicio),
                          self._fmt(e.ts_fin) if e.ts_fin else "—",
                          f"{e.duracion_seg:.0f}s" if e.duracion_seg else "—",
                          e.ts_inicio) for e in evs]
        except Exception:
            datos = []
        self.tab_ev.setRowCount(len(datos))
        for i, (crit, titulo, tipo, maq, ini, fin, dur, ts) in enumerate(datos):
            badge = Badge(crit, {
                "CRITICO": C.CRITICAL, "ALTO": C.HIGH,
                "MEDIO": C.MEDIUM, "INFORMATIVO": C.INFO,
            }.get(crit, C.MUTED))
            badge.setFixedWidth(90)
            self.tab_ev.setCellWidget(i, 0, badge)
            for j, v in enumerate([titulo, tipo, maq, ini, fin, dur], start=1):
                self.tab_ev.setItem(i, j, QTableWidgetItem(str(v)))
            # Guardar ts en UserRole de la fila
            self.tab_ev.item(i, 1).setData(Qt.ItemDataRole.UserRole, ts)

    def _cargar_reportes(self) -> None:
        self.tab_rep.setRowCount(0)
        try:
            with get_session() as s:
                reps = RepositorioDispatch(s).listar_reportes(job_id=self.job_id)
                datos = [(r.id, r.titulo, r.formato.upper(), r.creado_en[:16],
                          os.path.basename(r.ruta_archivo or ""), r.ruta_archivo)
                         for r in reps]
        except Exception:
            datos = []
        self.tab_rep.setRowCount(len(datos))
        for i, (rid, titulo, formato, fecha, arch, ruta) in enumerate(datos):
            for j, v in enumerate([titulo, formato, fecha, arch]):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setData(Qt.ItemDataRole.UserRole, rid)
                self.tab_rep.setItem(i, j, item)
            bd = icon_button("trash", "Eliminar reporte")
            bd.clicked.connect(lambda _c, r=rid: self._eliminar_reporte(r))
            self.tab_rep.setCellWidget(i, 4, bd)

    def _eliminar_reporte(self, reporte_id: int) -> None:
        r = QMessageBox.question(
            self, "Eliminar reporte",
            "Se eliminará el registro y el archivo asociado.\n¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            with get_session() as s:
                ruta = RepositorioDispatch(s).eliminar_reporte(reporte_id)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo eliminar:\n{e}")
            return
        if ruta:
            try:
                if os.path.exists(ruta):
                    os.remove(ruta)
            except OSError:
                pass
        self._cargar_reportes()

    @staticmethod
    def _fmt(seg: float | None) -> str:
        if seg is None:
            return "—"
        s = int(max(0, seg))
        return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

    # ── Acciones ───────────────────────────────────────────────────────────────
    def _on_evento_doble_clic(self, row: int, _col: int) -> None:
        item = self.tab_ev.item(row, 1)
        if item is None:
            return
        ts = item.data(Qt.ItemDataRole.UserRole)
        if ts is None:
            return
        self.tabs.setCurrentWidget(self._tab_video_original)
        self._seek_to(ts)

    def _aplicar_seek(self) -> None:
        if self._seek_pending is not None:
            self._seek_to(self._seek_pending)
            self._seek_pending = None

    def _seek_to(self, seconds: float) -> None:
        self.player_original.seek_seconds(seconds)
        self.player_original.play()

    def _generar_pdf(self) -> None:
        try:
            res = self.ctx.gestor.generar_reporte_pdf_job(self.job_id)
            QMessageBox.information(
                self, "Reporte generado",
                f"PDF creado en:\n{res['ruta']}",
            )
            self._cargar_reportes()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo generar el reporte:\n{e}")

    def _tick(self) -> None:
        """Actualiza progreso y drena eventos del gestor."""
        estado = self.ctx.gestor.obtener_estado(self.job_id)
        if estado is None:
            return

        prog = max(0, min(100, estado.progreso))
        self.progress.setValue(int(prog))
        self.lbl_prog_txt.setText(f"{prog:.1f}%")
        self.lbl_frame.setText(f"Frame: {estado.frame_actual} / {estado.total_frames}")
        self.lbl_fps.setText(f"FPS: {estado.fps:.1f}")
        self.lbl_activos.setText(f"Activos: {estado.activos}")
        self.lbl_msg.setText(estado.mensaje or "")

        # Etapas: progreso -> etapa actual
        idx = min(int(prog / 100 * len(ETAPAS)), len(ETAPAS) - 1)
        for i, dot in enumerate(self.etapa_labels):
            if i < idx:
                dot.setText("●")
                dot.setStyleSheet(f"color: {C.OK}; font-size: 14px;")
            elif i == idx and estado.estado in ESTADOS_ACTIVOS:
                dot.setText("◐")
                dot.setStyleSheet(f"color: {C.ACCENT}; font-size: 14px;")
            else:
                dot.setText("○")
                dot.setStyleSheet(f"color: {C.TEXT_FAINT}; font-size: 14px;")

        # Drenar eventos IA del procesador
        for ev in self.ctx.gestor.drenar_eventos(self.job_id):
            row = self.tab_log.rowCount()
            self.tab_log.insertRow(row)
            hora = time.strftime("%H:%M:%S")
            detalle = getattr(ev, "zona", "") or ""
            vals = [hora, getattr(ev, "tipo", ""), getattr(ev, "maquina", ""), str(detalle)]
            for j, v in enumerate(vals):
                self.tab_log.setItem(row, j, QTableWidgetItem(v))
            self.tab_log.scrollToBottom()

        # Si termino, refrescar datos finales una vez
        if estado.estado not in ESTADOS_ACTIVOS and estado.estado != getattr(self, "_ultimo_estado", None):
            self._ultimo_estado = estado.estado
            self._cargar_job()
            self._refrescar_datos_finales()

    def _refrescar_datos_finales(self) -> None:
        self._refrescar()

    def closeEvent(self, e) -> None:  # noqa: N802
        self._poll.stop()
        for attr in ("player_original", "player_anotado"):
            p = getattr(self, attr, None)
            if p:
                p.stop()
        if getattr(self, "_anim", None) is not None:
            try:
                self._anim.detener()
            except Exception:
                pass
        self.closed.emit(self.job_id)
        super().closeEvent(e)
