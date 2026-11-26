"""
Analizar videos — carga, asociación a nodos y cola de procesamiento.

Soporta selección múltiple y drag & drop. Los videos se registran como
jobs en el GestorJobs (pendiente -> procesando -> completado/error).
"""
from __future__ import annotations

import os
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database.db import get_session
from src.ui.context import AppContext
from src.ui.job_detail import JobDetailDialog
from src.ui.theme import C
from src.ui.widgets import Card, IconWidget, SectionTitle, estado_badge, icon_button

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".m4v", ".ts"}


class DropZone(QFrame):
    """Área de drop para archivos de video."""

    files_dropped = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(170)
        self._style(False)
        self._build_content()

    def _style(self, activo: bool) -> None:
        borde = C.ACCENT if activo else C.BORDER_STRONG
        fondo = "rgba(139,92,246,18)" if activo else C.PANEL
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {fondo};
                border: 2px {'solid' if activo else 'dashed'} {borde};
                border-radius: 14px;
            }}
        """)

    def _build_content(self) -> None:
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 16)

        ic = IconWidget("upload", 40, C.ACCENT)
        ic_wrap = QWidget()
        ic_lay = QHBoxLayout(ic_wrap)
        ic_lay.setContentsMargins(0, 0, 0, 0)
        ic_lay.addStretch(1)
        ic_lay.addWidget(ic)
        ic_lay.addStretch(1)
        lay.addWidget(ic_wrap)

        t = QLabel("Arrastra videos aquí")
        t.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {C.TEXT};")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        s = QLabel("o usa Examinar  ·  MP4, AVI, MKV, MOV, WMV, FLV, TS")
        s.setObjectName("dim")
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(s)

    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._style(True)

    def dragMoveEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragLeaveEvent(self, e) -> None:  # noqa: N802
        self._style(False)

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802
        self._style(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        vids = [p for p in paths if os.path.splitext(p)[1].lower() in VIDEO_EXT]
        if vids:
            self.files_dropped.emit(vids)


class AnalyzerPage(QWidget):
    """Página de carga y análisis de videos."""

    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._archivos: list[str] = []
        self._dialogs: list[JobDetailDialog] = []
        self._build()

        self._poll = QTimer(self)
        self._poll.timeout.connect(self._refrescar_cola)
        self._poll.start(2000)

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(16)

        # ── Izquierda: formulario (en scroll para ventanas bajas) ──────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_widget = QWidget()
        left_widget.setStyleSheet("background: transparent;")
        left = QVBoxLayout(left_widget)
        left.setContentsMargins(0, 0, 4, 0)
        left.setSpacing(14)
        scroll.setWidget(left_widget)

        t = QLabel("ANALIZAR VIDEOS")
        t.setObjectName("title")
        left.addWidget(t)
        s = QLabel("Analiza videos sueltos o todos los videos montados en un mapa topológico")
        s.setObjectName("dim")
        left.addWidget(s)

        # Alcance del análisis
        alcance_row = QHBoxLayout()
        alcance_row.setSpacing(8)
        alcance_row.addWidget(QLabel("Alcance:"))
        self.cmb_alcance = QComboBox()
        self.cmb_alcance.addItem("Videos sueltos", "suelto")
        self.cmb_alcance.addItem("Mapa topológico", "mapa")
        self.cmb_alcance.setMinimumWidth(190)
        self.cmb_alcance.currentIndexChanged.connect(self._al_cambiar_alcance)
        alcance_row.addWidget(self.cmb_alcance)
        alcance_row.addStretch(1)
        left.addLayout(alcance_row)

        # ── Modo: videos sueltos ──────────────────────────────────────────────
        self.w_suelto = QWidget()
        sw = QVBoxLayout(self.w_suelto)
        sw.setContentsMargins(0, 0, 0, 0)
        sw.setSpacing(8)

        self.drop = DropZone()
        self.drop.files_dropped.connect(self._add_files)
        sw.addWidget(self.drop)

        b_examinar = QPushButton("Examinar archivos...")
        b_examinar.setFixedHeight(32)
        b_examinar.clicked.connect(self._examinar)
        sw.addWidget(b_examinar)

        files_row = QHBoxLayout()
        files_row.setSpacing(8)
        self.lbl_nfiles = QLabel("0 videos")
        self.lbl_nfiles.setObjectName("dim")
        files_row.addWidget(self.lbl_nfiles)
        files_row.addStretch(1)
        b_limpiar = QPushButton("Limpiar todo")
        b_limpiar.setObjectName("ghost")
        b_limpiar.setFixedHeight(26)
        b_limpiar.clicked.connect(self._limpiar_files)
        files_row.addWidget(b_limpiar)
        sw.addLayout(files_row)

        self.lst_files = QListWidget()
        self.lst_files.setMinimumHeight(120)
        sw.addWidget(self.lst_files, 1)
        b_quitar = QPushButton("Quitar seleccionados")
        b_quitar.setObjectName("ghost")
        b_quitar.setFixedHeight(28)
        b_quitar.clicked.connect(self._quitar_files)
        sw.addWidget(b_quitar)
        left.addWidget(self.w_suelto)

        # ── Modo: mapa topológico ─────────────────────────────────────────────
        self.w_mapa = QWidget()
        mw = QVBoxLayout(self.w_mapa)
        mw.setContentsMargins(0, 0, 0, 0)
        mw.setSpacing(8)
        self.w_mapa.setVisible(False)

        mw.addWidget(QLabel("Selecciona el mapa cuyos videos se analizarán:"))
        self.cmb_mapa = QComboBox()
        self.cmb_mapa.currentIndexChanged.connect(self._al_cambiar_mapa)
        mw.addWidget(self.cmb_mapa)

        self.lbl_mapa_info = QLabel("")
        self.lbl_mapa_info.setObjectName("dim")
        mw.addWidget(self.lbl_mapa_info)

        self.lst_mapa_videos = QListWidget()
        self.lst_mapa_videos.setMinimumHeight(140)
        mw.addWidget(self.lst_mapa_videos, 1)

        hint_mapa = QLabel(
            "Los videos se analizan con su zona de origen asignada. "
            "Gestiona el diseño en Mapa topológico."
        )
        hint_mapa.setObjectName("faint")
        hint_mapa.setWordWrap(True)
        mw.addWidget(hint_mapa)
        left.addWidget(self.w_mapa)

        # Formulario
        form_card = Card()
        fl = QVBoxLayout(form_card)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(10)
        fl.addWidget(SectionTitle("Datos del análisis"))

        f = QFormLayout()
        f.setSpacing(8)
        self.ed_nombre = QLineEdit()
        self.ed_nombre.setPlaceholderText("Nombre del análisis (opcional)")
        self.ed_desc = QLineEdit()
        self.ed_desc.setPlaceholderText("Descripción (opcional)")
        self.dt_fecha = QDateTimeEdit()
        self.dt_fecha.setCalendarPopup(True)
        self.dt_fecha.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.dt_fecha.setDateTime(datetime.now())
        f.addRow("Nombre:", self.ed_nombre)
        f.addRow("Descripción:", self.ed_desc)
        f.addRow("Fecha grabación:", self.dt_fecha)
        fl.addLayout(f)

        # Opciones
        opts = QHBoxLayout()
        self.chk_ocr = QCheckBox("OCR flota")
        self.chk_clasif = QCheckBox("Clasificador IA")
        opts.addWidget(self.chk_ocr)
        opts.addWidget(self.chk_clasif)
        opts.addStretch(1)
        fl.addLayout(opts)

        perf = QHBoxLayout()
        perf.addWidget(QLabel("Skip frames:"))
        self.sp_skip = QSpinBox()
        self.sp_skip.setRange(1, 30)
        self.sp_skip.setValue(self.ctx.config.track_skip)
        perf.addWidget(self.sp_skip)
        perf.addWidget(QLabel("ImgSz:"))
        self.sp_imgsz = QSpinBox()
        self.sp_imgsz.setRange(128, 1024)
        self.sp_imgsz.setSingleStep(64)
        self.sp_imgsz.setValue(self.ctx.config.track_imgsz)
        perf.addWidget(self.sp_imgsz)
        perf.addStretch(1)
        fl.addLayout(perf)

        self.btn_iniciar = QPushButton("▶  Iniciar análisis")
        self.btn_iniciar.setObjectName("primary")
        self.btn_iniciar.setFixedHeight(40)
        self.btn_iniciar.clicked.connect(self._iniciar)
        fl.addWidget(self.btn_iniciar)

        left.addWidget(form_card)
        left.addStretch(1)
        root.addWidget(scroll, 1)

        # ── Derecha: cola de procesamiento (estilo terminal) ─────────────────
        right = QVBoxLayout()
        right.setSpacing(10)
        rt = QLabel("▚ COLA DE PROCESAMIENTO")
        rt.setStyleSheet(
            f"font-size: 13px; font-weight: 800; color: {C.OK};"
            " font-family: 'Consolas', monospace; letter-spacing: 1px;")
        right.addWidget(rt)

        self._wrap_cola = QWidget()
        wl = QVBoxLayout(self._wrap_cola)
        wl.setContentsMargins(0, 0, 0, 0)

        self.tab_cola = QTableWidget(0, 6)
        self.tab_cola.setHorizontalHeaderLabels(
            ["Video", "Zona", "Estado", "Progreso", "Detecciones", "Acciones"]
        )
        self.tab_cola.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.tab_cola.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tab_cola.setColumnWidth(3, 130)
        self.tab_cola.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.tab_cola.setColumnWidth(5, 130)
        self.tab_cola.verticalHeader().setVisible(False)
        self.tab_cola.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_cola.setAlternatingRowColors(True)
        self.tab_cola.setStyleSheet(
            f"QTableWidget {{ font-family: 'Consolas', monospace; font-size: 11px; }}")
        self.tab_cola.cellDoubleClicked.connect(self._abrir_detalle)
        wl.addWidget(self.tab_cola)

        self.lbl_cola_vacia = QLabel(
            "No hay análisis en cola.\nAgrega videos o inicia un análisis de mapa.")
        self.lbl_cola_vacia.setObjectName("dim")
        self.lbl_cola_vacia.setAlignment(Qt.AlignmentFlag.AlignCenter)
        wl.addWidget(self.lbl_cola_vacia)

        hint = QLabel("Doble clic en un video para ver monitoreo, resultados y reportes.")
        hint.setObjectName("faint")
        right.addWidget(hint)

        cola_card = Card()
        cl = QVBoxLayout(cola_card)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self._wrap_cola)
        right.addWidget(cola_card, 1)
        root.addLayout(right, 2)

        self._cargar_mapas_analyzer()
        self._al_cambiar_alcance()
        self._refrescar_cola()

    # ── Archivos ───────────────────────────────────────────────────────────────
    def _examinar(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Seleccionar videos", "",
            "Videos (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.m4v *.ts)"
        )
        if paths:
            self._add_files(paths)

    def _add_files(self, paths: list[str]) -> None:
        for p in paths:
            if p in self._archivos or not os.path.exists(p):
                continue
            self._archivos.append(p)
            try:
                mb = os.path.getsize(p) / (1024 * 1024)
                tam = f"{mb:.0f} MB" if mb >= 1 else f"{mb * 1024:.0f} KB"
            except OSError:
                tam = ""
            item = QListWidgetItem(f"{os.path.basename(p)}   ·   {tam}")
            item.setToolTip(p)
            self.lst_files.addItem(item)
        self._actualizar_nfiles()

    def _quitar_files(self) -> None:
        for it in self.lst_files.selectedItems():
            p = it.toolTip()
            if p in self._archivos:
                self._archivos.remove(p)
            self.lst_files.takeItem(self.lst_files.row(it))
        self._actualizar_nfiles()

    def _limpiar_files(self) -> None:
        self._archivos.clear()
        self.lst_files.clear()
        self._actualizar_nfiles()

    def _actualizar_nfiles(self) -> None:
        n = len(self._archivos)
        self.lbl_nfiles.setText(
            f"{n} video{'s' if n != 1 else ''} seleccionado{'s' if n != 1 else ''}")

    def _files_seleccionados(self) -> list[str]:
        """Devuelve las rutas de los items marcados (o todos si ninguno)."""
        sel = self.lst_files.selectedItems()
        if sel:
            return [it.toolTip() for it in sel]
        return list(self._archivos)

    # ── Mapas topológicos ──────────────────────────────────────────────────────
    def _al_cambiar_alcance(self, _idx: int = 0) -> None:
        es_mapa = self.cmb_alcance.currentData() == "mapa"
        self.w_suelto.setVisible(not es_mapa)
        self.w_mapa.setVisible(es_mapa)
        # En modo mapa los campos se usan como prefijo del análisis
        self.ed_nombre.setPlaceholderText(
            "Nombre base del análisis (opcional)" if es_mapa
            else "Nombre del análisis (opcional)")
        self.ed_desc.setPlaceholderText(
            "Descripción base (opcional)" if es_mapa
            else "Descripción (opcional)")

    def _cargar_mapas_analyzer(self) -> None:
        self.cmb_mapa.blockSignals(True)
        self.cmb_mapa.clear()
        try:
            from src.database.db_topology import RepositorioTopologia
            with get_session() as s:
                mapas = RepositorioTopologia(s).listar_mapas()
        except Exception:
            mapas = []
        for m in mapas:
            self.cmb_mapa.addItem(m["nombre"], m["id"])
        self.cmb_mapa.blockSignals(False)
        self._al_cambiar_mapa()

    def _al_cambiar_mapa(self, _idx: int = 0) -> None:
        mapa_id = self.cmb_mapa.currentData()
        self.lst_mapa_videos.clear()
        if mapa_id is None:
            self.lbl_mapa_info.setText("No hay mapas topológicos. Créalos en el módulo Mapa topológico.")
            return
        try:
            videos = self._videos_del_mapa(mapa_id)
        except Exception as e:
            self.lbl_mapa_info.setText(f"Error cargando videos: {e}")
            return
        for v in videos:
            it = QListWidgetItem(f"{v['nombre']}  —  {v['nodo']}")
            it.setToolTip(v["ruta"])
            it.setData(Qt.ItemDataRole.UserRole, v)
            self.lst_mapa_videos.addItem(it)
        n = len(videos)
        nodos = len({v["nodo_id"] for v in videos})
        self.lbl_mapa_info.setText(
            f"{n} video(s) en {nodos} zona(s). Se analizarán todos al iniciar."
        )

    def _videos_del_mapa(self, mapa_id: int) -> list[dict]:
        """Videos (NodoCamara) de todos los nodos del mapa."""
        from src.database.models_topology import NodoCamara, TopologiaNodo
        with get_session() as s:
            rows = (
                s.query(NodoCamara, TopologiaNodo)
                .join(TopologiaNodo, NodoCamara.nodo_id == TopologiaNodo.id)
                .filter(TopologiaNodo.mapa_id == mapa_id, NodoCamara.activo == True)  # noqa: E712
                .all()
            )
            return [
                {
                    "camara_id": c.id,
                    "nombre": c.nombre,
                    "ruta": c.uri_stream,
                    "nodo_id": n.id,
                    "nodo": n.nombre,
                }
                for c, n in rows
            ]

    # ── Cola ───────────────────────────────────────────────────────────────────
    def _iniciar(self) -> None:
        if self.cmb_alcance.currentData() == "mapa":
            self._iniciar_mapa()
        else:
            self._iniciar_sueltos()

    def _kwargs_comunes(self) -> dict:
        return {
            "guardar_db": True,
            "usar_ocr": self.chk_ocr.isChecked(),
            "usar_clasificador": self.chk_clasif.isChecked(),
            "track_skip": self.sp_skip.value(),
            "track_imgsz": self.sp_imgsz.value(),
        }

    def _iniciar_sueltos(self) -> None:
        files = self._files_seleccionados()
        if not files:
            QMessageBox.information(self, "Sin videos", "Selecciona al menos un video.")
            return
        fecha = self.dt_fecha.dateTime().toString("yyyy-MM-ddTHH:mm:ss")
        desc = " — ".join(x for x in (
            self.ed_nombre.text().strip(), self.ed_desc.text().strip()
        ) if x)

        creados, errores = 0, []
        for ruta in files:
            try:
                kwargs = self._kwargs_comunes()
                if desc:
                    kwargs["descripcion"] = desc
                if fecha:
                    kwargs["fecha_grabacion"] = fecha
                self.ctx.gestor.crear_job(ruta, **kwargs)
                creados += 1
            except Exception as e:
                errores.append(f"{os.path.basename(ruta)}: {e}")

        self._reportar_cola(creados, errores)
        if creados:
            self._archivos.clear()
            self.lst_files.clear()
            self._actualizar_nfiles()

    def _iniciar_mapa(self) -> None:
        mapa_id = self.cmb_mapa.currentData()
        if mapa_id is None:
            QMessageBox.information(self, "Sin mapa", "Selecciona un mapa topológico.")
            return
        videos = self._videos_del_mapa(mapa_id)
        if not videos:
            QMessageBox.information(
                self, "Sin videos",
                "El mapa seleccionado no tiene videos asociados.",
            )
            return

        base_nombre = self.ed_nombre.text().strip()
        base_desc = self.ed_desc.text().strip()
        fecha = self.dt_fecha.dateTime().toString("yyyy-MM-ddTHH:mm:ss")

        creados, errores = 0, []
        for v in videos:
            try:
                kwargs = self._kwargs_comunes()
                kwargs["nodo_id"] = v["nodo_id"]
                det = " — ".join(x for x in (
                    base_desc, f"{v['nodo']} — {v['nombre']}") if x)
                kwargs["descripcion"] = det
                if base_nombre:
                    kwargs["nombre"] = f"{base_nombre} — {v['nodo']} — {v['nombre']}"
                if fecha:
                    kwargs["fecha_grabacion"] = fecha
                self.ctx.gestor.crear_job(v["ruta"], **kwargs)
                creados += 1
            except Exception as e:
                errores.append(f"{v['nombre']}: {e}")

        self._reportar_cola(creados, errores)

    def _reportar_cola(self, creados: int, errores: list[str]) -> None:
        if errores:
            QMessageBox.warning(self, "Errores", "\n".join(errores[:5]))
        if creados:
            QMessageBox.information(
                self, "Cola actualizada",
                f"{creados} video(s) encolados para análisis.",
            )
        self._refrescar_cola()

    def _refrescar_cola(self) -> None:
        try:
            jobs = self.ctx.gestor.listar_jobs()
        except Exception:
            return

        self._actualizar_nfiles()
        self.lbl_cola_vacia.setVisible(not jobs)
        self.tab_cola.setVisible(bool(jobs))
        self.tab_cola.setRowCount(0)

        # Agrupar por mapa: nodo_id -> mapa (id, nombre)
        nodo_mapa: dict[int, tuple[int, str]] = {}
        try:
            from src.database.models_topology import TopologiaMapa, TopologiaNodo
            with get_session() as s:
                mapas = {m.id: m.nombre for m in s.query(TopologiaMapa).all()}
                for n in s.query(TopologiaNodo).all():
                    if n.mapa_id in mapas:
                        nodo_mapa[n.id] = (n.mapa_id, mapas[n.mapa_id])
        except Exception:
            pass

        filas: list[dict] = []
        grupos: dict[int, dict] = {}
        for j in jobs:
            mapa = nodo_mapa.get(j.get("nodo_id"))
            if mapa is None:
                filas.append({"tipo": "job", "job": j})
                continue
            g = grupos.setdefault(mapa[0], {
                "tipo": "mapa", "mapa_id": mapa[0], "nombre": mapa[1],
                "jobs": [], "nodos": set(),
            })
            g["jobs"].append(j)
            if j.get("nodo_id"):
                g["nodos"].add(j["nodo_id"])
        filas.extend(grupos.values())

        for i, f in enumerate(filas):
            self.tab_cola.insertRow(i)
            if f["tipo"] == "mapa":
                self._fila_mapa(i, f)
            else:
                self._fila_job(i, f["job"])

    def _estado_grupo(self, jobs: list[dict]) -> str:
        estados = [j.get("estado", "") for j in jobs]
        for e in ("procesando", "generando_video", "pendiente",
                  "error", "cancelado"):
            if e in estados:
                return e
        return "completado"

    def _fila_mapa(self, row: int, g: dict) -> None:
        jobs = g["jobs"]
        n = len(jobs)
        estado = self._estado_grupo(jobs)
        prog = sum(int(j.get("progreso") or 0) for j in jobs) / max(n, 1)
        det = sum(j.get("total_detecciones") or 0 for j in jobs)

        it0 = QTableWidgetItem(
            f"◈ {g['nombre']} — análisis de mapa ({n} video{'s' if n != 1 else ''})")
        it0.setData(Qt.ItemDataRole.UserRole, ("mapa", g["mapa_id"]))
        it0.setToolTip("\n".join(j.get("nombre", "") for j in jobs))
        self.tab_cola.setItem(row, 0, it0)
        self.tab_cola.setItem(row, 1, QTableWidgetItem(
            f"{len(g['nodos'])} zona{'s' if len(g['nodos']) != 1 else ''}"))

        badge = estado_badge(estado)
        badge.setFixedWidth(110)
        wrap = QWidget()
        hl = QHBoxLayout(wrap)
        hl.setContentsMargins(4, 0, 4, 0)
        hl.addWidget(badge)
        self.tab_cola.setCellWidget(row, 2, wrap)

        prog_bar = QProgressBar()
        prog_bar.setRange(0, 100)
        prog_bar.setValue(int(prog))
        prog_bar.setTextVisible(True)
        prog_bar.setFormat(f"{int(prog)}%")
        prog_bar.setFixedHeight(20)
        prog_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background: {C.ACCENT}; }}")
        self.tab_cola.setCellWidget(row, 3, prog_bar)

        self.tab_cola.setItem(row, 4, QTableWidgetItem(str(det)))

        aw = QWidget()
        al = QHBoxLayout(aw)
        al.setContentsMargins(4, 2, 4, 2)
        al.setSpacing(6)
        b_ver = icon_button("map", "Ver análisis del mapa")
        b_ver.clicked.connect(
            lambda _c, mid=g["mapa_id"]: self._abrir_mapa(mid))
        al.addWidget(b_ver)
        activos = [j for j in jobs
                   if j.get("estado") in ("pendiente", "procesando",
                                          "generando_video")]
        if activos:
            b_can = icon_button("stop", "Cancelar análisis")
            b_can.clicked.connect(lambda _c, js=activos: self._cancelar_jobs(js))
            al.addWidget(b_can)
        if estado in ("completado", "error", "cancelado") or activos:
            b_del = icon_button("trash", "Eliminar análisis")
            b_del.clicked.connect(lambda _c, js=jobs: self._eliminar_jobs(js))
            al.addWidget(b_del)
        al.addStretch(1)
        self.tab_cola.setCellWidget(row, 5, aw)

    def _fila_job(self, row: int, j: dict) -> None:
        estado = j["estado"]
        it0 = QTableWidgetItem(j["nombre"])
        it0.setData(Qt.ItemDataRole.UserRole, j["id"])
        self.tab_cola.setItem(row, 0, it0)
        self.tab_cola.setItem(row, 1, QTableWidgetItem(self._nombre_nodo(j.get("nodo_id"))))

        badge = estado_badge(estado)
        badge.setFixedWidth(110)
        wrap = QWidget()
        hl = QHBoxLayout(wrap)
        hl.setContentsMargins(4, 0, 4, 0)
        hl.addWidget(badge)
        self.tab_cola.setCellWidget(row, 2, wrap)

        prog = QProgressBar()
        prog.setRange(0, 100)
        prog.setValue(int(j.get("progreso") or 0))
        prog.setTextVisible(True)
        prog.setFormat(f"{int(j.get('progreso') or 0)}%")
        prog.setFixedHeight(20)
        self.tab_cola.setCellWidget(row, 3, prog)

        det = j.get("total_detecciones")
        self.tab_cola.setItem(row, 4, QTableWidgetItem(
            str(det) if det is not None else "—"
        ))

        aw = QWidget()
        al = QHBoxLayout(aw)
        al.setContentsMargins(4, 2, 4, 2)
        al.setSpacing(6)
        b_ver = icon_button("play", "Ver detalle")
        b_ver.clicked.connect(lambda _c, jid=j["id"]: self._abrir_detalle_job(jid))
        al.addWidget(b_ver)
        if estado in ("pendiente", "procesando", "generando_video"):
            b_can = icon_button("stop", "Cancelar análisis")
            b_can.clicked.connect(lambda _c, jid=j["id"]: self._cancelar(jid))
            al.addWidget(b_can)
        if estado in ("completado", "error", "cancelado"):
            b_del = icon_button("trash", "Eliminar análisis")
            b_del.clicked.connect(lambda _c, jid=j["id"]: self._eliminar(jid))
            al.addWidget(b_del)
        al.addStretch(1)
        self.tab_cola.setCellWidget(row, 5, aw)

    def _nombre_nodo(self, nodo_id) -> str:
        if not nodo_id:
            return "—"
        try:
            from src.database.models_topology import TopologiaNodo
            with get_session() as s:
                n = s.get(TopologiaNodo, nodo_id)
                return n.nombre if n else f"#{nodo_id}"
        except Exception:
            return f"#{nodo_id}"

    def _cancelar(self, job_id: int) -> None:
        try:
            self.ctx.gestor.cancelar_job(job_id)
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))
        self._refrescar_cola()

    def _eliminar(self, job_id: int) -> None:
        r = QMessageBox.question(
            self, "Eliminar análisis",
            "Se eliminará el video, el resultado y los reportes. ¿Continuar?",
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            self.ctx.gestor.eliminar_job(job_id)
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))
        self._refrescar_cola()

    def _abrir_detalle(self, row: int, _col: int) -> None:
        item = self.tab_cola.item(row, 0)
        if item is None:
            return
        val = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(val, tuple) and val[0] == "mapa":
            self._abrir_mapa(val[1])
        elif val is not None:
            self._abrir_detalle_job(val)

    def _abrir_mapa(self, mapa_id: int) -> None:
        from src.ui.pages.history import _MapaDialog
        dlg = _MapaDialog(self.ctx, mapa_id, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()

    def _cancelar_jobs(self, jobs: list[dict]) -> None:
        for j in jobs:
            try:
                self.ctx.gestor.cancelar_job(j["id"])
            except Exception:
                pass
        self._refrescar_cola()

    def _eliminar_jobs(self, jobs: list[dict]) -> None:
        r = QMessageBox.question(
            self, "Eliminar análisis",
            f"Se eliminarán {len(jobs)} análisis del mapa con sus videos, "
            "resultados y reportes. ¿Continuar?",
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        for j in jobs:
            try:
                self.ctx.gestor.eliminar_job(j["id"])
            except Exception as e:
                QMessageBox.warning(self, "Error", str(e))
        self._refrescar_cola()

    def _abrir_detalle_job(self, job_id: int) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()

    def on_show(self) -> None:
        self._cargar_mapas_analyzer()
        self._refrescar_cola()
