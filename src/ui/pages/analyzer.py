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
from src.ui.widgets import Card, SectionTitle, estado_badge

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".m4v", ".ts"}


class DropZone(QFrame):
    """Área de drop para archivos de video."""

    files_dropped = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(140)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {C.PANEL};
                border: 2px dashed {C.BORDER_STRONG};
                border-radius: 12px;
            }}
            QFrame:hover {{ border-color: {C.ACCENT}; }}
        """)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(8)
        t = QLabel("Arrastra videos aquí")
        t.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {C.TEXT};")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        s = QLabel("o usa el botón Examinar  ·  MP4, AVI, MKV, MOV, WMV")
        s.setObjectName("dim")
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(s)

    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setStyleSheet(f"""
                QFrame {{ background-color: {C.PANEL_ALT};
                    border: 2px dashed {C.ACCENT}; border-radius: 12px; }}
            """)

    def dragLeaveEvent(self, e) -> None:  # noqa: N802
        self._reset_style()

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802
        self._reset_style()
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        vids = [p for p in paths if os.path.splitext(p)[1].lower() in VIDEO_EXT]
        if vids:
            self.files_dropped.emit(vids)

    def _reset_style(self) -> None:
        self.setStyleSheet(f"""
            QFrame {{ background-color: {C.PANEL};
                border: 2px dashed {C.BORDER_STRONG}; border-radius: 12px; }}
        """)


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

        # ── Izquierda: formulario ────────────────────────────────────────────
        left = QVBoxLayout()
        left.setSpacing(14)

        t = QLabel("ANALIZAR VIDEOS")
        t.setObjectName("title")
        left.addWidget(t)
        s = QLabel("Analiza videos sueltos o todos los videos montados en un mapa topológico")
        s.setObjectName("dim")
        left.addWidget(s)

        # Alcance del análisis
        alcance_row = QHBoxLayout()
        alcance_row.addWidget(QLabel("Alcance:"))
        self.cmb_alcance = QComboBox()
        self.cmb_alcance.addItem("Videos sueltos", "suelto")
        self.cmb_alcance.addItem("Mapa topológico", "mapa")
        self.cmb_alcance.setMinimumWidth(200)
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
        b_examinar.clicked.connect(self._examinar)
        sw.addWidget(b_examinar)

        self.lst_files = QListWidget()
        self.lst_files.setMaximumHeight(150)
        sw.addWidget(self.lst_files)
        b_quitar = QPushButton("Quitar seleccionados")
        b_quitar.setObjectName("ghost")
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
        root.addLayout(left, 1)

        # ── Derecha: cola de procesamiento ───────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(10)
        rt = QLabel("COLA DE PROCESAMIENTO")
        rt.setObjectName("title")
        right.addWidget(rt)

        self.tab_cola = QTableWidget(0, 6)
        self.tab_cola.setHorizontalHeaderLabels(
            ["Video", "Zona", "Estado", "Progreso", "Detecciones", "Acciones"]
        )
        self.tab_cola.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.tab_cola.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tab_cola.setColumnWidth(3, 140)
        self.tab_cola.verticalHeader().setVisible(False)
        self.tab_cola.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tab_cola.setAlternatingRowColors(True)
        self.tab_cola.cellDoubleClicked.connect(self._abrir_detalle)
        right.addWidget(self.tab_cola, 1)

        hint = QLabel("Doble clic en un video para ver monitoreo, resultados y reportes.")
        hint.setObjectName("faint")
        right.addWidget(hint)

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
            if p in self._archivos:
                continue
            self._archivos.append(p)
            item = QListWidgetItem(os.path.basename(p))
            item.setToolTip(p)
            self.lst_files.addItem(item)

    def _quitar_files(self) -> None:
        for it in self.lst_files.selectedItems():
            p = it.toolTip()
            if p in self._archivos:
                self._archivos.remove(p)
            self.lst_files.takeItem(self.lst_files.row(it))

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
        self.ed_nombre.setEnabled(not es_mapa)
        self.ed_desc.setEnabled(not es_mapa)
        self.dt_fecha.setEnabled(not es_mapa)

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

        creados, errores = 0, []
        for v in videos:
            try:
                kwargs = self._kwargs_comunes()
                kwargs["nodo_id"] = v["nodo_id"]
                kwargs["descripcion"] = f"{v['nodo']} — {v['nombre']}"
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

        self.tab_cola.setRowCount(len(jobs))
        for i, j in enumerate(jobs):
            estado = j["estado"]
            it0 = QTableWidgetItem(j["nombre"])
            it0.setData(Qt.ItemDataRole.UserRole, j["id"])
            self.tab_cola.setItem(i, 0, it0)
            self.tab_cola.setItem(i, 1, QTableWidgetItem(self._nombre_nodo(j.get("nodo_id"))))

            badge = estado_badge(estado)
            badge.setFixedWidth(110)
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(4, 0, 4, 0)
            hl.addWidget(badge)
            self.tab_cola.setCellWidget(i, 2, wrap)

            # Progreso
            prog = QProgressBar()
            prog.setRange(0, 100)
            prog.setValue(int(j.get("progreso") or 0))
            prog.setTextVisible(True)
            prog.setFormat(f"{int(j.get('progreso') or 0)}%")
            prog.setFixedHeight(20)
            self.tab_cola.setCellWidget(i, 3, prog)

            det = j.get("total_detecciones")
            self.tab_cola.setItem(i, 4, QTableWidgetItem(
                str(det) if det is not None else "—"
            ))

            # Botones de acción
            aw = QWidget()
            al = QHBoxLayout(aw)
            al.setContentsMargins(4, 2, 4, 2)
            al.setSpacing(6)
            b_det = QPushButton("Ver")
            b_det.setFixedHeight(26)
            b_det.clicked.connect(lambda _c, jid=j["id"]: self._abrir_detalle_job(jid))
            al.addWidget(b_det)
            if estado in ("pendiente", "procesando", "generando_video"):
                b_can = QPushButton("Cancelar")
                b_can.setObjectName("danger")
                b_can.setFixedHeight(26)
                b_can.clicked.connect(lambda _c, jid=j["id"]: self._cancelar(jid))
                al.addWidget(b_can)
            elif estado in ("completado", "error", "cancelado"):
                b_del = QPushButton("Eliminar")
                b_del.setObjectName("danger")
                b_del.setFixedHeight(26)
                b_del.clicked.connect(lambda _c, jid=j["id"]: self._eliminar(jid))
                al.addWidget(b_del)
            al.addStretch(1)
            self.tab_cola.setCellWidget(i, 5, aw)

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
        # Buscar job_id por nombre en la fila (guardado en UserRole)
        # Usamos la columna oculta: guardamos job_id en item de col 0
        jid = item.data(Qt.ItemDataRole.UserRole)
        if jid is None:
            return
        self._abrir_detalle_job(jid)

    def _abrir_detalle_job(self, job_id: int) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()

    def on_show(self) -> None:
        self._cargar_mapas_analyzer()
        self._refrescar_cola()
