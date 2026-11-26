"""Reportes — por video, por nodo y por periodo, con exportación PDF."""
from __future__ import annotations

import os
import subprocess
import sys

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database.db import RepositorioDispatch, get_session
from src.database.models import VideoJob
from src.database.models_topology import TopologiaNodo
from src.ui.context import AppContext
from src.ui.theme import C
from src.ui.widgets import Card, SectionTitle, icon_button


class ReportsPage(QWidget):
    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        t = QLabel("REPORTES")
        t.setObjectName("title")
        root.addWidget(t)
        s = QLabel("Genera y consulta reportes de análisis por video, zona o periodo")
        s.setObjectName("dim")
        root.addWidget(s)

        row = QHBoxLayout()
        row.setSpacing(14)

        # ── Por video ────────────────────────────────────────────────────────
        c1 = Card()
        c1l = QVBoxLayout(c1)
        c1l.setContentsMargins(14, 12, 14, 12)
        c1l.setSpacing(8)
        c1l.addWidget(SectionTitle("Por video"))
        self.cmb_video = QComboBox()
        self.cmb_video.setMinimumWidth(260)
        c1l.addWidget(self.cmb_video)
        b1 = QPushButton("Generar PDF")
        b1.setObjectName("primary")
        b1.clicked.connect(self._gen_video)
        c1l.addWidget(b1)
        row.addWidget(c1)

        # ── Por zona ─────────────────────────────────────────────────────────
        c2 = Card()
        c2l = QVBoxLayout(c2)
        c2l.setContentsMargins(14, 12, 14, 12)
        c2l.setSpacing(8)
        c2l.addWidget(SectionTitle("Por zona"))
        self.cmb_nodo = QComboBox()
        self.cmb_nodo.setMinimumWidth(260)
        c2l.addWidget(self.cmb_nodo)
        b2 = QPushButton("Generar PDF")
        b2.clicked.connect(self._gen_nodo)
        c2l.addWidget(b2)
        row.addWidget(c2)

        # ── Por periodo ──────────────────────────────────────────────────────
        c3 = Card()
        c3l = QVBoxLayout(c3)
        c3l.setContentsMargins(14, 12, 14, 12)
        c3l.setSpacing(8)
        c3l.addWidget(SectionTitle("Por periodo"))
        d1 = QHBoxLayout()
        d1.addWidget(QLabel("Desde:"))
        self.dt_desde = QDateEdit()
        self.dt_desde.setCalendarPopup(True)
        self.dt_desde.setDate(self.dt_desde.date().addDays(-7))
        d1.addWidget(self.dt_desde)
        d1.addWidget(QLabel("Hasta:"))
        self.dt_hasta = QDateEdit()
        self.dt_hasta.setCalendarPopup(True)
        d1.addWidget(self.dt_hasta)
        c3l.addLayout(d1)
        b3 = QPushButton("Generar PDF consolidado")
        b3.clicked.connect(self._gen_periodo)
        c3l.addWidget(b3)
        row.addWidget(c3)

        # ── Por mapa (reporte topológico consolidado) ────────────────────────
        c4 = Card()
        c4l = QVBoxLayout(c4)
        c4l.setContentsMargins(14, 12, 14, 12)
        c4l.setSpacing(8)
        c4l.addWidget(SectionTitle("Mapa topológico"))
        self.cmb_mapa = QComboBox()
        self.cmb_mapa.setMinimumWidth(220)
        c4l.addWidget(self.cmb_mapa)
        b4 = QPushButton("Generar reporte único")
        b4.setObjectName("primary")
        b4.clicked.connect(self._gen_mapa)
        c4l.addWidget(b4)
        hint = QLabel("Un solo PDF con todas las zonas, videos,\n"
                      "eventos y conexiones del mapa.")
        hint.setObjectName("faint")
        hint.setWordWrap(True)
        c4l.addWidget(hint)
        row.addWidget(c4)

        row.addStretch(1)
        root.addLayout(row)

        # ── Historial de reportes generados ──────────────────────────────────
        c4 = Card()
        c4l = QVBoxLayout(c4)
        c4l.setContentsMargins(14, 12, 14, 12)
        c4l.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(SectionTitle("Reportes generados"))
        top.addStretch(1)
        b_ref = QPushButton("Actualizar")
        b_ref.setObjectName("ghost")
        b_ref.clicked.connect(self._cargar_reportes)
        top.addWidget(b_ref)
        c4l.addLayout(top)

        self.tab = QTableWidget(0, 5)
        self.tab.setHorizontalHeaderLabels(["Título", "Tipo", "Fecha", "Archivo", "Acciones"])
        self.tab.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tab.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tab.setColumnWidth(4, 160)
        self.tab.verticalHeader().setVisible(False)
        self.tab.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        c4l.addWidget(self.tab, 1)
        root.addWidget(c4, 1)

        self._cargar_listas()

    # ── Listas ────────────────────────────────────────────────────────────────
    def _cargar_listas(self) -> None:
        try:
            with get_session() as s:
                jobs = [
                    (j.id, j.nombre_original)
                    for j in s.query(VideoJob)
                    .filter(VideoJob.estado == "completado").all()
                ]
                nodos = [
                    (n.id, n.nombre)
                    for n in s.query(TopologiaNodo).order_by(TopologiaNodo.nombre).all()
                ]
                from src.database.models_topology import TopologiaMapa
                mapas = [
                    (m.id, m.nombre)
                    for m in s.query(TopologiaMapa)
                    .filter(TopologiaMapa.activo == True)  # noqa: E712
                    .order_by(TopologiaMapa.nombre).all()
                ]
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudieron cargar datos:\n{e}")
            return

        self.cmb_video.clear()
        for jid, nombre in jobs:
            self.cmb_video.addItem(nombre, jid)

        self.cmb_nodo.clear()
        for nid, nombre in nodos:
            self.cmb_nodo.addItem(nombre, nid)

        self.cmb_mapa.clear()
        for mid, nombre in mapas:
            self.cmb_mapa.addItem(nombre, mid)

        self._cargar_reportes()

    def _cargar_reportes(self) -> None:
        try:
            with get_session() as s:
                reps = RepositorioDispatch(s).listar_reportes()
                datos = [
                    (r.id, r.titulo, r.tipo, r.creado_en[:16],
                     os.path.basename(r.ruta_archivo or "—"), r.ruta_archivo)
                    for r in reps
                ]
        except Exception:
            datos = []
        self.tab.setRowCount(len(datos))
        for i, (rid, titulo, tipo, fecha, arch, ruta) in enumerate(datos):
            for j, v in enumerate([titulo, tipo, fecha, arch]):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setData(Qt.ItemDataRole.UserRole, rid)
                self.tab.setItem(i, j, item)
            aw = QWidget()
            al = QHBoxLayout(aw)
            al.setContentsMargins(4, 2, 4, 2)
            al.setSpacing(6)
            b = icon_button("report", "Abrir reporte")
            b.clicked.connect(lambda _c, r=ruta: self._abrir(r))
            al.addWidget(b)
            bd = icon_button("trash", "Eliminar reporte")
            bd.clicked.connect(lambda _c, r=rid: self._eliminar(r))
            al.addWidget(bd)
            self.tab.setCellWidget(i, 4, aw)

    def _eliminar(self, reporte_id: int) -> None:
        r = QMessageBox.question(
            self, "Eliminar reporte",
            "Se eliminará el registro y el archivo PDF/Excel asociado.\n¿Continuar?",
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

    # ── Generación ─────────────────────────────────────────────────────────────
    def _gen_video(self) -> None:
        jid = self.cmb_video.currentData()
        if not jid:
            QMessageBox.information(self, "Aviso", "Selecciona un video completado.")
            return
        self._generar(lambda: self.ctx.gestor.generar_reporte_pdf_job(jid))

    def _gen_nodo(self) -> None:
        nid = self.cmb_nodo.currentData()
        if not nid:
            return
        # Generar un PDF consolidado con los jobs del nodo
        self._generar(lambda: self._gen_nodo_pdf(nid))

    def _gen_periodo(self) -> None:
        desde = self.dt_desde.date().toString("yyyy-MM-dd")
        hasta = self.dt_hasta.date().toString("yyyy-MM-dd")
        self._generar(lambda: self._gen_periodo_pdf(desde, hasta))

    def _gen_mapa(self) -> None:
        mid = self.cmb_mapa.currentData()
        if not mid:
            QMessageBox.information(self, "Aviso", "Selecciona un mapa.")
            return
        try:
            from src.reports.topologico import generar_reporte_mapa
            res = generar_reporte_mapa(mid, self.ctx.config.reports_dir
                                       if getattr(self.ctx, "config", None) else None)
            QMessageBox.information(
                self, "Reporte generado",
                f"PDF consolidado creado en:\n{res['ruta']}\n\n"
                "Puedes abrirlo desde la tabla inferior."
            )
            self._cargar_reportes()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error generando reporte:\n{e}")

    def _generar(self, fn) -> None:
        try:
            res = fn()
            if res and res.get("ruta"):
                QMessageBox.information(
                    self, "Reporte generado",
                    f"PDF creado en:\n{res['ruta']}\n\n"
                    "Puedes abrirlo desde la tabla inferior."
                )
                self._cargar_reportes()
            else:
                QMessageBox.warning(self, "Error", "No se pudo generar el reporte.")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Error generando reporte:\n{e}")

    def _gen_nodo_pdf(self, nodo_id: int) -> dict | None:
        """Genera un PDF por cada job del nodo y devuelve el primero."""
        from src.database.models_topology import TopologiaNodo
        with get_session() as s:
            nodo = s.get(TopologiaNodo, nodo_id)
            jobs = [
                j.id for j in s.query(VideoJob).filter(
                    VideoJob.nodo_id == nodo_id,
                    VideoJob.estado == "completado",
                ).all()
            ]
            nodo_nombre = nodo.nombre if nodo else str(nodo_id)
        if not jobs:
            raise ValueError("La zona no tiene videos analizados completados.")
        primer = None
        for jid in jobs:
            res = self.ctx.gestor.generar_reporte_pdf_job(jid)
            if primer is None:
                primer = res
        # Renombrar título del reporte de nodo en DB
        with get_session() as s:
            repo = RepositorioDispatch(s)
            reps = repo.listar_reportes()
            for r in reps:
                if r.job_id in jobs and r.tipo == "video":
                    r.tipo = "nodo"
                    r.titulo = f"Reporte zona {nodo_nombre}"
        return primer

    def _gen_periodo_pdf(self, desde: str, hasta: str) -> dict | None:
        """Genera PDFs de los jobs del periodo; devuelve resumen."""
        with get_session() as s:
            jobs = [
                j.id for j in s.query(VideoJob).filter(
                    VideoJob.estado == "completado",
                    VideoJob.creado_en >= desde,
                    VideoJob.creado_en <= hasta + "T23:59:59",
                ).all()
            ]
        if not jobs:
            raise ValueError("No hay análisis completados en el periodo.")
        n = 0
        for jid in jobs:
            self.ctx.gestor.generar_reporte_pdf_job(jid)
            n += 1
        return {"ruta": f"{n} reportes generados (ver tabla)", "job_id": None}

    @staticmethod
    def _abrir(ruta: str | None) -> None:
        if not ruta or not os.path.exists(ruta):
            QMessageBox.information(None, "Aviso", "El archivo ya no existe.")
            return
        try:
            if sys.platform == "win32":
                os.startfile(ruta)  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", ruta])
        except Exception as e:
            QMessageBox.warning(None, "Error", f"No se pudo abrir:\n{e}")

    def on_show(self) -> None:
        self._cargar_listas()
