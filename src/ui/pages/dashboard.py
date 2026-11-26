"""Dashboard — centro de control con KPIs operativos, graficos y actividad."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database.db import get_session
from src.database.models import Evento, VideoJob
from src.database.models_dispatch import EventoInteligente, VisitaZona
from src.ui.context import AppContext
from src.ui.job_detail import JobDetailDialog
from src.ui.theme import C
from src.ui.widgets import (
    BarChart,
    Card,
    SectionTitle,
    StatCard,
)


def _fmt_horas(seg: float) -> str:
    if not seg:
        return "0h"
    h = int(seg // 3600)
    m = int((seg % 3600) // 60)
    return f"{h}h {m:02d}m" if h else f"{m} min"


def _fmt_dur(seg: float) -> str:
    s = int(max(0, seg))
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60}min"
    if s >= 60:
        return f"{s // 60}min {s % 60}s"
    return f"{s}s"


class DashboardPage(QWidget):
    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._dialogs: list[JobDetailDialog] = []
        self._build()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(10000)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(16)

        # Encabezado
        hdr = QHBoxLayout()
        col_t = QVBoxLayout()
        col_t.setSpacing(2)
        titulo = QLabel("CENTRO DE CONTROL")
        titulo.setObjectName("title")
        col_t.addWidget(titulo)
        self.lbl_sub = QLabel("Estado operativo del análisis de video minero")
        self.lbl_sub.setObjectName("dim")
        col_t.addWidget(self.lbl_sub)
        hdr.addLayout(col_t)
        hdr.addStretch(1)
        root.addLayout(hdr)

        # ── KPIs operativos ─────────────────────────────────────────────────
        grid = QGridLayout()
        grid.setSpacing(12)
        self.kpi_horas = StatCard("Material analizado", "0h", "video", C.ACCENT)
        self.kpi_ok = StatCard("Análisis completados", "0", "check", C.OK)
        self.kpi_visitas = StatCard("Visitas de maquinaria", "0", "map", C.INFO)
        self.kpi_equipos = StatCard("Equipos detectados", "0", "camera", C.ACCENT)
        self.kpi_estadia = StatCard("Estadía promedio", "—", "clock", C.MEDIUM)
        self.kpi_ocup = StatCard("Ocupación de zonas", "—", "play", C.HIGH)
        self.kpi_crit = StatCard("Eventos críticos/altos", "0", "alert", C.CRITICAL)
        self.kpi_zonas = StatCard("Zonas con actividad", "0", "map", C.INFO)

        for i, k in enumerate([
            self.kpi_horas, self.kpi_ok, self.kpi_visitas, self.kpi_equipos,
            self.kpi_estadia, self.kpi_ocup, self.kpi_crit, self.kpi_zonas,
        ]):
            grid.addWidget(k, i // 4, i % 4)
        root.addLayout(grid)

        # ── Gráficos + paneles laterales ────────────────────────────────────
        mid = QHBoxLayout()
        mid.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(12)

        c1 = Card()
        c1l = QVBoxLayout(c1)
        c1l.setContentsMargins(14, 12, 14, 12)
        c1l.addWidget(SectionTitle("Detecciones por tipo de maquinaria"))
        self.chart_maquinas = BarChart()
        c1l.addWidget(self.chart_maquinas, 1)
        left.addWidget(c1, 1)

        c2 = Card()
        c2l = QVBoxLayout(c2)
        c2l.setContentsMargins(14, 12, 14, 12)
        c2l.addWidget(SectionTitle("Eventos por criticidad"))
        self.chart_crit = BarChart()
        c2l.addWidget(self.chart_crit, 1)
        left.addWidget(c2, 1)

        c3 = Card()
        c3l = QVBoxLayout(c3)
        c3l.setContentsMargins(14, 12, 14, 12)
        c3l.addWidget(SectionTitle("Visitas por zona"))
        self.chart_zonas = BarChart()
        c3l.addWidget(self.chart_zonas, 1)
        left.addWidget(c3, 1)
        mid.addLayout(left, 3)

        right = QVBoxLayout()
        right.setSpacing(12)

        c4 = Card()
        c4l = QVBoxLayout(c4)
        c4l.setContentsMargins(14, 12, 14, 12)
        c4l.addWidget(SectionTitle("Últimos análisis"))
        self.lst_analisis = QListWidget()
        self.lst_analisis.setMaximumHeight(190)
        self.lst_analisis.itemDoubleClicked.connect(self._abrir_job)
        c4l.addWidget(self.lst_analisis)
        right.addWidget(c4)

        c5 = Card()
        c5l = QVBoxLayout(c5)
        c5l.setContentsMargins(14, 12, 14, 12)
        c5l.addWidget(SectionTitle("Eventos recientes"))
        self.lst_eventos = QListWidget()
        self.lst_eventos.itemDoubleClicked.connect(self._abrir_evento)
        c5l.addWidget(self.lst_eventos, 1)
        right.addWidget(c5, 1)
        mid.addLayout(right, 2)

        root.addLayout(mid, 1)

    # ── Datos ──────────────────────────────────────────────────────────────────
    def refresh(self) -> None:
        try:
            with get_session() as s:
                jobs = s.query(VideoJob).order_by(VideoJob.id.desc()).all()

                total = len(jobs)
                completados = sum(1 for j in jobs if j.estado == "completado")
                errores = sum(1 for j in jobs if j.estado == "error")
                en_proceso = sum(
                    1 for j in jobs
                    if j.estado in ("pendiente", "en_cola",
                                    "procesando", "generando_video")
                )

                # Material analizado (solo completados con duración)
                duraciones = [float(j.duracion_seg or 0) for j in jobs]
                horas_seg = sum(duraciones)

                # Visitas de maquinaria
                visitas = s.query(VisitaZona).all()
                n_visitas = len(visitas)
                est_days = [v.duracion_seg for v in visitas]
                estadia_prom = (sum(est_days) / len(est_days)) if est_days else 0
                seg_en_zona = sum(est_days)

                # Equipos distintos (por maquina_id real de visitas)
                equipos = {v.maquina_id for v in visitas if v.maquina_id}
                if not equipos:
                    equipos = {
                        r[0] for r in s.query(VisitaZona.tipo_maquina)
                        .distinct().all() if r[0]
                    } or {
                        r[0] for r in s.query(Evento.tipo_maquina)
                        .distinct().all() if r[0]
                    }

                # Ocupación global: tiempo-máquina / material analizado
                ocupacion = (seg_en_zona / horas_seg * 100) if horas_seg > 0 else 0

                # Zonas con actividad (jobs con nodo_id completados)
                zonas_con_act = {
                    j.nodo_id for j in jobs
                    if j.nodo_id and j.estado == "completado"
                }

                # Eventos inteligentes
                ev_int = s.query(EventoInteligente).all()
                n_criticos = sum(
                    1 for e in ev_int
                    if e.criticidad in ("CRITICO", "ALTO")
                )

                # Gráfico: detecciones por tipo
                from sqlalchemy import func
                rows_maq = (
                    s.query(Evento.tipo_maquina, func.count(Evento.id))
                    .group_by(Evento.tipo_maquina)
                    .order_by(func.count(Evento.id).desc())
                    .limit(8).all()
                )
                series_maq = [
                    (r[0] or "?", int(r[1]), C.ACCENT) for r in rows_maq
                ] or [("Sin datos", 0, C.ACCENT)]
                self.chart_maquinas.set_data(series_maq)

                # Gráfico: criticidad
                rows_crit = (
                    s.query(EventoInteligente.criticidad,
                            func.count(EventoInteligente.id))
                    .group_by(EventoInteligente.criticidad).all()
                )
                colores = {"CRITICO": C.CRITICAL, "ALTO": C.HIGH,
                           "MEDIO": C.MEDIUM, "INFORMATIVO": C.INFO}
                series_crit = [
                    (r[0].lower(), int(r[1]),
                     colores.get(r[0], C.MUTED)) for r in rows_crit
                ] or [("sin datos", 0, C.MUTED)]
                self.chart_crit.set_data(series_crit)

                # Gráfico: visitas por zona (nombre de zona)
                from src.database.models_topology import TopologiaNodo
                nodos = {n.id: n.nombre for n in s.query(TopologiaNodo).all()}
                # Contar visitas por nodo vía job
                job_nodo = {j.id: j.nodo_id for j in jobs if j.nodo_id}
                cnt_zona: dict[str, int] = {}
                for v in visitas:
                    nid = job_nodo.get(v.job_id)
                    if nid:
                        zn = nodos.get(nid, f"Zona {nid}")
                        cnt_zona[zn] = cnt_zona.get(zn, 0) + 1
                series_zonas = [
                    (zn, c, C.INFO) for zn, c in
                    sorted(cnt_zona.items(), key=lambda x: -x[1])[:8]
                ] or [("Sin datos", 0, C.INFO)]
                self.chart_zonas.set_data(series_zonas)

                # Listas recientes
                self.lst_analisis.clear()
                estado_colores = {
                    "completado": C.OK, "procesando": C.ACCENT,
                    "generando_video": C.INFO, "pendiente": C.MUTED,
                    "en_cola": C.INFO, "error": C.CRITICAL,
                    "cancelado": C.MEDIUM,
                }
                for j in jobs[:7]:
                    item = QListWidgetItem(
                        f"{j.nombre_original}   ·   {_fmt_horas(j.duracion_seg or 0)}"
                    )
                    item.setData(Qt.ItemDataRole.UserRole, j.id)
                    item.setForeground(
                        QColor(estado_colores.get(j.estado, C.MUTED)))
                    self.lst_analisis.addItem(item)

                self.lst_eventos.clear()
                crit_colores = {
                    "CRITICO": C.CRITICAL, "ALTO": C.HIGH,
                    "MEDIO": C.MEDIUM, "INFORMATIVO": C.INFO,
                }
                evs_rec = (
                    s.query(EventoInteligente)
                    .order_by(EventoInteligente.id.desc()).limit(9).all()
                )
                for e in evs_rec:
                    item = QListWidgetItem(
                        f"[{e.criticidad}] {e.titulo}"
                        + (f"  ({e.timestamp_txt})" if e.timestamp_txt else "")
                    )
                    item.setData(Qt.ItemDataRole.UserRole, e.job_id)
                    item.setForeground(
                        QColor(crit_colores.get(e.criticidad, C.MUTED)))
                    self.lst_eventos.addItem(item)

        except Exception as e:
            print(f"[DASHBOARD] Error refrescando: {e}")
            return

        self.kpi_horas.set_value(_fmt_horas(horas_seg))
        self.kpi_ok.set_value(f"{completados}/{total}")
        self.kpi_visitas.set_value(str(n_visitas))
        self.kpi_equipos.set_value(str(len(equipos)))
        self.kpi_estadia.set_value(_fmt_dur(estadia_prom) if est_days else "—")
        self.kpi_ocup.set_value(f"{ocupacion:.0f}%")
        self.kpi_crit.set_value(str(n_criticos))
        self.kpi_zonas.set_value(str(len(zonas_con_act)))
        self.lbl_sub.setText(
            f"{total} análisis · {completados} completados · "
            f"{errores} con error · {en_proceso} en proceso"
        )

    # ── Interacción ────────────────────────────────────────────────────────────
    def _abrir_job(self, item: QListWidgetItem) -> None:
        jid = item.data(Qt.ItemDataRole.UserRole)
        if jid is None:
            return
        dlg = JobDetailDialog(jid, self.ctx, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.closed.connect(
            lambda _i, d=dlg: self._dialogs.remove(d)
            if d in self._dialogs else None)
        self._dialogs.append(dlg)
        dlg.show()

    def _abrir_evento(self, item: QListWidgetItem) -> None:
        jid = item.data(Qt.ItemDataRole.UserRole)
        if jid is None:
            return
        ts = None
        try:
            texto = item.text()
            if "(" in texto and ")" in texto:
                ts_txt = texto.split("(")[-1].rstrip(")")
                h, m, s = ts_txt.split(":")
                ts = int(h) * 3600 + int(m) * 60 + int(s)
        except Exception:
            ts = None
        dlg = JobDetailDialog(jid, self.ctx, self, seek_seconds=ts)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()

    def on_show(self) -> None:
        self.refresh()
