"""Eventos inteligentes — tarjetas por criticidad y salto a timestamp."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.database.db import get_session
from src.database.models_dispatch import EventoInteligente
from src.database.models_topology import TopologiaNodo
from src.ui.context import AppContext
from src.ui.job_detail import JobDetailDialog
from src.ui.theme import C
from src.ui.widgets import Badge, IconWidget

CRIT_COLORES = {
    "CRITICO": C.CRITICAL, "ALTO": C.HIGH,
    "MEDIO": C.MEDIUM, "INFORMATIVO": C.INFO,
}
CRIT_ORDEN = {"CRITICO": 0, "ALTO": 1, "MEDIO": 2, "INFORMATIVO": 3}

TIPO_ICONOS = {
    "INACTIVIDAD": "clock",
    "CONGESTION": "events",
    "DEMORA": "clock",
    "MOVIMIENTO": "play",
    "ANOMALIA": "alert",
}
TIPO_COLORES = {
    "INACTIVIDAD": C.MEDIUM,
    "CONGESTION": C.HIGH,
    "DEMORA": C.MEDIUM,
    "MOVIMIENTO": C.INFO,
    "ANOMALIA": C.CRITICAL,
}


class CritSummary(QPushButton):
    """Tarjeta-resumen de criticidad; clic filtra la lista."""

    def __init__(self, nivel: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self.nivel = nivel
        self.color = color
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._build()
        self._aplicar_estilo()

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        top = QHBoxLayout()
        ic = IconWidget("alert", 16, self.color)
        ic.setObjectName("crit_icon")
        top.addWidget(ic)
        top.addStretch(1)
        self.lbl_nivel = QLabel(self.nivel)
        self.lbl_nivel.setObjectName("crit_nivel")
        top.addWidget(self.lbl_nivel)
        lay.addLayout(top)
        self.lbl_count = QLabel("0")
        self.lbl_count.setObjectName("crit_count")
        lay.addWidget(self.lbl_count)

    def _aplicar_estilo(self) -> None:
        a = self.color
        self.setStyleSheet(
            f"QPushButton {{ background-color: {C.PANEL};"
            f" border: 1px solid {C.BORDER}; border-left: 3px solid {a};"
            f" border-radius: 8px; text-align: left; }}"
            f"QPushButton:hover {{ background-color: {C.PANEL_HOVER}; }}"
            f"QPushButton:checked {{ background-color: {C.PANEL_ALT};"
            f" border: 1px solid {a}; border-left: 3px solid {a}; }}"
            f"#crit_nivel {{ color: {a}; font-size: 10px; font-weight: 800;"
            f" letter-spacing: 1px; }}"
            f"#crit_count {{ color: {C.TEXT}; font-size: 22px; font-weight: 700; }}"
        )

    def set_count(self, n: int) -> None:
        self.lbl_count.setText(str(n))


class EventCard(QFrame):
    """Tarjeta de un evento inteligente."""

    abrir = Signal(int, float)   # job_id, ts_inicio

    def __init__(self, d: dict, parent=None) -> None:
        super().__init__(parent)
        self.d = d
        self._build()

    def _build(self) -> None:
        d = self.d
        color = CRIT_COLORES.get(d["criticidad"], C.MUTED)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame {{ background-color: {C.PANEL};"
            f" border: 1px solid {C.BORDER};"
            f" border-left: 4px solid {color}; border-radius: 8px; }}"
            f"QFrame:hover {{ background-color: {C.PANEL_HOVER}; }}"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 12, 10)
        lay.setSpacing(14)

        # Icono del tipo de evento
        tipo = d.get("tipo") or "ANOMALIA"
        ic_color = TIPO_COLORES.get(tipo, C.MUTED)
        ic = IconWidget(TIPO_ICONOS.get(tipo, "info"), 22, ic_color)
        lay.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)

        # Cuerpo
        body = QVBoxLayout()
        body.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(8)
        titulo = QLabel(d.get("titulo") or "Evento")
        titulo.setStyleSheet(
            f"color: {C.TEXT}; font-size: 13px; font-weight: 700;")
        titulo.setWordWrap(True)
        top.addWidget(titulo, 1)
        badge = Badge(d["criticidad"], color)
        badge.setFixedWidth(96)
        top.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        body.addLayout(top)

        if d.get("descripcion"):
            desc = QLabel(d["descripcion"])
            desc.setObjectName("dim")
            desc.setWordWrap(True)
            desc.setStyleSheet("font-size: 11px;")
            body.addWidget(desc)

        meta = QHBoxLayout()
        meta.setSpacing(10)
        for txt, icn in (
            (d.get("maquina") or "—", "camera"),
            (d.get("nodo") or "—", "map"),
            (d.get("video") or "—", "video"),
        ):
            row = QHBoxLayout()
            row.setSpacing(4)
            row.addWidget(IconWidget(icn, 12, C.TEXT_FAINT))
            lbl = QLabel(txt)
            lbl.setObjectName("dim")
            lbl.setStyleSheet("font-size: 11px;")
            row.addWidget(lbl)
            meta.addLayout(row)
        meta.addStretch(1)
        body.addLayout(meta)

        # Tiempos
        times = QHBoxLayout()
        times.setSpacing(14)
        for label, val in (
            ("INICIO", d.get("ini") or "—"),
            ("FIN", d.get("fin") or "—"),
            ("DURACIÓN", d.get("dur") or "—"),
        ):
            col = QVBoxLayout()
            col.setSpacing(0)
            l1 = QLabel(label)
            l1.setObjectName("subtitle")
            l1.setStyleSheet("font-size: 8px;")
            l2 = QLabel(val)
            l2.setStyleSheet(f"font-family: Consolas; color: {C.TEXT_DIM};"
                             " font-size: 11px; font-weight: 600;")
            col.addWidget(l1)
            col.addWidget(l2)
            times.addLayout(col)
        times.addStretch(1)

        b_ver = QPushButton("▶  Ver en video")
        b_ver.setObjectName("primary")
        b_ver.setFixedHeight(26)
        b_ver.setCursor(Qt.CursorShape.PointingHandCursor)
        b_ver.clicked.connect(
            lambda _=False: self.abrir.emit(d["job_id"], d["ts"] or 0.0))
        times.addWidget(b_ver)
        body.addLayout(times)

        lay.addLayout(body, 1)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.abrir.emit(self.d["job_id"], self.d["ts"] or 0.0)
        super().mouseDoubleClickEvent(e)


class EventsPage(QWidget):
    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._dialogs: list[JobDetailDialog] = []
        self._cards: list[EventCard] = []
        self._build()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(8000)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        t = QLabel("EVENTOS INTELIGENTES")
        t.setObjectName("title")
        root.addWidget(t)
        s = QLabel(
            "Eventos operacionales detectados por la IA. "
            "Clic en un evento para abrir el video en el instante exacto."
        )
        s.setObjectName("dim")
        root.addWidget(s)

        # ── Resumen por criticidad (clic = filtro) ──────────────────────────
        self.summary_cards: dict[str, CritSummary] = {}
        sum_row = QHBoxLayout()
        sum_row.setSpacing(10)
        for nivel in ("CRITICO", "ALTO", "MEDIO", "INFORMATIVO"):
            card = CritSummary(nivel, CRIT_COLORES[nivel])
            card.toggled.connect(self._al_toggle_crit)
            self.summary_cards[nivel] = card
            sum_row.addWidget(card, 1)
        root.addLayout(sum_row)

        # ── Filtros ─────────────────────────────────────────────────────────
        fbar = QHBoxLayout()
        fbar.addWidget(QLabel("Tipo:"))
        self.cmb_tipo = QComboBox()
        self.cmb_tipo.addItems(["Todos", "INACTIVIDAD", "CONGESTION", "DEMORA",
                                "MOVIMIENTO", "ANOMALIA"])
        self.cmb_tipo.currentTextChanged.connect(self.refresh)
        fbar.addWidget(self.cmb_tipo)

        fbar.addWidget(QLabel("  Buscar:"))
        self.ed_buscar = QLineEdit()
        self.ed_buscar.setPlaceholderText("título, video, zona, maquinaria…")
        self.ed_buscar.setClearButtonEnabled(True)
        self.ed_buscar.textChanged.connect(self._aplicar_filtro_texto)
        fbar.addWidget(self.ed_buscar, 1)

        fbar.addStretch(1)
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("dim")
        fbar.addWidget(self.lbl_count)
        b_ref = QPushButton("Actualizar")
        b_ref.setObjectName("ghost")
        b_ref.clicked.connect(self.refresh)
        fbar.addWidget(b_ref)
        root.addLayout(fbar)

        # ── Lista de eventos ────────────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.container = QWidget()
        self.col = QVBoxLayout(self.container)
        self.col.setContentsMargins(0, 0, 6, 0)
        self.col.setSpacing(8)
        self.col.addStretch(1)
        scroll.setWidget(self.container)
        root.addWidget(scroll, 1)

    # ── Datos ──────────────────────────────────────────────────────────────────
    def _cargar_datos(self) -> tuple[list[dict], dict[str, int]]:
        try:
            with get_session() as s:
                evs = (s.query(EventoInteligente)
                      .order_by(EventoInteligente.ts_inicio.asc())
                      .limit(2000).all())
                nodos = {n.id: n.nombre for n in s.query(TopologiaNodo).all()}
                from src.database.models import VideoJob
                jobs = {j.id: j.nombre_original
                        for j in s.query(VideoJob).all()}

                datos = [
                    {
                        "id": e.id, "criticidad": e.criticidad,
                        "titulo": e.titulo, "descripcion": e.descripcion,
                        "tipo": e.tipo, "maquina": e.maquina,
                        "nodo_id": e.nodo_id, "job_id": e.job_id,
                        "ini": e.timestamp_txt or self._fmt(e.ts_inicio),
                        "fin": self._fmt(e.ts_fin) if e.ts_fin else "—",
                        "dur": f"{e.duracion_seg:.0f}s" if e.duracion_seg else "—",
                        "ts": e.ts_inicio,
                        "nodo": nodos.get(e.nodo_id, "—") if e.nodo_id else "—",
                        "video": jobs.get(e.job_id, f"#{e.job_id}"),
                    }
                    for e in evs
                ]
                conteos = {n: 0 for n in CRIT_COLORES}
                for d in datos:
                    conteos[d["criticidad"]] = conteos.get(d["criticidad"], 0) + 1
                return datos, conteos
        except Exception as e:
            print(f"[EVENTOS] Error cargando: {e}")
            return [], {n: 0 for n in CRIT_COLORES}

    def refresh(self) -> None:
        datos, conteos = self._cargar_datos()
        for nivel, card in self.summary_cards.items():
            card.blockSignals(True)
            card.set_count(conteos.get(nivel, 0))
            card.setChecked(self._crit_filtro() == nivel)
            card.blockSignals(False)
        self._datos = datos
        self._aplicar_filtro_texto()

    def _crit_filtro(self) -> str | None:
        for nivel, card in self.summary_cards.items():
            if card.isChecked():
                return nivel
        return None

    def _al_toggle_crit(self, _checked: bool) -> None:
        # Un solo filtro activo: al activar uno se desmarcan los demás
        sender = self.sender()
        if isinstance(sender, CritSummary) and sender.isChecked():
            for card in self.summary_cards.values():
                if card is not sender:
                    card.blockSignals(True)
                    card.setChecked(False)
                    card.blockSignals(False)
        self.refresh()

    def _aplicar_filtro_texto(self, *_a) -> None:
        crit = self._crit_filtro()
        tipo = self.cmb_tipo.currentText()
        texto = self.ed_buscar.text().strip().lower()

        visibles = []
        for d in getattr(self, "_datos", []):
            if crit and d["criticidad"] != crit:
                continue
            if tipo != "Todos" and d.get("tipo") != tipo:
                continue
            if texto:
                blob = " ".join(str(d.get(k) or "") for k in
                                ("titulo", "descripcion", "video", "nodo",
                                 "maquina", "tipo")).lower()
                if texto not in blob:
                    continue
            visibles.append(d)

        # Más críticos primero; dentro del mismo nivel, más reciente primero
        visibles.sort(key=lambda d: (
            CRIT_ORDEN.get(d["criticidad"], 9),
            -(d.get("ts") or 0.0),
        ))

        # Reconstruir tarjetas
        for card in self._cards:
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()
        while self.col.count() > 1:  # conservar el stretch final
            item = self.col.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not visibles:
            vacio = QLabel("No hay eventos con los filtros actuales.")
            vacio.setObjectName("dim")
            vacio.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.col.insertWidget(0, vacio)
        else:
            for d in visibles[:300]:
                card = EventCard(d)
                card.abrir.connect(self._abrir_en_video)
                self._cards.append(card)
                self.col.insertWidget(self.col.count() - 1, card)

        self.lbl_count.setText(f"{len(visibles)} eventos")

    @staticmethod
    def _fmt(seg: float | None) -> str:
        if seg is None:
            return "—"
        s = int(max(0, seg))
        return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

    def _abrir_en_video(self, job_id: int, ts: float) -> None:
        dlg = JobDetailDialog(job_id, self.ctx, self, seek_seconds=ts)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs.append(dlg)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _backfill_eventos(self) -> None:
        """Genera eventos inteligentes para jobs completados que no tengan."""
        try:
            from src.database.models import VideoJob
            from src.database.models_dispatch import VisitaZona
            from src.pipeline.despacho import generar_visitas_job
            from src.pipeline.eventos_inteligentes import generar_eventos_inteligentes
            with get_session() as s:
                jobs = [
                    (j.id, j.fps_video or 30.0)
                    for j in s.query(VideoJob)
                    .filter(VideoJob.estado == "completado").all()
                ]
                con_ev = {
                    r[0] for r in s.query(EventoInteligente.job_id)
                    .distinct().all()
                }
                con_vis = {
                    r[0] for r in s.query(VisitaZona.job_id).distinct().all()
                }
            for jid, fps in jobs:
                if jid not in con_ev:
                    generar_eventos_inteligentes(jid, fps=fps)
                if jid not in con_vis:
                    generar_visitas_job(jid)
        except Exception as e:
            print(f"[EVENTOS] Backfill falló: {e}")

    def on_show(self) -> None:
        if not getattr(self, "_backfilled", False):
            self._backfilled = True
            self._backfill_eventos()
        self.refresh()
