"""
Mapa topológico — editor GIS de nodos y conexiones sobre plano de mina.

QGraphicsView + QGraphicsScene:
  - Fondo: imagen del plano (cargar/cambiar).
  - Zoom con rueda, pan con drag medio o espacio.
  - Crear/mover/seleccionar/eliminar nodos (cámaras virtuales de video).
  - Crear/eliminar conexiones (rutas entre ubicaciones).
  - Panel lateral con propiedades del nodo y sus videos asociados.
  - Persistencia en SQLite vía RepositorioTopologia.
"""
from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.database.db import get_session, migrate
from src.database.db_topology import RepositorioTopologia
from src.ui.context import AppContext
from src.ui.theme import C
from src.ui.widgets import Card, SectionTitle, estado_badge

TIPOS_ZONA = {
    "CARGUIO":      "#5EEAD4",
    "BOTADERO":     "#8A93A3",
    "CHANCADORA":   "#4D9FFF",
    "INTERSECCION": "#FFC53D",
    "TALLER":       "#3DDC84",
    "PLANTA":       "#B48CFF",
    "OTRA":         "#6B7480",
}

MODO_SELECCION = "seleccion"
MODO_NODO = "nodo"
MODO_CONEXION = "conexion"
MODO_ELIMINAR = "eliminar"


# ── Items del grafo ────────────────────────────────────────────────────────────

class NodoItem(QGraphicsEllipseItem):
    """Nodo del mapa: zona de grabación con videos asociados."""

    def __init__(self, data: dict[str, Any], parent=None) -> None:
        radio = self.radio = float(data.get("radio", 44) or 44)
        super().__init__(-radio, -radio, radio * 2, radio * 2, parent)
        self.data = data
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(10)
        self._aplicar_estilo()

        # Etiqueta con código/nombre
        nombre = data.get("nombre", "?")
        self.label = QGraphicsSimpleTextItem(nombre[:20], self)
        f = QFont("Segoe UI", 10)
        f.setBold(True)
        self.label.setFont(f)
        self.label.setBrush(QBrush(QColor(C.TEXT)))
        br = self.label.boundingRect()
        self.label.setPos(-br.width() / 2, radio + 6)

    def set_radio(self, radio: float) -> None:
        """Cambia el tamaño (radio) del nodo y reajusta su etiqueta."""
        radio = max(12.0, min(300.0, float(radio)))
        self.radio = radio
        self.setRect(-radio, -radio, radio * 2, radio * 2)
        self.label.setPos(-self.label.boundingRect().width() / 2, radio + 6)

    def _aplicar_estilo(self) -> None:
        tipo = self.data.get("tipo", "OTRA")
        color = QColor(TIPOS_ZONA.get(tipo, C.MUTED))
        pen = QPen(color, 3)
        self.setPen(pen)
        brush = QBrush(QColor(color.red(), color.green(), color.blue(), 60))
        self.setBrush(brush)

    def itemChange(self, change, value):  # noqa: N802
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            # Mantener etiqueta centrada bajo el nodo
            self.label.setPos(-self.label.boundingRect().width() / 2,
                              self.rect().height() / 2 + 6)
            p = self.pos()
            self.data["x"] = p.x()
            self.data["y"] = p.y()
            # Notificar a la escena para redibujar aristas
            scene = self.scene()
            if scene is not None and hasattr(scene, "nodo_movido"):
                scene.nodo_movido(self)
        return super().itemChange(change, value)


class AristaItem(QGraphicsLineItem):
    """Conexion/ruta entre dos nodos."""

    def __init__(self, origen: NodoItem, destino: NodoItem, data: dict | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.origen = origen
        self.destino = destino
        self.data = data or {}
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(5)
        self.setPen(QPen(QColor(C.BORDER_STRONG), 2, Qt.PenStyle.DashLine))
        self.actualizar()

    def actualizar(self) -> None:
        self.setLine(
            self.origen.pos().x(), self.origen.pos().y(),
            self.destino.pos().x(), self.destino.pos().y(),
        )

    def paint(self, painter, option, widget=None) -> None:  # noqa: N802
        # Flecha simple al final
        super().paint(painter, option, widget)
        p1 = QPointF(self.line().x1(), self.line().y1())
        p2 = QPointF(self.line().x2(), self.line().y2())
        import math
        ang = math.atan2(p2.y() - p1.y(), p2.x() - p1.x())
        size = 9.0
        p_a = QPointF(p2.x() - size * math.cos(ang - 0.4),
                      p2.y() - size * math.sin(ang - 0.4))
        p_b = QPointF(p2.x() - size * math.cos(ang + 0.4),
                      p2.y() - size * math.sin(ang + 0.4))
        painter.setPen(QPen(QColor(C.BORDER_STRONG), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath(p2)
        path.lineTo(p_a)
        path.moveTo(p2)
        path.lineTo(p_b)
        painter.drawPath(path)


class TopoScene(QGraphicsScene):
    """Escena del editor: fondo + nodos + aristas."""

    nodo_clicked = Signal(object)   # NodoItem
    nodo_creado = Signal(object)
    arista_creada = Signal(object)
    seleccion_cambiada = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBackgroundBrush(QBrush(QColor(C.BG)))
        self.nodos: dict[int, NodoItem] = {}       # scene key -> item
        self.aristas: list[AristaItem] = []
        self._temp_counter = -1
        self._fondo_item: QGraphicsPixmapItem | None = None
        self._conexion_desde: NodoItem | None = None
        self._modo = MODO_SELECCION
        self._pendiente_nodo_pos: QPointF | None = None

    # ── Modos ──────────────────────────────────────────────────────────────────
    def set_modo(self, modo: str) -> None:
        self._modo = modo
        self._conexion_desde = None

    # ── Fondo ──────────────────────────────────────────────────────────────────
    def set_fondo(self, ruta: str) -> None:
        if self._fondo_item:
            self.removeItem(self._fondo_item)
            self._fondo_item = None
        if ruta and os.path.exists(ruta):
            pm = QPixmap(ruta)
            if not pm.isNull():
                self._fondo_item = self.addPixmap(pm)
                self._fondo_item.setZValue(-1000)
                self.setSceneRect(QRectF(pm.rect()))
                # Centrar vista
                return
        self.setSceneRect(QRectF(-2000, -2000, 4000, 4000))

    # ── Nodos ──────────────────────────────────────────────────────────────────
    def nuevo_nodo(self, x: float, y: float, nombre: str = "Nueva zona",
                   tipo: str = "CARGUIO") -> NodoItem:
        self._temp_counter -= 1
        data = {
            "id": self._temp_counter,   # id temporal negativo hasta guardar
            "nombre": nombre,
            "tipo": tipo,
            "x": x, "y": y,
            "radio": 44,
            "videos": [],
            "camaras": [],
        }
        item = NodoItem(data)
        item.setPos(x, y)
        self.addItem(item)
        self.nodos[id(item)] = item
        self.nodo_creado.emit(item)
        return item

    def importar_nodo(self, data: dict[str, Any]) -> NodoItem:
        item = NodoItem(data)
        item.setPos(float(data.get("x", 0)), float(data.get("y", 0)))
        self.addItem(item)
        self.nodos[id(item)] = item
        return item

    def nodo_por_db_id(self, db_id: int) -> NodoItem | None:
        for it in self.nodos.values():
            if it.data.get("id") == db_id:
                return it
        return None

    # ── Aristas ────────────────────────────────────────────────────────────────
    def nueva_arista(self, origen: NodoItem, destino: NodoItem,
                     data: dict | None = None) -> AristaItem:
        if origen is destino:
            return None
        arista = AristaItem(origen, destino, data)
        self.addItem(arista)
        arista.setZValue(-50)
        self.aristas.append(arista)
        self.arista_creada.emit(arista)
        return arista

    def nodo_movido(self, nodo: NodoItem) -> None:
        for a in self.aristas:
            if a.origen is nodo or a.destino is nodo:
                a.actualizar()

    def limpiar(self) -> None:
        for it in list(self.items()):
            if isinstance(it, (NodoItem, AristaItem)):
                self.removeItem(it)
        self.nodos.clear()
        self.aristas.clear()
        self._temp_counter = -1
        self._conexion_desde = None

    # ── Mouse ──────────────────────────────────────────────────────────────────
    def _item_en(self, pos: QPointF):
        """Primer NodoItem/AristaItem bajo el punto (sube por padres si es etiqueta)."""
        for it in self.items(pos):
            cur = it
            while cur is not None:
                if isinstance(cur, (NodoItem, AristaItem)):
                    return cur
                cur = cur.parentItem()
        return None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.scenePos()
        item = self._item_en(pos)

        # Modo eliminar: click sobre nodo o arista
        if self._modo == MODO_ELIMINAR:
            if isinstance(item, NodoItem):
                self._eliminar_nodo(item)
                return
            if isinstance(item, AristaItem):
                self._eliminar_arista(item)
                return

        # Modo crear nodo
        if self._modo == MODO_NODO:
            nombre, ok = QInputDialog.getText(
                None, "Nueva zona", "Nombre de la zona:", text="Nueva zona"
            )
            if ok and nombre.strip():
                tipo, ok2 = QInputDialog.getItem(
                    None, "Tipo de zona", "Tipo:", list(TIPOS_ZONA.keys()), 0, False
                )
                self.nuevo_nodo(pos.x(), pos.y(), nombre.strip(),
                                tipo if ok2 else "CARGUIO")
            return

        # Modo conectar
        if self._modo == MODO_CONEXION:
            if isinstance(item, NodoItem):
                if self._conexion_desde is None:
                    self._conexion_desde = item
                    item.setPen(QPen(QColor(C.ACCENT), 3))
                elif self._conexion_desde is item:
                    item.setPen(QPen(QColor(TIPOS_ZONA.get(item.data.get("tipo"), C.MUTED)), 2.5))
                    self._conexion_desde = None
                else:
                    self.nueva_arista(self._conexion_desde, item)
                    self._conexion_desde.setPen(
                        QPen(QColor(TIPOS_ZONA.get(
                            self._conexion_desde.data.get("tipo"), C.MUTED)), 2.5)
                    )
                    self._conexion_desde = None
            return

        # Selección normal
        if isinstance(item, NodoItem):
            self.nodo_clicked.emit(item)
        elif isinstance(item, AristaItem):
            pass
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        item = self._item_en(event.scenePos())
        if isinstance(item, NodoItem):
            self.nodo_clicked.emit(item)
        super().mouseDoubleClickEvent(event)

    def _eliminar_nodo(self, nodo: NodoItem) -> None:
        # Eliminar aristas conectadas
        for a in [a for a in self.aristas if a.origen is nodo or a.destino is nodo]:
            self.aristas.remove(a)
            self.removeItem(a)
        self.nodos.pop(id(nodo), None)
        self.removeItem(nodo)

    def _eliminar_arista(self, arista: AristaItem) -> None:
        if arista in self.aristas:
            self.aristas.remove(arista)
        self.removeItem(arista)

    # ── Serialización ──────────────────────────────────────────────────────────
    def exportar_grafo(self) -> tuple[list[dict], list[dict]]:
        """Retorna (nodos, aristas) en formato para RepositorioTopologia."""
        nodos = []
        key_a_db: dict[int, int] = {}
        for key, item in self.nodos.items():
            d = item.data
            nodos.append({
                "id": d.get("id"),
                "nombre": d.get("nombre"),
                "tipo": d.get("tipo"),
                "x": item.pos().x(),
                "y": item.pos().y(),
                "radio": item.radio,
                "videos": list(d.get("videos", [])),
                "camaras": list(d.get("camaras", [])),
            })
            key_a_db[key] = d.get("id")
        aristas = []
        for a in self.aristas:
            aristas.append({
                "origen": key_a_db.get(id(a.origen)),
                "destino": key_a_db.get(id(a.destino)),
                "distancia": a.data.get("distancia", 100.0),
                "velocidad_max_kmh": a.data.get("velocidad_max_kmh", 40.0),
                "sentido_doble": a.data.get("sentido_doble", False),
            })
        return nodos, aristas


class TopoView(QGraphicsView):
    """Vista con zoom, pan y rueda."""

    fondo_dropped = Signal(str)

    def __init__(self, scene: TopoScene, parent=None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor(C.BG)))
        self.setAcceptDrops(True)
        self._pan_last: QPointF | None = None
        self._space_pan = False

    _IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".svg")

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if u.toLocalFile().lower().endswith(self._IMG_EXT):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        for u in event.mimeData().urls():
            path = u.toLocalFile()
            if path.lower().endswith(self._IMG_EXT):
                self.fondo_dropped.emit(path)
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self._space_pan = True
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            self._space_pan = False
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        super().keyReleaseEvent(event)


class TopologyPage(QWidget):
    """Pagina del editor topológico."""

    navigate_requested = Signal(str)

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.mapas: list[dict] = []
        self.mapa_actual: dict | None = None
        self._build()
        self._cargar_mapas()

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Toolbar superior
        tb = QHBoxLayout()
        tb.setSpacing(8)

        self.cmb_mapa = QComboBox()
        self.cmb_mapa.setMinimumWidth(220)
        self.cmb_mapa.currentIndexChanged.connect(self._al_cambiar_mapa)
        tb.addWidget(self.cmb_mapa)

        b_nuevo = QPushButton("＋ Nuevo mapa")
        b_nuevo.clicked.connect(self._nuevo_mapa)
        tb.addWidget(b_nuevo)

        b_del_mapa = QPushButton("🗑 Eliminar mapa")
        b_del_mapa.setObjectName("danger")
        b_del_mapa.clicked.connect(self._eliminar_mapa_actual)
        tb.addWidget(b_del_mapa)

        b_fondo = QPushButton("🖼 Fondo")
        b_fondo.clicked.connect(self._cargar_fondo)
        tb.addWidget(b_fondo)

        tb.addSpacing(16)

        self.btn_sel = QPushButton("Seleccionar")
        self.btn_nodo = QPushButton("＋ Zona")
        self.btn_conn = QPushButton("Conectar")
        self.btn_del = QPushButton("Eliminar")
        for b in (self.btn_sel, self.btn_nodo, self.btn_conn, self.btn_del):
            b.setCheckable(True)
            b.setFixedHeight(32)
        self.btn_sel.setChecked(True)
        self.btn_sel.clicked.connect(lambda: self._set_modo(MODO_SELECCION))
        self.btn_nodo.clicked.connect(lambda: self._set_modo(MODO_NODO))
        self.btn_conn.clicked.connect(lambda: self._set_modo(MODO_CONEXION))
        self.btn_del.clicked.connect(lambda: self._set_modo(MODO_ELIMINAR))
        tb.addWidget(self.btn_sel)
        tb.addWidget(self.btn_nodo)
        tb.addWidget(self.btn_conn)
        tb.addWidget(self.btn_del)

        tb.addSpacing(16)
        self.btn_guardar = QPushButton("Guardar topología")
        self.btn_guardar.setObjectName("primary")
        self.btn_guardar.clicked.connect(self._guardar)
        tb.addWidget(self.btn_guardar)

        tb.addStretch(1)
        self.lbl_info = QLabel("")
        self.lbl_info.setObjectName("dim")
        tb.addWidget(self.lbl_info)
        root.addLayout(tb)

        # Área principal: canvas + panel derecho
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.scene = TopoScene(self)
        self.view = TopoView(self.scene)
        self.view.fondo_dropped.connect(self._al_soltar_fondo)
        splitter.addWidget(self.view)

        # Panel de propiedades
        self.panel = self._build_panel()
        splitter.addWidget(self.panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([900, 320])
        root.addWidget(splitter, 1)

        # Conexiones de escena
        self.scene.nodo_clicked.connect(self._seleccionar_nodo)
        self.scene.seleccion_cambiada.connect(self._actualizar_panel)

    def _build_panel(self) -> QWidget:
        wrap = QScrollArea()
        wrap.setWidgetResizable(True)
        wrap.setFixedWidth(320)
        wrap.setFrameShape(QFrame.Shape.NoFrame)

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)

        self.panel_vacio = QLabel(
            "Selecciona una zona para ver sus propiedades.\n\n"
            "Las zonas representan ubicaciones de grabación "
            "(cámaras virtuales) asociadas a videos ya grabados."
        )
        self.panel_vacio.setObjectName("dim")
        self.panel_vacio.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.panel_vacio.setWordWrap(True)
        lay.addWidget(self.panel_vacio)

        # ── Formulario de nodo ──────────────────────────────────────────────
        self.form_nodo = QFrame()
        self.form_nodo.setVisible(False)
        fl = QVBoxLayout(self.form_nodo)
        fl.setSpacing(10)

        fl.addWidget(SectionTitle("Propiedades de la zona"))

        self.lbl_nodo_id = QLabel("—")
        self.lbl_nodo_id.setObjectName("dim")
        fl.addWidget(self.lbl_nodo_id)

        form = QFormLayout()
        form.setSpacing(8)
        self.ed_nombre = QLineEdit()
        self.cmb_tipo = QComboBox()
        self.cmb_tipo.addItems(list(TIPOS_ZONA.keys()))
        self.ed_x = QDoubleSpinBox()
        self.ed_y = QDoubleSpinBox()
        self.sp_radio = QDoubleSpinBox()
        self.sp_radio.setRange(15, 200)
        self.sp_radio.setSuffix(" px")
        for s in (self.ed_x, self.ed_y, self.sp_radio):
            if s is self.sp_radio:
                s.setDecimals(0)
            else:
                s.setRange(-100000, 100000)
                s.setDecimals(1)
        form.addRow("Nombre:", self.ed_nombre)
        form.addRow("Tipo de zona:", self.cmb_tipo)
        form.addRow("Posición X:", self.ed_x)
        form.addRow("Posición Y:", self.ed_y)
        form.addRow("Tamaño:", self.sp_radio)
        fl.addLayout(form)

        self.ed_nombre.editingFinished.connect(self._aplicar_cambios_nodo)
        self.cmb_tipo.currentTextChanged.connect(self._aplicar_cambios_nodo)
        self.ed_x.valueChanged.connect(self._aplicar_cambios_nodo)
        self.ed_y.valueChanged.connect(self._aplicar_cambios_nodo)
        self.sp_radio.valueChanged.connect(self._aplicar_cambios_nodo)

        fl.addWidget(SectionTitle("Videos asociados"))
        self.lst_videos = QListWidget()
        self.lst_videos.setMaximumHeight(160)
        fl.addWidget(self.lst_videos)

        vb = QHBoxLayout()
        b_add = QPushButton("＋ Agregar video")
        b_add.clicked.connect(self._agregar_video_nodo)
        vb.addWidget(b_add)
        b_delv = QPushButton("Quitar")
        b_delv.setObjectName("danger")
        b_delv.clicked.connect(self._quitar_video_nodo)
        vb.addWidget(b_delv)
        b_renv = QPushButton("Renombrar")
        b_renv.clicked.connect(self._renombrar_video_nodo)
        vb.addWidget(b_renv)
        fl.addLayout(vb)

        b_analizar = QPushButton("▶ Analizar videos de la zona")
        b_analizar.setObjectName("primary")
        b_analizar.clicked.connect(self._analizar_videos_nodo)
        fl.addWidget(b_analizar)

        b_del_nodo = QPushButton("Eliminar zona")
        b_del_nodo.setObjectName("danger")
        b_del_nodo.clicked.connect(self._eliminar_nodo_seleccionado)
        fl.addWidget(b_del_nodo)

        lay.addWidget(self.form_nodo)
        lay.addStretch(1)

        wrap.setWidget(inner)
        return wrap

    # ── Mapas ──────────────────────────────────────────────────────────────────
    def _cargar_mapas(self) -> None:
        self.cmb_mapa.blockSignals(True)
        self.cmb_mapa.clear()
        try:
            migrate()
            with get_session() as s:
                self.mapas = RepositorioTopologia(s).listar_mapas()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo cargar mapas:\n{e}")
            self.mapas = []
        for m in self.mapas:
            self.cmb_mapa.addItem(f"{m['nombre']} ({m['num_nodos']}z/{m['num_aristas']}c)", m["id"])
        self.cmb_mapa.blockSignals(False)
        if self.mapas:
            self.cmb_mapa.setCurrentIndex(0)
            self._cargar_mapa_actual()
        else:
            self.lbl_info.setText("Sin mapas — crea uno nuevo")

    def _al_cambiar_mapa(self, _idx: int) -> None:
        self._cargar_mapa_actual()

    def _cargar_mapa_actual(self) -> None:
        mapa_id = self.cmb_mapa.currentData()
        if mapa_id is None:
            return
        self.mapa_actual = next((m for m in self.mapas if m["id"] == mapa_id), None)
        self.scene.limpiar()
        try:
            with get_session() as s:
                repo = RepositorioTopologia(s)
                grafo = repo.cargar_grafo(mapa_id)

            if grafo.get("fondo"):
                self.scene.set_fondo(grafo["fondo"])
                self.view.resetTransform()
                self.view.fitInView(self.scene.sceneRect(),
                                    Qt.AspectRatioMode.KeepAspectRatio)

            nodos_cargados = grafo.get("nodos", {})
            items_por_dbid: dict[Any, NodoItem] = {}
            for nid, nd in (nodos_cargados.items() if isinstance(nodos_cargados, dict)
                            else enumerate(nodos_cargados)):
                item = self.scene.importar_nodo(dict(nd))
                items_por_dbid[nd.get("id")] = item

            # Segunda pasada: aristas (necesitan items ya creados)
            for ad in grafo.get("aristas", []):
                o = items_por_dbid.get(ad.get("origen"))
                d = items_por_dbid.get(ad.get("destino"))
                if o and d:
                    self.scene.nueva_arista(o, d, ad)

            self.lbl_info.setText(
                f"{grafo.get('nombre', '')} — {len(self.scene.nodos)} zonas, "
                f"{len(self.scene.aristas)} conexiones"
            )
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo cargar el mapa:\n{e}")

    def _item_por_db_id(self, db_id) -> NodoItem | None:
        for it in self.scene.nodos.values():
            if it.data.get("id") == db_id:
                return it
        return None

    def _nuevo_mapa(self) -> None:
        nombre, ok = QInputDialog.getText(self, "Nuevo mapa", "Nombre del plano:")
        if not ok or not nombre.strip():
            return
        try:
            with get_session() as s:
                repo = RepositorioTopologia(s)
                mapa = repo.crear_mapa(nombre.strip())
                mapa_id = mapa.id
            self._cargar_mapas()
            # Seleccionar el nuevo
            for i in range(self.cmb_mapa.count()):
                if self.cmb_mapa.itemData(i) == mapa_id:
                    self.cmb_mapa.setCurrentIndex(i)
                    break
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo crear el mapa:\n{e}")

    def _eliminar_mapa_actual(self) -> None:
        if not self.mapa_actual:
            QMessageBox.information(self, "Aviso", "No hay mapa seleccionado.")
            return
        nombre = self.mapa_actual.get("nombre", "este mapa")
        r = QMessageBox.question(
            self, "Eliminar mapa",
            f"¿Eliminar el mapa '{nombre}' con todas sus zonas, "
            "conexiones y videos asociados?\n\nEsta acción no se puede deshacer.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            with get_session() as s:
                ok = RepositorioTopologia(s).eliminar_mapa(self.mapa_actual["id"])
            if not ok:
                raise ValueError("No se encontró el mapa")
            self.mapa_actual = None
            self.scene.limpiar()
            self._nodo_sel = None
            self.form_nodo.setVisible(False)
            self.panel_vacio.setVisible(True)
            self._cargar_mapas()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo eliminar el mapa:\n{e}")

    def _cargar_fondo(self) -> None:
        if not self.mapa_actual:
            QMessageBox.information(self, "Aviso", "Selecciona o crea un mapa primero.")
            return
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Imagen de fondo del plano",
            "", "Imágenes (*.png *.jpg *.jpeg *.bmp *.svg)"
        )
        if not ruta:
            return
        self._aplicar_fondo(ruta)

    def _al_soltar_fondo(self, ruta: str) -> None:
        if not self.mapa_actual:
            QMessageBox.information(self, "Aviso",
                                    "Selecciona o crea un mapa primero.")
            return
        self._aplicar_fondo(ruta)

    def _aplicar_fondo(self, ruta: str) -> None:
        self.scene.set_fondo(ruta)
        self.mapa_actual["imagen_fondo_path"] = ruta
        # Encuadrar el plano completo en la vista
        self.view.resetTransform()
        self.view.fitInView(self.scene.sceneRect(),
                            Qt.AspectRatioMode.KeepAspectRatio)

    # ── Modos de herramienta ───────────────────────────────────────────────────
    def _set_modo(self, modo: str) -> None:
        self.scene.set_modo(modo)
        self.btn_sel.setChecked(modo == MODO_SELECCION)
        self.btn_nodo.setChecked(modo == MODO_NODO)
        self.btn_conn.setChecked(modo == MODO_CONEXION)
        self.btn_del.setChecked(modo == MODO_ELIMINAR)
        hints = {
            MODO_SELECCION: "Clic en una zona para editarla · arrastra para moverla",
            MODO_NODO: "Clic en el lienzo para crear una zona",
            MODO_CONEXION: "Clic en zona origen y luego en zona destino",
            MODO_ELIMINAR: "Clic en una zona o conexión para eliminarla",
        }
        self.lbl_info.setText(hints.get(modo, ""))

    # ── Selección y panel ──────────────────────────────────────────────────────
    def _seleccionar_nodo(self, item: NodoItem) -> None:
        self._nodo_sel = item
        self.form_nodo.setVisible(True)
        self.panel_vacio.setVisible(False)
        self._actualizar_panel()

    def _actualizar_panel(self, _item=None) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        if nodo is None:
            return
        d = nodo.data
        nid = d.get("id")
        self.lbl_nodo_id.setText(
            f"ID: {nid if nid and nid > 0 else 'sin guardar'}"
            + ("  ⚠ guarda para asociar videos" if not nid or nid <= 0 else "")
        )
        self.ed_nombre.blockSignals(True)
        self.ed_nombre.setText(d.get("nombre", ""))
        self.ed_nombre.blockSignals(False)
        self.cmb_tipo.blockSignals(True)
        self.cmb_tipo.setCurrentText(d.get("tipo", "CARGUIO"))
        self.cmb_tipo.blockSignals(False)
        self.ed_x.blockSignals(True)
        self.ed_x.setValue(float(d.get("x", nodo.pos().x())))
        self.ed_x.blockSignals(False)
        self.ed_y.blockSignals(True)
        self.ed_y.setValue(float(d.get("y", nodo.pos().y())))
        self.ed_y.blockSignals(False)
        self.sp_radio.blockSignals(True)
        self.sp_radio.setValue(float(d.get("radio", nodo.radio)))
        self.sp_radio.blockSignals(False)

        # Lista de videos
        self.lst_videos.clear()
        for v in d.get("videos", []):
            it = QListWidgetItem(v.get("nombre", "video"))
            it.setData(Qt.ItemDataRole.UserRole, v)
            self.lst_videos.addItem(it)
        if not d.get("videos"):
            it = QListWidgetItem("Sin videos asociados")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.lst_videos.addItem(it)

    def _aplicar_cambios_nodo(self) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        if nodo is None:
            return
        d = nodo.data
        nuevo_nombre = self.ed_nombre.text().strip() or d.get("nombre")
        if nuevo_nombre != d.get("nombre"):
            d["nombre"] = nuevo_nombre
            nodo.label.setText(nuevo_nombre[:18])
            br = nodo.label.boundingRect()
            nodo.label.setPos(-br.width() / 2,
                              nodo.rect().height() / 2 + 4)
        d["tipo"] = self.cmb_tipo.currentText()
        nodo._aplicar_estilo()
        # Posición desde spinboxes
        if abs(self.ed_x.value() - nodo.pos().x()) > 0.5 or \
           abs(self.ed_y.value() - nodo.pos().y()) > 0.5:
            nodo.setPos(self.ed_x.value(), self.ed_y.value())
        # Tamaño
        nuevo_radio = float(self.sp_radio.value())
        if abs(nuevo_radio - float(d.get("radio", nodo.radio))) > 0.5:
            d["radio"] = nuevo_radio
            nodo.set_radio(nuevo_radio)

    def _agregar_video_nodo(self) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        if nodo is None:
            return
        db_id = nodo.data.get("id")
        if not db_id or db_id <= 0:
            # Zona sin guardar: ofrecer guardar la topología y continuar
            r = QMessageBox.question(
                self, "Guardar primero",
                "Esta zona aún no está guardada.\n"
                "¿Guardar la topología ahora para poder asociar videos?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if r != QMessageBox.StandardButton.Yes:
                return
            marca = (nodo.data.get("nombre"), nodo.data.get("tipo"),
                     round(nodo.pos().x(), 1), round(nodo.pos().y(), 1))
            self._guardar()
            nodo = self._buscar_nodo_cargado(*marca)
            if nodo is None:
                QMessageBox.warning(
                    self, "Error",
                    "No se pudo recuperar la zona tras guardar.")
                return
            self._nodo_sel = nodo
            self._seleccionar_nodo(nodo)
            db_id = nodo.data.get("id")
            if not db_id or db_id <= 0:
                return
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar video", "",
            "Videos (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.ts *.m4v *.webm)"
        )
        if not ruta:
            return
        nombre = os.path.basename(ruta)
        try:
            with get_session() as s:
                vid = RepositorioTopologia(s).asociar_video_a_nodo(
                    db_id, nombre, ruta
                )
                # Refrescar lista del nodo desde DB
            self._recargar_videos_nodo(nodo)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo asociar el video:\n{e}")

    def _buscar_nodo_cargado(self, nombre, tipo, x, y) -> NodoItem | None:
        """Encuentra una zona recién guardada/recargada por sus datos."""
        for it in self.scene.nodos.values():
            d = it.data
            if (d.get("nombre") == nombre and d.get("tipo") == tipo
                    and abs(it.pos().x() - x) < 1.0
                    and abs(it.pos().y() - y) < 1.0):
                return it
        return None

    def _recargar_videos_nodo(self, nodo: NodoItem) -> None:
        from src.database.models_topology import NodoCamara
        db_id = nodo.data.get("id")
        try:
            with get_session() as s:
                cams = s.query(NodoCamara).filter_by(nodo_id=db_id).all()
                vids = [
                    {"id": c.id, "nombre": c.nombre, "uri_stream": c.uri_stream,
                     "ruta_video": c.uri_stream}
                    for c in cams
                ]
            nodo.data["videos"] = vids
            nodo.data["camaras"] = vids
            self._actualizar_panel()
        except Exception as e:
            QMessageBox.warning(
                self, "Error",
                f"No se pudieron recargar los videos de la zona:\n{e}")

    def _quitar_video_nodo(self) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        row = self.lst_videos.currentRow()
        if nodo is None or row < 0:
            return
        item = self.lst_videos.item(row)
        v = item.data(Qt.ItemDataRole.UserRole)
        if v and v.get("id"):
            try:
                from src.database.models_topology import NodoCamara
                with get_session() as s:
                    cam = s.get(NodoCamara, v["id"])
                    if cam:
                        s.delete(cam)
            except Exception as e:
                QMessageBox.warning(self, "Error", f"No se pudo quitar:\n{e}")
                return
        self._recargar_videos_nodo(nodo)

    def _renombrar_video_nodo(self) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        row = self.lst_videos.currentRow()
        if nodo is None or row < 0:
            return
        v = self.lst_videos.item(row).data(Qt.ItemDataRole.UserRole)
        if not v or not v.get("id"):
            return
        nombre, ok = QInputDialog.getText(
            self, "Renombrar video", "Nuevo nombre:",
            text=v.get("nombre", ""))
        if not ok or not nombre.strip():
            return
        try:
            from src.database.models_topology import NodoCamara
            with get_session() as s:
                cam = s.get(NodoCamara, v["id"])
                if cam:
                    cam.nombre = nombre.strip()
            self._recargar_videos_nodo(nodo)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo renombrar:\n{e}")

    def _eliminar_nodo_seleccionado(self) -> None:
        nodo = getattr(self, "_nodo_sel", None)
        if nodo is None:
            return
        r = QMessageBox.question(
            self, "Eliminar zona",
            f"¿Eliminar '{nodo.data.get('nombre')}' y sus conexiones?",
        )
        if r == QMessageBox.StandardButton.Yes:
            self.scene._eliminar_nodo(nodo)
            self._nodo_sel = None
            self.form_nodo.setVisible(False)
            self.panel_vacio.setVisible(True)

    def _analizar_videos_nodo(self) -> None:
        """Crea jobs de análisis para los videos del nodo seleccionado."""
        nodo = getattr(self, "_nodo_sel", None)
        if nodo is None:
            return
        videos = nodo.data.get("videos", [])
        if not videos:
            QMessageBox.information(self, "Sin videos", "Esta zona no tiene videos asociados.")
            return
        creados = 0
        for v in videos:
            ruta = v.get("uri_stream") or v.get("ruta_video")
            if not ruta or not os.path.exists(ruta):
                continue
            try:
                self.ctx.gestor.crear_job(
                    ruta,
                    nodo_id=nodo.data.get("id") if (nodo.data.get("id") or 0) > 0 else None,
                )
                creados += 1
            except Exception as e:
                print(f"[TOPO] Error creando job para {ruta}: {e}")
        if creados:
            QMessageBox.information(
                self, "Análisis iniciado",
                f"{creados} video(s) enviados a la cola de análisis.\n"
                "Sigue el progreso en el módulo Analizar videos."
            )
            self.navigate_requested.emit("analizador")

    # ── Guardar ────────────────────────────────────────────────────────────────
    def _guardar(self) -> None:
        if not self.mapa_actual:
            QMessageBox.information(self, "Aviso", "No hay mapa seleccionado.")
            return
        try:
            nodos, aristas = self.scene.exportar_grafo()
            with get_session() as s:
                repo = RepositorioTopologia(s)
                fondo = self.mapa_actual.get("imagen_fondo_path")
                repo.guardar_grafo(self.mapa_actual["id"], nodos, aristas, fondo)
            # Refrescar para obtener IDs reales
            self._cargar_mapas()
            QMessageBox.information(self, "Guardado", "Topología guardada correctamente.")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"No se pudo guardar:\n{e}")

    def on_show(self) -> None:
        self._cargar_mapas()
