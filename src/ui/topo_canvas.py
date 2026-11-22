"""
Lienzo interactivo para diagramación de mapas de mina, zonas operativas y rutas.
"""
from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.ui.topo_dialogs import dialogo_confirmar, dialogo_input, centrar_sobre_padre

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None

# Paleta industrial de zonas mineras (SCADA)
COLORES_ZONA = {
    "CARGUIO": "#2563eb",       # Azul Minero (Frente de carguío)
    "CHANCADORA": "#dc2626",    # Rojo (Trituración primaria)
    "BOTADERO": "#d97706",      # Ámbar (Botadero de estéril)
    "INTERSECCION": "#64748b",  # Pizarra (Punto de convergencia)
    "TALLER": "#16a34a",        # Verde (Mantenimiento de flota)
}

COLORES_BORDE = {
    "CARGUIO": "#93c5fd",
    "CHANCADORA": "#fca5a5",
    "BOTADERO": "#fde68a",
    "INTERSECCION": "#cbd5e1",
    "TALLER": "#86efac",
}


def _distancia_punto_a_segmento(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Calcula la distancia mínima entre un punto (px, py) y el segmento de recta (x1, y1)-(x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


class TopologicalCanvas(tk.Frame):
    """
    Lienzo gráfico para modelado y visualización de la topología de acarreo.
    Soporta imagen de fondo, drag & drop de nodos, aristas dirigidas y vinculación de cámaras.
    """

    def __init__(
        self,
        parent,
        on_selection_change: Optional[Callable[[Optional[int]], None]] = None,
        on_graph_change: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent, bg="#0f172a")
        self.on_selection_change = on_selection_change
        self.on_graph_change = on_graph_change

        # Grafo en memoria: id -> {id, x, y, nombre, tipo, camaras: [...]}
        self.nodos: Dict[int, Dict[str, Any]] = {}
        # Aristas: [{origen, destino, distancia, velocidad_max_kmh}]
        self.aristas: List[Dict[str, Any]] = []

        self.nodo_counter: int = 1
        self.nodo_seleccionado: Optional[int] = None
        self.nodo_conectar_origen: Optional[int] = None
        self.arista_seleccionada: Optional[int] = None

        # Herramientas: "SELECT" | "ADD_NODE" | "CONNECT"
        self.herramienta_actual: str = "SELECT"

        # Arrastre de nodos
        self._drag_data = {"x": 0, "y": 0, "nodo_id": None}

        # Fondo
        self.imagen_fondo_path: Optional[str] = None
        self._bg_img_raw = None
        self._bg_photo = None

        self._crear_ui()

    def _crear_ui(self) -> None:
        # Barra de herramientas superior
        tb = tk.Frame(self, bg="#1e293b", height=42)
        tb.pack(fill="x", side="top")

        tk.Button(
            tb, text="🗺 Cargar Plano", command=self._cargar_imagen_fondo,
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="white", bd=0, padx=10, pady=5, cursor="hand2"
        ).pack(side="left", padx=5, pady=4)

        tk.Button(
            tb, text="🧹 Quitar Plano", command=self._quitar_fondo,
            font=("Segoe UI", 8), bg="#334155", fg="#cbd5e1", bd=0, padx=8, pady=5, cursor="hand2"
        ).pack(side="left", padx=2, pady=4)

        tk.Label(tb, text=" | ", bg="#1e293b", fg="#475569").pack(side="left")

        self.btn_select = tk.Button(
            tb, text="👆 Mover / Elegir", command=lambda: self._set_tool("SELECT"),
            font=("Segoe UI", 8, "bold"), bg="#2563eb", fg="white", bd=0, padx=10, pady=5, cursor="hand2"
        )
        self.btn_select.pack(side="left", padx=2)

        self.btn_add = tk.Button(
            tb, text="➕ Agregar Nodo", command=lambda: self._set_tool("ADD_NODE"),
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="white", bd=0, padx=10, pady=5, cursor="hand2"
        )
        self.btn_add.pack(side="left", padx=2)

        self.combo_tipo = ttk.Combobox(
            tb, values=["CARGUIO", "CHANCADORA", "BOTADERO", "INTERSECCION", "TALLER"],
            width=13, state="readonly", font=("Segoe UI", 8)
        )
        self.combo_tipo.set("CARGUIO")
        self.combo_tipo.pack(side="left", padx=4)

        self.btn_link = tk.Button(
            tb, text="🔁 Trazar Ruta", command=lambda: self._set_tool("CONNECT"),
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="white", bd=0, padx=10, pady=5, cursor="hand2"
        )
        self.btn_link.pack(side="left", padx=2)

        tk.Button(
            tb, text="🗑 Borrar Todo", command=self._limpiar_aristas,
            font=("Segoe UI", 8), bg="#475569", fg="#f1f5f9", bd=0, padx=8, pady=5, cursor="hand2"
        ).pack(side="left", padx=4)

        tk.Label(tb, text=" | ", bg="#1e293b", fg="#475569").pack(side="left")

        # Botones de gestión directa de rutas individuales
        self.btn_invertir_ruta = tk.Button(
            tb, text="🔄 Invertir Ruta", command=self.invertir_arista_seleccionada,
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="#94a3b8", bd=0, padx=8, pady=5, cursor="hand2",
            state="disabled"
        )
        self.btn_invertir_ruta.pack(side="left", padx=2)

        self.btn_eliminar_ruta = tk.Button(
            tb, text="🗑 Quitar Ruta", command=self.eliminar_arista_seleccionada,
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="#94a3b8", bd=0, padx=8, pady=5, cursor="hand2",
            state="disabled"
        )
        self.btn_eliminar_ruta.pack(side="left", padx=2)

        self.lbl_tool_status = tk.Label(
            tb, text="👆 Modo Selección: Clic para editar zonas o rutas.",
            font=("Segoe UI", 8), fg="#38bdf8", bg="#1e293b"
        )
        self.lbl_tool_status.pack(side="left", padx=10)

        # Barra de ayuda inferior en el lienzo
        self.lbl_help_bar = tk.Label(
            self,
            text="💡 Pista: 1. Agrega zonas con '➕ Agregar Nodo' • 2. Únelas con '🔁 Trazar Ruta' • 3. Clic en una línea para invertir su sentido o eliminarla.",
            font=("Segoe UI", 8), bg="#0f172a", fg="#94a3b8", pady=4
        )
        self.lbl_help_bar.pack(fill="x", side="bottom")

        # Canvas principal
        self.canvas = tk.Canvas(self, bg="#0b0f19", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<ButtonPress-1>", self._on_click_canvas)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<B1-Motion>", self._on_drag_node)
        self.canvas.bind("<ButtonRelease-1>", self._on_release_node)
        self.canvas.bind("<Button-3>", self._mostrar_menu_contextual)
        self.canvas.bind("<Configure>", lambda e: self._redibujar_todo())

        # Menú contextual de Zona
        self.menu_ctx = tk.Menu(self, tearoff=0, bg="#1e293b", fg="white", activebackground="#2563eb")
        self.menu_ctx.add_command(label="🔗 Trazar Ruta hacia otra Zona...", command=self._iniciar_conexion_desde_seleccionado)
        self.menu_ctx.add_separator()
        self.menu_ctx.add_command(label="📁 Vincular Video de Zona (.mp4, .avi, ...)", command=self._dialogo_vincular_video_archivo)
        self.menu_ctx.add_separator()
        self.menu_ctx.add_command(label="✏️ Renombrar Zona Operativa", command=self._dialogo_renombrar_nodo)
        self.menu_ctx.add_command(label="🏷 Cambiar Tipo de Zona", command=self._dialogo_cambiar_tipo_nodo)
        self.menu_ctx.add_separator()
        self.menu_ctx.add_command(label="🗑 Eliminar Zona", command=self._eliminar_nodo_seleccionado)

        # Menú contextual de Ruta / Línea
        self.menu_edge_ctx = tk.Menu(self, tearoff=0, bg="#1e293b", fg="white", activebackground="#2563eb")
        self.menu_edge_ctx.add_command(label="🔄 Invertir Sentido de la Ruta", command=self.invertir_arista_seleccionada)
        self.menu_edge_ctx.add_separator()
        self.menu_edge_ctx.add_command(label="🗑 Eliminar Esta Ruta de Acarreo", command=self.eliminar_arista_seleccionada)

        self._dibujar_cuadricula()

    def _set_tool(self, tool: str) -> None:
        self.herramienta_actual = tool
        self.nodo_conectar_origen = None
        self.arista_seleccionada = None
        self.btn_invertir_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
        self.btn_eliminar_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
        self.canvas.delete("rubber_band")
        self.btn_select.configure(bg="#2563eb" if tool == "SELECT" else "#334155")
        self.btn_add.configure(bg="#2563eb" if tool == "ADD_NODE" else "#334155")
        self.btn_link.configure(bg="#2563eb" if tool == "CONNECT" else "#334155")

        if tool == "SELECT":
            self.lbl_tool_status.configure(text="👆 Selección: Haz clic en una zona o ruta para editarla.")
        elif tool == "ADD_NODE":
            self.lbl_tool_status.configure(text="➕ Agregar: Haz clic en el lienzo para posicionar la nueva zona.")
        elif tool == "CONNECT":
            self.lbl_tool_status.configure(text="🔁 Conectar: Haz clic en el nodo ORIGEN y luego en el DESTINO.")

    def _dibujar_cuadricula(self) -> None:
        w = max(self.canvas.winfo_width(), 2000)
        h = max(self.canvas.winfo_height(), 2000)
        step = 40
        for x in range(0, w, step):
            self.canvas.create_line(x, 0, x, h, fill="#151d2f", width=1, tags="grid")
        for y in range(0, h, step):
            self.canvas.create_line(0, y, w, y, fill="#151d2f", width=1, tags="grid")
        self.canvas.tag_lower("grid")

    def _cargar_imagen_fondo(self) -> None:
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            parent=self,
            title="Seleccionar plano o mapa de mina",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp"), ("Todos", "*.*")]
        )
        if not path or not os.path.exists(path):
            return
        try:
            self.imagen_fondo_path = path
            if Image:
                self._bg_img_raw = Image.open(path)
            self._redibujar_todo()
            self._notificar_cambio()
            self.lbl_tool_status.configure(text=f"✓ Plano de mina cargado: {os.path.basename(path)}", fg="#10b981")
        except Exception as e:
            self.lbl_tool_status.configure(text=f"✗ Error al cargar plano: {e}", fg="#f87171")

    def _quitar_fondo(self) -> None:
        self.imagen_fondo_path = None
        self._bg_img_raw = None
        self._bg_photo = None
        self._redibujar_todo()
        self._notificar_cambio()

    def _obtener_nodo_en_posicion(self, x: float, y: float, radio_tolerancia: float = 30.0) -> Optional[int]:
        """Localiza de forma geométrica y exacta qué nodo fue tocado por el cursor."""
        # 1. Búsqueda por proximidad al centro (100% infalible)
        for nid, n in self.nodos.items():
            if math.hypot(n["x"] - x, n["y"] - y) <= radio_tolerancia:
                return nid

        # 2. Respaldo por superposición de tags
        items = self.canvas.find_overlapping(x - 5, y - 5, x + 5, y + 5)
        for item in items:
            for t in self.canvas.gettags(item):
                if t.startswith("nid_"):
                    try:
                        return int(t.split("_")[1])
                    except ValueError:
                        pass
        return None

    def _obtener_arista_en_posicion(self, x: float, y: float, tolerancia: float = 14.0) -> Optional[int]:
        """Detecta si el clic ocurrió sobre una arista/ruta o su etiqueta métrica."""
        # 1. Tags directos de canvas
        items = self.canvas.find_overlapping(x - 6, y - 6, x + 6, y + 6)
        for item in items:
            for t in self.canvas.gettags(item):
                if t.startswith("edge_") and not t.startswith("edge_lbl"):
                    try:
                        idx = int(t.split("_")[1])
                        if 0 <= idx < len(self.aristas):
                            return idx
                    except ValueError:
                        pass

        # 2. Distancia euclídea al segmento de la línea
        mejor_idx = None
        menor_dist = tolerancia
        for i, a in enumerate(self.aristas):
            u = self.nodos.get(a["origen"])
            v = self.nodos.get(a["destino"])
            if u and v:
                d = _distancia_punto_a_segmento(x, y, u["x"], u["y"], v["x"], v["y"])
                if d < menor_dist:
                    menor_dist = d
                    mejor_idx = i
        return mejor_idx

    def _on_click_canvas(self, event) -> None:
        x, y = event.x, event.y
        nid_clicado = self._obtener_nodo_en_posicion(x, y)

        if self.herramienta_actual == "ADD_NODE":
            self._crear_nodo(x, y, self.combo_tipo.get())
            self._set_tool("SELECT")
            return

        if self.herramienta_actual == "CONNECT":
            if nid_clicado is not None:
                if self.nodo_conectar_origen is None:
                    self.nodo_conectar_origen = nid_clicado
                    nom_orig = self.nodos[nid_clicado]["nombre"]
                    self.lbl_tool_status.configure(text=f"🔁 Origen: '{nom_orig}'. Ahora haz clic en el nodo DESTINO para unir con línea.")
                    self._redibujar_todo()
                else:
                    if self.nodo_conectar_origen != nid_clicado:
                        self._crear_arista(self.nodo_conectar_origen, nid_clicado)
                        nom_orig = self.nodos[self.nodo_conectar_origen]["nombre"]
                        nom_dest = self.nodos[nid_clicado]["nombre"]
                        self.lbl_tool_status.configure(text=f"✓ Línea trazada: {nom_orig} ➔ {nom_dest}")
                    self.nodo_conectar_origen = None
                    self.canvas.delete("rubber_band")
                    self._set_tool("SELECT")
                    self._redibujar_todo()
            else:
                # Clic en lienzo libre cancela trazado
                self.nodo_conectar_origen = None
                self.canvas.delete("rubber_band")
                self._set_tool("SELECT")
                self._redibujar_todo()
            return

        # Modo SELECT
        if nid_clicado is not None:
            self.nodo_seleccionado = nid_clicado
            self.arista_seleccionada = None
            self._drag_data["x"] = x
            self._drag_data["y"] = y
            self._drag_data["nodo_id"] = nid_clicado
            self.btn_invertir_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
            self.btn_eliminar_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
        else:
            idx_arista = self._obtener_arista_en_posicion(x, y)
            if idx_arista is not None:
                self.arista_seleccionada = idx_arista
                self.nodo_seleccionado = None
                self.btn_invertir_ruta.configure(state="normal", bg="#d97706", fg="white")
                self.btn_eliminar_ruta.configure(state="normal", bg="#dc2626", fg="white")
                a = self.aristas[idx_arista]
                u_nom = self.nodos.get(a["origen"], {}).get("nombre", f"Nodo_{a['origen']}")
                v_nom = self.nodos.get(a["destino"], {}).get("nombre", f"Nodo_{a['destino']}")
                self.lbl_tool_status.configure(text=f"Ruta: {u_nom} ➔ {v_nom} ({a['distancia']}m). Usa 🔄 Invertir o 🗑 Quitar.")
            else:
                self.nodo_seleccionado = None
                self.arista_seleccionada = None
                self.btn_invertir_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
                self.btn_eliminar_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
                self.lbl_tool_status.configure(text="👆 Selección: Haz clic en una zona para editarla o arrástrala.")

        if self.on_selection_change:
            self.on_selection_change(self.nodo_seleccionado)
        self._redibujar_todo()

    def _on_mouse_move(self, event) -> None:
        """Dibuja línea elástica guía en tiempo real al conectar nodos."""
        if self.herramienta_actual == "CONNECT" and self.nodo_conectar_origen is not None:
            orig = self.nodos.get(self.nodo_conectar_origen)
            if orig:
                ox, oy = orig["x"], orig["y"]
                if self.canvas.find_withtag("rubber_band"):
                    self.canvas.coords("rubber_band", ox, oy, event.x, event.y)
                else:
                    self.canvas.create_line(
                        ox, oy, event.x, event.y,
                        fill="#38bdf8", width=3, dash=(6, 4),
                        arrow=tk.LAST, arrowshape=(14, 16, 5),
                        tags="rubber_band"
                    )

    def _on_drag_node(self, event) -> None:
        nid = self._drag_data.get("nodo_id")
        if nid is not None and nid in self.nodos:
            self.nodos[nid]["x"] = float(event.x)
            self.nodos[nid]["y"] = float(event.y)
            # Recalcular distancias métricas de las líneas conectadas
            for a in self.aristas:
                if a["origen"] == nid or a["destino"] == nid:
                    u = self.nodos.get(a["origen"])
                    v = self.nodos.get(a["destino"])
                    if u and v:
                        dist_px = math.hypot(u["x"] - v["x"], u["y"] - v["y"])
                        a["distancia"] = round(dist_px * 2.0, 1)
            self._redibujar_todo()

    def _on_release_node(self, event) -> None:
        if self._drag_data.get("nodo_id") is not None:
            self._notificar_cambio()
        self._drag_data["nodo_id"] = None

    def _iniciar_conexion_desde_seleccionado(self) -> None:
        if self.nodo_seleccionado is not None and self.nodo_seleccionado in self.nodos:
            self.iniciar_trazado_ruta_desde(self.nodo_seleccionado)

    def iniciar_trazado_ruta_desde(self, nid: int) -> None:
        """Inicia conexión por línea teniendo como origen el nodo indicado."""
        if nid in self.nodos:
            self.herramienta_actual = "CONNECT"
            self.nodo_conectar_origen = nid
            self.btn_select.configure(bg="#334155")
            self.btn_add.configure(bg="#334155")
            self.btn_link.configure(bg="#2563eb")
            nom_orig = self.nodos[nid]["nombre"]
            self.lbl_tool_status.configure(text=f"🔁 Trazando línea desde '{nom_orig}'. Haz clic en el nodo DESTINO.")
            self._redibujar_todo()

    def _mostrar_menu_contextual(self, event) -> None:
        nid = self._obtener_nodo_en_posicion(event.x, event.y)
        if nid is not None:
            self.nodo_seleccionado = nid
            self.arista_seleccionada = None
            self.btn_invertir_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
            self.btn_eliminar_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
            if self.on_selection_change:
                self.on_selection_change(self.nodo_seleccionado)
            self._redibujar_todo()
            self.menu_ctx.post(event.x_root, event.y_root)
            return

        idx_arista = self._obtener_arista_en_posicion(event.x, event.y)
        if idx_arista is not None:
            self.arista_seleccionada = idx_arista
            self.nodo_seleccionado = None
            self.btn_invertir_ruta.configure(state="normal", bg="#d97706", fg="white")
            self.btn_eliminar_ruta.configure(state="normal", bg="#dc2626", fg="white")
            if self.on_selection_change:
                self.on_selection_change(None)
            self._redibujar_todo()
            self.menu_edge_ctx.post(event.x_root, event.y_root)
            return

    def invertir_arista_seleccionada(self) -> None:
        """Invierte el sentido origen -> destino de la ruta seleccionada."""
        if self.arista_seleccionada is not None and 0 <= self.arista_seleccionada < len(self.aristas):
            a = self.aristas[self.arista_seleccionada]
            a["origen"], a["destino"] = a["destino"], a["origen"]
            u_nom = self.nodos.get(a["origen"], {}).get("nombre", f"Nodo_{a['origen']}")
            v_nom = self.nodos.get(a["destino"], {}).get("nombre", f"Nodo_{a['destino']}")
            self.lbl_tool_status.configure(text=f"✓ Sentido invertido: Ahora va de {u_nom} ➔ {v_nom}")
            self._redibujar_todo()
            self._notificar_cambio()

    def eliminar_arista_seleccionada(self) -> None:
        """Elimina del mapa la ruta de acarreo seleccionada."""
        if self.arista_seleccionada is not None and 0 <= self.arista_seleccionada < len(self.aristas):
            self.aristas.pop(self.arista_seleccionada)
            self.arista_seleccionada = None
            self.btn_invertir_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
            self.btn_eliminar_ruta.configure(state="disabled", bg="#334155", fg="#94a3b8")
            self.lbl_tool_status.configure(text="✓ Ruta eliminada del mapa.")
            self._redibujar_todo()
            self._notificar_cambio()

    def _crear_nodo(self, x: float, y: float, tipo: str) -> None:
        while self.nodo_counter in self.nodos:
            self.nodo_counter += 1
        nid = self.nodo_counter
        self.nodo_counter += 1

        nombre = f"{tipo}_{nid}"
        self.nodos[nid] = {
            "id": nid,
            "x": float(x),
            "y": float(y),
            "nombre": nombre,
            "tipo": tipo,
            "camaras": []
        }
        self.nodo_seleccionado = nid
        if self.on_selection_change:
            self.on_selection_change(nid)
        self._redibujar_todo()
        self._notificar_cambio()

    def _crear_arista(self, u: int, v: int) -> None:
        p1 = (self.nodos[u]["x"], self.nodos[u]["y"])
        p2 = (self.nodos[v]["x"], self.nodos[v]["y"])
        dist_px = math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        # Evitar duplicados exactos
        for a in self.aristas:
            if a["origen"] == u and a["destino"] == v:
                return

        self.aristas.append({
            "origen": u,
            "destino": v,
            "distancia": round(dist_px * 2.0, 1), # 1 px = 2 metros
            "velocidad_max_kmh": 40.0,
            "sentido_doble": False,
        })
        self._notificar_cambio()

    def _limpiar_aristas(self) -> None:
        if self.aristas and dialogo_confirmar(
            self,
            titulo="Limpiar Rutas de Acarreo",
            mensaje="¿Estás seguro de eliminar todas las rutas de acarreo del mapa actual?",
            texto_confirmar="Eliminar Todas",
            es_peligroso=True
        ):
            self.aristas.clear()
            self.arista_seleccionada = None
            self._redibujar_todo()
            self._notificar_cambio()
            self.lbl_tool_status.configure(text="✓ Se han eliminado todas las rutas.", fg="#38bdf8")

    def _eliminar_nodo_seleccionado(self) -> None:
        nid = self.nodo_seleccionado
        if nid is not None and nid in self.nodos:
            del self.nodos[nid]
            self.aristas = [a for a in self.aristas if a["origen"] != nid and a["destino"] != nid]
            self.nodo_seleccionado = None
            if self.on_selection_change:
                self.on_selection_change(None)
            self._redibujar_todo()
            self._notificar_cambio()

    def _dialogo_renombrar_nodo(self) -> None:
        nid = self.nodo_seleccionado
        if nid is None or nid not in self.nodos:
            return
        actual = self.nodos[nid]["nombre"]
        nuevo = dialogo_input(
            self,
            titulo="Renombrar Zona",
            prompt="Ingresa el nuevo nombre o código para esta zona operativa:",
            valor_inicial=actual
        )
        if nuevo and nuevo.strip():
            self.nodos[nid]["nombre"] = nuevo.strip()
            self._redibujar_todo()
            if self.on_selection_change:
                self.on_selection_change(nid)
            self._notificar_cambio()

    def _dialogo_cambiar_tipo_nodo(self) -> None:
        nid = self.nodo_seleccionado
        if nid is None or nid not in self.nodos:
            return
        tipos = list(COLORES_ZONA.keys())
        top = tk.Toplevel(self)
        top.title("Tipo de Zona")
        top.geometry("280x150")
        top.configure(bg="#0f172a")
        top.transient(self)
        top.grab_set()

        card = tk.Frame(top, bg="#1e293b", highlightthickness=1, highlightbackground="#334155", padx=16, pady=14)
        card.pack(fill="both", expand=True, padx=4, pady=4)

        tk.Label(card, text="Tipo de Zona Operativa:", bg="#1e293b", fg="#38bdf8", font=("Segoe UI", 10, "bold")).pack(pady=(0, 6))
        combo = ttk.Combobox(card, values=tipos, state="readonly", font=("Segoe UI", 9))
        combo.set(self.nodos[nid]["tipo"])
        combo.pack(pady=4, fill="x")

        def _guardar():
            self.nodos[nid]["tipo"] = combo.get()
            top.destroy()
            self._redibujar_todo()
            if self.on_selection_change:
                self.on_selection_change(nid)
            self._notificar_cambio()

        tk.Button(
            card, text="Aplicar Tipo", command=_guardar,
            bg="#2563eb", fg="white", font=("Segoe UI", 9, "bold"), bd=0, padx=14, pady=6, cursor="hand2"
        ).pack(pady=(10, 0))

        centrar_sobre_padre(top, self)
        self.wait_window(top)
        try:
            self.lift()
            self.focus_force()
        except Exception:
            pass

    def _dialogo_vincular_video_archivo(self) -> None:
        """Permite al usuario seleccionar un archivo de video para análisis en la zona."""
        nid = self.nodo_seleccionado
        if nid is None or nid not in self.nodos:
            self.lbl_tool_status.configure(
                text="⚠️ Haz clic en una zona primero antes de vincular un video grabado.",
                fg="#f59e0b"
            )
            return
        nodo = self.nodos[nid]

        from tkinter import filedialog
        ruta_archivo = filedialog.askopenfilename(
            parent=self,
            title=f"Seleccionar Video para Zona: '{nodo['nombre']}'",
            filetypes=[
                ("Videos Mineros", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.ts"),
                ("Todos los Archivos", "*.*")
            ]
        )
        if not ruta_archivo:
            return

        ruta_norm = os.path.normpath(ruta_archivo)
        nombre_base = os.path.splitext(os.path.basename(ruta_norm))[0]
        max_id = max([c["id"] for c in nodo["camaras"]], default=0) + 1

        nodo["camaras"].append({
            "id": max_id,
            "nombre": f"VID_{nodo['nombre']}_{max_id}",
            "uri_stream": ruta_norm,
            "protocolo": "FILE",
            "activo": True
        })
        self._redibujar_todo()
        if self.on_selection_change:
            self.on_selection_change(nid)
        self._notificar_cambio()

    def _dialogo_asociar_camara(self) -> None:
        """Compatibilidad: abre selección de video."""
        self._dialogo_vincular_video_archivo()

    def _notificar_cambio(self) -> None:
        if self.on_graph_change:
            self.on_graph_change()

    def _redibujar_todo(self) -> None:
        self.canvas.delete("all")
        self._dibujar_cuadricula()

        # 1. Imagen de fondo
        if self._bg_img_raw is not None and Image and ImageTk:
            cw = max(self.canvas.winfo_width(), 200)
            ch = max(self.canvas.winfo_height(), 200)
            img_res = self._bg_img_raw.resize((cw, ch), Image.Resampling.BILINEAR)
            self._bg_photo = ImageTk.PhotoImage(img_res)
            self.canvas.create_image(0, 0, image=self._bg_photo, anchor="nw", tags="bg")

        # 2. Aristas (Rutas dirigidas con flechas de sentido de acarreo)
        for i, a in enumerate(self.aristas):
            u = self.nodos.get(a["origen"])
            v = self.nodos.get(a["destino"])
            if u and v:
                ux, uy = u["x"], u["y"]
                vx, vy = v["x"], v["y"]

                es_sel = (i == self.arista_seleccionada)
                color = "#f59e0b" if es_sel else "#38bdf8"
                ancho = 5 if es_sel else 3
                arrow_shape = (16, 18, 6) if es_sel else (14, 16, 5)

                # Flecha dirigida
                self.canvas.create_line(
                    ux, uy, vx, vy,
                    fill=color, width=ancho,
                    arrow=tk.LAST, arrowshape=arrow_shape,
                    tags=("edge", f"edge_{i}")
                )

                # Etiqueta de distancia métrica en el centro
                mx = (ux + vx) / 2
                my = (uy + vy) / 2
                bg_fill = "#1e1b4b" if es_sel else "#0f172a"
                bd_color = "#f59e0b" if es_sel else "#38bdf8"
                self.canvas.create_rectangle(
                    mx - 24, my - 16, mx + 24, my - 2,
                    fill=bg_fill, outline=bd_color, width=1, tags=("edge_lbl_bg", f"edge_{i}")
                )
                self.canvas.create_text(
                    mx, my - 9, text=f"{a['distancia']}m",
                    font=("Segoe UI", 7, "bold"), fill="#f8fafc", tags=("edge_lbl", f"edge_{i}")
                )

        # 3. Nodos (Zonas operativas)
        r = 25
        for nid, n in self.nodos.items():
            x, y = n["x"], n["y"]
            tipo = n["tipo"]
            color = COLORES_ZONA.get(tipo, "#2563eb")
            borde = COLORES_BORDE.get(tipo, "#ffffff")
            es_sel = (nid == self.nodo_seleccionado)
            es_src = (nid == self.nodo_conectar_origen)

            # Anillo de selección
            if es_sel or es_src:
                halo_color = "#facc15" if es_src else "#60a5fa"
                self.canvas.create_oval(
                    x - r - 7, y - r - 7, x + r + 7, y + r + 7,
                    outline=halo_color, width=3, tags=("node_halo", f"nid_{nid}")
                )

            # Círculo base del nodo
            self.canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill=color, outline=borde, width=2,
                tags=("node_body", f"nid_{nid}")
            )

            # Texto superior: Nombre de la zona
            self.canvas.create_text(
                x, y - r - 12, text=n["nombre"],
                font=("Segoe UI", 9, "bold"), fill="#f8fafc",
                tags=("node_label", f"nid_{nid}")
            )

            # Badge interior: indicador de cantidad de videos vinculados
            cams = n.get("camaras", [])
            n_vids = len(cams)
            if n_vids > 0:
                self.canvas.create_text(
                    x, y, text=f"📁{n_vids}",
                    font=("Segoe UI", 8, "bold"), fill="#ffffff",
                    tags=("node_icon", f"nid_{nid}")
                )
            else:
                self.canvas.create_text(
                    x, y, text=tipo[:3],
                    font=("Segoe UI", 7, "bold"), fill="#ffffff",
                    tags=("node_icon", f"nid_{nid}")
                )
