"""
Panel de Control y Dispatch Topológico Minero (SCADA View).
Integra el lienzo con el selector Global/Selectivo y la gestión de cámaras y tránsitos.
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional, Set

try:
    import cv2
    from PIL import Image, ImageTk
except ImportError:
    cv2 = None
    Image = None
    ImageTk = None

from src.config import Settings, load_config
from src.database.db import get_session, migrate
from src.database.db_topology import RepositorioTopologia
from src.pipeline.topo_manager import TelemetriaTopologica, TopoCameraResourceManager
from src.ui.topo_canvas import TopologicalCanvas
from src.ui.topo_dialogs import ToastBanner, dialogo_input, dialogo_confirmar, centrar_sobre_padre


class TopologicalDispatchView(tk.Toplevel):
    """
    Ventana de Control Topológico de Zonas y Análisis de Video Minero.
    Permite modelar el plano, vincular videos por zona y controlar el alcance de análisis de la IA.
    """

    def __init__(self, parent, config: Optional[Settings] = None):
        super().__init__(parent)
        self.config = config or load_config()

        self.title("Mining Dispatch — Mapa Topológico y Control de Videos por Zonas")
        self.geometry("1240x780")
        self.minsize(980, 640)
        self.configure(bg="#0b0f19")
        self.protocol("WM_DELETE_WINDOW", self._on_cerrar)

        # Gestor de cómputo multi-video
        self.resource_mgr = TopoCameraResourceManager(self.config)

        # Estado del mapa y de análisis
        self.mapas_registrados: List[Dict[str, Any]] = []
        self.mapa_id: int = 1
        self.modo_analisis = tk.StringVar(value="GLOBAL")  # "GLOBAL" | "SELECTIVO"
        self.nodos_seleccionados_analisis: Set[int] = set()
        self._analisis_activo = False
        self._poll_eventos_id = None

        self._crear_ui()

        # Banner de notificación Toast moderno
        self.toast = ToastBanner(self)

        self._refrescar_lista_mapas()
        self._cargar_grafo_desde_bd()
        self._iniciar_polling_eventos()

    def _volver_a_inicio(self) -> None:
        """Pone en foco la ventana principal del sistema sin interrumpir análisis."""
        try:
            if hasattr(self, "master") and self.master:
                self.master.deiconify()
                self.master.lift()
                self.master.focus_force()
        except Exception:
            pass

    def _crear_ui(self) -> None:
        # ── Barra de herramientas superior ──────────────────────────────────────
        top_bar = tk.Frame(self, bg="#1e293b", height=50)
        top_bar.pack(fill="x", side="top")
        top_bar.pack_propagate(False)

        # Botón de navegación hacia ventana principal
        tk.Button(
            top_bar, text="⬅ Volver a Inicio", command=self._volver_a_inicio,
            font=("Segoe UI", 8, "bold"), bg="#334155", fg="#cbd5e1",
            activebackground="#475569", activeforeground="white",
            bd=0, padx=10, pady=5, cursor="hand2"
        ).pack(side="left", padx=(10, 4), pady=8)

        tk.Label(top_bar, text=" | ", fg="#475569", bg="#1e293b").pack(side="left")

        tk.Label(
            top_bar, text="DISPATCH SCADA", font=("Segoe UI", 11, "bold"),
            fg="#38bdf8", bg="#1e293b"
        ).pack(side="left", padx=(4, 6))

        tk.Label(top_bar, text=" | ", fg="#475569", bg="#1e293b").pack(side="left")

        # Selector de modelo de mapa topológico
        tk.Label(
            top_bar, text="🗺 Modelo Activo:", font=("Segoe UI", 9, "bold"),
            fg="#e2e8f0", bg="#1e293b"
        ).pack(side="left", padx=(6, 4))

        self.combo_mapas = ttk.Combobox(top_bar, state="readonly", width=22, font=("Segoe UI", 9))
        self.combo_mapas.pack(side="left", padx=4, pady=8)
        self.combo_mapas.bind("<<ComboboxSelected>>", self._al_cambiar_mapa_combo)

        tk.Button(
            top_bar, text="➕ Nuevo", command=self._dialogo_nuevo_mapa,
            font=("Segoe UI", 8, "bold"), bg="#10b981", fg="white",
            activebackground="#059669", activeforeground="white",
            bd=0, padx=8, pady=5, cursor="hand2"
        ).pack(side="left", padx=2, pady=8)

        tk.Button(
            top_bar, text="✏️ Renombrar", command=self._dialogo_renombrar_mapa,
            font=("Segoe UI", 8), bg="#334155", fg="white",
            activebackground="#475569", activeforeground="white",
            bd=0, padx=8, pady=5, cursor="hand2"
        ).pack(side="left", padx=2, pady=8)

        tk.Button(
            top_bar, text="🗑 Eliminar", command=self._dialogo_eliminar_mapa,
            font=("Segoe UI", 8), bg="#475569", fg="#fca5a5",
            activebackground="#dc2626", activeforeground="white",
            bd=0, padx=8, pady=5, cursor="hand2"
        ).pack(side="left", padx=2, pady=8)

        # Botones de persistencia (lado derecho)
        tk.Button(
            top_bar, text="💾 Guardar Cambios", command=self._guardar_grafo_en_bd,
            font=("Segoe UI", 9, "bold"), bg="#2563eb", fg="white",
            activebackground="#1d4ed8", activeforeground="white",
            bd=0, padx=14, pady=6, cursor="hand2"
        ).pack(side="right", padx=10, pady=8)

        tk.Button(
            top_bar, text="🔄 Recargar", command=self._cargar_grafo_desde_bd,
            font=("Segoe UI", 8), bg="#334155", fg="#cbd5e1",
            activebackground="#475569", activeforeground="white",
            bd=0, padx=10, pady=6, cursor="hand2"
        ).pack(side="right", padx=4, pady=8)

        # ── Cuerpo: Canvas a la izquierda, Panel a la derecha ──────────────────
        cuerpo = tk.Frame(self, bg="#0b0f19")
        cuerpo.pack(fill="both", expand=True, padx=8, pady=8)
        cuerpo.columnconfigure(0, weight=3)
        cuerpo.columnconfigure(1, weight=1, minsize=360)
        cuerpo.rowconfigure(0, weight=1)

        # 1. Lienzo Topológico
        self.canvas_topo = TopologicalCanvas(
            cuerpo,
            on_selection_change=self._al_seleccionar_nodo,
            on_graph_change=self._al_cambiar_grafo,
        )
        self.canvas_topo.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # 2. Panel Lateral de Gestión
        p_side = tk.Frame(cuerpo, bg="#111827", highlightthickness=1, highlightbackground="#1f2937")
        p_side.grid(row=0, column=1, sticky="nsew")
        p_side.pack_propagate(False)

        self._construir_panel_lateral(p_side)

    def _construir_panel_lateral(self, parent: tk.Frame) -> None:
        # Scrollable lateral
        canvas_s = tk.Canvas(parent, bg="#111827", highlightthickness=0)
        sb = tk.Scrollbar(parent, orient="vertical", command=canvas_s.yview)
        canvas_s.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas_s.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas_s, bg="#111827")
        canvas_s.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas_s.configure(scrollregion=canvas_s.bbox("all")))
        canvas_s.bind("<Configure>", lambda e: canvas_s.itemconfigure("all", width=e.width))

        # Scroll con mouse
        def _on_mousewheel(e):
            canvas_s.yview_scroll(int(-1 * (e.delta / 120)), "units")
        parent.bind("<Enter>", lambda e: canvas_s.bind_all("<MouseWheel>", _on_mousewheel))
        parent.bind("<Leave>", lambda e: canvas_s.unbind_all("<MouseWheel>"))

        # ── 1. SELECTOR DE ALCANCE DE ANÁLISIS ─────────────────────────────────
        f_scope = tk.LabelFrame(
            inner, text="1. Alcance de Análisis de Video",
            font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#1f2937", padx=10, pady=10
        )
        f_scope.pack(fill="x", padx=10, pady=(10, 6))

        tk.Radiobutton(
            f_scope, text="🌐 Modo Global (Todos los videos del yacimiento)",
            variable=self.modo_analisis, value="GLOBAL",
            command=self._actualizar_alcance,
            bg="#1f2937", fg="#f8fafc", selectcolor="#0f172a",
            activebackground="#1f2937", activeforeground="white", font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=2)

        tk.Radiobutton(
            f_scope, text="🎯 Modo Selectivo (Solo videos de zonas elegidas)",
            variable=self.modo_analisis, value="SELECTIVO",
            command=self._actualizar_alcance,
            bg="#1f2937", fg="#f8fafc", selectcolor="#0f172a",
            activebackground="#1f2937", activeforeground="white", font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=2)

        self.lbl_alcance_desc = tk.Label(
            f_scope, text="Modo Global activo: Todos los videos de todas las zonas serán analizados.",
            font=("Segoe UI", 8), fg="#94a3b8", bg="#1f2937", wraplength=310, justify="left"
        )
        self.lbl_alcance_desc.pack(anchor="w", pady=4)

        # Botones de control de ejecución
        btn_frame = tk.Frame(f_scope, bg="#1f2937")
        btn_frame.pack(fill="x", pady=(6, 2))

        self.btn_iniciar_ia = tk.Button(
            btn_frame, text="▶ Iniciar Análisis", command=self._iniciar_analisis_ia,
            font=("Segoe UI", 8, "bold"), bg="#16a34a", fg="white", bd=0, padx=10, pady=6, cursor="hand2"
        )
        self.btn_iniciar_ia.pack(side="left", fill="x", expand=True, padx=(0, 3))

        self.btn_analisis_batch = tk.Button(
            btn_frame, text="📦 Análisis Batch", command=self._iniciar_analisis_batch,
            font=("Segoe UI", 8, "bold"), bg="#2563eb", fg="white", bd=0, padx=10, pady=6, cursor="hand2"
        )
        self.btn_analisis_batch.pack(side="left", fill="x", expand=True, padx=(3, 3))

        self.btn_detener_ia = tk.Button(
            btn_frame, text="■ Detener", command=self._detener_analisis_ia,
            font=("Segoe UI", 8, "bold"), bg="#dc2626", fg="white", bd=0, padx=10, pady=6, cursor="hand2",
            state="disabled"
        )
        self.btn_detener_ia.pack(side="left", fill="x", expand=True, padx=(3, 0))

        # ── 2. INSPECTOR DEL NODO SELECCIONADO ─────────────────────────────────
        f_node = tk.LabelFrame(
            inner, text="2. Inspector y Edición de Zona",
            font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#1f2937", padx=10, pady=10
        )
        f_node.pack(fill="x", padx=10, pady=6)

        self.lbl_node_hint = tk.Label(
            f_node, text="👈 Haz clic en una zona en el lienzo para ver y editar sus propiedades.",
            font=("Segoe UI", 8, "italic"), fg="#f59e0b", bg="#1f2937", wraplength=310, justify="left"
        )
        self.lbl_node_hint.pack(anchor="w", pady=(0, 6))

        # Nombre editable
        tk.Label(
            f_node, text="Nombre / Identificador de Zona:",
            font=("Segoe UI", 8), fg="#cbd5e1", bg="#1f2937"
        ).pack(anchor="w", pady=(0, 2))

        self.var_nodo_nombre = tk.StringVar(value="")
        self.ent_nodo_nombre = tk.Entry(
            f_node, textvariable=self.var_nodo_nombre,
            font=("Segoe UI", 9, "bold"), bg="#0f172a", fg="#38bdf8",
            insertbackground="white", bd=1, relief="solid", state="disabled"
        )
        self.ent_nodo_nombre.pack(fill="x", pady=(0, 6))
        self.ent_nodo_nombre.bind("<KeyRelease>", self._al_editar_nombre_nodo)

        # Tipo editable
        tk.Label(
            f_node, text="Tipo Operativo de Zona:",
            font=("Segoe UI", 8), fg="#cbd5e1", bg="#1f2937"
        ).pack(anchor="w", pady=(0, 2))

        self.var_nodo_tipo = tk.StringVar(value="")
        self.combo_nodo_tipo = ttk.Combobox(
            f_node, textvariable=self.var_nodo_tipo,
            values=["CARGUIO", "CHANCADORA", "BOTADERO", "INTERSECCION", "TALLER"],
            state="disabled", font=("Segoe UI", 8)
        )
        self.combo_nodo_tipo.pack(fill="x", pady=(0, 6))
        self.combo_nodo_tipo.bind("<<ComboboxSelected>>", self._al_cambiar_tipo_nodo)

        # Botones de acción directa sobre el nodo
        f_node_actions = tk.Frame(f_node, bg="#1f2937")
        f_node_actions.pack(fill="x", pady=(2, 6))

        self.btn_trazar_ruta = tk.Button(
            f_node_actions, text="🔗 Conectar con Línea", command=self._conectar_nodo_actual,
            font=("Segoe UI", 7, "bold"), bg="#2563eb", fg="white", bd=0, padx=6, pady=4, cursor="hand2",
            state="disabled"
        )
        self.btn_trazar_ruta.pack(side="left", padx=(0, 4))

        self.btn_eliminar_nodo = tk.Button(
            f_node_actions, text="🗑 Eliminar Zona", command=self.canvas_topo._eliminar_nodo_seleccionado,
            font=("Segoe UI", 7), bg="#475569", fg="#f8fafc", bd=0, padx=6, pady=4, cursor="hand2",
            state="disabled"
        )
        self.btn_eliminar_nodo.pack(side="left")

        # Checkbox para incluir en modo selectivo
        self.var_nodo_en_selectivo = tk.BooleanVar(value=False)
        self.chk_selectivo = tk.Checkbutton(
            f_node, text="Incluir en análisis selectivo",
            variable=self.var_nodo_en_selectivo, command=self._toggle_nodo_selectivo,
            bg="#1f2937", fg="#f1f5f9", selectcolor="#0f172a",
            activebackground="#1f2937", activeforeground="white", font=("Segoe UI", 8),
            state="disabled"
        )
        self.chk_selectivo.pack(anchor="w", pady=(4, 6))

        # Archivos de Video Vinculados a la Zona
        tk.Label(
            f_node, text="Archivos de Video Vinculados a la Zona:",
            font=("Segoe UI", 8, "bold"), fg="#cbd5e1", bg="#1f2937"
        ).pack(anchor="w", pady=(8, 2))

        cols_vids = ("id", "nombre", "stream")
        self.tree_cams = ttk.Treeview(f_node, columns=cols_vids, show="headings", height=4)
        self.tree_cams.heading("id", text="ID")
        self.tree_cams.heading("nombre", text="Video")
        self.tree_cams.heading("stream", text="Ruta del Archivo")
        self.tree_cams.column("id", width=30, anchor="center")
        self.tree_cams.column("nombre", width=105)
        self.tree_cams.column("stream", width=195)
        self.tree_cams.pack(fill="x", pady=2)

        # Botones de gestión de videos
        f_cambtn = tk.Frame(f_node, bg="#1f2937")
        f_cambtn.pack(fill="x", pady=4)

        self.btn_add_video = tk.Button(
            f_cambtn, text="📁 Vincular Video", command=self.canvas_topo._dialogo_vincular_video_archivo,
            font=("Segoe UI", 7, "bold"), bg="#2563eb", fg="white", bd=0, padx=8, pady=4, cursor="hand2",
            state="disabled"
        )
        self.btn_add_video.pack(side="left", padx=(0, 4))

        self.btn_preview = tk.Button(
            f_cambtn, text="▶ Previa", command=self._previsualizar_fuente_seleccionada,
            font=("Segoe UI", 7), bg="#334155", fg="#f8fafc", bd=0, padx=8, pady=4, cursor="hand2",
            state="disabled"
        )
        self.btn_preview.pack(side="left", padx=(0, 4))

        self.btn_del_cam = tk.Button(
            f_cambtn, text="🗑 Quitar", command=self._eliminar_camara_seleccionada,
            font=("Segoe UI", 7), bg="#475569", fg="#f8fafc", bd=0, padx=8, pady=4, cursor="hand2",
            state="disabled"
        )
        self.btn_del_cam.pack(side="left")

        # ── 3. MONITOR DE TRANSITOS Y TIEMPOS DE CICLO ─────────────────────────
        f_transit = tk.LabelFrame(
            inner, text="3. Auditoría de Tránsitos en Vivo",
            font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#1f2937", padx=10, pady=10
        )
        f_transit.pack(fill="x", padx=10, pady=6)

        cols_tr = ("equipo", "tramo", "tiempo", "vel")
        self.tree_transitos = ttk.Treeview(f_transit, columns=cols_tr, show="headings", height=5)
        self.tree_transitos.heading("equipo", text="Equipo")
        self.tree_transitos.heading("tramo", text="Tramo (Origen -> Destino)")
        self.tree_transitos.heading("tiempo", text="Tiempo")
        self.tree_transitos.heading("vel", text="Velocidad")
        self.tree_transitos.column("equipo", width=70)
        self.tree_transitos.column("tramo", width=140)
        self.tree_transitos.column("tiempo", width=55, anchor="center")
        self.tree_transitos.column("vel", width=55, anchor="center")
        self.tree_transitos.pack(fill="x", pady=2)

    # ── Métodos de sincronización y gestión de múltiples mapas ───────────────────

    def _refrescar_lista_mapas(self) -> None:
        """Carga la lista de mapas disponibles desde la BD y actualiza el ComboBox."""
        try:
            with get_session() as session:
                repo = RepositorioTopologia(session)
                mapas = repo.listar_mapas()
                if not mapas:
                    mapa_def = repo.obtener_o_crear_mapa_defecto()
                    session.commit()
                    mapas = repo.listar_mapas()
                self.mapas_registrados = mapas

            valores = [f"{m['id']}: {m['nombre']}" for m in self.mapas_registrados]
            self.combo_mapas["values"] = valores

            # Sincronizar selección actual
            indice_sel = 0
            for idx, m in enumerate(self.mapas_registrados):
                if m["id"] == self.mapa_id:
                    indice_sel = idx
                    break
            if valores:
                self.combo_mapas.current(indice_sel)
                self.mapa_id = self.mapas_registrados[indice_sel]["id"]
        except Exception as e:
            print(f"[ERROR REFRESCAR MAPAS] {e}")

    def _al_cambiar_mapa_combo(self, event=None) -> None:
        """Manejador cuando el usuario selecciona otro modelo de mapa en el ComboBox."""
        sel = self.combo_mapas.get()
        if not sel:
            return
        try:
            nuevo_id = int(sel.split(":")[0].strip())
            if nuevo_id != self.mapa_id:
                if self._analisis_activo:
                    self._detener_analisis_ia()
                self.mapa_id = nuevo_id
                self._cargar_grafo_desde_bd()
        except Exception as e:
            print(f"[ERROR CAMBIO MAPA] {e}")

    def _dialogo_nuevo_mapa(self) -> None:
        """Solicita el nombre para un nuevo mapa y lo persiste en la base de datos."""
        nombre = dialogo_input(
            self,
            titulo="Nuevo Modelo Topológico",
            prompt="Ingresa el nombre descriptivo para el nuevo mapa de mina:",
            placeholder="Ej: Tajo Abierto - Fase 2"
        )
        if not nombre or not nombre.strip():
            return

        try:
            with get_session() as session:
                repo = RepositorioTopologia(session)
                nuevo = repo.crear_mapa(nombre.strip())
                session.commit()
                self.mapa_id = nuevo.id

            if self._analisis_activo:
                self._detener_analisis_ia()

            self._refrescar_lista_mapas()
            self._cargar_grafo_desde_bd()
            self.toast.mostrar(f"✓ Modelo '{nombre.strip()}' creado. Ya puedes añadir zonas y trazar rutas.", "success")
        except Exception as e:
            self.toast.mostrar(f"Error al crear mapa: {e}", "error")

    def _dialogo_renombrar_mapa(self) -> None:
        """Permite renombrar el modelo de mapa topológico activo."""
        nombre_actual = ""
        for m in self.mapas_registrados:
            if m["id"] == self.mapa_id:
                nombre_actual = m["nombre"]
                break

        nuevo_nombre = dialogo_input(
            self,
            titulo="Renombrar Modelo",
            prompt=f"Ingresa el nuevo nombre para el mapa (ID: {self.mapa_id}):",
            valor_inicial=nombre_actual
        )
        if not nuevo_nombre or not nuevo_nombre.strip() or nuevo_nombre.strip() == nombre_actual:
            return

        try:
            with get_session() as session:
                repo = RepositorioTopologia(session)
                ok = repo.renombrar_mapa(self.mapa_id, nuevo_nombre.strip())
                session.commit()

            if ok:
                self._refrescar_lista_mapas()
                self.toast.mostrar(f"✓ Modelo renombrado a '{nuevo_nombre.strip()}'", "info")
        except Exception as e:
            self.toast.mostrar(f"Error al renombrar: {e}", "error")

    def _dialogo_eliminar_mapa(self) -> None:
        """Elimina el modelo de mapa topológico actual tras confirmación del operador."""
        if len(self.mapas_registrados) <= 1:
            self.toast.mostrar("Acción no permitida: Debe haber al menos un modelo de mapa guardado.", "warning")
            return

        nombre_actual = f"Mapa {self.mapa_id}"
        for m in self.mapas_registrados:
            if m["id"] == self.mapa_id:
                nombre_actual = m["nombre"]
                break

        confirm = dialogo_confirmar(
            self,
            titulo="Eliminar Modelo de Mina",
            mensaje=f"¿Estás seguro de eliminar el modelo '{nombre_actual}' (ID: {self.mapa_id}) con todas sus zonas, rutas y videos vinculados?\n\nEsta acción no se puede deshacer.",
            texto_confirmar="Eliminar Mapa",
            es_peligroso=True
        )
        if not confirm:
            return

        try:
            if self._analisis_activo:
                self._detener_analisis_ia()

            with get_session() as session:
                repo = RepositorioTopologia(session)
                repo.eliminar_mapa(self.mapa_id)
                session.commit()

            self._refrescar_lista_mapas()
            if self.mapas_registrados:
                self.mapa_id = self.mapas_registrados[0]["id"]
            self._cargar_grafo_desde_bd()
            self.toast.mostrar(f"✓ Modelo '{nombre_actual}' eliminado correctamente.", "info")
        except Exception as e:
            self.toast.mostrar(f"Error al eliminar mapa: {e}", "error")

    def _cargar_grafo_desde_bd(self) -> None:
        try:
            migrate()
            with get_session() as session:
                repo = RepositorioTopologia(session)
                mapas = repo.listar_mapas()
                ids_existentes = [m["id"] for m in mapas]
                if not ids_existentes:
                    mapa = repo.obtener_o_crear_mapa_defecto()
                    session.commit()
                    self.mapa_id = mapa.id
                elif self.mapa_id not in ids_existentes:
                    self.mapa_id = ids_existentes[0]

                datos = repo.cargar_grafo(self.mapa_id)

                self.canvas_topo.nodos = datos["nodos"]
                self.canvas_topo.aristas = datos["aristas"]
                self.canvas_topo.imagen_fondo_path = datos["fondo"]

                if datos["fondo"] and os.path.exists(datos["fondo"]):
                    try:
                        from PIL import Image
                        self.canvas_topo._bg_img_raw = Image.open(datos["fondo"])
                    except Exception:
                        self.canvas_topo._bg_img_raw = None
                else:
                    self.canvas_topo._bg_img_raw = None

                self.canvas_topo.nodo_seleccionado = None
                self.canvas_topo.arista_seleccionada = None
                self.canvas_topo._redibujar_todo()
                self._actualizar_metadatos_en_engine()
                self._al_seleccionar_nodo(None)
        except Exception as e:
            print(f"[TOPO BD ERROR] No se pudo cargar topología: {e}")

    def _guardar_grafo_en_bd(self) -> None:
        try:
            with get_session() as session:
                repo = RepositorioTopologia(session)
                nodos_list = list(self.canvas_topo.nodos.values())
                repo.guardar_grafo(
                    self.mapa_id,
                    nodos_list,
                    self.canvas_topo.aristas,
                    fondo_path=self.canvas_topo.imagen_fondo_path
                )
                session.commit()

            self._actualizar_metadatos_en_engine()
            self._refrescar_lista_mapas()

            nombre_mapa = f"Mapa {self.mapa_id}"
            for m in self.mapas_registrados:
                if m["id"] == self.mapa_id:
                    nombre_mapa = m["nombre"]
                    break

            # Notificación elegante sin bloquear ni minimizar la ventana
            self.toast.mostrar(f"✓ Modelo '{nombre_mapa}' guardado exitosamente.", "success")

            try:
                self.lift()
                self.focus_force()
            except Exception:
                pass
        except Exception as e:
            self.toast.mostrar(f"Error al guardar: {e}", "error")

    def _actualizar_metadatos_en_engine(self) -> None:
        self.resource_mgr.actualizar_metadatos_red(
            self.canvas_topo.nodos, self.canvas_topo.aristas
        )

    # ── Callbacks de interacción y Canvas ───────────────────────────────────────

    def _al_seleccionar_nodo(self, nodo_id: Optional[int]) -> None:
        if nodo_id is None or nodo_id not in self.canvas_topo.nodos:
            self.lbl_node_hint.configure(
                text="👈 Haz clic en una zona en el lienzo para ver y editar sus propiedades.",
                fg="#f59e0b"
            )
            self.var_nodo_nombre.set("")
            self.var_nodo_tipo.set("")
            self.ent_nodo_nombre.configure(state="disabled")
            self.combo_nodo_tipo.configure(state="disabled")
            self.btn_trazar_ruta.configure(state="disabled")
            self.btn_eliminar_nodo.configure(state="disabled")
            self.btn_add_video.configure(state="disabled")
            self.btn_preview.configure(state="disabled")
            self.btn_del_cam.configure(state="disabled")
            self.chk_selectivo.configure(state="disabled")
            self.var_nodo_en_selectivo.set(False)
            for r in self.tree_cams.get_children():
                self.tree_cams.delete(r)
            return

        nodo = self.canvas_topo.nodos[nodo_id]
        self.lbl_node_hint.configure(
            text=f"✓ Zona activa: '{nodo['nombre']}' ({nodo['tipo']})",
            fg="#38bdf8"
        )
        self.var_nodo_nombre.set(nodo["nombre"])
        self.var_nodo_tipo.set(nodo["tipo"])
        self.ent_nodo_nombre.configure(state="normal")
        self.combo_nodo_tipo.configure(state="readonly")
        self.btn_trazar_ruta.configure(state="normal")
        self.btn_eliminar_nodo.configure(state="normal")
        self.btn_add_video.configure(state="normal")
        self.btn_preview.configure(state="normal")
        self.btn_del_cam.configure(state="normal")
        self.chk_selectivo.configure(state="normal")
        self.var_nodo_en_selectivo.set(nodo_id in self.nodos_seleccionados_analisis)

        self._refrescar_tabla_camaras(nodo)

    def _al_editar_nombre_nodo(self, event=None) -> None:
        nid = self.canvas_topo.nodo_seleccionado
        if nid is not None and nid in self.canvas_topo.nodos:
            nuevo = self.var_nodo_nombre.get().strip()
            if nuevo:
                self.canvas_topo.nodos[nid]["nombre"] = nuevo
                self.canvas_topo._redibujar_todo()
                self._actualizar_metadatos_en_engine()

    def _al_cambiar_tipo_nodo(self, event=None) -> None:
        nid = self.canvas_topo.nodo_seleccionado
        if nid is not None and nid in self.canvas_topo.nodos:
            nuevo_tipo = self.var_nodo_tipo.get()
            if nuevo_tipo:
                self.canvas_topo.nodos[nid]["tipo"] = nuevo_tipo
                self.canvas_topo._redibujar_todo()
                self._actualizar_metadatos_en_engine()

    def _conectar_nodo_actual(self) -> None:
        nid = self.canvas_topo.nodo_seleccionado
        if nid is not None:
            self.canvas_topo.iniciar_trazado_ruta_desde(nid)

    def _al_cambiar_grafo(self) -> None:
        self._actualizar_metadatos_en_engine()

    def _refrescar_tabla_camaras(self, nodo: Dict[str, Any]) -> None:
        for r in self.tree_cams.get_children():
            self.tree_cams.delete(r)
        for c in nodo.get("camaras", []):
            uri = c.get("uri_stream", "")
            self.tree_cams.insert("", "end", values=(c["id"], c["nombre"], uri))

    def _previsualizar_fuente_seleccionada(self) -> None:
        """Abre un cuadro de diálogo con un fotograma y metadatos del archivo de video."""
        sel = self.tree_cams.selection()
        if not sel:
            self.toast.mostrar("Selecciona un archivo de video en la lista para previsualizarlo.", "warning")
            return
        vals = self.tree_cams.item(sel[0], "values")
        nombre = vals[1]
        uri = vals[2]

        if cv2 is None or Image is None or ImageTk is None:
            self.toast.mostrar("OpenCV o Pillow no están disponibles para renderizar la previsualización.", "error")
            return

        cap = cv2.VideoCapture(uri)
        if not cap.isOpened():
            self.toast.mostrar(f"No se pudo acceder al archivo de video: {os.path.basename(uri)}", "error")
            return

        ret, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if not ret or frame is None:
            self.toast.mostrar("No se pudo decodificar un cuadro del video.", "error")
            return

        top = tk.Toplevel(self)
        top.title(f"Previsualización: {nombre}")
        top.geometry("640x480")
        top.minsize(500, 380)
        top.configure(bg="#0b0f19")
        top.transient(self)

        info_str = f"Resolución: {w}x{h} | FPS: {fps:.1f}"
        if total_frames > 0:
            dur_seg = total_frames / max(fps, 1.0)
            info_str += f" | Cuadros: {total_frames} (~{dur_seg:.1f}s)"
        tk.Label(top, text=info_str, font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#0b0f19").pack(pady=6)
        tk.Label(top, text=f"Origen: {uri}", font=("Segoe UI", 7), fg="#94a3b8", bg="#0b0f19", wraplength=600).pack(pady=(0, 6))

        aspect = w / max(h, 1)
        nw = 580
        nh = int(nw / aspect)
        if nh > 350:
            nh = 350
            nw = int(nh * aspect)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        img_pil = Image.fromarray(frame_resized)
        photo = ImageTk.PhotoImage(img_pil)

        lbl_img = tk.Label(top, image=photo, bg="#000000")
        lbl_img.image = photo
        lbl_img.pack(pady=4)

        tk.Button(
            top, text="Cerrar", command=top.destroy,
            bg="#334155", fg="white", bd=0, padx=14, pady=5, font=("Segoe UI", 8, "bold"), cursor="hand2"
        ).pack(pady=6)

        centrar_sobre_padre(top, self)

    def _eliminar_camara_seleccionada(self) -> None:
        nid = self.canvas_topo.nodo_seleccionado
        if nid is None or nid not in self.canvas_topo.nodos:
            return
        sel = self.tree_cams.selection()
        if not sel:
            return
        vals = self.tree_cams.item(sel[0], "values")
        cam_id = int(vals[0])

        nodo = self.canvas_topo.nodos[nid]
        nodo["camaras"] = [c for c in nodo["camaras"] if c["id"] != cam_id]
        self._refrescar_tabla_camaras(nodo)
        self.canvas_topo._redibujar_todo()
        self._actualizar_metadatos_en_engine()

    def _toggle_nodo_selectivo(self) -> None:
        nid = self.canvas_topo.nodo_seleccionado
        if nid is None:
            return
        if self.var_nodo_en_selectivo.get():
            self.nodos_seleccionados_analisis.add(nid)
        else:
            self.nodos_seleccionados_analisis.discard(nid)
        self._actualizar_alcance()

    def _actualizar_alcance(self) -> None:
        modo = self.modo_analisis.get()
        if modo == "GLOBAL":
            self.lbl_alcance_desc.configure(
                text="Modo Global activo: Todos los videos de todas las zonas del yacimiento serán analizados.",
                fg="#38bdf8"
            )
        else:
            count = len(self.nodos_seleccionados_analisis)
            self.lbl_alcance_desc.configure(
                text=f"Modo Selectivo activo: Análisis restringido a los videos de {count} zona(s) activa(s).",
                fg="#f59e0b"
            )

        # Si el análisis está corriendo en vivo, sincronizar en caliente
        if self._analisis_activo:
            self._aplicar_workers()

    # ── Control de Inferencia Topológica ────────────────────────────────────────

    def _compilar_lista_camaras(self) -> List[Dict[str, Any]]:
        todas = []
        for nid, nodo in self.canvas_topo.nodos.items():
            for c in nodo.get("camaras", []):
                uri = c.get("uri_stream", "")
                todas.append({
                    "id": c["id"],
                    "nodo_id": nid,
                    "nombre": c["nombre"],
                    "uri_stream": uri,
                    "protocolo": "FILE",
                    "activo": c.get("activo", True),
                })
        return todas

    def _iniciar_analisis_ia(self) -> None:
        videos = self._compilar_lista_camaras()
        if not videos:
            self.toast.mostrar(
                "Sin videos: Vincula al menos una grabación (.mp4) a una zona usando '📁 Vincular Video'.",
                "warning",
                duracion_ms=4500
            )
            return

        self._analisis_activo = True
        self.btn_iniciar_ia.configure(state="disabled", bg="#475569")
        self.btn_detener_ia.configure(state="normal")
        self._aplicar_workers()
        self.toast.mostrar("▶ Análisis de IA en ejecución sobre los videos de las zonas activas.", "success")

    def _aplicar_workers(self) -> None:
        camaras = self._compilar_lista_camaras()
        modo = self.modo_analisis.get()

        if modo == "GLOBAL":
            self.resource_mgr.set_modo_global(camaras)
        else:
            self.resource_mgr.set_modo_selectivo(self.nodos_seleccionados_analisis, camaras)

    def _detener_analisis_ia(self) -> None:
        if self._analisis_activo:
            self._analisis_activo = False
            self.resource_mgr.shutdown()
            self.btn_iniciar_ia.configure(state="normal", bg="#16a34a")
            self.btn_detener_ia.configure(state="disabled")
            self.btn_analisis_batch.configure(state="normal", bg="#2563eb")
            self.toast.mostrar("⏹ Análisis de IA detenido.", "info")
        else:
            self.resource_mgr.shutdown()
            self.btn_iniciar_ia.configure(state="normal", bg="#16a34a")
            self.btn_detener_ia.configure(state="disabled")
            self.btn_analisis_batch.configure(state="normal", bg="#2563eb")

    def _iniciar_analisis_batch(self) -> None:
        """Envía todos los videos a la vista principal para análisis batch."""
        videos = self._compilar_lista_camaras()
        if not videos:
            self.toast.mostrar(
                "Sin videos: Vincula al menos una grabación (.mp4) a una zona usando '📁 Vincular Video'.",
                "warning",
                duracion_ms=4500
            )
            return

        # Volver a la ventana principal
        self._volver_a_inicio()

        # Cargar videos en la vista principal uno por uno
        if hasattr(self, "master") and self.master:
            from src.batch.jobs import GestorJobs
            if not hasattr(self.master, "_gestor") or self.master._gestor is None:
                self.toast.mostrar("La vista principal aún no está lista. Intenta de nuevo.", "warning")
                return

            gestor = self.master._gestor
            videos_procesados = 0
            videos_creados = []

            # Activar indicador visual en vista principal
            if hasattr(self.master, "actualizar_estado_topo"):
                self.master.actualizar_estado_topo(True, videos)

            for video in videos:
                try:
                    info = gestor.crear_job(
                        ruta_video=video["uri_stream"],
                        guardar_db=True,
                        usar_ocr=False,
                        usar_clasificador=False,
                        track_skip=3,
                        track_imgsz=320,
                    )
                    videos_procesados += 1
                    videos_creados.append({
                        "id": info["job_id"],
                        "nombre": info["nombre"],
                        "estado": "procesando"
                    })
                except Exception as e:
                    print(f"[BATCH] Error procesando {video['nombre']}: {e}")

            self.toast.mostrar(
                f"📦 Análisis batch iniciado: {videos_procesados} videos enviados a procesamiento.",
                "success",
                duracion_ms=5000
            )

            # Actualizar la lista de videos en la vista principal
            if hasattr(self.master, "actualizar_estado_topo"):
                self.master.actualizar_estado_topo(True, videos_creados)

    def _iniciar_polling_eventos(self) -> None:
        if self._analisis_activo:
            eventos = self.resource_mgr.drenar_eventos()
            for ev in eventos:
                if ev.transito is not None:
                    self._registrar_transito_ui(ev.transito)

        self._poll_eventos_id = self.after(600, self._iniciar_polling_eventos)

    def _registrar_transito_ui(self, tr) -> None:
        u_nom = self.canvas_topo.nodos.get(tr.nodo_origen_id, {}).get("nombre", f"Nodo_{tr.nodo_origen_id}")
        v_nom = self.canvas_topo.nodos.get(tr.nodo_destino_id, {}).get("nombre", f"Nodo_{tr.nodo_destino_id}")
        tramo_str = f"{u_nom} -> {v_nom}"
        dur_str = f"{tr.duracion_segundos:.0f}s"
        vel_str = f"{tr.velocidad_media_kmh:.1f} km/h"

        self.tree_transitos.insert("", 0, values=(tr.equipo_id, tramo_str, dur_str, vel_str))
        if len(self.tree_transitos.get_children()) > 50:
            self.tree_transitos.delete(self.tree_transitos.get_children()[-1])

        # Persistir tránsito en BD
        try:
            with get_session() as session:
                repo = RepositorioTopologia(session)
                repo.registrar_transito({
                    "equipo_id": tr.equipo_id,
                    "tipo_equipo": tr.equipo_id.split("_")[0] if "_" in tr.equipo_id else "camion",
                    "nodo_origen_id": tr.nodo_origen_id,
                    "nodo_destino_id": tr.nodo_destino_id,
                    "ts_salida": tr.ts_salida,
                    "ts_llegada": tr.ts_llegada,
                    "duracion_segundos": tr.duracion_segundos,
                    "velocidad_media_kmh": tr.velocidad_media_kmh,
                    "estado_carga": tr.estado_carga,
                    "cumplimiento_nominal": tr.cumplimiento_nominal,
                })
                session.commit()
        except Exception as e:
            print(f"[TRANSITO BD ERROR] {e}")

    def _on_cerrar(self) -> None:
        if self._poll_eventos_id is not None:
            self.after_cancel(self._poll_eventos_id)
        self._detener_analisis_ia()
        if hasattr(self, "master") and hasattr(self.master, "_topo_win"):
            self.master._topo_win = None
        self.destroy()
