"""
Interfaz de escritorio para análisis de video con IA.

Una sola ventana: cargar video → analiza en segundo plano → muestra
el resultado ahí mismo. Sin pestañas, sin preguntar rutas, con historial.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def _configurar_tcl_tk() -> None:
    base = Path(sys.base_prefix)
    if not os.environ.get("TCL_LIBRARY"):
        for candidato in (base / "tcl" / "tcl8.6", base / "lib" / "tcl8.6"):
            if (candidato / "init.tcl").exists():
                os.environ["TCL_LIBRARY"] = str(candidato)
                break
    if not os.environ.get("TK_LIBRARY"):
        for candidato in (base / "tk" / "tk8.6", base / "lib" / "tk8.6"):
            if (candidato / "tk.tcl").exists():
                os.environ["TK_LIBRARY"] = str(candidato)
                break


_configurar_tcl_tk()

if getattr(sys, "frozen", False):
    # En el .exe los recursos viven junto al ejecutable, no en _internal.
    RAIZ_PROYECTO = Path(sys.executable).resolve().parent
else:
    RAIZ_PROYECTO = Path(__file__).resolve().parents[2]

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from src.batch.jobs import GestorJobs
from src.config import load_config
from src.pipeline.runner import EventoUI

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


# ── Tema morado dark mode moderno ──────────────────────────────────────────────

T = {
    "bg":           "#0f0f1a",           # Fondo base muy oscuro con tinte morado
    "panel":        "#1a1a2e",           # Superficie panel (morado oscuro)
    "panel_alt":    "#2d2d44",           # Superficie alt (hover states)
    "border":       "#4a4a6a",           # Bordes sutiles
    "text":         "#e2e2e8",           # Texto primario (off-white)
    "text_dim":     "#a0a0b0",           # Texto secundario (muted)
    "accent":       "#8b5cf6",           # Accent morado (violet-500)
    "accent_light": "#ede9fe",           # Accent light (violet-100)
    "success":      "#10b981",           # Success (emerald-500)
    "success_light":"#d1fae5",           # Success light
    "warning":      "#f59e0b",           # Warning (amber-500)
    "warning_light":"#fef3c7",           # Warning light
    "danger":       "#ef4444",           # Danger (red-500)
    "danger_light": "#fee2e2",           # Danger light
    "track":        "#2d2d44",           # Track/inputs
}

ESTADO_INFO = {
    "pendiente":       ("En espera",        T["text_dim"],   "◐"),
    "procesando":      ("Analizando...",     T["accent"],    "▶"),
    "generando_video": ("Generando video",   T["accent"],    "◈"),
    "completado":      ("Confirmado",       T["success"],   "✓"),
    "revision":        ("Revisión sugerida", T["warning"],   "⚠"),
    "verificar":       ("Verificar",        T["danger"],     "◉"),
    "error":           ("Error",            T["danger"],    "✗"),
    "cancelado":       ("Cancelado",        T["warning"],   "⊘"),
}

TIPO_COLOR = {
    "APARICION":   T["success"],
    "DESAPARICION": T["danger"],
    "ZONA":        T["warning"],
}


# ── Helpers simples ─────────────────────────────────────────────────────────────

def btn(parent, text, command, color="accent", width=None):
    """Botón moderno con tema morado dark mode."""
    bg = T.get(color, T["accent"])
    b = tk.Button(parent, text=text, command=command, font=("Segoe UI", 9, "bold"),
                  bg=bg, fg="white", activebackground=T["panel_alt"], activeforeground="white",
                  bd=0, relief="flat", padx=16, pady=8, cursor="hand2")
    if width:
        b.configure(width=width)
    return b


def lbl(parent, text="", font=("Segoe UI", 9), fg=None, bg=None, **kw):
    return tk.Label(parent, text=text, font=font,
                    fg=fg or T["text"], bg=bg or T["panel"], **kw)


def seccion(parent, titulo):
    """Cabecera de sección con título y línea separadora."""
    f = tk.Frame(parent, bg=T["panel"])
    f.pack(fill="x")
    lbl(f, text=titulo, font=("Segoe UI", 9, "bold"), fg=T["text"]).pack(anchor="w")
    tk.Frame(f, bg=T["border"], height=1).pack(fill="x", pady=(3, 0))
    return f


# ── Ventana principal ──────────────────────────────────────────────────────────

class AplicacionDesk(tk.Tk):

    def __init__(self) -> None:
        super().__init__()
        self.config_app = load_config()

        self.title("Análisis de Video con IA")
        self.geometry("1200x720")
        self.minsize(900, 600)
        self.configure(bg=T["bg"])
        self._icono()

        # Estado de procesamiento y selección
        self._gestor: GestorJobs | None = None
        self._job_en_proceso: int | None = None     # Job analizándose actualmente
        self._job_seleccionado: int | None = None   # Job seleccionado en UI / historial
        self._poll_id = None
        self._t_inicio = 0.0
        self._cargando = False  # evita doble carga

        # Variables de configuración (inicializadas aquí para evitar errores)
        self.var_guardar = tk.BooleanVar(value=True)
        self.var_ocr = tk.BooleanVar(value=self.config_app.ocr_habilitado)
        self.var_clasif = tk.BooleanVar(value=self.config_app.clasificador_habilitado)
        self.var_skip = tk.StringVar(value=str(self.config_app.track_skip))
        self.var_imgsz = tk.StringVar(value=str(self.config_app.track_imgsz))

        # Reproductor
        self._player_cap = None
        self._player_playing = False
        self._player_frame = 0
        self._player_total = 0
        self._player_fps = 30.0
        self._player_after = None
        self._player_photo = None
        self._player_vel_idx = 2  # x1.0 por defecto
        self._player_seeking = False
        self._user_dragging_slider = False
        self._canvas_img_id = None

        self._crear_ui()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

        # Inicializar gestor diferido
        self.after(100, self._init_gestor)

    def _icono(self) -> None:
        icono = RAIZ_PROYECTO / "logo.ico"
        if sys.platform == "win32" and icono.exists():
            try:
                self.iconbitmap(str(icono))
            except tk.TclError:
                pass

    def _init_gestor(self) -> None:
        try:
            self._gestor = GestorJobs(self.config_app)
            # Inicializar historial YouTube
            self._hist_items_youtube = {}
            self._refrescar_historial()
            self._iniciar_poll()
            # Inicializar chip de IA
            self._actualizar_chip_ai("inactiva")
        except Exception as e:
            print(f"[UI] Error inicializando gestor: {e}")

    # ── Construcción de la UI ──────────────────────────────────────────────────

    def _crear_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._toolbar()
        self._cuerpo()
        self._barra_eventos()

    def _toolbar(self) -> None:
        bar = tk.Frame(self, bg=T["panel"], height=56)
        bar.grid(row=0, column=0, sticky="ew")
        bar.pack_propagate(False)

        tk.Frame(bar, bg=T["border"], height=1).pack(side="bottom", fill="x")

        inner = tk.Frame(bar, bg=T["panel"])
        inner.pack(fill="x", padx=16, pady=10)

        # Logo/Título
        title_frame = tk.Frame(inner, bg=T["panel"])
        title_frame.pack(side="left", padx=(0, 24))

        lbl(title_frame, text="🎬", font=("Segoe UI", 14), fg=T["accent"], bg=T["panel"]).pack(side="left")
        lbl(title_frame, text="IA-Dis", font=("Segoe UI", 12, "bold"),
            fg=T["text"], bg=T["panel"]).pack(side="left", padx=(4, 0))

        # Botones principales
        self.b_cargar = btn(inner, "Cargar Video", self._cargar_video, "accent")
        self.b_cargar.pack(side="left", padx=(0, 8))

        self.b_detener = btn(inner, "Detener", self._detener, "danger")
        self.b_detener.pack(side="left", padx=(0, 8))
        self.b_detener.configure(state="disabled", bg=T["panel_alt"],
                                   fg=T["text_dim"], activebackground=T["panel_alt"])

        self.b_eliminar = btn(inner, "Eliminar", self._eliminar, "danger")
        self.b_eliminar.pack(side="left", padx=(0, 8))
        self.b_eliminar.configure(state="disabled", bg=T["panel_alt"],
                                    fg=T["text_dim"], activebackground=T["panel_alt"])

        # Info del video actual
        self.var_fuente = tk.StringVar(value="Sin video cargado")
        lbl(inner, textvariable=self.var_fuente, font=("Segoe UI", 9),
            fg=T["text_dim"], bg=T["panel"]).pack(side="left", padx=(16, 0))

        # Chip de estado de IA
        self.var_ai_estado = tk.StringVar(value="⏸ IA Inactiva")
        self.lbl_ai_chip = tk.Label(inner, textvariable=self.var_ai_estado,
                                   font=("Segoe UI", 8, "bold"),
                                   bg=T["panel_alt"], fg=T["text_dim"],
                                   padx=8, pady=4, relief="flat", bd=0)
        self.lbl_ai_chip.pack(side="left", padx=(16, 0))

        # Indicador de análisis topológico
        self.var_topo_activo = tk.StringVar(value="")
        self.lbl_topo_indicador = lbl(inner, textvariable=self.var_topo_activo,
                                       font=("Segoe UI", 8, "bold"), fg=T["accent"])
        self.lbl_topo_indicador.pack(side="left", padx=(8, 0))

        # Botón de control topológico
        self.b_topo = btn(inner, "🗺 Control Topológico", self._abrir_mapa_topologico, "success")
        self.b_topo.pack(side="right", padx=(8, 0))

    def _abrir_mapa_topologico(self) -> None:
        from src.ui.topo_dispatch_view import TopologicalDispatchView
        if hasattr(self, "_topo_win") and self._topo_win is not None and self._topo_win.winfo_exists():
            self._topo_win.deiconify()
            self._topo_win.lift()
            self._topo_win.focus_force()
            return
        self._topo_win = TopologicalDispatchView(self, self.config_app)

    def _cuerpo(self) -> None:
        cuerpo = tk.Frame(self, bg=T["bg"])
        cuerpo.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        # Layout estilo YouTube: Historial (izq) | Video (centro) | Info (der)
        cuerpo.columnconfigure(0, weight=0, minsize=300)  # Historial - sidebar izquierda
        cuerpo.columnconfigure(1, weight=1)                 # Video - área principal
        cuerpo.columnconfigure(2, weight=0, minsize=320)  # Info - sidebar derecha
        cuerpo.rowconfigure(0, weight=1)

        self._panel_historial_sidebar(cuerpo)  # Panel izquierdo estilo YouTube
        self._panel_video(cuerpo)                # Panel central
        self._panel_info_sidebar(cuerpo)         # Panel derecho estilo YouTube

    # ── Panel de historial lateral izquierdo (estilo YouTube) ───────────────────

    def _panel_historial_sidebar(self, parent) -> None:
        """Panel izquierdo estilo YouTube con historial de análisis."""
        cont = tk.Frame(parent, bg=T["panel"], highlightthickness=2,
                       highlightbackground=T["accent"])
        cont.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        cont.pack_propagate(False)

        # Header con título y filtros
        hdr = tk.Frame(cont, bg=T["panel"], height=56)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        lbl(hdr, text="📚 Historial", font=("Segoe UI", 11, "bold"),
            fg=T["text"], bg=T["panel"]).pack(side="left", padx=12, pady=14)

        # Filtros
        filter_frame = tk.Frame(hdr, bg=T["panel"])
        filter_frame.pack(side="right", padx=12, pady=10)

        # Filtro por nombre
        tk.Label(filter_frame, text="🔍", font=("Segoe UI", 9),
                fg=T["text_dim"], bg=T["panel"]).pack(side="left")
        self.var_filtro_nombre = tk.StringVar()
        self.ent_filtro_nombre = tk.Entry(filter_frame, textvariable=self.var_filtro_nombre,
                                          font=("Segoe UI", 8), width=14, bg=T["panel_alt"],
                                          fg=T["text"], bd=0, relief="flat", insertbackground=T["accent"])
        self.ent_filtro_nombre.pack(side="left", padx=4)
        self.ent_filtro_nombre.bind("<KeyRelease>", self._filtrar_historial)

        # Filtro por fecha
        tk.Label(filter_frame, text="📅", font=("Segoe UI", 9),
                fg=T["text_dim"], bg=T["panel"]).pack(side="left", padx=(8, 0))
        self.var_filtro_fecha = tk.StringVar()
        self.combo_filtro_fecha = ttk.Combobox(filter_frame, textvariable=self.var_filtro_fecha,
                                                values=["Todos", "Hoy", "Ayer", "Últimos 7 días"],
                                                state="readonly", width=12, font=("Segoe UI", 8))
        self.combo_filtro_fecha.pack(side="left", padx=4)
        self.combo_filtro_fecha.bind("<<ComboboxSelected>>", self._filtrar_historial)

        tk.Frame(cont, bg=T["border"], height=1).pack(fill="x")

        # Contenedor scrollable de videos
        canvas_s = tk.Canvas(cont, bg=T["panel"], highlightthickness=0)
        sb = tk.Scrollbar(cont, orient="vertical", command=canvas_s.yview,
                         bg=T["panel"], troughcolor=T["panel_alt"], width=8)
        canvas_s.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas_s.pack(side="left", fill="both", expand=True)

        self.hist_scroll_frame = tk.Frame(canvas_s, bg=T["panel"])
        canvas_s.create_window((0, 0), window=self.hist_scroll_frame, anchor="nw")
        self.hist_scroll_frame.bind("<Configure>",
                    lambda e: canvas_s.configure(scrollregion=canvas_s.bbox("all")))
        canvas_s.bind("<Configure>",
                    lambda e: canvas_s.itemconfigure("all", width=e.width))

        def _on_mousewheel(e):
            canvas_s.yview_scroll(int(-1 * (e.delta / 120)), "units")
        cont.bind("<Enter>", lambda e: canvas_s.bind_all("<MouseWheel>", _on_mousewheel))
        cont.bind("<Leave>", lambda e: canvas_s.unbind_all("<MouseWheel>"))

        self._hist_items_youtube: dict[int, tk.Frame] = {}

        # Mensaje de vacío
        self.lbl_historial_vacio = lbl(self.hist_scroll_frame,
                                      text="No hay análisis aún\nCarga un video para comenzar",
                                      font=("Segoe UI", 9),
                                      fg=T["text_dim"], bg=T["panel"])
        self.lbl_historial_vacio.pack(pady=40)

    def _panel_info_sidebar(self, parent) -> None:
        """Panel derecho estilo YouTube con información y reportes."""
        cont = tk.Frame(parent, bg=T["panel"], highlightthickness=1,
                       highlightbackground=T["border"])
        cont.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
        cont.pack_propagate(False)

        # Header
        hdr = tk.Frame(cont, bg=T["panel"], height=56)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        lbl(hdr, text="📊 Información", font=("Segoe UI", 11, "bold"),
            fg=T["text"], bg=T["panel"]).pack(side="left", padx=12, pady=14)

        tk.Frame(cont, bg=T["border"], height=1).pack(fill="x")

        # Contenedor scrollable
        canvas_s = tk.Canvas(cont, bg=T["panel"], highlightthickness=0)
        sb = tk.Scrollbar(cont, orient="vertical", command=canvas_s.yview,
                         bg=T["panel"], troughcolor=T["panel_alt"], width=8)
        canvas_s.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas_s.pack(side="left", fill="both", expand=True)

        self.info_scroll_frame = tk.Frame(canvas_s, bg=T["panel"])
        canvas_s.create_window((0, 0), window=self.info_scroll_frame, anchor="nw")
        self.info_scroll_frame.bind("<Configure>",
                    lambda e: canvas_s.configure(scrollregion=canvas_s.bbox("all")))
        canvas_s.bind("<Configure>",
                    lambda e: canvas_s.itemconfigure("all", width=e.width))

        def _on_mousewheel(e):
            canvas_s.yview_scroll(int(-1 * (e.delta / 120)), "units")
        cont.bind("<Enter>", lambda e: canvas_s.bind_all("<MouseWheel>", _on_mousewheel))
        cont.bind("<Leave>", lambda e: canvas_s.unbind_all("<MouseWheel>"))

        # Secciones de información
        self._panel_info_detalle(self.info_scroll_frame)
        self._panel_metricas(self.info_scroll_frame)
        self._panel_info_reportes(self.info_scroll_frame)
        self._panel_topo(self.info_scroll_frame)

    def _panel_info_detalle(self, parent) -> None:
        """Detalle del análisis seleccionado con chip de confianza AI."""
        seccion(parent, "Detalle del Análisis")

        f = tk.Frame(parent, bg=T["panel"])
        f.pack(fill="x", padx=12, pady=10)

        self.var_sel_nombre = tk.StringVar(value="Ninguno seleccionado")
        self.var_sel_fecha = tk.StringVar(value="—")
        self.var_sel_estado = tk.StringVar(value="—")
        self.var_sel_duracion = tk.StringVar(value="—")

        for lbl_text, var in [
            ("Nombre:", self.var_sel_nombre),
            ("Fecha:", self.var_sel_fecha),
            ("Estado:", self.var_sel_estado),
            ("Duración:", self.var_sel_duracion),
        ]:
            rf = tk.Frame(f, bg=T["panel"])
            rf.pack(fill="x", pady=3)
            lbl(rf, text=lbl_text, font=("Segoe UI", 8),
                fg=T["text_dim"], bg=T["panel"]).pack(side="left")
            lbl(rf, textvariable=var, font=("Segoe UI", 8, "bold"),
                fg=T["text"], bg=T["panel"]).pack(side="right")

        # Chip de confianza AI
        self.var_sel_confianza = tk.StringVar(value="⏸ Sin análisis")
        self.lbl_sel_confianza = tk.Label(f, textvariable=self.var_sel_confianza,
                                         font=("Segoe UI", 8, "bold"),
                                         bg=T["panel_alt"], fg=T["text_dim"],
                                         padx=8, pady=4, relief="flat", bd=0)
        self.lbl_sel_confianza.pack(fill="x", pady=(6, 0))

    def _panel_info_reportes(self, parent) -> None:
        """Sección de reportes disponibles."""
        seccion(parent, "Reportes Disponibles")

        f = tk.Frame(parent, bg=T["panel"])
        f.pack(fill="x", padx=12, pady=10)

        self.lista_reportes = tk.Frame(f, bg=T["panel"])
        self.lista_reportes.pack(fill="x", pady=(4, 0))
        self._reporte_items: dict[str, tk.Frame] = {}

        self.b_generar_reporte = btn(f, "📄 Generar Reporte", self._generar_reporte, "accent")
        self.b_generar_reporte.pack(fill="x", pady=(8, 0))
        self.b_generar_reporte.configure(state="disabled", bg=T["panel_alt"],
                                         fg=T["text_dim"], activebackground=T["panel_alt"])

    def _generar_reporte(self) -> None:
        """Genera reporte del análisis seleccionado."""
        if self._job_seleccionado is None or self._gestor is None:
            return
        try:
            # Aquí iría la lógica para generar reporte
            messagebox.showinfo("Reporte", "Funcionalidad de generación de reporte en desarrollo.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo generar el reporte: {e}")

    def _filtrar_historial(self, event=None) -> None:
        """Filtra el historial por nombre y fecha."""
        self._refrescar_historial()

    # ── Panel de video (centro) ─────────────────────────────────────────────

    def _panel_video(self, parent) -> None:
        cont = tk.Frame(parent, bg=T["panel"], highlightthickness=1,
                       highlightbackground=T["border"])
        cont.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        cont.columnconfigure(0, weight=1)
        cont.rowconfigure(0, weight=1)

        # Canvas de video
        self.canvas = tk.Canvas(cont, bg=T["bg"], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._dibujar_placeholder()

        # Controles del reproductor
        ctrl = tk.Frame(cont, bg=T["panel_alt"], height=52)
        ctrl.grid(row=1, column=0, sticky="ew")
        ctrl.pack_propagate(False)
        ctrl.columnconfigure(3, weight=1)

        # Botón Play/Pause
        self.b_play = btn(ctrl, "▶", self._player_play_pause, "accent", width=4)
        self.b_play.grid(row=0, column=0, padx=(8, 4), pady=8)
        self.b_play.configure(state="disabled", bg=T["panel"],
                               fg=T["text_dim"], activebackground=T["panel_alt"])

        # Botón Stop
        self.b_stop = btn(ctrl, "■", self._player_stop, "danger", width=4)
        self.b_stop.grid(row=0, column=1, padx=4, pady=8)
        self.b_stop.configure(state="disabled", bg=T["panel"],
                               fg=T["text_dim"], activebackground=T["panel_alt"])

        # Botón de velocidad — cicla entre x0.25, x0.5, x1, x2, x4, x8
        self.b_vel = tk.Button(ctrl, text="x1", command=self._player_vel_ciclar,
                                font=("Segoe UI", 8, "bold"),
                                bg=T["panel"], fg=T["text_dim"],
                                activebackground=T["panel_alt"],
                                activeforeground=T["accent"],
                                bd=0, relief="flat", padx=12, pady=8,
                                state="disabled", cursor="hand2", width=5)
        self.b_vel.grid(row=0, column=2, padx=4, pady=8)

        # Slider de progreso
        self.slider = tk.Scale(ctrl, from_=0, to=100, orient="horizontal",
                               command=self._player_seek, bg=T["panel_alt"],
                               fg=T["accent"], troughcolor=T["track"],
                               highlightthickness=0, bd=0, showvalue=False,
                               sliderrelief="flat", state="disabled")
        self.slider.grid(row=0, column=3, sticky="ew", padx=8, pady=8)
        self.slider.bind("<ButtonPress-1>", self._on_slider_press)
        self.slider.bind("<ButtonRelease-1>", self._on_slider_release)

        # Tiempo actual/total
        self.var_tiempo = tk.StringVar(value="0:00 / 0:00")
        lbl(ctrl, textvariable=self.var_tiempo, font=("Segoe UI", 8, "bold"),
            fg=T["text_dim"], bg=T["panel_alt"]).grid(row=0, column=4, padx=(4, 12))

    def _dibujar_placeholder(self) -> None:
        c = self.canvas
        c.delete("all")
        self._canvas_img_id = None
        self.canvas.after(50, self._dibujar_placeholder_delayed)

    def _dibujar_placeholder_delayed(self) -> None:
        c = self.canvas
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10 or h < 10:
            self.canvas.after(100, self._dibujar_placeholder_delayed)
            return
        c.delete("all")
        self._canvas_img_id = None
        c.create_text(w // 2, h // 2 - 10,
                       text="Carga un video para comenzar",
                       font=("Segoe UI", 14, "bold"), fill=T["text_dim"])
        c.create_text(w // 2, h // 2 + 16,
                       text="El análisis se ejecutará en segundo plano",
                       font=("Segoe UI", 9), fill=T["text_dim"])

    def _dibujar_progreso(self, pct, frame, total, fps, activos) -> None:
        c = self.canvas
        c.delete("all")
        self._canvas_img_id = None
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10:
            return
        cx, cy = w // 2, h // 2

        c.create_text(cx, cy - 50, text="Analizando video...",
                       font=("Segoe UI", 16, "bold"), fill=T["accent"])

        # Barra de progreso
        bw = min(w - 160, 440)
        bx = cx - bw // 2
        by = cy - 10
        bh = 22
        c.create_rectangle(bx, by, bx + bw, by + bh, fill=T["panel_alt"], outline=T["border"])
        fw = int(bw * pct / 100)
        if fw > 0:
            c.create_rectangle(bx, by, bx + fw, by + bh, fill=T["accent"], outline="")
        c.create_text(cx, by + bh // 2, text=f"{pct:.1f}%",
                       font=("Segoe UI", 10, "bold"), fill="white")

        total_s = str(total) if total else "?"
        c.create_text(cx, by + bh + 22,
                       text=f"Frame {frame} / {total_s}    {fps:.1f} FPS    Activos: {activos}",
                       font=("Segoe UI", 9), fill=T["text_dim"])

    def _dibujar_completado(self) -> None:
        c = self.canvas
        c.delete("all")
        self._canvas_img_id = None
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10:
            return
        c.create_text(w // 2, h // 2 - 10, text="Análisis completado",
                       font=("Segoe UI", 14, "bold"), fill=T["success"])
        c.create_text(w // 2, h // 2 + 16,
                       text="Pulsa ▶ para ver el video procesado",
                       font=("Segoe UI", 9), fill=T["text_dim"])

    # ── Panel lateral (derecha): métricas + configuración + historial ────────────

    def _panel_lateral(self, parent) -> None:
        panel = tk.Frame(parent, bg=T["panel"], highlightthickness=1,
                         highlightbackground=T["border"], width=300)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.pack_propagate(False)
        panel.columnconfigure(0, weight=1)

        # Scrollable
        canvas_s = tk.Canvas(panel, bg=T["panel"], highlightthickness=0)
        sb = tk.Scrollbar(panel, orient="vertical", command=canvas_s.yview,
                         bg=T["panel"], troughcolor=T["panel_alt"])
        canvas_s.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas_s.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas_s, bg=T["panel"])
        canvas_s.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                    lambda e: canvas_s.configure(scrollregion=canvas_s.bbox("all")))
        canvas_s.bind("<Configure>",
                        lambda e: canvas_s.itemconfigure("all", width=e.width))

        def _on_mousewheel(event):
            canvas_s.yview_scroll(int(-1 * (event.delta / 120)), "units")
        panel.bind("<Enter>", lambda e: canvas_s.bind_all("<MouseWheel>", _on_mousewheel))
        panel.bind("<Leave>", lambda e: canvas_s.unbind_all("<MouseWheel>"))

        self._panel_metricas(inner)
        self._panel_topo(inner)
        self._panel_config(inner)
        self._panel_historial(inner)

    def _panel_metricas(self, parent) -> None:
        seccion(parent, "Métricas en tiempo real")

        f = tk.Frame(parent, bg=T["panel"])
        f.pack(fill="x", padx=12, pady=10)

        # Progreso
        pf = tk.Frame(f, bg=T["panel"])
        pf.pack(fill="x", pady=4)
        lbl(pf, text="Progreso", font=("Segoe UI", 8), fg=T["text_dim"]).pack(side="left")
        self.var_progreso = tk.StringVar(value="0%")
        lbl(pf, textvariable=self.var_progreso, font=("Segoe UI", 8, "bold"),
            fg=T["accent"]).pack(side="right")

        self.bar_progreso = tk.Canvas(f, height=10, bg=T["track"], highlightthickness=0)
        self.bar_progreso.pack(fill="x", pady=(4, 8))

        # Métricas en grid 2x3 (frame separado para no mezclar pack y grid)
        grid_f = tk.Frame(f, bg=T["panel"])
        grid_f.pack(fill="x")
        grid_f.columnconfigure(0, weight=1)
        grid_f.columnconfigure(1, weight=1)

        datos = [
            ("Frames", "var_frames", T["text"]),
            ("Detecciones", "var_dets", T["success"]),
            ("Eventos", "var_eventos", T["warning"]),
            ("Activos", "var_activos", T["accent"]),
            ("Ciclos", "var_ciclos", T["text_dim"]),
            ("FPS", "var_fps", T["text"]),
        ]
        for i, (nombre, var_name, color) in enumerate(datos):
            row = i // 2
            col = i % 2
            card = tk.Frame(grid_f, bg=T["panel_alt"], highlightthickness=1,
                           highlightbackground=T["border"])
            card.grid(row=row, column=col, sticky="ew", padx=3, pady=3)
            lbl(card, text=nombre, font=("Segoe UI", 7), fg=T["text_dim"],
                bg=T["panel_alt"]).pack(anchor="w", padx=8, pady=(6, 0))
            var = tk.StringVar(value="0")
            setattr(self, var_name, var)
            lbl(card, textvariable=var, font=("Segoe UI", 16, "bold"),
                fg=color, bg=T["panel_alt"]).pack(anchor="w", padx=8, pady=(0, 6))

    def _panel_topo(self, parent) -> None:
        """Panel para mostrar estado del análisis topológico."""
        seccion(parent, "Análisis Topológico")

        f = tk.Frame(parent, bg=T["panel"])
        f.pack(fill="x", padx=12, pady=10)

        # Estado del análisis
        self.var_topo_estado = tk.StringVar(value="⏸ Inactivo")
        lbl(f, textvariable=self.var_topo_estado, font=("Segoe UI", 9, "bold"),
            fg=T["text_dim"], bg=T["panel"]).pack(anchor="w", pady=4)

        # Barra de progreso topológico
        self.bar_topo = tk.Canvas(f, height=6, bg=T["track"], highlightthickness=0)
        self.bar_topo.pack(fill="x", pady=(6, 8))

        # Lista de videos en análisis
        self.lista_topo = tk.Frame(f, bg=T["panel"])
        self.lista_topo.pack(fill="x", pady=(4, 0))
        self._topo_items: dict[str, tk.Frame] = {}

        # Botón para ver resultados
        self.b_ver_resultados_topo = btn(f, "📁 Ver Resultados", self._ver_resultados_topo, "success")
        self.b_ver_resultados_topo.pack(fill="x", pady=(8, 0))
        self.b_ver_resultados_topo.configure(state="disabled", bg=T["panel_alt"],
                                              fg=T["text_dim"], activebackground=T["panel_alt"])

    def actualizar_estado_topo(self, activo: bool, videos: list = None) -> None:
        """Actualiza el indicador visual del análisis topológico."""
        if activo:
            self.var_topo_activo.set("🔄 Análisis Topológico Activo")
            self.var_topo_estado.set("▶ Analizando videos...")
            self.lbl_topo_indicador.configure(fg=T["success"])
            self.b_ver_resultados_topo.configure(state="disabled")
            self._actualizar_chip_ai("procesando")
        else:
            self.var_topo_activo.set("")
            self.var_topo_estado.set("✓ Completado")
            self.lbl_topo_indicador.configure(fg=T["text_dim"])
            self.b_ver_resultados_topo.configure(state="normal", bg=T["accent"], fg="white",
                                                  activebackground=T["accent"])
            self._actualizar_chip_ai("completado")

        # Actualizar lista de videos
        if videos:
            for video in videos:
                vid_id = video.get("id", "")
                if vid_id and vid_id not in self._topo_items:
                    item = self._crear_item_topo(video)
                    self._topo_items[vid_id] = item
                    item.pack(fill="x", pady=1)

    def _actualizar_chip_ai(self, estado: str) -> None:
        """Actualiza el chip de estado de IA basado en confianza."""
        estado_map = {
            "inactiva": ("⏸ IA Inactiva", T["text_dim"], T["panel_alt"]),
            "procesando": ("▶ IA Procesando", T["accent"], T["panel_alt"]),
            "completado": ("✓ Confirmado", T["success"], T["panel_alt"]),
            "revision": ("⚠ Revisión sugerida", T["warning"], T["panel_alt"]),
            "verificar": ("◉ Verificar", T["danger"], T["panel_alt"]),
        }
        texto, fg, bg = estado_map.get(estado, estado_map["inactiva"])
        self.var_ai_estado.set(texto)
        self.lbl_ai_chip.configure(fg=fg, bg=bg)

    def _crear_item_topo(self, video: dict) -> tk.Frame:
        """Crea un item visual para un video en análisis topológico."""
        item = tk.Frame(self.lista_topo, bg=T["panel_alt"], highlightthickness=1,
                       highlightbackground=T["border"])
        nombre = video.get("nombre", "Desconocido")
        estado = video.get("estado", "pendiente")

        if len(nombre) > 25:
            nombre = nombre[:23] + "…"

        estado_txt, estado_color, estado_sym = ESTADO_INFO.get(estado, ("?", T["text_dim"], "?"))

        lbl(item, text=f"{estado_sym} {nombre}", font=("Segoe UI", 8),
            fg=estado_color, bg=T["panel_alt"]).pack(anchor="w", padx=6, pady=2)

        return item

    def _ver_resultados_topo(self) -> None:
        """Abre el explorador de archivos en la carpeta de resultados."""
        import os
        import subprocess
        import platform

        resultados_dir = Path("data/output")
        if not resultados_dir.exists():
            messagebox.showinfo("Sin resultados", "Aún no hay videos procesados.")
            return

        if platform.system() == "Windows":
            os.startfile(str(resultados_dir))
        elif platform.system() == "Darwin":  # macOS
            subprocess.run(["open", str(resultados_dir)])
        else:  # Linux
            subprocess.run(["xdg-open", str(resultados_dir)])

    def _panel_config(self, parent) -> None:
        seccion(parent, "Configuración")

        f = tk.Frame(parent, bg=T["panel"])
        f.pack(fill="x", padx=10, pady=8)

        # Skip frames
        rf = tk.Frame(f, bg=T["panel"])
        rf.pack(fill="x", pady=2)
        lbl(rf, text="Procesar 1 de cada N frames", font=("Segoe UI", 8),
            fg=T["text_dim"]).pack(side="left")
        ttk.Combobox(rf, textvariable=self.var_skip, width=4, state="readonly",
                      values=("1", "2", "3", "4", "5", "6", "8", "10"),
                      font=("Segoe UI", 8)).pack(side="right")

        # Imgsz
        rf2 = tk.Frame(f, bg=T["panel"])
        rf2.pack(fill="x", pady=2)
        lbl(rf2, text="Resolución de inferencia", font=("Segoe UI", 8),
            fg=T["text_dim"]).pack(side="left")
        self.var_imgsz = tk.StringVar(value=str(self.config_app.track_imgsz))
        ttk.Combobox(rf2, textvariable=self.var_imgsz, width=4, state="readonly",
                      values=("160", "320", "480", "640"),
                      font=("Segoe UI", 8)).pack(side="right")

        # Checks (variables ya inicializadas en __init__)
        for txt, var in [
            ("Guardar eventos en base de datos", self.var_guardar),
            ("Leer números de flota (OCR)", self.var_ocr),
            ("Clasificar estado (LSTM/CNN)", self.var_clasif),
        ]:
            tk.Checkbutton(f, text=txt, variable=var, font=("Segoe UI", 8),
                           fg=T["text"], bg=T["panel"], selectcolor=T["panel_alt"],
                           activebackground=T["panel"], activeforeground=T["text"],
                           bd=0, highlightthickness=0, anchor="w").pack(fill="x", pady=1)

    def _refrescar_historial(self) -> None:
        if self._gestor is None:
            return
        jobs = self._gestor.listar_jobs()

        # Aplicar filtros
        filtro_nombre = self.var_filtro_nombre.get().lower()
        filtro_fecha = self.var_filtro_fecha.get()

        if filtro_nombre or filtro_fecha != "Todos":
            jobs_filtrados = []
            for job in jobs:
                # Filtro por nombre
                if filtro_nombre and filtro_nombre not in job["nombre"].lower():
                    continue
                # Filtro por fecha (simplificado)
                if filtro_fecha == "Hoy":
                    from datetime import datetime, date
                    job_date = datetime.fromtimestamp(job.get("fecha", 0)).date()
                    if job_date != date.today():
                        continue
                jobs_filtrados.append(job)
            jobs = jobs_filtrados

        # IDs actuales en DB
        ids_db = {j["id"] for j in jobs}
        # IDs actualmente en pantalla
        ids_ui = set(self._hist_items_youtube.keys())

        # Eliminar los que ya no están en DB
        for jid in ids_ui - ids_db:
            if jid in self._hist_items_youtube:
                self._hist_items_youtube[jid].destroy()
                del self._hist_items_youtube[jid]

        # Agregar o actualizar cada job, manteniendo orden
        for job in jobs:
            jid = job["id"]
            if jid not in self._hist_items_youtube:
                self._hist_items_youtube[jid] = self._crear_item_historial_youtube(job)
            else:
                self._actualizar_item_historial_youtube(job)

        # Mostrar/ocultar mensaje de vacío
        if hasattr(self, 'lbl_historial_vacio'):
            if jobs:
                self.lbl_historial_vacio.pack_forget()
            else:
                self.lbl_historial_vacio.pack(pady=40)
            self._hist_items_youtube[jid].pack(fill="x", pady=4)

        # Si no hay nada, mostrar mensaje vacío
        if not jobs:
            if not hasattr(self, "_hist_vacio_yt") or not self._hist_vacio_yt.winfo_exists():
                self._hist_vacio_yt = lbl(
                    self.hist_scroll_frame, text="No hay análisis coincidentes",
                    font=("Segoe UI", 8), fg=T["text_dim"], bg=T["panel"])
                self._hist_vacio_yt.pack(pady=12)
        else:
            if hasattr(self, "_hist_vacio_yt"):
                try:
                    self._hist_vacio_yt.destroy()
                except Exception:
                    pass

        self._actualizar_seleccion_historial()

    def _crear_item_historial_youtube(self, job: dict) -> tk.Frame:
        """Crea un item estilo YouTube (miniatura + título + fecha) con tema morado."""
        estado_txt, estado_color, estado_sym = ESTADO_INFO.get(
            job["estado"], ("?", T["text_dim"], "?"))
        completado = job["estado"] == "completado" and job["video_disponible"]
        es_seleccionado = job["id"] == self._job_seleccionado

        # Color de fondo del item cambia si está seleccionado
        bg_item = T["panel_alt"] if es_seleccionado else T["panel"]

        item = tk.Frame(self.hist_scroll_frame, bg=bg_item,
                        highlightthickness=1 if es_seleccionado else 0,
                        highlightbackground=T["accent"] if es_seleccionado else T["border"],
                        cursor="hand2")
        item.pack(fill="x", pady=3, padx=4)

        # Layout horizontal: miniatura (izq) + info (der)
        item.columnconfigure(1, weight=1)

        # Miniatura (placeholder con gradiente morado)
        thumb = tk.Frame(item, bg=T["panel_alt"], width=100, height=56)
        thumb.grid(row=0, column=0, padx=8, pady=6)
        thumb.pack_propagate(False)

        # Overlay de estado en miniatura
        thumb_bg = tk.Frame(thumb, bg=T["accent"], width=100, height=56)
        thumb_bg.place(relx=0, rely=0, relwidth=1, relheight=1)

        # Estado en miniatura
        lbl(thumb, text=estado_sym, font=("Segoe UI", 12, "bold"),
            fg="white", bg=T["accent"]).place(relx=0.5, rely=0.5, anchor="center")

        # Información del video
        info = tk.Frame(item, bg=bg_item)
        info.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=6)

        # Título
        nombre = job["nombre"]
        if len(nombre) > 28:
            nombre = nombre[:26] + "…"
        lbl(info, text=nombre, font=("Segoe UI", 9, "bold"),
            fg=T["text"], bg=bg_item).pack(anchor="w")

        # Fecha
        from datetime import datetime
        fecha = datetime.fromtimestamp(job.get("fecha", 0)).strftime("%d/%m/%Y %H:%M")
        lbl(info, text=fecha, font=("Segoe UI", 7),
            fg=T["text_dim"], bg=bg_item).pack(anchor="w", pady=(2, 0))

        # Estado y duración
        estado_row = tk.Frame(info, bg=bg_item)
        estado_row.pack(anchor="w", pady=(2, 0))
        lbl(estado_row, text=estado_txt, font=("Segoe UI", 7, "bold"),
            fg=estado_color, bg=bg_item).pack(side="left")
        if job.get("duracion_segundos"):
            duracion = f"{job['duracion_segundos']:.0f}s"
            lbl(estado_row, text=f" • {duracion}", font=("Segoe UI", 7),
                fg=T["text_dim"], bg=bg_item).pack(side="left")

        # Click handler
        jid = job["id"]
        for w in self._todos_hijos(item):
            w.bind("<Button-1>", lambda e, j=jid: self._ver_historial(j))

        return item

    def _actualizar_item_historial_youtube(self, job: dict) -> None:
        """Actualiza un item existente de historial estilo YouTube."""
        # Para simplificar, recreamos el item
        item = self._hist_items_youtube.get(job["id"])
        if item:
            item.destroy()
            self._hist_items_youtube[job["id"]] = self._crear_item_historial_youtube(job)
            self._hist_items_youtube[job["id"]].pack(fill="x", pady=4)

    def _actualizar_seleccion_historial(self) -> None:
        """Actualiza el borde visual de las tarjetas según el job seleccionado."""
        for jid, item in self._hist_items_youtube.items():
            if not item.winfo_exists():
                continue
            if jid == self._job_seleccionado:
                item.configure(highlightbackground=T["accent"], highlightthickness=2)
            else:
                item.configure(highlightbackground=T["border"], highlightthickness=1)

    def _crear_item_historial(self, job: dict) -> tk.Frame:
        estado_txt, estado_color, estado_sym = ESTADO_INFO.get(
            job["estado"], ("?", T["text_dim"], "?"))
        completado = job["estado"] == "completado" and job["video_disponible"]
        es_seleccionado = job["id"] == self._job_seleccionado

        item = tk.Frame(self.hist_frame, bg=T["panel_alt"],
                        highlightthickness=2 if es_seleccionado else 1,
                        highlightbackground=T["accent"] if es_seleccionado else T["border"],
                        cursor="hand2")
        item.pack(fill="x", pady=2)

        # Fila superior: símbolo + nombre + estado
        top = tk.Frame(item, bg=T["panel_alt"])
        top.pack(fill="x", padx=8, pady=(4, 0))

        item._sym_lbl = tk.Label(top, text=estado_sym, font=("Segoe UI", 10),
                                  fg=estado_color, bg=T["panel_alt"])
        item._sym_lbl.pack(side="left")

        nombre = job["nombre"]
        if len(nombre) > 22:
            nombre = nombre[:20] + "…"
        item._nom_lbl = lbl(top, text=nombre, font=("Segoe UI", 8, "bold"),
                             fg=T["text"], bg=T["panel_alt"])
        item._nom_lbl.pack(side="left", padx=4)

        item._est_lbl = lbl(top, text=estado_txt, font=("Segoe UI", 7, "bold"),
                             fg=estado_color, bg=T["panel_alt"])
        item._est_lbl.pack(side="right")

        # Fila inferior: info + acción
        bot = tk.Frame(item, bg=T["panel_alt"])
        bot.pack(fill="x", padx=8, pady=(2, 4))

        item._info_lbl = lbl(bot, text=self._hist_info_text(job),
                              font=("Segoe UI", 7), fg=T["text_dim"], bg=T["panel_alt"])
        item._info_lbl.pack(side="left")

        if completado:
            lbl(bot, text="▶ Ver", font=("Segoe UI", 7, "bold"),
                fg=T["accent"], bg=T["panel_alt"]).pack(side="right")
        elif job["estado"] == "error":
            lbl(bot, text="Detalle", font=("Segoe UI", 7),
                fg=T["danger"], bg=T["panel_alt"]).pack(side="right")

        # Barra de progreso (visible mientras procesa)
        item._bar = tk.Canvas(item, height=3, bg=T["track"], highlightthickness=0)
        if job["estado"] in ("procesando", "pendiente", "generando_video"):
            item._bar.pack(fill="x", padx=0, pady=0)
            self._dibujar_barra_hist(item._bar, job["progreso"] or 0)
        item._estado_cache = job["estado"]

        # Cualquier tarjeta se puede hacer clic para seleccionar y ver o eliminar
        jid = job["id"]
        for w in self._todos_hijos(item):
            w.bind("<Button-1>", lambda e, j=jid: self._ver_historial(j))

        return item

    def _actualizar_item_historial(self, job: dict) -> None:
        item = self._hist_items.get(job["id"])
        if item is None or not item.winfo_exists():
            return

        estado_txt, estado_color, estado_sym = ESTADO_INFO.get(
            job["estado"], ("?", T["text_dim"], "?"))
        completado = job["estado"] == "completado" and job["video_disponible"]

        # Solo actualizar si cambió el estado
        if getattr(item, "_estado_cache", None) != job["estado"]:
            item._estado_cache = job["estado"]
            item._sym_lbl.configure(text=estado_sym, fg=estado_color)
            item._est_lbl.configure(text=estado_txt, fg=estado_color)

            # Mostrar/ocultar barra
            if job["estado"] in ("procesando", "pendiente", "generando_video"):
                item._bar.pack(fill="x")
            else:
                item._bar.pack_forget()

        # Actualizar barra e info siempre
        item._info_lbl.configure(text=self._hist_info_text(job))
        if job["estado"] in ("procesando", "pendiente", "generando_video"):
            self._dibujar_barra_hist(item._bar, job["progreso"] or 0)

    def _hist_info_text(self, job: dict) -> str:
        if job["estado"] in ("procesando", "generando_video"):
            pct = job["progreso"] or 0
            return f"{pct:.0f}%  frame {job['frame_actual']}/{job['total_frames'] or '?'}"
        if job["estado"] == "pendiente":
            return "En cola de espera..."
        if job["estado"] == "completado":
            evts = job.get("total_eventos") or 0
            dur = job.get("duracion_seg") or 0
            mins = int(dur // 60)
            segs = int(dur % 60)
            return f"{mins}:{segs:02d} min  •  {evts} eventos"
        if job["estado"] == "error":
            msg = job.get("error_msg") or "Error en el procesamiento"
            return msg[:28] + ("…" if len(msg) > 28 else "")
        if job["estado"] == "cancelado":
            return "Cancelado por el usuario"
        return ""

    def _dibujar_barra_hist(self, canvas: tk.Canvas, pct: float) -> None:
        canvas.delete("all")
        w = canvas.winfo_width()
        if w < 2:
            return
        fw = int(w * pct / 100)
        if fw > 0:
            canvas.create_rectangle(0, 0, fw, 3, fill=T["accent"], outline="")

    def _todos_hijos(self, widget) -> list:
        """Retorna el widget y todos sus descendientes."""
        result = [widget]
        for child in widget.winfo_children():
            result.extend(self._todos_hijos(child))
        return result

    # ── Barra de eventos (abajo) ───────────────────────────────────────────────

    def _ver_historial(self, job_id: int) -> None:
        """Carga un video del historial en el reproductor o muestra info del job."""
        if self._gestor is None:
            return
        jobs = self._gestor.listar_jobs()
        job = next((j for j in jobs if j["id"] == job_id), None)
        if not job:
            return

        self._job_seleccionado = job_id
        self.var_fuente.set(job["nombre"])
        self.b_eliminar.configure(state="normal", bg=T["danger"], fg="white",
                                   activebackground=T["danger"])

        # Actualizar métricas del job seleccionado
        self.var_frames.set(f"{job['frame_actual']}/{job['total_frames'] or '?'}")
        self.var_dets.set(str(job.get("total_detecciones") or 0))
        self.var_eventos.set(str(job.get("total_eventos") or 0))
        self.var_activos.set(str(job.get("total_unicos") or 0))
        self.var_ciclos.set("—")
        self.var_fps.set(f"{job.get('fps_video') or 0:.1f}")
        self.var_progreso.set(f"{job.get('progreso') or 0:.0f}%")
        self._dibujar_barra(job.get("progreso") or 0)
        self._actualizar_seleccion_historial()

        # Si el video procesado existe, cargarlo en el reproductor
        if job["ruta_salida"] and os.path.exists(job["ruta_salida"]):
            self._player_cargar(job["ruta_salida"])
        else:
            self._player_detener()
            self._player_limpiar()
            c = self.canvas
            c.delete("all")
            self._canvas_img_id = None
            w = max(320, c.winfo_width())
            h = max(240, c.winfo_height())
            estado = job.get("estado", "desconocido")
            color_txt = T["danger"] if estado == "error" else T["warning"]
            c.create_text(w // 2, h // 2 - 14,
                          text=f"Análisis: {estado.upper()}",
                          font=("Segoe UI", 14, "bold"), fill=color_txt)
            info_txt = job.get("error_msg") or ("Video no disponible para este análisis" if estado != "error" else "")
            if info_txt:
                c.create_text(w // 2, h // 2 + 14,
                              text=info_txt[:70],
                              font=("Segoe UI", 9), fill="#64748b")
            c.create_text(w // 2, h // 2 + 38,
                          text="Puedes eliminar este registro pulsando 'Eliminar'",
                          font=("Segoe UI", 8), fill="#94a3b8")

    def _barra_eventos(self) -> None:
        cont = tk.Frame(self, bg=T["panel"], highlightthickness=1,
                        highlightbackground=T["border"])
        cont.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        cont.columnconfigure(0, weight=1)

        seccion(cont, "Eventos detectados")

        # Mejorada: más columnas con más información
        cols = ("tipo", "maquina", "id", "timestamp", "frame", "conf", "bbox")
        self.tabla = ttk.Treeview(cont, columns=cols, show="headings", height=8)
        for col, titulo, ancho in [
            ("tipo", "Tipo", 100),
            ("maquina", "Máquina", 100),
            ("id", "ID", 50),
            ("timestamp", "Tiempo", 80),
            ("frame", "Frame", 60),
            ("conf", "Conf", 60),
            ("bbox", "Posición", 150),
        ]:
            self.tabla.heading(col, text=titulo)
            self.tabla.column(col, width=ancho, anchor="w")

        self.tabla.tag_configure("APARICION", foreground=T["success"], background="#dcfce7")
        self.tabla.tag_configure("DESAPARICION", foreground=T["danger"], background="#fee2e2")
        self.tabla.tag_configure("ZONA", foreground=T["warning"], background="#fef3c7")

        sb = ttk.Scrollbar(cont, orient="horizontal", command=self.tabla.xview)
        self.tabla.configure(xscrollcommand=sb.set)
        self.tabla.pack(fill="x", padx=10, pady=(4, 0))
        sb.pack(fill="x", padx=10, pady=(0, 6))

    def _insertar_evento(self, ev: EventoUI) -> None:
        conf = f"{ev.confianza:.2f}" if ev.confianza is not None else "—"
        timestamp = ev.timestamp if ev.timestamp else "—"
        frame = str(ev.frame) if ev.frame else "—"
        bbox = f"({ev.bbox[0]:.0f},{ev.bbox[1]:.0f})" if ev.bbox else "—"

        self.tabla.insert("", "end", values=(
            ev.tipo,
            ev.maquina or "—",
            str(ev.track_id),
            timestamp,
            frame,
            conf,
            bbox,
        ), tags=(ev.tipo,))
        if len(self.tabla.get_children()) > 200:
            self.tabla.delete(self.tabla.get_children()[0])

    def _limpiar_eventos(self) -> None:
        for item in self.tabla.get_children():
            self.tabla.delete(item)

    # ── Acciones ────────────────────────────────────────────────────────────────

    def _cargar_video(self) -> None:
        if self._cargando:
            return
        if self._gestor is None:
            messagebox.showwarning("Espera", "El sistema aún se está inicializando.")
            return

        ruta = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=(("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("Todos", "*.*")),
        )
        if not ruta:
            return

        if not Path(self.config_app.model_path).exists():
            messagebox.showerror(
                "Modelo no encontrado",
                f"No existe el modelo:\n{self.config_app.model_path}\n\n"
                "Coloca el archivo .pt en models/ o ajusta MODEL_PATH en .env.",
            )
            return

        self._cargando = True
        self._limpiar_eventos()
        try:
            info = self._gestor.crear_job(
                ruta_video=ruta,
                guardar_db=self.var_guardar.get(),
                usar_ocr=self.var_ocr.get(),
                usar_clasificador=self.var_clasif.get(),
                track_skip=int(self.var_skip.get()),
                track_imgsz=int(self.var_imgsz.get()),
            )
            self._job_en_proceso = info["job_id"]
            self._job_seleccionado = info["job_id"]
            self._t_inicio = time.perf_counter()
            self.var_fuente.set(f"Analizando: {info['nombre']}")
            self.b_detener.configure(state="normal", bg=T["danger"], fg="white",
                                       activebackground=T["danger"])
            self.b_eliminar.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                       activebackground=T["border"])
            self._player_detener()
            self._player_limpiar()
            self._dibujar_progreso(0, 0, info["total_frames"], 0, 0)
            self._refrescar_historial()
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo iniciar el análisis:\n{e}")
        finally:
            self._cargando = False

    def _detener(self) -> None:
        if self._job_en_proceso is None or self._gestor is None:
            return
        self._gestor.cancelar_job(self._job_en_proceso)
        self.b_detener.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                   activebackground=T["border"])

    def _eliminar(self) -> None:
        if self._job_seleccionado is None or self._gestor is None:
            return
        if not messagebox.askyesno("Eliminar", "¿Eliminar este análisis y sus archivos asociados?"):
            return
        jid = self._job_seleccionado
        if self._job_en_proceso == jid:
            self._detener()
        self._gestor.eliminar_job(jid)
        self._job_seleccionado = None
        self.var_fuente.set("Sin video cargado")
        self._player_detener()
        self._player_limpiar()
        self._dibujar_placeholder()
        self._limpiar_eventos()
        self.b_eliminar.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                    activebackground=T["border"])
        self.b_detener.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                   activebackground=T["border"])
        self._refrescar_historial()

    # ── Polling ─────────────────────────────────────────────────────────────────

    def _iniciar_poll(self) -> None:
        if self._poll_id is None:
            self._poll()

    def _poll(self) -> None:
        self._poll_id = None
        # Solo monitorear progreso si hay un análisis en segundo plano
        if self._gestor is not None and self._job_en_proceso is not None:
            info = self._gestor.obtener_estado(self._job_en_proceso)
            if info is not None:
                self._actualizar_metricas(info)

                if info.estado in ("pendiente", "procesando", "generando_video"):
                    self._dibujar_progreso(info.progreso, info.frame_actual,
                                            info.total_frames, info.fps, info.activos)
                    # Drenar eventos
                    for ev in self._gestor.drenar_eventos(self._job_en_proceso):
                        self._insertar_evento(ev)

                elif info.estado == "completado":
                    # Completado: ejecutar una sola vez y desenganchar
                    self._on_completado(info)
                    self._job_en_proceso = None

                elif info.estado in ("error", "cancelado"):
                    # Error o cancelado: ejecutar una sola vez y desenganchar
                    self._on_error(info)
                    self._job_en_proceso = None

        # Refrescar historial
        self._refrescar_historial()
        self._poll_id = self.after(500, self._poll)

    def _actualizar_metricas(self, info) -> None:
        self.var_progreso.set(f"{info.progreso:.1f}%")
        self._dibujar_barra(info.progreso)
        total_s = str(info.total_frames) if info.total_frames else "?"
        self.var_frames.set(f"{info.frame_actual}/{total_s}")
        self.var_dets.set(str(info.eventos))
        self.var_eventos.set(str(info.eventos))
        self.var_activos.set(str(info.activos))
        self.var_ciclos.set(str(info.ciclos))
        self.var_fps.set(f"{info.fps:.1f}")

    def _dibujar_barra(self, pct) -> None:
        c = self.bar_progreso
        c.delete("all")
        w = c.winfo_width()
        if w < 2:
            return
        fw = int(w * pct / 100)
        if fw > 0:
            c.create_rectangle(0, 0, fw, 10, fill=T["accent"], outline="")

    def _on_completado(self, info) -> None:
        self.b_detener.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                   activebackground=T["border"])
        self.b_eliminar.configure(state="normal", bg=T["danger"], fg="white",
                                    activebackground=T["danger"])
        self.var_fuente.set(info.nombre)
        if info.ruta_salida and os.path.exists(info.ruta_salida):
            self._player_cargar(info.ruta_salida)
        else:
            self._dibujar_completado()
        self._refrescar_historial()

    def _on_error(self, info) -> None:
        self.b_detener.configure(state="disabled", bg=T["border"], fg=T["text_dim"],
                                   activebackground=T["border"])
        self.b_eliminar.configure(state="normal", bg=T["danger"], fg="white",
                                    activebackground=T["danger"])
        if info.error:
            messagebox.showerror("Error en el análisis", info.error)
        self._dibujar_placeholder()
        self._refrescar_historial()

    # ── Reproductor ──────────────────────────────────────────────────────────────

    VELOCIDADES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    VEL_LABELS  = ["x0.25", "x0.5", "x1", "x2", "x4", "x8"]
    VEL_DEFAULT = 2   # índice de x1.0

    def _on_slider_press(self, event) -> None:
        self._user_dragging_slider = True

    def _on_slider_release(self, event) -> None:
        self._user_dragging_slider = False
        self._player_seek(str(self.slider.get()))

    def _player_cargar(self, ruta: str) -> None:
        """Abre el video y prepara el reproductor."""
        self._player_detener()
        if self._player_cap is not None:
            self._player_cap.release()
            self._player_cap = None
        self._canvas_img_id = None
        self._player_photo = None

        cap = cv2.VideoCapture(ruta)
        if not cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir el video procesado.")
            return

        self._player_cap   = cap
        self._player_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._player_fps   = max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._player_frame = 0
        self._player_vel_idx = self.VEL_DEFAULT
        self._player_seeking = False
        self._user_dragging_slider = False

        # Leer y mostrar el primer frame
        ret, frame = cap.read()
        if ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._player_frame = 0
            self._player_dibujar(frame)

        self._player_actualizar_tiempo()
        self._player_actualizar_slider()

        # Habilitar controles
        self.b_play.configure(state="normal", text="▶", bg=T["accent"], fg="white",
                               activebackground=T["accent"])
        self.b_stop.configure(state="normal", bg=T["danger"], fg="white",
                               activebackground=T["danger"])
        self.b_vel.configure(state="normal", bg=T["panel_alt"], fg=T["text"],
                              activebackground=T["panel_alt"],
                              text=self.VEL_LABELS[self._player_vel_idx])
        self.slider.configure(state="normal")

    def _player_dibujar(self, frame) -> None:
        """Dibuja un frame BGR en el canvas de forma fluida y sin parpadeo."""
        if Image is None or frame is None:
            return
        c = self.canvas
        cw = max(320, c.winfo_width())
        ch = max(240, c.winfo_height())
        fh, fw = frame.shape[:2]
        if fw == 0 or fh == 0:
            return

        # Escalar manteniendo aspect ratio con OpenCV (mucho más rápido que PIL)
        escala = min(cw / fw, ch / fh)
        dw = max(1, int(fw * escala))
        dh = max(1, int(fh * escala))

        resized = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._player_photo = ImageTk.PhotoImage(img)

        # Actualizar imagen existente para evitar parpadeos
        if getattr(self, "_canvas_img_id", None) is not None and self._canvas_img_id in c.find_all():
            c.itemconfig(self._canvas_img_id, image=self._player_photo)
            c.coords(self._canvas_img_id, cw // 2, ch // 2)
        else:
            c.delete("all")
            self._canvas_img_id = c.create_image(cw // 2, ch // 2, image=self._player_photo, anchor="center")

    def _player_actualizar_slider(self) -> None:
        """Mueve el slider sin disparar el callback _player_seek."""
        if getattr(self, "_user_dragging_slider", False):
            return
        if self._player_total > 0:
            self._player_seeking = True
            pct = (self._player_frame / self._player_total) * 100.0
            self.slider.set(min(100.0, max(0.0, pct)))
            self._player_seeking = False

    def _player_play_pause(self) -> None:
        if self._player_cap is None:
            return
        if self._player_playing:
            self._player_playing = False
            self.b_play.configure(text="▶")
            if self._player_after is not None:
                self.after_cancel(self._player_after)
                self._player_after = None
        else:
            self._player_playing = True
            self.b_play.configure(text="❚❚")
            self._player_tick()

    def _player_tick(self) -> None:
        """Avanza un frame y se agenda con compensación de tiempo real."""
        if not self._player_playing or self._player_cap is None:
            return

        t_start = time.perf_counter()
        vel = self.VELOCIDADES[self._player_vel_idx]
        target_fps = max(1.0, self._player_fps * vel)
        nominal_delay_ms = int(1000.0 / target_fps)

        # Para velocidades altas, saltar frames
        skip = int(vel) - 1 if vel >= 2.0 else 0
        if skip > 0:
            nueva = self._player_frame + skip
            if self._player_total > 0 and nueva >= self._player_total:
                self._player_fin()
                return
            self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, nueva)
            self._player_frame = nueva

        ret, frame = self._player_cap.read()
        if not ret:
            self._player_fin()
            return

        self._player_frame += 1
        self._player_dibujar(frame)
        self._player_actualizar_slider()
        self._player_actualizar_tiempo()

        if self._player_total > 0 and self._player_frame >= self._player_total:
            self._player_fin()
            return

        # Compensar el tiempo empleado para mantener la tasa de fotogramas real
        t_spent_ms = int((time.perf_counter() - t_start) * 1000)
        delay_ms = max(5, nominal_delay_ms - t_spent_ms)
        self._player_after = self.after(delay_ms, self._player_tick)

    def _player_fin(self) -> None:
        """El video llegó al final: pausa y vuelve al inicio."""
        self._player_playing = False
        if self._player_after is not None:
            self.after_cancel(self._player_after)
            self._player_after = None
        self.b_play.configure(text="▶")
        self._player_frame = 0
        if self._player_cap is not None:
            self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._player_cap.read()
            if ret:
                self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._player_dibujar(frame)
        self._player_actualizar_slider()
        self._player_actualizar_tiempo()

    def _player_vel_ciclar(self) -> None:
        """Cicla entre las velocidades disponibles."""
        if self._player_cap is None:
            return
        self._player_vel_idx = (self._player_vel_idx + 1) % len(self.VELOCIDADES)
        self.b_vel.configure(text=self.VEL_LABELS[self._player_vel_idx])

    def _player_stop(self) -> None:
        """Para y vuelve al inicio."""
        self._player_detener()
        self._player_frame = 0
        if self._player_cap is not None:
            self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._player_cap.read()
            if ret:
                self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._player_dibujar(frame)
        self._player_actualizar_slider()
        self._player_actualizar_tiempo()

    def _player_detener(self) -> None:
        """Pausa sin cerrar el cap."""
        self._player_playing = False
        if self._player_after is not None:
            self.after_cancel(self._player_after)
            self._player_after = None
        if hasattr(self, "b_play"):
            self.b_play.configure(text="▶")

    def _player_seek(self, val: str) -> None:
        """Seek manual desde el slider."""
        if self._player_cap is None or self._player_total == 0:
            return
        if getattr(self, "_player_seeking", False):
            return
        try:
            pct = float(val)
        except ValueError:
            return

        frame_idx = max(0, min(int(pct / 100.0 * self._player_total), self._player_total - 1))
        if self._player_after is not None:
            self.after_cancel(self._player_after)
            self._player_after = None

        self._player_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._player_cap.read()
        if ret:
            self._player_frame = frame_idx
            self._player_dibujar(frame)
        self._player_actualizar_tiempo()

        if self._player_playing:
            vel = self.VELOCIDADES[self._player_vel_idx]
            self._player_after = self.after(
                max(8, int(1000.0 / (self._player_fps * vel))),
                self._player_tick,
            )

    def _player_actualizar_tiempo(self) -> None:
        if self._player_fps == 0:
            self.var_tiempo.set("0:00 / 0:00")
            return
        cur = self._player_frame / self._player_fps
        tot = (self._player_total / self._player_fps) if self._player_total else 0
        self.var_tiempo.set(f"{self._fmt(cur)} / {self._fmt(tot)}")

    @staticmethod
    def _fmt(seg: float) -> str:
        m = int(seg // 60)
        s = int(seg % 60)
        return f"{m}:{s:02d}"

    def _player_limpiar(self) -> None:
        self._player_detener()
        if self._player_cap is not None:
            self._player_cap.release()
            self._player_cap = None
        self._canvas_img_id = None
        self._player_photo = None
        if hasattr(self, "b_play"):
            self.b_play.configure(state="disabled", text="▶",
                                   bg=T["border"], fg=T["text_dim"],
                                   activebackground=T["border"])
            self.b_stop.configure(state="disabled", bg=T["border"],
                                   fg=T["text_dim"], activebackground=T["border"])
            self.b_vel.configure(state="disabled", text="x1",
                                  bg=T["border"], fg=T["text_dim"],
                                  activebackground=T["border"])
        self.slider.configure(state="disabled")
        self.slider.set(0)
        self.var_tiempo.set("0:00 / 0:00")

    # ── Cerrar ─────────────────────────────────────────────────────────────────

    def _cerrar(self) -> None:
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
        self._player_detener()
        if self._player_cap is not None:
            self._player_cap.release()
        if self._gestor is not None:
            self._gestor.shutdown()
        self.destroy()


def main() -> None:
    app = AplicacionDesk()
    app.mainloop()


if __name__ == "__main__":
    main()
