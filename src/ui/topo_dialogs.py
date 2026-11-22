"""
Componentes de interfaz modernos y no bloqueantes para el Despacho Topológico:
- ToastBanner: Notificaciones flotantes no invasivas (sin dings ni popups molestos de Windows).
- dialogo_input: Diálogo modal moderno integrado con estilo visual SCADA oscuro.
- dialogo_confirmar: Diálogo modal de confirmación con estilo SCADA.
- centrar_sobre_padre: Posicionamiento visual coherente sobre la ventana activa.
"""
from __future__ import annotations

import tkinter as tk
from typing import Optional


def centrar_sobre_padre(dialogo: tk.Toplevel, padre: tk.Misc) -> None:
    """Posiciona la ventana modal centrada sobre la ventana padre."""
    dialogo.update_idletasks()
    try:
        px = padre.winfo_rootx()
        py = padre.winfo_rooty()
        pw = padre.winfo_width()
        ph = padre.winfo_height()
        dw = dialogo.winfo_reqwidth()
        dh = dialogo.winfo_reqheight()
        x = max(10, px + (pw - dw) // 2)
        y = max(10, py + (ph - dh) // 2)
        dialogo.geometry(f"+{x}+{y}")
    except Exception:
        dialogo.geometry("+200+200")


class ToastBanner(tk.Frame):
    """
    Banner de notificación visual elegante, moderno y auto-desvaneciente.
    No roba el foco de Windows ni minimiza la ventana activa.
    """

    ESTILOS = {
        "success": {"bg": "#065f46", "border": "#10b981", "fg": "#ecfdf5", "icon": "✓"},
        "info":    {"bg": "#0c4a6e", "border": "#38bdf8", "fg": "#f0f9ff", "icon": "ℹ"},
        "warning": {"bg": "#78350f", "border": "#f59e0b", "fg": "#fffbeb", "icon": "⚠"},
        "error":   {"bg": "#7f1d1d", "border": "#ef4444", "fg": "#fef2f2", "icon": "✕"},
    }

    def __init__(self, parent: tk.Misc, **kwargs):
        super().__init__(parent, bg="#1e293b", highlightthickness=1, **kwargs)
        self.pack_propagate(False)

        self._timer_id: Optional[str] = None

        self.lbl_icon = tk.Label(self, text="✓", font=("Segoe UI", 11, "bold"), bg="#1e293b", fg="white")
        self.lbl_icon.pack(side="left", padx=(12, 6), pady=6)

        self.lbl_msg = tk.Label(self, text="", font=("Segoe UI", 9, "bold"), bg="#1e293b", fg="white", anchor="w")
        self.lbl_msg.pack(side="left", fill="both", expand=True, pady=6)

        self.btn_cerrar = tk.Label(self, text="✕", font=("Segoe UI", 9), bg="#1e293b", fg="#94a3b8", cursor="hand2")
        self.btn_cerrar.pack(side="right", padx=(6, 12), pady=6)
        self.btn_cerrar.bind("<Button-1>", lambda e: self.ocultar())

        # Oculto por defecto
        self._es_visible = False

    def mostrar(self, mensaje: str, tipo: str = "success", duracion_ms: int = 3500) -> None:
        """Muestra la notificación con el estilo indicado y auto-cierre."""
        if self._timer_id is not None:
            try:
                self.after_cancel(self._timer_id)
            except Exception:
                pass
            self._timer_id = None

        estilo = self.ESTILOS.get(tipo, self.ESTILOS["info"])
        self.configure(bg=estilo["bg"], highlightbackground=estilo["border"])
        self.lbl_icon.configure(text=estilo["icon"], bg=estilo["bg"], fg=estilo["fg"])
        self.lbl_msg.configure(text=mensaje, bg=estilo["bg"], fg=estilo["fg"])
        self.btn_cerrar.configure(bg=estilo["bg"], fg=estilo["fg"])

        if not self._es_visible:
            # Mostrar sobre el contenedor padre
            self.place(relx=0.5, y=28, anchor="n", relwidth=0.72, height=42)
            self.lift()
            self._es_visible = True

        if duracion_ms > 0:
            self._timer_id = self.after(duracion_ms, self.ocultar)

    def ocultar(self) -> None:
        """Oculta el banner suavemente."""
        if self._timer_id is not None:
            try:
                self.after_cancel(self._timer_id)
            except Exception:
                pass
            self._timer_id = None
        self.place_forget()
        self._es_visible = False


def dialogo_input(
    padre: tk.Misc,
    titulo: str,
    prompt: str,
    valor_inicial: str = "",
    placeholder: str = "Escribe aquí..."
) -> Optional[str]:
    """
    Diálogo modal de entrada de texto moderno, con estética SCADA oscura.
    Evita que Windows saque al usuario de la ventana principal.
    """
    resultado: list[Optional[str]] = [None]

    dlg = tk.Toplevel(padre)
    dlg.title(titulo)
    dlg.configure(bg="#0f172a")
    dlg.resizable(False, False)
    dlg.transient(padre)
    dlg.grab_set()

    # Contenedor con borde elegante
    card = tk.Frame(dlg, bg="#1e293b", highlightthickness=1, highlightbackground="#334155", padx=20, pady=16)
    card.pack(fill="both", expand=True, padx=4, pady=4)

    # Título y prompt
    tk.Label(
        card, text=titulo, font=("Segoe UI", 11, "bold"),
        fg="#38bdf8", bg="#1e293b", anchor="w"
    ).pack(fill="x", pady=(0, 4))

    tk.Label(
        card, text=prompt, font=("Segoe UI", 9),
        fg="#cbd5e1", bg="#1e293b", anchor="w", wraplength=340, justify="left"
    ).pack(fill="x", pady=(0, 10))

    # Entrada de texto
    var_texto = tk.StringVar(value=valor_inicial)
    ent = tk.Entry(
        card, textvariable=var_texto, font=("Segoe UI", 10),
        bg="#0f172a", fg="#f8fafc", insertbackground="#38bdf8",
        relief="flat", highlightthickness=1, highlightbackground="#475569",
        highlightcolor="#38bdf8"
    )
    ent.pack(fill="x", ipady=6, pady=(0, 16))
    ent.focus_set()
    ent.select_range(0, tk.END)

    def _aceptar(event=None):
        val = var_texto.get().strip()
        if val:
            resultado[0] = val
            dlg.destroy()

    def _cancelar(event=None):
        resultado[0] = None
        dlg.destroy()

    # Botones
    f_btns = tk.Frame(card, bg="#1e293b")
    f_btns.pack(fill="x", side="bottom")

    btn_cancel = tk.Button(
        f_btns, text="Cancelar", command=_cancelar,
        font=("Segoe UI", 9), bg="#334155", fg="#cbd5e1",
        activebackground="#475569", activeforeground="white",
        bd=0, padx=14, pady=6, cursor="hand2"
    )
    btn_cancel.pack(side="right", padx=(8, 0))

    btn_ok = tk.Button(
        f_btns, text="Aceptar", command=_aceptar,
        font=("Segoe UI", 9, "bold"), bg="#2563eb", fg="white",
        activebackground="#1d4ed8", activeforeground="white",
        bd=0, padx=16, pady=6, cursor="hand2"
    )
    btn_ok.pack(side="right")

    dlg.bind("<Return>", _aceptar)
    dlg.bind("<Escape>", _cancelar)

    centrar_sobre_padre(dlg, padre)
    padre.wait_window(dlg)

    # Restaurar el foco en el padre para no perder la ventana
    try:
        padre.lift()
        padre.focus_force()
    except Exception:
        pass

    return resultado[0]


def dialogo_confirmar(
    padre: tk.Misc,
    titulo: str,
    mensaje: str,
    texto_confirmar: str = "Confirmar",
    es_peligroso: bool = False
) -> bool:
    """
    Diálogo modal de confirmación con diseño SCADA moderno.
    Garantiza que la ventana padre permanezca en foco y visible.
    """
    confirmado = [False]

    dlg = tk.Toplevel(padre)
    dlg.title(titulo)
    dlg.configure(bg="#0f172a")
    dlg.resizable(False, False)
    dlg.transient(padre)
    dlg.grab_set()

    card = tk.Frame(dlg, bg="#1e293b", highlightthickness=1, highlightbackground="#334155", padx=20, pady=16)
    card.pack(fill="both", expand=True, padx=4, pady=4)

    icono = "⚠️" if es_peligroso else "❓"
    color_titulo = "#f87171" if es_peligroso else "#38bdf8"
    color_btn_ok = "#dc2626" if es_peligroso else "#2563eb"
    hover_btn_ok = "#b91c1c" if es_peligroso else "#1d4ed8"

    # Header con icono
    f_hdr = tk.Frame(card, bg="#1e293b")
    f_hdr.pack(fill="x", pady=(0, 8))

    tk.Label(
        f_hdr, text=icono, font=("Segoe UI", 14),
        bg="#1e293b", fg=color_titulo
    ).pack(side="left", padx=(0, 8))

    tk.Label(
        f_hdr, text=titulo, font=("Segoe UI", 11, "bold"),
        fg=color_titulo, bg="#1e293b", anchor="w"
    ).pack(side="left", fill="x")

    tk.Label(
        card, text=mensaje, font=("Segoe UI", 9),
        fg="#e2e8f0", bg="#1e293b", anchor="w", wraplength=360, justify="left"
    ).pack(fill="x", pady=(0, 16))

    def _aceptar(event=None):
        confirmado[0] = True
        dlg.destroy()

    def _cancelar(event=None):
        confirmado[0] = False
        dlg.destroy()

    f_btns = tk.Frame(card, bg="#1e293b")
    f_btns.pack(fill="x", side="bottom")

    btn_cancel = tk.Button(
        f_btns, text="Cancelar", command=_cancelar,
        font=("Segoe UI", 9), bg="#334155", fg="#cbd5e1",
        activebackground="#475569", activeforeground="white",
        bd=0, padx=14, pady=6, cursor="hand2"
    )
    btn_cancel.pack(side="right", padx=(8, 0))

    btn_ok = tk.Button(
        f_btns, text=texto_confirmar, command=_aceptar,
        font=("Segoe UI", 9, "bold"), bg=color_btn_ok, fg="white",
        activebackground=hover_btn_ok, activeforeground="white",
        bd=0, padx=16, pady=6, cursor="hand2"
    )
    btn_ok.pack(side="right")
    btn_ok.focus_set()

    dlg.bind("<Return>", _aceptar)
    dlg.bind("<Escape>", _cancelar)

    centrar_sobre_padre(dlg, padre)
    padre.wait_window(dlg)

    try:
        padre.lift()
        padre.focus_force()
    except Exception:
        pass

    return confirmado[0]
