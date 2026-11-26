"""Reproducción animada de maquinaria sobre el mapa topológico.

Toma las trayectorias reales registradas durante el análisis (tabla
``trayectorias``) o, si no existen, sintetiza un recorrido a partir de los
eventos de aparición/desaparición para poder animar jobs ya procesados.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPen
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsSimpleTextItem

from src.ui.theme import C

# Color por tipo de maquinaria
COLORES_TIPO = {
    "camion":     C.INFO,
    "camiones":   C.INFO,
    "volqueta":   C.INFO,
    "excavadora": C.HIGH,
    "pala":       C.HIGH,
    "cargador":   C.OK,
    "retro":      C.OK,
}


def color_maquina(tipo: str | None) -> str:
    return COLORES_TIPO.get((tipo or "").lower(), C.ACCENT)


def _abrev(tipo: str | None) -> str:
    t = (tipo or "").lower()
    if t.startswith(("camion", "volqueta")):
        return "C"
    if t.startswith(("excav", "pala", "carg", "retro")):
        return "E"
    return "M"


@dataclass
class MachineTrack:
    """Recorrido de una máquina. ``samples`` = [(t, x, y)] con x/y en 0..1."""

    key: str
    etiqueta: str
    tipo: str
    samples: list[tuple[float, float, float]]

    @property
    def inicio(self) -> float:
        return self.samples[0][0] if self.samples else 0.0

    @property
    def fin(self) -> float:
        return self.samples[-1][0] if self.samples else 0.0

    def pos_en(self, t: float) -> tuple[float, float] | None:
        s = self.samples
        if not s:
            return None
        if t < s[0][0] or t > s[-1][0]:
            return None
        if t <= s[0][0]:
            return (s[0][1], s[0][2])
        if t >= s[-1][0]:
            return (s[-1][1], s[-1][2])
        for i in range(1, len(s)):
            if t <= s[i][0]:
                t0, x0, y0 = s[i - 1]
                t1, x1, y1 = s[i]
                span = t1 - t0
                a = (t - t0) / span if span > 0 else 0.0
                return (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a)
        return (s[-1][1], s[-1][2])


# ── Construcción de pistas ────────────────────────────────────────────────────

def tracks_desde_puntos(
    puntos: list[dict],
    offset: float = 0.0,
    job_tag: str = "j",
) -> list[MachineTrack]:
    """Agrupa muestras reales (dicts con maquina_id/tipo_maquina/frame/ts/x/y)."""
    grupos: dict[str, list[dict]] = {}
    for p in puntos:
        grupos.setdefault(str(p["maquina_id"]), []).append(p)

    tracks: list[MachineTrack] = []
    for maquina_id, ps in grupos.items():
        ps = sorted(ps, key=lambda p: p["frame"])
        samples = [
            (offset + float(p["ts"]), float(p["x"]), float(p["y"]))
            for p in ps
        ]
        if len(samples) < 2:
            continue
        tipo = ps[0].get("tipo_maquina") or "maquina"
        num = str(maquina_id).split("_")[-1]
        tracks.append(
            MachineTrack(
                key=f"{job_tag}:{maquina_id}",
                etiqueta=f"{_abrev(tipo)}{num}",
                tipo=tipo,
                samples=samples,
            )
        )
    return tracks


def sintetizar_tracks(
    eventos: list[dict],
    fps: float,
    offset: float = 0.0,
    job_tag: str = "j",
) -> list[MachineTrack]:
    """Genera recorridos deterministas emparejando aparición/desaparición.

    Se usa para jobs antiguos que no tienen trayectorias persistidas. El
    punto entra por un borde de la zona, se mueve por el interior y sale por
    otro borde, simulando el paso de la maquinaria.
    """
    if not fps or fps <= 0:
        fps = 30.0

    abiertos: dict[str, list[dict]] = {}
    tracks: list[MachineTrack] = []
    contador = 0

    for ev in sorted(eventos, key=lambda e: e.get("numero_fotograma") or 0):
        tipo = (ev.get("tipo_maquina") or "maquina").lower()
        ciclo = (ev.get("tipo_evento_ciclo") or "").lower()
        t = offset + (ev.get("numero_fotograma") or 0) / fps

        if ciclo == "aparicion":
            contador += 1
            abiertos.setdefault(tipo, []).append({"t0": t, "n": contador})
        elif ciclo == "desaparicion":
            lst = abiertos.get(tipo) or []
            if not lst:
                continue
            o = lst.pop(0)
            t0 = o["t0"]
            t1 = max(t, t0 + 1.0)
            mid = (t0 + t1) / 2.0

            rnd = random.Random(f"{job_tag}-{tipo}-{o['n']}")

            def _borde() -> tuple[float, float]:
                lado = rnd.randint(0, 3)
                p = rnd.uniform(0.15, 0.85)
                if lado == 0:
                    return (0.05, p)
                if lado == 1:
                    return (0.95, p)
                if lado == 2:
                    return (p, 0.05)
                return (p, 0.95)

            e1 = _borde()
            e2 = _borde()
            samples = [
                (t0, e1[0], e1[1]),
                (t0 + (mid - t0) * 0.5, rnd.uniform(0.25, 0.75), rnd.uniform(0.25, 0.75)),
                (mid, rnd.uniform(0.35, 0.65), rnd.uniform(0.35, 0.65)),
                (mid + (t1 - mid) * 0.5, rnd.uniform(0.25, 0.75), rnd.uniform(0.25, 0.75)),
                (t1, e2[0], e2[1]),
            ]
            tracks.append(
                MachineTrack(
                    key=f"{job_tag}:{tipo}:{o['n']}",
                    etiqueta=f"{_abrev(tipo)}{o['n']}",
                    tipo=tipo,
                    samples=samples,
                )
            )

    return tracks


# ── Animador ──────────────────────────────────────────────────────────────────

class MapAnimator(QObject):
    """Dibuja y mueve los puntos de maquinaria sobre los nodos del mapa."""

    progreso = Signal(float, float)
    finished = Signal()

    FPS = 30
    MARGEN_FINAL = 0.8

    def __init__(self, scene, zonas, parent=None, speed: float = 1.0) -> None:
        super().__init__(parent)
        self.scene = scene
        self.zonas = zonas  # [(nodo_item, [MachineTrack, ...]), ...]
        self.speed = max(0.1, float(speed))

        duracion = 0.0
        for _nodo, tracks in self.zonas:
            for tr in tracks:
                duracion = max(duracion, tr.fin)
        self.duracion = duracion

        self._t = 0.0
        self._items: dict[str, tuple] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / self.FPS))
        self._timer.timeout.connect(self._tick)

    # ── control ───────────────────────────────────────────────────────────────
    def iniciar(self) -> None:
        self._limpiar()
        self._t = 0.0
        self._render()
        self._timer.start()

    def detener(self) -> None:
        self._timer.stop()
        self._limpiar()

    def pausar(self) -> None:
        self._timer.stop()

    def reanudar(self) -> None:
        self._timer.start()

    def is_running(self) -> bool:
        return self._timer.isActive()

    def sync_to(self, t: float) -> None:
        """Posiciona la animación en un tiempo dado (sin avanzar el timer).

        Usado para seguir la reproducción del video frame a frame.
        """
        self._t = max(0.0, float(t))
        self._render()
        self.progreso.emit(self._t, self.duracion)

    # ── bucle ─────────────────────────────────────────────────────────────────
    def _tick(self) -> None:
        self._t += (1.0 / self.FPS) * self.speed
        self._render()
        self.progreso.emit(self._t, self.duracion)
        if self._t > self.duracion + self.MARGEN_FINAL:
            self._timer.stop()
            self.finished.emit()

    def _limpiar(self) -> None:
        for ell, lbl, *_ in self._items.values():
            for it in (ell, lbl):
                try:
                    self.scene.removeItem(it)
                except Exception:
                    pass
        self._items.clear()

    def _render(self) -> None:
        for nodo, tracks in self.zonas:
            for tr in tracks:
                pos = tr.pos_en(self._t)
                item = self._items.get(tr.key)
                if pos is None:
                    if item is not None:
                        item[0].setVisible(False)
                        item[1].setVisible(False)
                    continue
                if item is None:
                    item = self._crear_item(tr)
                    self._items[tr.key] = item
                ell, lbl, _tr, _nodo = item
                sx, sy = self._mapear(nodo, pos[0], pos[1])
                ell.setPos(sx, sy)
                ell.setVisible(True)
                lbl.setPos(sx + 8, sy - 9)
                lbl.setVisible(True)

    def _crear_item(self, tr: MachineTrack):
        color = QColor(color_maquina(tr.tipo))
        r = 6.0
        ell = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
        ell.setBrush(QBrush(color))
        ell.setPen(QPen(QColor("#0B0D11"), 1.5))
        ell.setZValue(5000)
        ell.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(ell)

        lbl = QGraphicsSimpleTextItem(tr.etiqueta)
        fuente = QFont("Segoe UI", 7)
        fuente.setBold(True)
        lbl.setFont(fuente)
        lbl.setBrush(QBrush(color.lighter(150)))
        lbl.setZValue(5001)
        lbl.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(lbl)
        return (ell, lbl, tr, None)

    @staticmethod
    def _mapear(nodo, x: float, y: float) -> tuple[float, float]:
        radio = float(getattr(nodo, "radio", 44) or 44)
        centro = nodo.pos()
        return (
            centro.x() + (x - 0.5) * 2.0 * radio * 0.8,
            centro.y() + (y - 0.5) * 2.0 * radio * 0.8,
        )
