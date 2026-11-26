"""
Reproductor de video ligero basado en OpenCV.

Un QThread lee frames y los envia como QImage a la UI. Soporta:
play/pausa/stop, seek por slider, velocidad, timestamp actual/duracion.
Se usa tanto para el video original como para el video procesado (anotado).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.ui.theme import C
from src.ui.widgets import IconWidget


def _fmt_tiempo(seg: float) -> str:
    seg = max(0, int(seg))
    h, rem = divmod(seg, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


@dataclass
class FrameInfo:
    frame_num: int
    total_frames: int
    fps_video: float
    time_sec: float
    duration_sec: float


class VideoReaderThread(QThread):
    """Lee frames del video y los emite como QImage (RGB888)."""

    frame_ready = Signal(QImage, object)   # (imagen, FrameInfo)
    finished_info = Signal(object)          # FrameInfo final
    error = Signal(str)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self.path = path
        self._running = False
        self._paused = False
        self._seek_frame: int | None = None
        self._speed = 1.0
        self._current_frame = 0
        import threading
        self._lock = threading.Lock()
        # Datos del video (rellenados en run)
        self.total_frames = 0
        self.fps = 30.0
        self.duration = 0.0

    # ── Control thread-safe ────────────────────────────────────────────────────
    def play(self) -> None:
        with self._lock:
            self._paused = False

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def seek(self, frame: int) -> None:
        with self._lock:
            self._seek_frame = max(0, frame)

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self._speed = speed

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    # ── Bucle principal ────────────────────────────────────────────────────────
    def run(self) -> None:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            self.error.emit(f"No se pudo abrir: {os.path.basename(self.path)}")
            return

        try:
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.duration = self.total_frames / self.fps if self.fps else 0.0

            with self._lock:
                self._running = True

            last_t = time.perf_counter()
            frame_idx = 0

            while True:
                with self._lock:
                    if not self._running:
                        break
                    paused = self._paused
                    seek = self._seek_frame
                    self._seek_frame = None
                    speed = self._speed

                if paused:
                    time.sleep(0.05)
                    continue

                if seek is not None and seek != frame_idx:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, seek)
                    frame_idx = seek

                # Verificar de nuevo antes de la lectura bloqueante
                with self._lock:
                    if not self._running:
                        break

                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                # Convertir BGR -> RGB -> QImage
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()

                info = FrameInfo(
                    frame_num=frame_idx,
                    total_frames=self.total_frames,
                    fps_video=self.fps,
                    time_sec=frame_idx / self.fps if self.fps else 0.0,
                    duration_sec=self.duration,
                )
                self.frame_ready.emit(img, info)

                # Control de velocidad
                target = 1.0 / (self.fps * max(speed, 0.05))
                elapsed = time.perf_counter() - last_t
                sleep_t = target - elapsed
                if sleep_t > 0:
                    # Dormir en intervalos cortos para responder a stop()
                    slept = 0.0
                    while slept < sleep_t:
                        with self._lock:
                            if not self._running:
                                break
                        step = min(0.02, sleep_t - slept)
                        time.sleep(step)
                        slept += step
                    if not self._running:
                        break
                last_t = time.perf_counter()
        except Exception as e:
            self.error.emit(f"Error leyendo video: {e}")
        finally:
            cap.release()
            with self._lock:
                self._running = False
            self.finished_info.emit(FrameInfo(
                frame_num=frame_idx,
                total_frames=self.total_frames,
                fps_video=self.fps,
                time_sec=self.duration,
                duration_sec=self.duration,
            ))


class VideoPlayerWidget(QWidget):
    """Widget de reproduccion con video + controles."""

    seeked = Signal(float)   # emite tiempo en segundos al hacer seek
    position_changed = Signal(float)  # emite tiempo actual durante reproduccion

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._path: str | None = None
        self._thread: VideoReaderThread | None = None
        self._user_seeking = False
        self._build_ui()
        self.setMinimumHeight(360)

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # Pantalla de video
        self.screen = QLabel("Sin video cargado")
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setMinimumHeight(280)
        self.screen.setStyleSheet(
            f"background-color: #0A0B0E; border: 1px solid {C.BORDER};"
            f" border-radius: 8px; color: {C.TEXT_FAINT};"
        )
        self.screen.setScaledContents(False)
        lay.addWidget(self.screen, 1)

        # Barra de progreso + tiempos
        mid = QHBoxLayout()
        self.lbl_time = QLabel("00:00")
        self.lbl_time.setStyleSheet(f"color: {C.TEXT_DIM}; font-size: 11px;")
        mid.addWidget(self.lbl_time)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(self._on_seek_start)
        self.slider.sliderReleased.connect(self._on_seek_end)
        self.slider.sliderMoved.connect(self._on_seek_move)
        mid.addWidget(self.slider, 1)

        self.lbl_dur = QLabel("00:00")
        self.lbl_dur.setStyleSheet(f"color: {C.TEXT_DIM}; font-size: 11px;")
        mid.addWidget(self.lbl_dur)
        lay.addLayout(mid)

        # Controles
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        self.btn_play = QPushButton()
        self.btn_play.setFixedSize(36, 36)
        self._set_play_icon(False)
        self.btn_play.clicked.connect(self._toggle_play)
        ctrl.addWidget(self.btn_play)

        self.btn_stop = QPushButton()
        self.btn_stop.setFixedSize(36, 36)
        self.btn_stop.setIcon(self._icon_pm("stop"))
        self.btn_stop.clicked.connect(self.stop)
        ctrl.addWidget(self.btn_stop)

        self.btn_restart = QPushButton("|◀")
        self.btn_restart.setFixedSize(36, 36)
        self.btn_restart.clicked.connect(lambda: self.seek_seconds(0))
        ctrl.addWidget(self.btn_restart)

        ctrl.addSpacing(12)

        spd_lbl = QLabel("Velocidad")
        spd_lbl.setObjectName("subtitle")
        ctrl.addWidget(spd_lbl)
        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["0.25x", "0.5x", "1x", "1.5x", "2x", "4x"])
        self.cmb_speed.setCurrentText("1x")
        self.cmb_speed.setFixedWidth(80)
        self.cmb_speed.currentTextChanged.connect(self._on_speed)
        ctrl.addWidget(self.cmb_speed)

        ctrl.addStretch(1)

        self.lbl_source = QLabel("")
        self.lbl_source.setObjectName("faint")
        self.lbl_source.setStyleSheet("font-size: 11px;")
        ctrl.addWidget(self.lbl_source)

        lay.addLayout(ctrl)

    def _icon_pm(self, name: str):
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QIcon, QPainter, QPixmap
        w = IconWidget(name, 16, C.TEXT)
        pm = QPixmap(16, 16)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        w.render(p, QPoint(0, 0))
        p.end()
        return QIcon(pm)

    def _set_play_icon(self, playing: bool) -> None:
        self.btn_play.setIcon(self._icon_pm("pause" if playing else "play"))

    # ── API pública ────────────────────────────────────────────────────────────
    def load(self, path: str) -> bool:
        """Carga un video. Retorna False si no existe."""
        if not path or not os.path.exists(path):
            return False
        self.stop()
        self._path = path
        self.lbl_source.setText(os.path.basename(path))
        self.screen.setText("Cargando...")
        self.screen.setPixmap(QPixmap())

        self._thread = VideoReaderThread(path, self)
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.finished_info.connect(self._on_finished)
        self._thread.error.connect(self._on_error)
        self._thread.start()
        self._set_play_icon(True)
        return True

    def play(self) -> None:
        if self._thread:
            self._thread.play()
            self._set_play_icon(True)

    def pause(self) -> None:
        if self._thread:
            self._thread.pause()
            self._set_play_icon(False)

    def _toggle_play(self) -> None:
        if not self._thread:
            return
        if self._thread._paused:
            self.play()
        else:
            self.pause()

    def stop(self) -> None:
        if self._thread:
            self._thread.stop()
            # Esperar hasta 5s; si no termina, forzar como último recurso
            if not self._thread.wait(5000):
                print("[WARN] VideoReaderThread no se detuvo a tiempo; terminando forzosamente")
                self._thread.terminate()
                self._thread.wait(1000)
            self._thread = None
        self._set_play_icon(False)
        self.slider.setValue(0)
        self.lbl_time.setText("00:00")

    def seek_seconds(self, seconds: float) -> None:
        if not self._thread:
            return
        frame = int(seconds * self._thread.fps) if self._thread.fps else 0
        self._thread.seek(frame)

    def seek_to_frame(self, frame: int) -> None:
        if not self._thread:
            return
        self._thread.seek(frame)

    @property
    def is_playing(self) -> bool:
        return bool(self._thread and not self._thread._paused and self._thread.is_running())

    # ── Slots ──────────────────────────────────────────────────────────────────
    def _on_frame(self, img: QImage, info: FrameInfo) -> None:
        pm = QPixmap.fromImage(img)
        # Escalar manteniendo aspecto
        scaled = pm.scaled(
            self.screen.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.screen.setPixmap(scaled)

        self.lbl_time.setText(_fmt_tiempo(info.time_sec))
        self.lbl_dur.setText(_fmt_tiempo(info.duration_sec))
        self.position_changed.emit(info.time_sec)

        if not self._user_seeking and self._thread and self._thread.total_frames:
            pct = int(1000 * info.frame_num / self._thread.total_frames)
            self.slider.setValue(min(1000, pct))

    def _on_finished(self, _info: FrameInfo) -> None:
        self._set_play_icon(False)
        self.slider.setValue(1000)

    def _on_error(self, msg: str) -> None:
        self.screen.setText(msg)
        self.screen.setStyleSheet(
            f"background-color: #0A0B0E; border: 1px solid {C.CRITICAL};"
            f" border-radius: 8px; color: {C.CRITICAL};"
        )

    def _on_speed(self, text: str) -> None:
        if self._thread:
            self._thread.set_speed(float(text.replace("x", "")))

    def _on_seek_start(self) -> None:
        self._user_seeking = True

    def _on_seek_move(self, val: int) -> None:
        if self._thread and self._thread.duration:
            self.lbl_time.setText(_fmt_tiempo(self._thread.duration * val / 1000))

    def _on_seek_end(self) -> None:
        self._user_seeking = False
        if self._thread and self._thread.duration:
            t = self._thread.duration * self.slider.value() / 1000
            self.seek_seconds(t)
            self.seeked.emit(t)

    def closeEvent(self, e) -> None:  # noqa: N802
        self.stop()
        super().closeEvent(e)
