"""
Modelos ORM del frontend DISPATCH (eventos inteligentes y reportes).

Se suman a las tablas existentes (video_jobs, eventos, topologia_*)
que ya gestiona src/database/models.py y models_topology.py.
"""
from __future__ import annotations

import datetime

from sqlalchemy import Column, Float, ForeignKey, Integer, String, Text

from src.database.models import Base


def _ahora() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class EventoInteligente(Base):
    """Evento operacional derivado del analisis de video.

    Jerarquia de criticidad: CRITICO | ALTO | MEDIO | INFORMATIVO
    """

    __tablename__ = "evento_inteligentes"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    job_id       = Column(Integer, ForeignKey("video_jobs.id"), nullable=False, index=True)
    nodo_id      = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=True)

    titulo       = Column(String(150), nullable=False)
    descripcion  = Column(Text, nullable=True)
    criticidad   = Column(String(15), nullable=False, default="INFORMATIVO")
    tipo         = Column(String(50), nullable=False, default="ANOMALIA")
    # tipos: INACTIVIDAD | CONGESTION | DEMORA | MOVIMIENTO | ANOMALIA

    maquina      = Column(String(100), nullable=True)
    ts_inicio    = Column(Float, nullable=False, default=0.0)   # segundos desde inicio del video
    ts_fin       = Column(Float, nullable=True)
    duracion_seg = Column(Float, nullable=True)
    timestamp_txt = Column(String(20), nullable=True)           # "HH:MM:SS" legible

    creado_en    = Column(String(30), nullable=False, default=_ahora)

    def __repr__(self) -> str:
        return f"EventoInteligente(id={self.id}, {self.criticidad}: {self.titulo!r})"


class Reporte(Base):
    """Reporte generado (PDF/Excel) asociado a un video, nodo o periodo."""

    __tablename__ = "reportes"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    job_id       = Column(Integer, ForeignKey("video_jobs.id"), nullable=True)
    nodo_id      = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=True)
    tipo         = Column(String(20), nullable=False, default="video")  # video | nodo | periodo
    titulo       = Column(String(150), nullable=False)
    ruta_archivo = Column(String(255), nullable=True)
    formato      = Column(String(10), nullable=False, default="pdf")
    resumen_json = Column(Text, nullable=True)
    creado_en    = Column(String(30), nullable=False, default=_ahora)

    def __repr__(self) -> str:
        return f"Reporte(id={self.id}, tipo={self.tipo!r}, titulo={self.titulo!r})"


class TrayectoriaPunto(Base):
    """Muestra de posición de una maquina durante el análisis de un video.

    Se usa para reproducir sobre el mapa topológico el movimiento de la
    maquinaria dentro de cada zona. ``x``/``y`` están normalizados (0..1)
    respecto al ancho/alto del frame.
    """

    __tablename__ = "trayectorias"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    job_id       = Column(Integer, ForeignKey("video_jobs.id"), nullable=False, index=True)
    maquina_id   = Column(String(50), nullable=False)
    tipo_maquina = Column(String(50), nullable=False)
    track_id     = Column(Integer, nullable=True)
    frame        = Column(Integer, nullable=False, default=0)
    ts           = Column(Float, nullable=False, default=0.0)   # segundos desde inicio
    x            = Column(Float, nullable=False)                # 0..1
    y            = Column(Float, nullable=False)                # 0..1

    def __repr__(self) -> str:
        return (
            f"TrayectoriaPunto(job={self.job_id}, maquina={self.maquina_id!r}, "
            f"frame={self.frame}, x={self.x:.2f}, y={self.y:.2f})"
        )


class VisitaZona(Base):
    """Una visita/estadía de una máquina dentro de la zona analizada.

    Se deriva de las trayectorias reales (o de los eventos de
    aparición/desaparición como respaldo) y alimenta los indicadores de
    despacho del reporte: tiempos de estadía, ocupación y ciclos.
    """

    __tablename__ = "visitas_zona"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    job_id         = Column(Integer, ForeignKey("video_jobs.id"), nullable=False, index=True)
    maquina_id     = Column(String(50), nullable=False)
    tipo_maquina   = Column(String(50), nullable=False)
    ts_entrada     = Column(Float, nullable=False)          # segundos desde inicio
    ts_salida      = Column(Float, nullable=True)           # None = sigue en zona
    duracion_seg   = Column(Float, nullable=False, default=0.0)
    puntos_muestra = Column(Integer, nullable=False, default=0)
    distancia_rec  = Column(Float, nullable=False, default=0.0)  # unidades normalizadas
    vel_promedio   = Column(Float, nullable=False, default=0.0)  # dist/seg
    ts_entrada_txt = Column(String(20), nullable=True)      # "HH:MM:SS"

    def __repr__(self) -> str:
        return (
            f"VisitaZona(job={self.job_id}, maquina={self.maquina_id!r}, "
            f"{self.duracion_seg:.0f}s)"
        )

