"""
Modelos ORM para el módulo de Mapa Topológico y Control de Zonas por Nodos.
"""
from __future__ import annotations

import datetime
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from src.database.models import Base


class TopologiaMapa(Base):
    """Metadatos del lienzo de la mina o layout de planta."""
    __tablename__ = "topologia_mapas"

    id = Column(Integer, primary_key=True, autoincrement=True)
    nombre = Column(String(100), nullable=False)
    imagen_fondo_path = Column(String(255), nullable=True)  # PNG/JPG/SVG
    escala_px_metro = Column(Float, default=1.0)           # 1 px = N metros
    grid_spacing_px = Column(Integer, default=25)
    activo = Column(Boolean, default=True)
    creado_en = Column(String(30), default=lambda: datetime.datetime.now().isoformat())

    nodos = relationship("TopologiaNodo", back_populates="mapa", cascade="all, delete-orphan")
    aristas = relationship("TopologiaArista", back_populates="mapa", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"TopologiaMapa(id={self.id}, nombre={self.nombre!r})"


class TopologiaNodo(Base):
    """Zonas operativas (Carguío, Chancador, Botadero, Intersección, Taller)."""
    __tablename__ = "topologia_nodos"

    id = Column(Integer, primary_key=True, autoincrement=True)
    mapa_id = Column(Integer, ForeignKey("topologia_mapas.id"), nullable=False)
    codigo = Column(String(50), nullable=False)            # ej. "CARG_FASE_4B"
    nombre = Column(String(100), nullable=False)
    tipo = Column(String(30), nullable=False)              # CARGUIO | BOTADERO | CHANCADORA | INTERSECCION | TALLER
    pos_x = Column(Float, nullable=False)                  # Coordenada lienzo X
    pos_y = Column(Float, nullable=False)                  # Coordenada lienzo Y
    radio_px = Column(Float, default=35.0)                 # Área de cobertura visual
    capacidad_max = Column(Integer, default=3)             # Capacidad máxima de cola
    metadata_json = Column(JSON, default=dict)

    mapa = relationship("TopologiaMapa", back_populates="nodos")
    camaras = relationship("NodoCamara", back_populates="nodo", cascade="all, delete-orphan")

    @property
    def videos(self):
        return self.camaras

    def __repr__(self) -> str:
        return f"TopologiaNodo(id={self.id}, codigo={self.codigo!r}, tipo={self.tipo!r})"


class TopologiaArista(Base):
    """Rutas de acarreo dirigidas entre zonas operativas."""
    __tablename__ = "topologia_aristas"

    id = Column(Integer, primary_key=True, autoincrement=True)
    mapa_id = Column(Integer, ForeignKey("topologia_mapas.id"), nullable=False)
    nodo_origen_id = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=False)
    nodo_destino_id = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=False)
    nombre = Column(String(100), nullable=True)
    distancia_metros = Column(Float, nullable=False, default=100.0)
    velocidad_max_kmh = Column(Float, default=40.0)
    sentido_doble = Column(Boolean, default=False)
    puntos_control = Column(JSON, default=list)            # Waypoints [(x,y), ...]

    mapa = relationship("TopologiaMapa", back_populates="aristas")
    origen = relationship("TopologiaNodo", foreign_keys=[nodo_origen_id])
    destino = relationship("TopologiaNodo", foreign_keys=[nodo_destino_id])

    def __repr__(self) -> str:
        return f"TopologiaArista(id={self.id}, origen={self.nodo_origen_id} -> destino={self.nodo_destino_id})"


class NodoCamara(Base):
    """Asociación 1:N entre Zonas y Archivos de Video para análisis de IA."""
    __tablename__ = "nodo_camaras"

    id = Column(Integer, primary_key=True, autoincrement=True)
    nodo_id = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=False)
    nombre = Column(String(100), nullable=False)
    uri_stream = Column(String(255), nullable=False)       # Ruta del archivo de video
    protocolo = Column(String(20), default="FILE")         # FILE
    fps_procesamiento = Column(Integer, default=5)         # Throttling de inferencia
    resolucion = Column(String(20), default="1280x720")
    activo = Column(Boolean, default=True)

    nodo = relationship("TopologiaNodo", back_populates="camaras")

    @property
    def ruta_video(self) -> str:
        return self.uri_stream

    def __repr__(self) -> str:
        return f"NodoVideo(id={self.id}, nodo_id={self.nodo_id}, nombre={self.nombre!r})"


# Alias para terminología exclusiva de video
NodoVideo = NodoCamara


class TransitoCicloFlota(Base):
    """Auditoría de transiciones topológicas y métricas de ciclo de acarreo."""
    __tablename__ = "transitos_ciclo_flota"

    id = Column(Integer, primary_key=True, autoincrement=True)
    equipo_id = Column(String(50), nullable=False)         # ej. "camion_12" o "C-47"
    tipo_equipo = Column(String(30), nullable=False)       # camion | pala | cargador
    nodo_origen_id = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=True)
    nodo_destino_id = Column(Integer, ForeignKey("topologia_nodos.id"), nullable=True)
    arista_id = Column(Integer, ForeignKey("topologia_aristas.id"), nullable=True)

    ts_salida = Column(String(30), nullable=False)
    ts_llegada = Column(String(30), nullable=True)
    duracion_segundos = Column(Float, nullable=True)
    velocidad_media_kmh = Column(Float, nullable=True)
    estado_carga = Column(String(20), default="DESCONOCIDO") # EMPTY | LOADED
    cumplimiento_nominal = Column(Boolean, default=True)      # False si excede tiempo límite

    def __repr__(self) -> str:
        return f"TransitoCicloFlota(equipo={self.equipo_id!r}, {self.nodo_origen_id} -> {self.nodo_destino_id}, dur={self.duracion_segundos}s)"
