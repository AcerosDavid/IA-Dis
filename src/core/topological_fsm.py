"""
Motor de transiciones topológicas y cálculo de tiempos de acarreo entre nodos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any


@dataclass
class EstadoEquipoTopologico:
    """Estado de seguimiento en el grafo de acarreo para un equipo."""
    maquina_id: str
    nodo_actual_id: Optional[int] = None
    ts_ingreso_nodo: Optional[str] = None
    nodo_previo_id: Optional[int] = None
    ts_salida_nodo: Optional[str] = None
    estado_carga: str = "DESCONOCIDO"  # EMPTY | LOADED
    total_viajes_completados: int = 0


@dataclass
class EventoTransito:
    """Resultado de una transición validada entre dos nodos del grafo."""
    equipo_id: str
    nodo_origen_id: int
    nodo_destino_id: int
    ts_salida: str
    ts_llegada: str
    duracion_segundos: float
    estado_carga: str
    distancia_metros: float = 0.0
    velocidad_media_kmh: float = 0.0
    cumplimiento_nominal: bool = True


class TopologicalCycleEngine:
    """
    Rastrea la posición de camiones y maquinaria entre nodos del grafo topológico.
    Calcula automáticamente tiempos de tramo y valida si el camino seguido
    corresponde a una arista definida.
    """

    def __init__(self):
        self._flota: Dict[str, EstadoEquipoTopologico] = {}
        # Matriz de adyacencia/distancias: (origen_id, destino_id) -> {distancia, vel_max}
        self._rutas: Dict[Tuple[int, int], Dict[str, float]] = {}

    def actualizar_red_rutas(self, aristas: List[Dict[str, Any]]) -> None:
        """Actualiza la tabla de adyacencias y longitudes de tramo."""
        self._rutas.clear()
        for a in aristas:
            u = a.get("origen")
            v = a.get("destino")
            if u is not None and v is not None:
                dist = float(a.get("distancia", 100.0))
                v_max = float(a.get("velocidad_max_kmh", 40.0))
                self._rutas[(u, v)] = {"distancia": dist, "velocidad_max": v_max}
                if a.get("sentido_doble", False):
                    self._rutas[(v, u)] = {"distancia": dist, "velocidad_max": v_max}

    def procesar_deteccion(
        self,
        maquina_id: str,
        nodo_id: int,
        timestamp: str,
        estado_operativo: str = "OPERANDO",
        estado_carga: str = "EMPTY"
    ) -> Optional[EventoTransito]:
        """
        Invocado cuando una cámara de un nodo detecta un equipo.
        Si el equipo estaba en otro nodo, se completa el tránsito u -> v.
        """
        if maquina_id not in self._flota:
            self._flota[maquina_id] = EstadoEquipoTopologico(
                maquina_id=maquina_id,
                nodo_actual_id=nodo_id,
                ts_ingreso_nodo=timestamp,
                estado_carga=estado_carga
            )
            return None

        eq = self._flota[maquina_id]

        # Si el equipo continúa en el mismo nodo
        if eq.nodo_actual_id == nodo_id:
            eq.estado_carga = estado_carga
            return None

        # Transición u -> v
        u = eq.nodo_actual_id
        v = nodo_id
        ts_salida = eq.ts_ingreso_nodo or timestamp
        ts_llegada = timestamp

        duracion_seg = self._segundos_entre(ts_salida, ts_llegada)

        # Consultar atributos de la ruta
        info_ruta = self._rutas.get((u, v), {"distancia": 100.0, "velocidad_max": 40.0})
        dist_m = info_ruta["distancia"]

        # Velocidad media (km/h)
        vel_media = 0.0
        if duracion_seg > 0:
            vel_media = round((dist_m / duracion_seg) * 3.6, 1)

        # Validación nominal: tiempo mínimo razonable a velocidad máxima
        t_minimo_esperado = (dist_m / (info_ruta["velocidad_max"] / 3.6)) * 0.7 if info_ruta["velocidad_max"] > 0 else 1.0
        cumplimiento = (duracion_seg >= t_minimo_esperado)

        evento = EventoTransito(
            equipo_id=maquina_id,
            nodo_origen_id=u,
            nodo_destino_id=v,
            ts_salida=ts_salida,
            ts_llegada=ts_llegada,
            duracion_segundos=duracion_seg,
            estado_carga=eq.estado_carga,
            distancia_metros=dist_m,
            velocidad_media_kmh=vel_media,
            cumplimiento_nominal=cumplimiento
        )

        # Actualizar estado del equipo
        eq.nodo_previo_id = u
        eq.ts_salida_nodo = ts_salida
        eq.nodo_actual_id = v
        eq.ts_ingreso_nodo = ts_llegada
        eq.estado_carga = estado_carga
        eq.total_viajes_completados += 1

        return evento

    def obtener_estado_equipo(self, maquina_id: str) -> Optional[EstadoEquipoTopologico]:
        return self._flota.get(maquina_id)

    def todos_los_estados(self) -> Dict[str, EstadoEquipoTopologico]:
        return dict(self._flota)

    def limpiar(self) -> None:
        self._flota.clear()

    @staticmethod
    def _segundos_entre(ts_inicio: str, ts_fin: str) -> float:
        def _parse(ts: str) -> float:
            partes = ts.replace(",", ".").split(":")
            if len(partes) == 3:
                return int(partes[0]) * 3600 + int(partes[1]) * 60 + float(partes[2])
            elif len(partes) == 2:
                return int(partes[0]) * 60 + float(partes[1])
            return float(ts)

        try:
            return max(0.0, _parse(ts_fin) - _parse(ts_inicio))
        except Exception:
            return 0.0
