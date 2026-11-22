"""
Gestor de recursos de inferencia y orquestador multi-video topológico.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from src.config import Settings
from src.core.topological_fsm import TopologicalCycleEngine, EventoTransito
from src.pipeline.runner import OpcionesAnalisis, Procesador, EventoUI


@dataclass
class TelemetriaTopologica:
    """Evento de detección enriquecido con datos del nodo y video de origen."""
    nodo_id: int
    nodo_nombre: str
    video_id: int
    video_nombre: str
    maquina_id: str
    tipo_maquina: str
    tipo_evento: str        # APARICION | DESAPARICION | ZONA
    timestamp: str
    confianza: float
    transito: Optional[EventoTransito] = None

    # Propiedades de compatibilidad
    @property
    def camara_id(self) -> int:
        return self.video_id

    @property
    def camara_nombre(self) -> str:
        return self.video_nombre


class TopoVideoResourceManager:
    """
    Administra dinámicamente los workers de procesamiento para cada archivo de video
    asociado a los nodos del mapa. Permite alternar entre Modo Global y
    Modo Selectivo en tiempo real para optimizar el consumo de GPU/CPU.
    """

    def __init__(self, config: Settings):
        self.config = config
        self._lock = threading.Lock()
        self._workers: Dict[int, Procesador] = {}          # video_id -> Thread Procesador
        self._video_info: Dict[int, Dict[str, Any]] = {}   # video_id -> {nodo_id, nombre, etc.}
        self._nodos_info: Dict[int, str] = {}              # nodo_id -> nombre
        self._modo: str = "GLOBAL"                         # GLOBAL | SELECTIVO
        self._nodos_activos: Set[int] = set()

        # Motor de tránsitos y tiempos de ciclo
        self.engine_ciclos = TopologicalCycleEngine()

        # Cola de eventos consolidados para la interfaz
        self.cola_eventos_ui: queue.Queue[TelemetriaTopologica] = queue.Queue()

    @property
    def modo(self) -> str:
        return self._modo

    @property
    def videos_activos_count(self) -> int:
        with self._lock:
            return len(self._workers)

    # Alias de compatibilidad
    @property
    def camaras_activas_count(self) -> int:
        return self.videos_activos_count

    def actualizar_metadatos_red(
        self,
        nodos: Dict[int, Dict[str, Any]],
        aristas: List[Dict[str, Any]]
    ) -> None:
        """Actualiza nombres de nodos y red de rutas para el motor de ciclos."""
        with self._lock:
            self._nodos_info = {nid: n.get("nombre", f"Nodo_{nid}") for nid, n in nodos.items()}
            self.engine_ciclos.actualizar_red_rutas(aristas)

    def set_modo_global(self, todos_los_videos: List[Dict[str, Any]]) -> None:
        """Activa el análisis de todos los videos de la red minera."""
        with self._lock:
            self._modo = "GLOBAL"
            videos_objetivo = {
                c["id"]: c for c in todos_los_videos if c.get("activo", True)
            }
            self._sincronizar_workers(videos_objetivo)

    def set_modo_selectivo(
        self,
        nodos_seleccionados: Set[int],
        todos_los_videos: List[Dict[str, Any]]
    ) -> None:
        """Activa solo los videos de los nodos marcados como activos."""
        with self._lock:
            self._modo = "SELECTIVO"
            self._nodos_activos = set(nodos_seleccionados)
            videos_objetivo = {
                c["id"]: c for c in todos_los_videos
                if c.get("nodo_id") in self._nodos_activos and c.get("activo", True)
            }
            self._sincronizar_workers(videos_objetivo)

    def _sincronizar_workers(self, videos_objetivo: Dict[int, Dict[str, Any]]) -> None:
        """Detiene workers que ya no se usan y levanta los nuevos."""
        ids_actuales = set(self._workers.keys())
        ids_nuevos = set(videos_objetivo.keys())

        # 1. Apagar workers que salieron de la selección
        for vid_id in ids_actuales - ids_nuevos:
            print(f"[TOPO DISPATCH] Finalizando análisis de Video {vid_id} para liberar recursos.")
            proc = self._workers.pop(vid_id, None)
            if proc is not None and proc.is_alive():
                proc.detener()
            self._video_info.pop(vid_id, None)

        # 2. Levantar workers de nuevos videos
        for vid_id in ids_nuevos - ids_actuales:
            v_data = videos_objetivo[vid_id]
            uri = v_data.get("uri_stream") or v_data.get("ruta_video") or ""
            nodo_id = v_data.get("nodo_id", -1)
            nodo_nombre = self._nodos_info.get(nodo_id, f"Nodo_{nodo_id}")
            vid_nombre = v_data.get("nombre", f"Video_{vid_id}")

            self._video_info[vid_id] = {
                "id": vid_id,
                "nodo_id": nodo_id,
                "nodo_nombre": nodo_nombre,
                "nombre": vid_nombre,
                "uri": uri,
                "protocolo": "FILE",
            }

            print(f"[TOPO DISPATCH] Levantando análisis de video ID {vid_id} ({vid_nombre}) en {nodo_nombre} -> {uri}")

            opciones = OpcionesAnalisis(
                guardar_db=False,      # El topo manager consolida las inserciones
                usar_ocr=self.config.ocr_habilitado,
                usar_clasificador=self.config.clasificador_habilitado,
                track_skip=self.config.track_skip,
                track_imgsz=self.config.track_imgsz,
                display_width=0,       # Headless para máximo rendimiento
                exportar_video=False,
            )

            try:
                proc = Procesador(fuente=uri, opciones=opciones, config=self.config)
                proc.daemon = True
                proc.start()
                self._workers[vid_id] = proc
            except Exception as e:
                print(f"[TOPO DISPATCH ERROR] No se pudo iniciar video {vid_id}: {e}")

    def drenar_eventos(self) -> List[TelemetriaTopologica]:
        """
        Drena los eventos emitidos por todos los workers activos, los etiqueta
        con su nodo/video, los procesa en la FSM y los retorna para la UI.
        """
        eventos_nuevos: List[TelemetriaTopologica] = []

        with self._lock:
            for vid_id, proc in list(self._workers.items()):
                info_vid = self._video_info.get(vid_id, {})
                nodo_id = info_vid.get("nodo_id", -1)
                nodo_nombre = info_vid.get("nodo_nombre", "Desconocido")
                vid_nombre = info_vid.get("nombre", f"Video_{vid_id}")

                while not proc.eventos.empty():
                    try:
                        ev: EventoUI = proc.eventos.get_nowait()
                    except queue.Empty:
                        break

                    maquina_tag = f"{ev.maquina}_{ev.track_id}"
                    transito = None

                    # Alimentar el motor de ciclos topológicos si es aparición
                    if ev.tipo in ("APARICION", "ZONA"):
                        transito = self.engine_ciclos.procesar_deteccion(
                            maquina_id=maquina_tag,
                            nodo_id=nodo_id,
                            timestamp=ev.timestamp,
                            estado_operativo="OPERANDO",
                        )

                    telemetria = TelemetriaTopologica(
                        nodo_id=nodo_id,
                        nodo_nombre=nodo_nombre,
                        video_id=vid_id,
                        video_nombre=vid_nombre,
                        maquina_id=maquina_tag,
                        tipo_maquina=ev.maquina,
                        tipo_evento=ev.tipo,
                        timestamp=ev.timestamp,
                        confianza=ev.confianza or 1.0,
                        transito=transito,
                    )
                    eventos_nuevos.append(telemetria)
                    self.cola_eventos_ui.put(telemetria)

        return eventos_nuevos

    def shutdown(self) -> None:
        """Detiene de forma limpia todos los workers activos."""
        with self._lock:
            for vid_id, proc in self._workers.items():
                if proc.is_alive():
                    proc.detener()
            self._workers.clear()
            self._video_info.clear()
            self.engine_ciclos.limpiar()
            print("[TOPO DISPATCH] Gestor de análisis de video cerrado correctamente.")


# Alias de compatibilidad
TopoCameraResourceManager = TopoVideoResourceManager
