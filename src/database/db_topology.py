"""
Repositorios CRUD para el mapa topológico, rutas y cámaras asociadas.
"""
from __future__ import annotations

import json
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session

from src.database.models_topology import (
    TopologiaMapa,
    TopologiaNodo,
    TopologiaArista,
    NodoCamara,
    TransitoCicloFlota,
)


class RepositorioTopologia:
    """Acceso a datos de la infraestructura topológica de la mina."""

    def __init__(self, session: Session):
        self.session = session

    def obtener_o_crear_mapa_defecto(self, nombre: str = "Planta Principal Mina") -> TopologiaMapa:
        mapa = (
            self.session.query(TopologiaMapa)
            .filter(TopologiaMapa.activo == True)
            .order_by(TopologiaMapa.id.asc())
            .first()
        )
        if mapa is None:
            mapa = TopologiaMapa(
                nombre=nombre,
                escala_px_metro=2.0,
                grid_spacing_px=40,
                activo=True
            )
            self.session.add(mapa)
            self.session.flush()
        return mapa

    def listar_mapas(self) -> List[Dict[str, Any]]:
        """Lista todos los modelos de mapa topológico guardados en la BD."""
        mapas = (
            self.session.query(TopologiaMapa)
            .filter(TopologiaMapa.activo == True)
            .order_by(TopologiaMapa.id.asc())
            .all()
        )
        return [
            {
                "id": m.id,
                "nombre": m.nombre,
                "imagen_fondo_path": m.imagen_fondo_path,
                "creado_en": m.creado_en,
                "num_nodos": len(m.nodos),
                "num_aristas": len(m.aristas),
            }
            for m in mapas
        ]

    def crear_mapa(self, nombre: str, imagen_fondo_path: Optional[str] = None) -> TopologiaMapa:
        """Crea y persiste un nuevo mapa topológico en la base de datos."""
        mapa = TopologiaMapa(
            nombre=nombre.strip(),
            imagen_fondo_path=imagen_fondo_path,
            escala_px_metro=2.0,
            grid_spacing_px=40,
            activo=True
        )
        self.session.add(mapa)
        self.session.flush()
        return mapa

    def renombrar_mapa(self, mapa_id: int, nuevo_nombre: str) -> bool:
        """Renombra un modelo de mapa topológico."""
        mapa = self.session.get(TopologiaMapa, mapa_id)
        if mapa and nuevo_nombre.strip():
            mapa.nombre = nuevo_nombre.strip()
            self.session.flush()
            return True
        return False

    def eliminar_mapa(self, mapa_id: int) -> bool:
        """Elimina un mapa topológico y sus nodos, rutas y videos en cascada."""
        mapa = self.session.get(TopologiaMapa, mapa_id)
        if not mapa:
            return False
        self.session.delete(mapa)
        self.session.flush()
        return True

    def guardar_grafo(
        self,
        mapa_id: int,
        nodos: List[Dict[str, Any]],
        aristas: List[Dict[str, Any]],
        fondo_path: Optional[str] = None
    ) -> None:
        """
        Sincroniza en base de datos los nodos, aristas y fondo del lienzo para el mapa especificado.
        """
        mapa = self.session.get(TopologiaMapa, mapa_id)
        if not mapa:
            return

        if fondo_path is not None:
            mapa.imagen_fondo_path = fondo_path

        # Mapeo id temporal/memoria -> id DB
        mapa_temp_to_db: Dict[int, int] = {}

        # 1. Eliminar aristas viejas
        self.session.query(TopologiaArista).filter(TopologiaArista.mapa_id == mapa_id).delete()

        # 2. Actualizar o crear nodos
        nodos_existentes = {n.id: n for n in mapa.nodos}
        ids_en_payload = set()

        for n_data in nodos:
            nid = n_data.get("id")
            nodo_obj = nodos_existentes.get(nid) if isinstance(nid, int) else None

            if nodo_obj:
                nodo_obj.nombre = n_data.get("nombre", nodo_obj.nombre)
                nodo_obj.tipo = n_data.get("tipo", nodo_obj.tipo)
                nodo_obj.pos_x = float(n_data.get("x", 0.0))
                nodo_obj.pos_y = float(n_data.get("y", 0.0))
                if n_data.get("radio") is not None:
                    nodo_obj.radio_px = float(n_data["radio"])
                mapa_temp_to_db[nid] = nodo_obj.id
                ids_en_payload.add(nodo_obj.id)

                # Sincronizar archivos de video de la zona existente
                nodo_vids_existentes = {c.id: c for c in nodo_obj.camaras}
                ids_vids_payload = set()
                lista_vids = n_data.get("videos") or n_data.get("camaras") or []
                for c_data in lista_vids:
                    cid = c_data.get("id")
                    uri = c_data.get("uri_stream") or c_data.get("ruta_video") or ""
                    proto = "FILE"
                    if isinstance(cid, int) and cid in nodo_vids_existentes:
                        c_obj = nodo_vids_existentes[cid]
                        c_obj.nombre = c_data.get("nombre", c_obj.nombre)
                        c_obj.uri_stream = uri
                        c_obj.protocolo = proto
                        c_obj.activo = c_data.get("activo", True)
                        ids_vids_payload.add(cid)
                    else:
                        nuevo_vid = NodoCamara(
                            nodo_id=nodo_obj.id,
                            nombre=c_data.get("nombre", "VIDEO"),
                            uri_stream=uri,
                            protocolo=proto,
                            activo=c_data.get("activo", True),
                        )
                        self.session.add(nuevo_vid)
                for cid, c_obj in nodo_vids_existentes.items():
                    if cid not in ids_vids_payload:
                        self.session.delete(c_obj)
            else:
                nuevo = TopologiaNodo(
                    mapa_id=mapa_id,
                    codigo=n_data.get("codigo", f"ZONA_{n_data.get('nombre', 'NODO')}"),
                    nombre=n_data.get("nombre", "Zona"),
                    tipo=n_data.get("tipo", "CARGUIO"),
                    pos_x=float(n_data.get("x", 0.0)),
                    pos_y=float(n_data.get("y", 0.0)),
                    radio_px=float(n_data.get("radio", 44.0)),
                )
                self.session.add(nuevo)
                self.session.flush()
                if nid is not None:
                    mapa_temp_to_db[nid] = nuevo.id
                ids_en_payload.add(nuevo.id)

                # Si el payload traía videos precargados
                lista_vids = n_data.get("videos") or n_data.get("camaras") or []
                for c_data in lista_vids:
                    uri = c_data.get("uri_stream") or c_data.get("ruta_video") or ""
                    proto = "FILE"
                    vid = NodoCamara(
                        nodo_id=nuevo.id,
                        nombre=c_data.get("nombre", "VIDEO"),
                        uri_stream=uri,
                        protocolo=proto,
                        activo=c_data.get("activo", True)
                    )
                    self.session.add(vid)

        # Eliminar nodos que ya no están en el grafo
        for nid, nodo_obj in nodos_existentes.items():
            if nid not in ids_en_payload:
                self.session.delete(nodo_obj)

        self.session.flush()

        # 3. Crear aristas con los IDs persistidos
        for a_data in aristas:
            u_raw = a_data.get("origen")
            v_raw = a_data.get("destino")
            u_id = mapa_temp_to_db.get(u_raw, u_raw)
            v_id = mapa_temp_to_db.get(v_raw, v_raw)

            if u_id and v_id and u_id != v_id:
                arista = TopologiaArista(
                    mapa_id=mapa_id,
                    nodo_origen_id=u_id,
                    nodo_destino_id=v_id,
                    distancia_metros=float(a_data.get("distancia", 100.0)),
                    velocidad_max_kmh=float(a_data.get("velocidad_max_kmh", 40.0)),
                    sentido_doble=bool(a_data.get("sentido_doble", False)),
                )
                self.session.add(arista)

        self.session.flush()

    def cargar_grafo(self, mapa_id: int) -> Dict[str, Any]:
        """Carga los nodos, aristas y cámaras en estructura dict para la UI."""
        mapa = self.session.get(TopologiaMapa, mapa_id)
        if not mapa:
            return {"nodos": {}, "aristas": [], "fondo": None}

        nodos_dict = {}
        for n in mapa.nodos:
            vids = [
                {
                    "id": c.id,
                    "nombre": c.nombre,
                    "uri_stream": c.uri_stream,
                    "ruta_video": c.uri_stream,
                    "protocolo": "FILE",
                    "activo": c.activo,
                }
                for c in n.camaras
            ]
            nodos_dict[n.id] = {
                "id": n.id,
                "nombre": n.nombre,
                "tipo": n.tipo,
                "x": n.pos_x,
                "y": n.pos_y,
                "radio": n.radio_px,
                "videos": vids,
                "camaras": vids,  # Compatibilidad
            }

        aristas_list = [
            {
                "id": a.id,
                "origen": a.nodo_origen_id,
                "destino": a.nodo_destino_id,
                "distancia": a.distancia_metros,
                "velocidad_max_kmh": a.velocidad_max_kmh,
                "sentido_doble": a.sentido_doble,
            }
            for a in mapa.aristas
        ]

        return {
            "mapa_id": mapa.id,
            "nombre": mapa.nombre,
            "fondo": mapa.imagen_fondo_path,
            "escala": mapa.escala_px_metro,
            "nodos": nodos_dict,
            "aristas": aristas_list,
        }

    def asociar_video_a_nodo(
        self,
        nodo_id: int,
        nombre: str,
        ruta_video: str,
        protocolo: str = "FILE"
    ) -> NodoCamara:
        vid = NodoCamara(
            nodo_id=nodo_id,
            nombre=nombre,
            uri_stream=ruta_video,
            protocolo="FILE",
            activo=True
        )
        self.session.add(vid)
        self.session.flush()
        return vid

    # Alias de compatibilidad
    asociar_camara_a_nodo = asociar_video_a_nodo

    def listar_videos_mapa(self, mapa_id: int) -> List[Dict[str, Any]]:
        vids = (
            self.session.query(NodoCamara)
            .join(TopologiaNodo, NodoCamara.nodo_id == TopologiaNodo.id)
            .filter(TopologiaNodo.mapa_id == mapa_id, NodoCamara.activo == True)
            .all()
        )
        return [
            {
                "id": c.id,
                "nodo_id": c.nodo_id,
                "nombre": c.nombre,
                "uri_stream": c.uri_stream,
                "ruta_video": c.uri_stream,
                "protocolo": "FILE",
                "activo": c.activo,
            }
            for c in vids
        ]

    # Alias de compatibilidad
    listar_camaras_mapa = listar_videos_mapa

    def registrar_transito(self, datos: Dict[str, Any]) -> TransitoCicloFlota:
        transito = TransitoCicloFlota(**datos)
        self.session.add(transito)
        self.session.flush()
        return transito

    def listar_transitos_recientes(self, limite: int = 50) -> List[TransitoCicloFlota]:
        return (
            self.session.query(TransitoCicloFlota)
            .order_by(TransitoCicloFlota.id.desc())
            .limit(limite)
            .all()
        )
