"""
Tests unitarios del módulo de Mapa Topológico y Control de Zonas por Nodos.
"""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.database.models import Base
from src.database.models_topology import TopologiaMapa, TopologiaNodo, TopologiaArista, NodoCamara, TransitoCicloFlota
from src.database.db_topology import RepositorioTopologia
from src.core.topological_fsm import TopologicalCycleEngine, EventoTransito
from src.pipeline.topo_manager import TopoCameraResourceManager
from src.config import Settings


@pytest.fixture
def session_topo():
    """Engine SQLite en memoria con tablas de topología."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_topological_cycle_engine_transito():
    engine = TopologicalCycleEngine()
    engine.actualizar_red_rutas([
        {"origen": 1, "destino": 2, "distancia": 500.0, "velocidad_max_kmh": 40.0}
    ])

    # 1. Avistamiento en Nodo 1 (Carguío)
    tr1 = engine.procesar_deteccion(
        maquina_id="camion_10",
        nodo_id=1,
        timestamp="00:01:00.000",
        estado_carga="LOADED"
    )
    assert tr1 is None  # Primer avistamiento no tiene origen previo

    # 2. Avistamiento posterior en el mismo nodo
    tr_mismo = engine.procesar_deteccion(
        maquina_id="camion_10",
        nodo_id=1,
        timestamp="00:01:10.000",
        estado_carga="LOADED"
    )
    assert tr_mismo is None

    # 3. Avistamiento en Nodo 2 (Chancadora) tras 60 segundos
    tr_llegada = engine.procesar_deteccion(
        maquina_id="camion_10",
        nodo_id=2,
        timestamp="00:02:00.000",
        estado_carga="LOADED"
    )
    assert tr_llegada is not None
    assert isinstance(tr_llegada, EventoTransito)
    assert tr_llegada.nodo_origen_id == 1
    assert tr_llegada.nodo_destino_id == 2
    assert tr_llegada.duracion_segundos == 60.0
    assert tr_llegada.distancia_metros == 500.0
    # 500m en 60s = 8.33 m/s = 30.0 km/h
    assert tr_llegada.velocidad_media_kmh == 30.0
    assert tr_llegada.cumplimiento_nominal is True


def test_repositorio_topologia_crud(session_topo):
    repo = RepositorioTopologia(session_topo)

    # 1. Crear mapa por defecto
    mapa = repo.obtener_o_crear_mapa_defecto("Fase 4 Norte")
    assert mapa.id is not None
    assert mapa.nombre == "Fase 4 Norte"

    # 2. Guardar Grafo (2 Nodos y 1 Arista)
    nodos_payload = [
        {"id": 1, "nombre": "Pala 01", "tipo": "CARGUIO", "x": 100, "y": 200, "videos": [
            {"nombre": "Video_Pala", "uri_stream": "data/videos/pala01.mp4"}
        ]},
        {"id": 2, "nombre": "Chancador 01", "tipo": "CHANCADORA", "x": 400, "y": 500, "videos": []}
    ]
    aristas_payload = [
        {"origen": 1, "destino": 2, "distancia": 450.0, "velocidad_max_kmh": 35.0}
    ]

    repo.guardar_grafo(mapa.id, nodos_payload, aristas_payload)
    session_topo.commit()

    # 3. Cargar Grafo y validar persistencia
    grafo = repo.cargar_grafo(mapa.id)
    assert len(grafo["nodos"]) == 2
    assert len(grafo["aristas"]) == 1
    arista_cargada = grafo["aristas"][0]
    assert arista_cargada["distancia"] == 450.0

    # 4. Registrar Tránsito de Flota
    tr = repo.registrar_transito({
        "equipo_id": "camion_05",
        "tipo_equipo": "camion",
        "nodo_origen_id": list(grafo["nodos"].keys())[0],
        "nodo_destino_id": list(grafo["nodos"].keys())[1],
        "ts_salida": "01:00:00",
        "ts_llegada": "01:05:00",
        "duracion_segundos": 300.0,
        "velocidad_media_kmh": 25.0,
        "estado_carga": "LOADED",
        "cumplimiento_nominal": True
    })
    session_topo.commit()
    assert tr.id is not None

    transitos = repo.listar_transitos_recientes(10)
    assert len(transitos) == 1
    assert transitos[0].equipo_id == "camion_05"


def test_resource_manager_modo_selectivo_filtrado():
    cfg = Settings(forzar_cpu=True)
    mgr = TopoCameraResourceManager(cfg)

    todos_los_videos = [
        {"id": 101, "nodo_id": 1, "nombre": "Vid1", "uri_stream": "fake1.mp4", "activo": True},
        {"id": 102, "nodo_id": 2, "nombre": "Vid2", "uri_stream": "fake2.mp4", "activo": True},
        {"id": 103, "nodo_id": 3, "nombre": "Vid3", "uri_stream": "fake3.mp4", "activo": True},
    ]

    # En modo selectivo solo para nodo 2
    mgr.set_modo_selectivo(nodos_seleccionados={2}, todos_los_videos=todos_los_videos)
    assert mgr.modo == "SELECTIVO"
    assert mgr.videos_activos_count == 1
    assert 102 in mgr._workers

    # Switch a modo global
    mgr.set_modo_global(todos_los_videos)
    assert mgr.modo == "GLOBAL"
    assert mgr.videos_activos_count == 3
    assert {101, 102, 103} == set(mgr._workers.keys())

    mgr.shutdown()
    assert mgr.videos_activos_count == 0


def test_asociar_videos_grabados_bd(session_topo):
    """Verifica que se pueden vincular y gestionar archivos de video a zonas operativas."""
    repo = RepositorioTopologia(session_topo)
    mapa = repo.obtener_o_crear_mapa_defecto("Tajo Abierto Este")

    # 1. Guardar nodo con archivos de video grabados (.mp4)
    nodos_payload = [
        {
            "id": 10,
            "nombre": "Frente de Pala 04",
            "tipo": "CARGUIO",
            "x": 150.0,
            "y": 250.0,
            "videos": [
                {
                    "id": 1,
                    "nombre": "VID_Pala04_TurnoDia",
                    "uri_stream": "C:/datos/mina/pala04_dia.mp4",
                    "protocolo": "FILE",
                    "activo": True
                },
                {
                    "id": 2,
                    "nombre": "VID_Pala04_Frente2",
                    "uri_stream": "C:/datos/mina/pala04_frente2.mp4",
                    "protocolo": "FILE",
                    "activo": True
                }
            ]
        }
    ]
    repo.guardar_grafo(mapa.id, nodos_payload, [])
    session_topo.commit()

    # 2. Cargar y verificar
    grafo = repo.cargar_grafo(mapa.id)
    nodos = list(grafo["nodos"].values())
    assert len(nodos) == 1
    vids = nodos[0]["videos"]
    assert len(vids) == 2

    vid1 = next(c for c in vids if c["nombre"] == "VID_Pala04_TurnoDia")
    assert vid1["protocolo"] == "FILE"
    assert "pala04_dia.mp4" in vid1["uri_stream"]

    vid2 = next(c for c in vids if c["nombre"] == "VID_Pala04_Frente2")
    assert vid2["protocolo"] == "FILE"
    assert "pala04_frente2.mp4" in vid2["uri_stream"]

    # 3. Actualizar agregando otro archivo de video a la zona existente
    nodos_payload[0]["id"] = nodos[0]["id"]
    nodos_payload[0]["videos"].append({
        "id": 3,
        "nombre": "VID_Pala04_TurnoNoche",
        "uri_stream": "C:/datos/mina/pala04_noche.mp4",
        "protocolo": "FILE",
        "activo": True
    })
    repo.guardar_grafo(mapa.id, nodos_payload, [])
    session_topo.commit()

    grafo_actualizado = repo.cargar_grafo(mapa.id)
    nodos_act = list(grafo_actualizado["nodos"].values())
    assert len(nodos_act[0]["videos"]) == 3
    assert any(c["nombre"] == "VID_Pala04_TurnoNoche" and c["protocolo"] == "FILE" for c in nodos_act[0]["videos"])


def test_multiples_mapas_topologicos_crud(session_topo):
    """Verifica la persistencia y gestión de múltiples modelos de mapas en la BD."""
    repo = RepositorioTopologia(session_topo)

    # 1. Crear varios modelos de mapas
    mapa1 = repo.crear_mapa("Tajo Sur - Fase 1", imagen_fondo_path="planos/fase1.png")
    mapa2 = repo.crear_mapa("Planta Concentradora", imagen_fondo_path="planos/planta.png")
    session_topo.commit()

    assert mapa1.id is not None
    assert mapa2.id is not None
    assert mapa1.id != mapa2.id

    # 2. Listar mapas
    mapas = repo.listar_mapas()
    assert len(mapas) >= 2
    nombres = [m["nombre"] for m in mapas]
    assert "Tajo Sur - Fase 1" in nombres
    assert "Planta Concentradora" in nombres

    # 3. Guardar nodos y rutas independientes en cada mapa
    repo.guardar_grafo(mapa1.id, [
        {"id": 1, "nombre": "Frente 01", "tipo": "CARGUIO", "x": 50, "y": 60, "videos": []},
        {"id": 2, "nombre": "Botadero 01", "tipo": "BOTADERO", "x": 200, "y": 200, "videos": []}
    ], [
        {"origen": 1, "destino": 2, "distancia": 350.0, "velocidad_max_kmh": 30.0}
    ])

    repo.guardar_grafo(mapa2.id, [
        {"id": 10, "nombre": "Chancador Primario", "tipo": "CHANCADORA", "x": 100, "y": 100, "videos": []}
    ], [])
    session_topo.commit()

    g1 = repo.cargar_grafo(mapa1.id)
    g2 = repo.cargar_grafo(mapa2.id)
    assert len(g1["nodos"]) == 2
    assert len(g1["aristas"]) == 1
    assert len(g2["nodos"]) == 1
    assert len(g2["aristas"]) == 0

    # 4. Renombrar mapa
    ok_ren = repo.renombrar_mapa(mapa1.id, "Tajo Sur - Expansión Fase 1")
    session_topo.commit()
    assert ok_ren is True

    mapas_ren = repo.listar_mapas()
    mapa1_actualizado = next(m for m in mapas_ren if m["id"] == mapa1.id)
    assert mapa1_actualizado["nombre"] == "Tajo Sur - Expansión Fase 1"

    # 5. Eliminar mapa
    ok_del = repo.eliminar_mapa(mapa2.id)
    session_topo.commit()
    assert ok_del is True

    mapas_post_del = repo.listar_mapas()
    assert not any(m["id"] == mapa2.id for m in mapas_post_del)
    # Mapa 1 debe seguir existiendo intacto
    g1_intacto = repo.cargar_grafo(mapa1.id)
    assert len(g1_intacto["nodos"]) == 2


def test_inversion_y_eliminacion_de_aristas():
    """Valida la lógica algorítmica de inversión de sentido y eliminación de rutas."""
    aristas = [
        {"origen": 1, "destino": 2, "distancia": 250.0, "velocidad_max_kmh": 40.0},
        {"origen": 2, "destino": 3, "distancia": 400.0, "velocidad_max_kmh": 35.0},
    ]

    # Invertir sentido de la primera ruta (1 -> 2 a 2 -> 1)
    idx_sel = 0
    a = aristas[idx_sel]
    a["origen"], a["destino"] = a["destino"], a["origen"]

    assert aristas[0]["origen"] == 2
    assert aristas[0]["destino"] == 1
    assert aristas[0]["distancia"] == 250.0

    # Eliminar la segunda ruta
    aristas.pop(1)
    assert len(aristas) == 1
    assert aristas[0]["origen"] == 2
    assert aristas[0]["destino"] == 1

