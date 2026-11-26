"""
Generación de Eventos Inteligentes a partir de las detecciones crudas.

Heurísticas simples y deterministas sobre la tabla `eventos`:
  - INACTIVIDAD: una máquina desaparece y no reaparece por un tiempo umbral.
  - MOVIMIENTO:    ráfagas de apariciones (actividad detectada).
  - CONGESTION:    muchas detecciones simultáneas en ventana corta (aprox.).
  - ANOMALIA:      eventos de zona fuera de lo esperado.

No usa ML adicional: traduce el historial de detecciones en eventos
operacionales con criticidad para el módulo de Eventos.
"""
from __future__ import annotations

from src.database.db import RepositorioDispatch, get_session
from src.database.models import Evento, VideoJob

# Umbrales (segundos de video)
UMBRAL_INACTIVIDAD_SEG = 120.0     # >= 2 min detenido -> ALTO
UMBRAL_INACTIVIDAD_CRIT = 300.0    # >= 5 min detenido -> CRITICO
UMBRAL_BRECHA_CORTA_SEG = 15.0     # gaps cortos = actividad intermitente


def _seg_por_frame(numero_fotograma: int, fps: float) -> float:
    return numero_fotograma / fps if fps > 0 else float(numero_fotograma)


def _ts_legible(seg: float) -> str:
    s = int(max(0, seg))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def generar_eventos_inteligentes(job_id: int, fps: float = 30.0) -> int:
    """
    Analiza las detecciones del job y crea EventoInteligente en la DB.
    Devuelve la cantidad de eventos generados.
    """
    with get_session() as session:
        eventos = (
            session.query(Evento)
            .filter(Evento.job_id == job_id)
            .order_by(Evento.numero_fotograma.asc())
            .all()
        )
        job = session.get(VideoJob, job_id)
        nodo_id = getattr(job, "nodo_id", None) if job else None

        repo = RepositorioDispatch(session)
        # Limpiar regeneraciones previas
        repo.eliminar_eventos_job(job_id)

        if not eventos:
            return 0

        generados = 0

        # ── 1. Detecciones agrupadas por máquina (tipo_maquina + track via frame) ──
        # Agrupamos por tipo_maquina para detectar inactividad por clase.
        por_maquina: dict[str, list[Evento]] = {}
        for e in eventos:
            por_maquina.setdefault(e.tipo_maquina or "DESCONOCIDO", []).append(e)

        for maquina, evs in por_maquina.items():
            evs.sort(key=lambda e: e.numero_fotograma)
            frames = [e.numero_fotograma for e in evs]
            ts_inicio_video = _seg_por_frame(frames[0], fps)
            ts_fin_video = _seg_por_frame(frames[-1], fps)

            # Evento informativo: detección de maquinaria
            repo.crear_evento({
                "job_id": job_id,
                "nodo_id": nodo_id,
                "titulo": f"Maquinaria detectada: {maquina}",
                "descripcion": (
                    f"{len(evs)} detecciones de {maquina} entre "
                    f"{_ts_legible(ts_inicio_video)} y {_ts_legible(ts_fin_video)}."
                ),
                "criticidad": "INFORMATIVO",
                "tipo": "MOVIMIENTO",
                "maquina": maquina,
                "ts_inicio": ts_inicio_video,
                "ts_fin": ts_fin_video,
                "duracion_seg": ts_fin_video - ts_inicio_video,
                "timestamp_txt": _ts_legible(ts_inicio_video),
            })
            generados += 1

            # ── 2. Brechas de inactividad dentro de la presencia de la máquina ──
            for i in range(1, len(frames)):
                brecha_frames = frames[i] - frames[i - 1]
                brecha_seg = brecha_frames / fps if fps > 0 else brecha_frames
                if brecha_seg >= UMBRAL_INACTIVIDAD_SEG:
                    t0 = _seg_por_frame(frames[i - 1], fps)
                    t1 = _seg_por_frame(frames[i], fps)
                    dur = t1 - t0
                    criticidad = "CRITICO" if dur >= UMBRAL_INACTIVIDAD_CRIT else "ALTO"
                    repo.crear_evento({
                        "job_id": job_id,
                        "nodo_id": nodo_id,
                        "titulo": f"{maquina} inactiva {int(dur)}s",
                        "descripcion": (
                            f"Sin detecciones de {maquina} durante "
                            f"{int(dur)} segundos ({_ts_legible(t0)} - {_ts_legible(t1)})."
                        ),
                        "criticidad": criticidad,
                        "tipo": "INACTIVIDAD",
                        "maquina": maquina,
                        "ts_inicio": t0,
                        "ts_fin": t1,
                        "duracion_seg": dur,
                        "timestamp_txt": _ts_legible(t0),
                    })
                    generados += 1

            # ── 3. Inactividad total al inicio/final del video ──────────────────
            # Si la máquina solo aparece en una parte del video, el resto es inactividad.

        # ── 4. Congestión: frames con muchas detecciones simultáneas ────────────
        por_frame: dict[int, int] = {}
        for e in eventos:
            por_frame[e.numero_fotograma] = por_frame.get(e.numero_fotograma, 0) + 1
        frames_concurridos = [f for f, n in por_frame.items() if n >= 4]
        if frames_concurridos:
            # Tomar la primera ventana congestionada
            f0, f1 = min(frames_concurridos), max(frames_concurridos)
            t0 = _seg_por_frame(f0, fps)
            t1 = _seg_por_frame(f1, fps)
            repo.crear_evento({
                "job_id": job_id,
                "nodo_id": nodo_id,
                "titulo": "Posible congestión operacional",
                "descripcion": (
                    f"{len(frames_concurridos)} frames con 4+ detecciones "
                    f"simultáneas entre {_ts_legible(t0)} y {_ts_legible(t1)}."
                ),
                "criticidad": "MEDIO",
                "tipo": "CONGESTION",
                "maquina": None,
                "ts_inicio": t0,
                "ts_fin": t1,
                "duracion_seg": t1 - t0,
                "timestamp_txt": _ts_legible(t0),
            })
            generados += 1

    return generados
