"""
Métricas de despacho minero por zona.

A partir de las trayectorias reales (tabla `trayectorias`) o, como respaldo,
de los eventos de aparición/desaparición, segmenta la presencia de cada
máquina en **visitas** (estadías) dentro de la zona analizada:

  - cuándo entró y salió cada equipo,
  - cuánto tiempo permaneció,
  - cuánto se desplazó dentro de la zona,
  - ocupación estimada de la zona en el periodo.

Las visitas se persisten en `visitas_zona` y generan eventos inteligentes
adicionales (estadías prolongadas, ciclos rápidos) que alimentan el módulo
de Eventos y los reportes.
"""
from __future__ import annotations

import math

from src.database.db import RepositorioDispatch, get_session
from src.database.models import Evento, VideoJob
from src.database.models_dispatch import TrayectoriaPunto, VisitaZona

# Una máquina se considera "fuera de la zona" si deja de tener muestras
# durante más de este tiempo (segundos de video).
GAP_VISITA_SEG = 10.0
# Visitas más cortas que esto no se contabilizan (ruido de tracking).
MIN_VISITA_SEG = 3.0
# Estadía a partir de la cual se genera evento de "estadía prolongada".
UMBRAL_ESTATIA_LARGA_SEG = 120.0
# Límite de eventos de visita generados por job (evita saturar la lista).
MAX_EVENTOS_VISITA = 40


def _ts_legible(seg: float) -> str:
    s = int(max(0, seg))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _fmt_dur(seg: float) -> str:
    s = int(max(0, seg))
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60}min"
    if s >= 60:
        return f"{s // 60}min {s % 60}s"
    return f"{s}s"


def _segmentar_visitas(muestras: list[dict]) -> list[dict]:
    """Agrupa muestras [{ts,x,y}] de UNA máquina en visitas por gaps."""
    muestras.sort(key=lambda m: m["ts"])
    visitas: list[list[dict]] = []
    actual: list[dict] = []
    for m in muestras:
        if actual and (m["ts"] - actual[-1]["ts"]) > GAP_VISITA_SEG:
            visitas.append(actual)
            actual = []
        actual.append(m)
    if actual:
        visitas.append(actual)

    out = []
    for v in visitas:
        t0 = v[0]["ts"]
        t1 = v[-1]["ts"]
        dur = max(0.0, t1 - t0)
        if dur < MIN_VISITA_SEG and len(v) < 2:
            continue
        dist = 0.0
        for a, b in zip(v, v[1:]):
            dist += math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        out.append({
            "ts_entrada": t0,
            "ts_salida": t1,
            "duracion_seg": dur,
            "puntos_muestra": len(v),
            "distancia_rec": round(dist, 4),
            "vel_promedio": round(dist / dur, 4) if dur > 0 else 0.0,
        })
    return out


def _visitas_desde_eventos(job_id: int, fps: float) -> list[dict]:
    """Respaldo: empareja aparición→desaparición por tipo de máquina."""
    with get_session() as s:
        evs = (
            s.query(Evento)
            .filter(Evento.job_id == job_id,
                    Evento.tipo_evento_ciclo.in_(["aparicion", "desaparicion"]))
            .order_by(Evento.numero_fotograma.asc())
            .all()
        )
    por_tipo: dict[str, list[Evento]] = {}
    for e in evs:
        por_tipo.setdefault(e.tipo_maquina or "DESCONOCIDO", []).append(e)

    visitas = []
    for tipo, lista in por_tipo.items():
        pendiente = None
        for e in lista:
            t = e.numero_fotograma / fps if fps > 0 else float(e.numero_fotograma)
            if e.tipo_evento_ciclo == "aparicion" and pendiente is None:
                pendiente = t
            elif e.tipo_evento_ciclo == "desaparicion" and pendiente is not None:
                dur = max(0.0, t - pendiente)
                if dur >= MIN_VISITA_SEG:
                    visitas.append({
                        "maquina_id": f"{tipo}_evt",
                        "tipo_maquina": tipo,
                        "ts_entrada": pendiente,
                        "ts_salida": t,
                        "duracion_seg": dur,
                        "puntos_muestra": 0,
                        "distancia_rec": 0.0,
                        "vel_promedio": 0.0,
                    })
                pendiente = None
        if pendiente is not None:
            visitas.append({
                "maquina_id": f"{tipo}_evt",
                "tipo_maquina": tipo,
                "ts_entrada": pendiente,
                "ts_salida": None,
                "duracion_seg": 0.0,
                "puntos_muestra": 0,
                "distancia_rec": 0.0,
                "vel_promedio": 0.0,
            })
    return visitas


def generar_visitas_job(job_id: int) -> int:
    """
    Calcula y persiste las visitas de cada máquina en la zona del job.
    También genera EventoInteligente de visitas destacadas.
    Devuelve el número de visitas registradas.
    """
    with get_session() as s:
        job = s.get(VideoJob, job_id)
        fps = float(getattr(job, "fps_video", 0) or 30.0) or 30.0
        nodo_id = getattr(job, "nodo_id", None) if job else None
        duracion_video = float(getattr(job, "duracion_seg", 0) or 0) if job else 0.0

        # Limpiar cálculo previo
        s.query(VisitaZona).filter(VisitaZona.job_id == job_id).delete(
            synchronize_session=False)
        s.flush()

        # 1) Trayectorias reales agrupadas por máquina
        puntos = (
            s.query(TrayectoriaPunto)
            .filter(TrayectoriaPunto.job_id == job_id)
            .order_by(TrayectoriaPunto.ts.asc())
            .all()
        )
        por_maquina: dict[str, list[dict]] = {}
        for p in puntos:
            por_maquina.setdefault(p.maquina_id, []).append(
                {"ts": float(p.ts), "x": float(p.x), "y": float(p.y),
                 "tipo": p.tipo_maquina})

        visitas: list[dict] = []
        for maq_id, muestras in por_maquina.items():
            tipo = muestras[0].get("tipo") or maq_id
            for v in _segmentar_visitas(muestras):
                visitas.append({
                    "maquina_id": maq_id,
                    "tipo_maquina": tipo,
                    **v,
                })

        # 2) Respaldo por eventos si no hubo trayectorias
        if not visitas:
            visitas = _visitas_desde_eventos(job_id, fps)

        # Ordenar por entrada y persistir
        visitas.sort(key=lambda v: v["ts_entrada"])
        for v in visitas:
            s.add(VisitaZona(
                job_id=job_id,
                maquina_id=v["maquina_id"],
                tipo_maquina=v["tipo_maquina"],
                ts_entrada=v["ts_entrada"],
                ts_salida=v.get("ts_salida"),
                duracion_seg=v["duracion_seg"],
                puntos_muestra=v["puntos_muestra"],
                distancia_rec=v["distancia_rec"],
                vel_promedio=v["vel_promedio"],
                ts_entrada_txt=_ts_legible(v["ts_entrada"]),
            ))
        s.flush()

        # ── Eventos inteligentes de visitas ──────────────────────────────────
        repo = RepositorioDispatch(s)
        n_eventos = 0
        for v in visitas[:MAX_EVENTOS_VISITA]:
            dur = v["duracion_seg"]
            if dur <= 0:
                continue
            maq = v["maquina_id"]
            t0 = v["ts_entrada"]
            t1 = v.get("ts_salida") or t0
            if dur >= UMBRAL_ESTATIA_LARGA_SEG:
                crit, tipo_ev = "MEDIO", "DEMORA"
                titulo = f"{maq}: estadía prolongada de {_fmt_dur(dur)} en la zona"
            else:
                crit, tipo_ev = "INFORMATIVO", "MOVIMIENTO"
                titulo = f"{maq}: visita de {_fmt_dur(dur)} en la zona"
            repo.crear_evento({
                "job_id": job_id,
                "nodo_id": nodo_id,
                "titulo": titulo,
                "descripcion": (
                    f"{v['tipo_maquina']} presente en la zona entre "
                    f"{_ts_legible(t0)} y {_ts_legible(t1)} ({_fmt_dur(dur)})."
                ),
                "criticidad": crit,
                "tipo": tipo_ev,
                "maquina": v["tipo_maquina"],
                "ts_inicio": t0,
                "ts_fin": t1,
                "duracion_seg": dur,
                "timestamp_txt": _ts_legible(t0),
            })
            n_eventos += 1

    return len(visitas)


def asegurar_visitas_job(job_id: int) -> list[VisitaZona]:
    """Devuelve las visitas del job; las genera si aún no existen."""
    with get_session() as s:
        visitas = (
            s.query(VisitaZona)
            .filter(VisitaZona.job_id == job_id)
            .order_by(VisitaZona.ts_entrada.asc())
            .all()
        )
        if visitas:
            return [
                {
                    "maquina_id": v.maquina_id, "tipo_maquina": v.tipo_maquina,
                    "ts_entrada": v.ts_entrada, "ts_salida": v.ts_salida,
                    "duracion_seg": v.duracion_seg,
                    "puntos_muestra": v.puntos_muestra,
                    "distancia_rec": v.distancia_rec,
                    "vel_promedio": v.vel_promedio,
                    "ts_entrada_txt": v.ts_entrada_txt,
                }
                for v in visitas
            ]
    generar_visitas_job(job_id)
    with get_session() as s:
        visitas = (
            s.query(VisitaZona)
            .filter(VisitaZona.job_id == job_id)
            .order_by(VisitaZona.ts_entrada.asc())
            .all()
        )
        return [
            {
                "maquina_id": v.maquina_id, "tipo_maquina": v.tipo_maquina,
                "ts_entrada": v.ts_entrada, "ts_salida": v.ts_salida,
                "duracion_seg": v.duracion_seg,
                "puntos_muestra": v.puntos_muestra,
                "distancia_rec": v.distancia_rec,
                "vel_promedio": v.vel_promedio,
                "ts_entrada_txt": v.ts_entrada_txt,
            }
            for v in visitas
        ]


def metricas_despacho(job_id: int) -> dict:
    """Indicadores de despacho agregados a partir de las visitas."""
    visitas = [v for v in asegurar_visitas_job(job_id) if v["duracion_seg"] > 0]
    if not visitas:
        return {}
    duraciones = [v["duracion_seg"] for v in visitas]
    por_maquina: dict[str, list[float]] = {}
    for v in visitas:
        por_maquina.setdefault(v["maquina_id"], []).append(v["duracion_seg"])
    return {
        "total_visitas": len(visitas),
        "duracion_promedio": sum(duraciones) / len(duraciones),
        "duracion_max": max(duraciones),
        "duracion_min": min(duraciones),
        "maquina_mas_visitas": max(por_maquina.items(), key=lambda x: len(x[1]))[0],
        "visitas_por_maquina": {k: len(v) for k, v in por_maquina.items()},
    }
