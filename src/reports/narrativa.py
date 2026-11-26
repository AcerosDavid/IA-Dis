"""
Narrativa del desempeño del despacho minero.

Traduce los datos reales del análisis (EventoInteligente + estadísticas de
detección) en texto narrativo para el reporte PDF: qué se observó, cómo se
comportó la operación, eventos importantes con hora y fallas detectadas.
"""
from __future__ import annotations

from src.database.db import get_session
from src.database.models import VideoJob
from src.database.models_dispatch import EventoInteligente
from src.database.models_topology import TopologiaNodo


def _fmt(seg: float | None) -> str:
    if seg is None:
        return "—"
    s = int(max(0, seg))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _fmt_dur(seg: float | None) -> str:
    if not seg:
        return "0s"
    s = int(seg)
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60}min"
    if s >= 60:
        return f"{s // 60}min {s % 60}s"
    return f"{s}s"


NIVEL_PALABRA = {
    "CRITICO": "crítica",
    "ALTO": "alta",
    "MEDIO": "media",
    "INFORMATIVO": "informativa",
}


def analizar_desempeno(job_id: int) -> dict:
    """
    Devuelve un dict con la narrativa del análisis:
      - parrafos: lista de párrafos narrativos en español
      - eventos:  lista de eventos importantes (criticidad ALTO+)
      - metricas: dict con totales para la tabla del reporte
    """
    with get_session() as s:
        job = s.get(VideoJob, job_id)
        evs = (
            s.query(EventoInteligente)
            .filter(EventoInteligente.job_id == job_id)
            .order_by(EventoInteligente.ts_inicio.asc())
            .all()
        )
        nodo = s.get(TopologiaNodo, job.nodo_id) if job and job.nodo_id else None
        datos = [
            {
                "criticidad": e.criticidad,
                "titulo": e.titulo,
                "descripcion": e.descripcion,
                "tipo": e.tipo,
                "maquina": e.maquina,
                "ts": e.ts_inicio,
                "ini": e.timestamp_txt or _fmt(e.ts_inicio),
                "fin": _fmt(e.ts_fin) if e.ts_fin else "—",
                "dur": e.duracion_seg,
            }
            for e in evs
        ]
        nombre_video = job.nombre_original if job else f"Job #{job_id}"
        duracion = float(job.duracion_seg or 0) if job else 0.0
        zona = nodo.nombre if nodo else None

    # ── Visitas / estadías de maquinaria en la zona ─────────────────────────
    visitas: list[dict] = []
    met_despacho: dict = {}
    try:
        from src.pipeline.despacho import asegurar_visitas_job, metricas_despacho
        visitas = [v for v in asegurar_visitas_job(job_id) if v["duracion_seg"] > 0]
        met_despacho = metricas_despacho(job_id)
    except Exception:
        pass

    # ── Métricas agregadas ──────────────────────────────────────────────────
    por_crit: dict[str, int] = {}
    por_tipo: dict[str, int] = {}
    maquinas: dict[str, int] = {}
    tiempo_inactivo = 0.0
    for d in datos:
        por_crit[d["criticidad"]] = por_crit.get(d["criticidad"], 0) + 1
        por_tipo[d["tipo"]] = por_tipo.get(d["tipo"], 0) + 1
        if d.get("maquina"):
            maquinas[d["maquina"]] = maquinas.get(d["maquina"], 0) + 1
        if d["tipo"] == "INACTIVIDAD" and d.get("dur"):
            tiempo_inactivo += d["dur"]

    if duracion > 0:
        tiempo_inactivo = min(tiempo_inactivo, duracion)

    # ── Narrativa ───────────────────────────────────────────────────────────
    parrafos: list[str] = []
    n_crit = por_crit.get("CRITICO", 0)
    n_alto = por_crit.get("ALTO", 0)
    n_medio = por_crit.get("MEDIO", 0)
    n_info = por_crit.get("INFORMATIVO", 0)

    # Párrafo 1: qué se analizó
    donde = f" en la zona '{zona}'" if zona else ""
    parrafos.append(
        f"Se analizó el video '{nombre_video}'{donde}, con una duración de "
        f"{_fmt(duracion)}. La IA registró {len(datos)} eventos operacionales: "
        f"{n_crit} de criticidad crítica, {n_alto} alta, {n_medio} media y "
        f"{n_info} informativa(s)."
    )

    # Párrafo 2: maquinaria observada
    if maquinas:
        lista = ", ".join(
            f"{m} ({n} evento{'s' if n != 1 else ''})"
            for m, n in sorted(maquinas.items(), key=lambda x: -x[1])
        )
        parrafos.append(
            f"Maquinaria identificada en la operación: {lista}."
        )

    # Párrafo 3: tiempo detenido / inactividad
    pct_inactivo = (tiempo_inactivo / duracion * 100) if duracion > 0 else 0.0
    n_inact = por_tipo.get("INACTIVIDAD", 0)
    if n_inact:
        parrafos.append(
            f"Se detectaron {n_inact} periodo(s) de inactividad que acumulan "
            f"aproximadamente {_fmt_dur(tiempo_inactivo)} sin actividad de "
            f"maquinaria ({pct_inactivo:.0f}% del video)."
        )

    # Párrafo 4: evaluación del desempeño del despacho
    if duracion > 0 and pct_inactivo > 40:
        parrafos.append(
            "El desempeño del despacho muestra una operación "
            "significativamente afectada por tiempos muertos: más del 40% "
            "del periodo analizado transcurrió sin maquinaria en movimiento. "
            "Se recomienda revisar la asignación de equipos y las causas de "
            "las detenciones."
        )
    elif duracion > 0 and pct_inactivo > 15:
        parrafos.append(
            "El desempeño del despacho es regular: la operación registró "
            "periodos de inactividad que redujeron el tiempo productivo, "
            "aunque se mantuvo actividad de maquinaria durante la mayor "
            "parte del análisis."
        )
    elif duracion > 0:
        parrafos.append(
            "El desempeño del despacho se considera adecuado: la maquinaria "
            "mantuvo actividad durante la mayor parte del periodo analizado, "
            "con pocas o ninguna detención prolongada."
        )

    # Párrafo 4b: visitas y estadías en la zona
    if visitas:
        n_vis = len(visitas)
        durs = [v["duracion_seg"] for v in visitas]
        prom = sum(durs) / len(durs)
        mas_larga = max(visitas, key=lambda v: v["duracion_seg"])
        maq_top = met_despacho.get("maquina_mas_visitas") or mas_larga["maquina_id"]
        ocupacion = (sum(durs) / duracion * 100) if duracion > 0 else 0.0
        parrafos.append(
            f"Flujo de maquinaria en la zona: se registraron {n_vis} visita(s) "
            f"o estadía(s) de equipos. El tiempo promedio de permanencia fue de "
            f"{_fmt_dur(prom)}, con una estadía máxima de "
            f"{_fmt_dur(max(durs))} ({mas_larga['maquina_id']} ingresó a las "
            f"{mas_larga.get('ts_entrada_txt') or _fmt(mas_larga['ts_entrada'])}). "
            f"El equipo con más ingresos fue {maq_top}. La ocupación estimada "
            f"de la zona alcanzó el {min(ocupacion, 100):.0f}% del periodo "
            "analizado (tiempo-máquina acumulado)."
        )

    # Párrafo 5: congestión / demoras
    n_cong = por_tipo.get("CONGESTION", 0)
    n_dem = por_tipo.get("DEMORA", 0)
    if n_cong:
        parrafos.append(
            f"Se identificaron {n_cong} evento(s) de posible congestión "
            "operacional, con múltiples equipos visibles simultáneamente."
        )
    if n_dem:
        parrafos.append(
            f"Se registraron {n_dem} evento(s) de demora operacional."
        )

    # Párrafo 6: conclusiones según criticidad máxima
    if n_crit:
        parrafos.append(
            f"ATENCIÓN: el análisis arrojó {n_crit} evento(s) de criticidad "
            "CRÍTICA. Se recomienda revisar los horarios indicados en la "
            "sección de eventos importantes."
        )
    elif n_alto:
        parrafos.append(
            f"El análisis no arrojó eventos críticos, pero sí {n_alto} de "
            "criticidad ALTA que conviene monitorear."
        )
    else:
        parrafos.append(
            "No se detectaron eventos de criticidad crítica ni alta en este "
            "periodo."
        )

    # ── Narrativa extendida: detalle de la operación ───────────────────────
    # Línea de tiempo general de actividad
    ts_con_eventos = [d["ts"] for d in datos if d.get("ts") is not None]
    if ts_con_eventos and duracion > 0:
        primera = min(ts_con_eventos)
        ultima = max(ts_con_eventos)
        parrafos.append(
            f"Línea de tiempo de la actividad: la primera señal de maquinaria "
            f"se registró a los {_fmt(primera)} del video y la última a los "
            f"{_fmt(ultima)}, lo que deja {(duracion - ultima):.0f} segundos "
            "de cierre sin actividad detectable. La operación concentró su "
            "actividad en la ventana central del periodo analizado."
        )

    # Comportamiento por equipo (visitas)
    if visitas:
        por_eq: dict[str, list[dict]] = {}
        for v in visitas:
            por_eq.setdefault(v["maquina_id"], []).append(v)
        detalles = []
        for maq, vs in sorted(por_eq.items(),
                              key=lambda x: -sum(v["duracion_seg"] for v in x[1])):
            durs = [v["duracion_seg"] for v in vs]
            tot = sum(durs)
            detalles.append(
                f"{maq} registró {len(vs)} visita(s) acumulando "
                f"{_fmt_dur(tot)} dentro de la zona (estadía media "
                f"{_fmt_dur(tot / len(vs))})"
            )
        parrafos.append(
            "Comportamiento individual de los equipos: "
            + ". ".join(detalles[:8])
            + ". Esto permite identificar qué unidades sostuvieron la "
            "operación y cuáles tuvieron presencia marginal."
        )
        # Reincidencia
        reincidentes = [m for m, vs in por_eq.items() if len(vs) >= 3]
        if reincidentes:
            parrafos.append(
                f"Los equipos {', '.join(reincidentes[:6])} reincidieron en "
                "la zona en tres o más ocasiones, lo que sugiere un patrón "
                "de trabajo cíclico (carga-descarga o acarreo recurrente) "
                "más que una presencia continua."
            )

    # Detalle de inactividad: cuándo ocurrió
    if n_inact:
        ventanas = [
            f"{d.get('ini', '—')}–{d.get('fin', '—')} ({_fmt_dur(d.get('dur') or 0)})"
            for d in datos if d["tipo"] == "INACTIVIDAD"
        ][:6]
        if ventanas:
            parrafos.append(
                "Las principales ventanas de inactividad se concentraron en: "
                + "; ".join(ventanas)
                + ". Estas brechas son candidatas a revisión de causa raíz "
                "(espera de carguío, cambio de turno, falla mecánica o "
                "simplemente equipos fuera del campo de la cámara)."
            )

    # Demoras y congestión con contexto
    if n_cong or n_dem:
        parrafos.append(
            "Respecto a las condiciones operacionales, "
            + (f"se presentaron {n_cong} episodio(s) de congestión con "
               "múltiples equipos simultáneos en cuadro" if n_cong else "no se "
               "registraron episodios claros de congestión")
            + " y "
            + (f"{n_dem} evento(s) clasificados como demora operacional"
               if n_dem else "ninguna demora operacional significativa")
            + "."
        )

    # Cierre narrativo y recomendaciones
    if visitas and pct_inactivo > 40:
        parrafos.append(
            "En conjunto, la zona pasó la mayor parte del periodo sin "
            "maquinaria operativa pese a registrar visitas puntuales. Esto "
            "configura un escenario de subutilización: el cuello de botella "
            "no parece estar en la capacidad de los equipos sino en la "
            "organización del flujo (colas, esperas o asignación de tareas). "
            "Se recomienda revisar la programación de despacho y la "
            "disponibilidad de frente de trabajo."
        )
    elif visitas:
        parrafos.append(
            "La operación muestra un flujo razonablemente continuo de "
            "equipos por la zona, con estadías que sugieren maniobras "
            "productivas más que detenciones anómalas. No obstante, conviene "
            "monitorear las visitas de estadía máxima para confirmar que "
            "corresponden a actividades de carguío/descarga y no a equipos "
            "detenidos."
        )

    # Eventos importantes: ALTO y CRITICO narrados con hora
    importantes = [d for d in datos if d["criticidad"] in ("CRITICO", "ALTO")]

    # ── Puntos clave del análisis ───────────────────────────────────────────
    puntos_clave: list[str] = []
    if visitas:
        puntos_clave.append(
            f"{len(visitas)} visita(s) de maquinaria registradas en la zona"
        )
        puntos_clave.append(
            f"Estadía promedio {_fmt_dur(met_despacho.get('duracion_promedio', 0))} "
            f"· máxima {_fmt_dur(met_despacho.get('duracion_max', 0))}"
        )
    if n_inact:
        puntos_clave.append(
            f"{_fmt_dur(tiempo_inactivo)} de tiempo sin actividad "
            f"({pct_inactivo:.0f}% del periodo)"
        )
    if n_crit:
        puntos_clave.append(f"{n_crit} evento(s) de criticidad CRÍTICA")
    if n_alto:
        puntos_clave.append(f"{n_alto} evento(s) de criticidad ALTA")
    if visitas and duracion > 0:
        ocupacion = min(100.0, sum(v["duracion_seg"] for v in visitas)
                        / duracion * 100)
        puntos_clave.append(f"Ocupación estimada de la zona: {ocupacion:.0f}%")

    return {
        "parrafos": parrafos,
        "eventos_importantes": importantes,
        "eventos_todos": datos,
        "visitas": visitas,
        "despacho": met_despacho,
        "puntos_clave": puntos_clave,
        "metricas": {
            "total": len(datos),
            "critico": n_crit, "alto": n_alto, "medio": n_medio,
            "informativo": n_info,
            "tiempo_inactivo": tiempo_inactivo,
            "pct_inactivo": pct_inactivo,
            "maquinas": maquinas,
            "zona": zona,
        },
    }
