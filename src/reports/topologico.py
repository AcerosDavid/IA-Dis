"""
Reporte topológico consolidado de un mapa de mina.

Unifica en UN SOLO PDF todos los análisis de video asociados a las zonas
de un mapa: estado por zona, videos analizados, eventos consolidados,
la red de conexiones entre zonas y una narrativa del desempeño general
de la operación de despacho.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

from src.database.db import RepositorioDispatch, get_session
from src.database.models import VideoJob
from src.database.models_dispatch import EventoInteligente, VisitaZona
from src.database.models_topology import (
    NodoCamara,
    TopologiaArista,
    TopologiaMapa,
    TopologiaNodo,
    TransitoCicloFlota,
)

ACCENT = "#8B5CF6"
CRIT_FG = {"CRITICO": "#8f1d1d", "ALTO": "#7a4a00"}
CRIT_BG = {"CRITICO": "#fde8e8", "ALTO": "#fff3d6"}
ORDEN_CRIT = {"CRITICO": 0, "ALTO": 1, "MEDIO": 2, "INFORMATIVO": 3}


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


def _recolectar(mapa_id: int) -> dict:
    """Lee del mapa: zonas, videos, jobs, eventos y conexiones."""
    with get_session() as s:
        mapa = s.get(TopologiaMapa, mapa_id)
        if not mapa:
            raise ValueError(f"Mapa {mapa_id} no encontrado")

        nodos = (
            s.query(TopologiaNodo)
            .filter(TopologiaNodo.mapa_id == mapa_id)
            .order_by(TopologiaNodo.nombre.asc())
            .all()
        )
        aristas = (
            s.query(TopologiaArista)
            .filter(TopologiaArista.mapa_id == mapa_id)
            .all()
        )
        nodo_ids = [n.id for n in nodos]
        nombre_nodo = {n.id: n.nombre for n in nodos}

        # Videos por zona
        camaras = (
            s.query(NodoCamara)
            .filter(NodoCamara.nodo_id.in_(nodo_ids))
            .all()
        ) if nodo_ids else []
        videos_por_nodo: dict[int, list] = {}
        for c in camaras:
            videos_por_nodo.setdefault(c.nodo_id, []).append({
                "id": c.id, "nombre": c.nombre, "ruta": c.uri_stream,
                "activo": c.activo,
            })

        # Jobs por zona (VideoJob.nodo_id)
        jobs = (
            s.query(VideoJob)
            .filter(VideoJob.nodo_id.in_(nodo_ids))
            .order_by(VideoJob.id.asc())
            .all()
        ) if nodo_ids else []
        jobs_por_nodo: dict[int, list] = {}
        for j in jobs:
            jobs_por_nodo.setdefault(j.nodo_id, []).append({
                "id": j.id, "nombre": j.nombre_original,
                "estado": j.estado, "duracion": j.duracion_seg,
                "creado_en": j.creado_en,
            })

        job_ids = [j["id"] for j in jobs_por_nodo.values() for j in j]
        flat_jobs = [j for v in jobs_por_nodo.values() for j in v]
        job_nodo = {j["id"]: nid for nid, js in jobs_por_nodo.items() for j in js}

        # Visitas/estadías por job -> agregadas por zona
        visitas_por_nodo: dict[int, list] = {}
        if job_ids:
            for v in (s.query(VisitaZona)
                      .filter(VisitaZona.job_id.in_(job_ids))
                      .order_by(VisitaZona.ts_entrada.asc())
                      .all()):
                nid = job_nodo.get(v.job_id)
                if nid is None:
                    continue
                visitas_por_nodo.setdefault(nid, []).append({
                    "maquina_id": v.maquina_id, "tipo_maquina": v.tipo_maquina,
                    "ts_entrada": v.ts_entrada, "ts_salida": v.ts_salida,
                    "duracion_seg": v.duracion_seg,
                    "ts_entrada_txt": v.ts_entrada_txt,
                })

        # Eventos inteligentes de todos los jobs del mapa
        eventos = []
        if job_ids:
            for e in (s.query(EventoInteligente)
                      .filter(EventoInteligente.job_id.in_(job_ids))
                      .order_by(EventoInteligente.ts_inicio.asc())
                      .all()):
                eventos.append({
                    "criticidad": e.criticidad, "titulo": e.titulo,
                    "descripcion": e.descripcion, "tipo": e.tipo,
                    "maquina": e.maquina, "job_id": e.job_id,
                    "nodo_id": e.nodo_id, "ts": e.ts_inicio,
                    "ini": e.timestamp_txt or _fmt(e.ts_inicio),
                    "dur": e.duracion_seg,
                })

        # Transitos registrados (si existen)
        transitos = []
        if nodo_ids:
            for t in (s.query(TransitoCicloFlota)
                      .filter(
                          (TransitoCicloFlota.nodo_origen_id.in_(nodo_ids)) |
                          (TransitoCicloFlota.nodo_destino_id.in_(nodo_ids))
                      )
                      .order_by(TransitoCicloFlota.id.desc())
                      .limit(200)
                      .all()):
                transitos.append({
                    "equipo": t.equipo_id,
                    "tipo": t.tipo_equipo,
                    "origen": nombre_nodo.get(t.nodo_origen_id, "—"),
                    "destino": nombre_nodo.get(t.nodo_destino_id, "—"),
                    "salida": t.ts_salida, "llegada": t.ts_llegada,
                    "duracion": t.duracion_segundos,
                })

        return {
            "mapa": {"id": mapa.id, "nombre": mapa.nombre},
            "nodos": [{
                "id": n.id, "nombre": n.nombre, "tipo": n.tipo,
                "videos": videos_por_nodo.get(n.id, []),
                "jobs": jobs_por_nodo.get(n.id, []),
                "visitas": visitas_por_nodo.get(n.id, []),
            } for n in nodos],
            "aristas": [{
                "origen": nombre_nodo.get(a.nodo_origen_id, "?"),
                "destino": nombre_nodo.get(a.nodo_destino_id, "?"),
                "distancia": a.distancia_metros,
                "velocidad": a.velocidad_max_kmh,
                "doble": a.sentido_doble,
            } for a in aristas],
            "jobs": flat_jobs,
            "eventos": eventos,
            "transitos": transitos,
        }


def _narrativa_consolidada(d: dict) -> list[str]:
    """Crónica narrativa del desempeño general del mapa: zonas, videos,
    relaciones entre zonas y todo lo ocurrido en la operación."""
    nodos = d["nodos"]
    jobs = d["jobs"]
    eventos = d["eventos"]
    aristas = d["aristas"]
    transitos = d["transitos"]

    n_videos = sum(len(n["videos"]) for n in nodos)
    n_jobs = len(jobs)
    n_ok = sum(1 for j in jobs if j["estado"] == "completado")
    n_err = sum(1 for j in jobs if j["estado"] == "error")
    n_pend = sum(1 for j in jobs if j["estado"] in ("pendiente", "en_cola", "procesando"))
    n_visitas = sum(len(n["visitas"]) for n in nodos)

    por_crit: dict[str, int] = {}
    por_tipo: dict[str, int] = {}
    maquinas: dict[str, int] = {}
    maq_tiempo: dict[str, float] = {}
    tiempo_inactivo = 0.0
    duracion_total = 0.0
    for e in eventos:
        por_crit[e["criticidad"]] = por_crit.get(e["criticidad"], 0) + 1
        por_tipo[e["tipo"]] = por_tipo.get(e["tipo"], 0) + 1
        if e.get("maquina"):
            maquinas[e["maquina"]] = maquinas.get(e["maquina"], 0) + 1
        if e["tipo"] == "INACTIVIDAD" and e.get("dur"):
            tiempo_inactivo += e["dur"]
    for j in jobs:
        if j.get("duracion"):
            duracion_total += j["duracion"]
    for n in nodos:
        for v in n["visitas"]:
            maq_tiempo[v["maquina_id"]] = (
                maq_tiempo.get(v["maquina_id"], 0.0) + v["duracion_seg"])

    parrafos: list[str] = []

    # ── Apertura: qué es este mapa y qué se analizó ──
    parrafos.append(
        f"Este reporte consolida la operación de despacho registrada en el "
        f"mapa topológico '{d['mapa']['nombre']}'. La infraestructura modelada "
        f"comprende {len(nodos)} zonas operativas interconectadas por "
        f"{len(aristas)} conexiones, con {n_videos} video(s) de vigilancia "
        f"asignados a las zonas y {n_jobs} análisis de video ya procesados "
        f"({n_ok} completados, {n_err} con error y {n_pend} en proceso o "
        f"pendientes). El material analizado suma aproximadamente "
        f"{_fmt_dur(duracion_total)} de grabación."
    )

    # ── Recorrido zona por zona ──
    for n in nodos:
        njobs = n["jobs"]
        nv = n["videos"]
        nvis = [v for v in n["visitas"] if v["duracion_seg"] > 0]
        if not njobs and not nv:
            continue
        partes = [f"La zona '{n['nombre']}' ({n['tipo']})"]
        if nv:
            partes.append(
                f"dispone de {len(nv)} video(s) de monitoreo")
        if njobs:
            comps = sum(1 for j in njobs if j["estado"] == "completado")
            partes.append(
                f"fue cubierta por {len(njobs)} análisis ({comps} "
                f"completados)")
        if nvis:
            durs = [v["duracion_seg"] for v in nvis]
            maq_top = max(
                {v["maquina_id"]: 0 for v in nvis}.keys(),
                key=lambda m: sum(1 for v in nvis if v["maquina_id"] == m),
                default="—")
            partes.append(
                f"registró {len(nvis)} visita(s) de maquinaria con estadía "
                f"promedio de {_fmt_dur(sum(durs)/len(durs))} y máxima de "
                f"{_fmt_dur(max(durs))}; el equipo más presente fue {maq_top}")
        zona_ev = [e for e in eventos
                   if any(j["id"] == e["job_id"] for j in njobs)]
        ncrit = sum(1 for e in zona_ev if e["criticidad"] in ("CRITICO", "ALTO"))
        if zona_ev:
            partes.append(
                f"acumuló {len(zona_ev)} evento(s) operacionales"
                + (f", {ncrit} de ellos de criticidad alta o crítica"
                   if ncrit else ""))
        parrafos.append(" ".join(partes) + ".")

    # ── Flujo de maquinaria entre zonas ──
    if maq_tiempo:
        ranking = sorted(maq_tiempo.items(), key=lambda x: -x[1])[:6]
        lista = ", ".join(
            f"{m} con {_fmt_dur(t)} acumulados" for m, t in ranking)
        parrafos.append(
            f"Distribución del tiempo de maquinaria en la operación: {lista}. "
            "Este ranking evidencia qué equipos concentraron la permanencia "
            "dentro de las zonas y permite detectar desequilibrios en la "
            "asignación de la flota."
        )

    # ── Conexiones y transitos ──
    if aristas:
        detalles_ar = ", ".join(
            f"{a['origen']}↔{a['destino']} ({a['distancia']:.0f} m)"
            for a in aristas[:8])
        parrafos.append(
            f"La red de la operación conecta las zonas mediante: {detalles_ar}. "
            "Estas relaciones definen los corredores por los que debería "
            "circular la flota entre puntos de carguío y descarga."
        )
    if transitos:
        parrafos.append(
            f"Se registraron {len(transitos)} tránsito(s) de equipos entre "
            "zonas del mapa, evidenciando movimiento efectivo de la flota a "
            "través de los corredores modelados."
        )

    # ── Eventos consolidados ──
    if eventos:
        resumen = ", ".join(
            f"{por_crit.get(k, 0)} {k.lower()}"
            for k in ("CRITICO", "ALTO", "MEDIO", "INFORMATIVO")
        )
        parrafos.append(
            f"En el consolidado de todos los análisis se identificaron "
            f"{len(eventos)} eventos operacionales ({resumen})."
        )
    if maquinas:
        lista = ", ".join(
            f"{m} ({n})" for m, n in sorted(maquinas.items(), key=lambda x: -x[1])
        )
        parrafos.append(f"Maquinaria identificada en la operación: {lista}.")

    if duracion_total > 0 and tiempo_inactivo > 0:
        pct = min(100.0, tiempo_inactivo / duracion_total * 100)
        parrafos.append(
            f"El tiempo estimado sin actividad de maquinaria suma "
            f"{_fmt_dur(tiempo_inactivo)} ({pct:.0f}% del material analizado), "
            "lo que sugiere periodos de espera, cambio de turno o "
            "intermitencia en el frente de trabajo."
        )

    n_cong = por_tipo.get("CONGESTION", 0)
    n_inact = por_tipo.get("INACTIVIDAD", 0)
    n_vis_larga = sum(
        1 for n in nodos for v in n["visitas"]
        if v["duracion_seg"] >= 120)
    parrafos.append(
        f"Los principales focos de atención son {n_inact} periodo(s) de "
        f"inactividad, {n_cong} evento(s) de posible congestión y "
        f"{n_vis_larga} estadía(s) prolongada(s) de equipos en zonas."
    )

    n_crit = por_crit.get("CRITICO", 0)
    n_alto = por_crit.get("ALTO", 0)
    if n_crit:
        parrafos.append(
            f"ATENCIÓN: {n_crit} evento(s) de criticidad CRÍTICA y "
            f"{n_alto} ALTA requieren revisión prioritaria antes de cerrar "
            "el turno."
        )
    elif eventos:
        parrafos.append(
            "No se registraron eventos de criticidad crítica en el periodo "
            "consolidado; la operación se mantuvo dentro de parámetros "
            "esperados."
        )
    else:
        parrafos.append(
            "Aún no hay eventos operacionales registrados para este mapa. "
            "Analiza los videos de las zonas para generar la narrativa."
        )

    parrafos.append(
        "Recomendaciones generales: verificar las ventanas de inactividad "
        "más largas, confirmar que las estadías prolongadas correspondan a "
        "actividades productivas de carguío/descarga, y usar los corredores "
        "entre zonas para programar el flujo de la flota y evitar "
        "concentraciones innecesarias."
    )

    return parrafos


def _estilo_tabla(header_bg: str = ACCENT) -> list:
    from reportlab.lib import colors
    return [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]


def generar_reporte_mapa(mapa_id: int, directorio: str | None = None) -> dict:
    """Genera el PDF consolidado del mapa y lo registra en `reportes`."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    )

    d = _recolectar(mapa_id)

    if directorio is None:
        directorio = os.path.join("data", "reports")
    Path(directorio).mkdir(parents=True, exist_ok=True)
    stem = f"reporte_mapa_{mapa_id}_{int(datetime.datetime.now().timestamp())}"
    ruta = os.path.join(directorio, f"{stem}.pdf")

    doc = SimpleDocTemplate(
        ruta, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title=f"Reporte Topológico - {d['mapa']['nombre']}",
    )
    styles = getSampleStyleSheet()
    titulo_style = ParagraphStyle(
        "TituloMapa", parent=styles["Title"], fontSize=18,
        textColor=colors.HexColor("#111318"), spaceAfter=8,
    )
    sub_style = ParagraphStyle(
        "SubMapa", parent=styles["Normal"], fontSize=9,
        textColor=colors.grey, spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "H2Mapa", parent=styles["Heading2"], fontSize=13,
        textColor=colors.HexColor(ACCENT), spaceAfter=8, spaceBefore=14,
    )
    normal_style = styles["Normal"]
    body_style = ParagraphStyle(
        "BodyJust", parent=styles["Normal"], fontSize=9.5,
        leading=14, alignment=4, spaceAfter=7,
    )

    def _header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#8a93a3"))
        canvas.drawString(2*cm, 1.2*cm,
                          f"MINING DISPATCH — Reporte Topológico: "
                          f"{d['mapa']['nombre']}")
        canvas.drawRightString(A4[0] - 2*cm, 1.2*cm, f"Página {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#d0d5dd"))
        canvas.setLineWidth(0.5)
        canvas.line(2*cm, 1.5*cm, A4[0] - 2*cm, 1.5*cm)
        canvas.restoreState()

    elementos = []
    elementos.append(Paragraph(
        "MINING DISPATCH — Reporte Topológico de Operación", titulo_style))
    elementos.append(Paragraph(
        f"Mapa: {d['mapa']['nombre']}   |   Generado: "
        f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sub_style))

    # ── 1. Resumen del mapa ────────────────────────────────────────────────
    elementos.append(Paragraph("1. Resumen del Mapa", h2_style))
    n_videos = sum(len(n["videos"]) for n in d["nodos"])
    n_jobs = len(d["jobs"])
    resumen = [
        ["Indicador", "Valor"],
        ["Zonas operativas", str(len(d["nodos"]))],
        ["Conexiones entre zonas", str(len(d["aristas"]))],
        ["Videos registrados", str(n_videos)],
        ["Análisis asociados", str(n_jobs)],
        ["Análisis completados", str(sum(1 for j in d["jobs"] if j["estado"] == "completado"))],
        ["Eventos consolidados", str(len(d["eventos"]))],
        ["Transitos registrados", str(len(d["transitos"]))],
    ]
    t = Table(resumen, colWidths=[8*cm, 8*cm])
    t.setStyle(TableStyle(_estilo_tabla()))
    elementos.append(t)
    elementos.append(Spacer(1, 10))

    # ── 2. Narrativa consolidada ───────────────────────────────────────────
    parrafos = _narrativa_consolidada(d)
    elementos.append(Paragraph("2. Crónica de la Operación", h2_style))
    for p in parrafos:
        elementos.append(Paragraph(p, body_style))
        elementos.append(Spacer(1, 5))
    elementos.append(Spacer(1, 8))

    # ── 3. Zonas y sus videos (historial topológico) ───────────────────────
    elementos.append(Paragraph("3. Historial por Zona", h2_style))
    rows = [["Zona", "Tipo", "Videos", "Análisis", "Estado", "Eventos"]]
    ev_por_job: dict[int, int] = {}
    for e in d["eventos"]:
        ev_por_job[e["job_id"]] = ev_por_job.get(e["job_id"], 0) + 1
    for n in d["nodos"]:
        njobs = n["jobs"]
        completados = sum(1 for j in njobs if j["estado"] == "completado")
        if njobs and completados == len(njobs):
            estado = "COMPLETADO"
        elif njobs:
            estado = "PARCIAL"
        else:
            estado = "PENDIENTE"
        nev = sum(ev_por_job.get(j["id"], 0) for j in njobs)
        rows.append([
            n["nombre"], n["tipo"], str(len(n["videos"])),
            f"{completados}/{len(njobs)}" if njobs else "0",
            estado, str(nev),
        ])
    if len(rows) == 1:
        rows.append(["—", "—", "0", "0", "—", "0"])
    tz = Table(rows, colWidths=[3.4*cm, 2.6*cm, 1.8*cm, 2.0*cm, 2.6*cm, 1.8*cm],
               repeatRows=1)
    tz.setStyle(TableStyle(_estilo_tabla()))
    elementos.append(tz)
    elementos.append(Spacer(1, 10))

    # Detalle de videos por zona
    for n in d["nodos"]:
        if not n["videos"] and not n["jobs"]:
            continue
        elementos.append(Paragraph(f"Zona: {n['nombre']}", h2_style))
        vrows = [["Video analizado", "Estado", "Duración", "Eventos"]]
        for j in n["jobs"]:
            vrows.append([
                j["nombre"][:42], j["estado"].upper(),
                _fmt(j["duracion"]), str(ev_por_job.get(j["id"], 0)),
            ])
        if len(vrows) == 1:
            vrows.append(["Sin análisis registrados", "—", "—", "0"])
        tv = Table(vrows, colWidths=[7.5*cm, 3.0*cm, 2.5*cm, 2.0*cm],
                   repeatRows=1)
        tv.setStyle(TableStyle(_estilo_tabla()))
        elementos.append(tv)
        elementos.append(Spacer(1, 6))

    # ── 4. Indicadores de despacho por zona ────────────────────────────────
    if any(n["visitas"] for n in d["nodos"]):
        elementos.append(Paragraph("4. Indicadores de Despacho por Zona", h2_style))
        irows = [["Zona", "Visitas", "Estadía prom.", "Estadía máx.",
                  "Equipo más activo"]]
        for n in d["nodos"]:
            vs = [v for v in n["visitas"] if v["duracion_seg"] > 0]
            if not vs:
                continue
            durs = [v["duracion_seg"] for v in vs]
            conteo: dict[str, int] = {}
            for v in vs:
                conteo[v["maquina_id"]] = conteo.get(v["maquina_id"], 0) + 1
            top = max(conteo.items(), key=lambda x: x[1])[0] if conteo else "—"
            irows.append([
                n["nombre"], str(len(vs)),
                _fmt_dur(sum(durs) / len(durs)), _fmt_dur(max(durs)), top,
            ])
        ti2 = Table(irows, colWidths=[4.5*cm, 2.0*cm, 2.6*cm, 2.6*cm, 4.3*cm],
                    repeatRows=1)
        ti2.setStyle(TableStyle(_estilo_tabla()))
        elementos.append(ti2)
        elementos.append(Spacer(1, 10))

        # Detalle de visitas por zona
        for n in d["nodos"]:
            vs = [v for v in n["visitas"] if v["duracion_seg"] > 0]
            if not vs:
                continue
            elementos.append(Paragraph(f"Visitas en {n['nombre']}", h2_style))
            vrows = [["Equipo", "Entrada", "Salida", "Estadía"]]
            for v in vs[:60]:
                vrows.append([
                    v["maquina_id"],
                    v.get("ts_entrada_txt") or _fmt(v["ts_entrada"]),
                    _fmt(v["ts_salida"]) if v.get("ts_salida") else "—",
                    _fmt_dur(v["duracion_seg"]),
                ])
            tv2 = Table(vrows, colWidths=[5.0*cm, 3.5*cm, 3.5*cm, 3.0*cm],
                        repeatRows=1)
            tv2.setStyle(TableStyle(_estilo_tabla()))
            elementos.append(tv2)
            elementos.append(Spacer(1, 8))

    # ── 5. Red de conexiones ───────────────────────────────────────────────
    if d["aristas"]:
        elementos.append(Paragraph("5. Conexiones entre Zonas", h2_style))
        crows = [["Origen", "Destino", "Distancia (m)", "Vel. máx (km/h)", "Sentido"]]
        for a in d["aristas"]:
            crows.append([
                a["origen"], a["destino"],
                f"{a['distancia']:.0f}", f"{a['velocidad']:.0f}",
                "Doble" if a["doble"] else "Simple",
            ])
        tc = Table(crows, colWidths=[4.5*cm, 4.5*cm, 2.5*cm, 2.5*cm, 2.0*cm],
                   repeatRows=1)
        tc.setStyle(TableStyle(_estilo_tabla()))
        elementos.append(tc)
        elementos.append(Spacer(1, 10))

    # ── 5. Eventos importantes consolidados ─────────────────────────────────
    imp = sorted(d["eventos"],
                 key=lambda e: (ORDEN_CRIT.get(e["criticidad"], 9),
                                -(e.get("ts") or 0)))
    imp = [e for e in imp if e["criticidad"] in ("CRITICO", "ALTO")][:40]
    if imp:
        elementos.append(Paragraph("6. Eventos Importantes", h2_style))
        # job -> (nombre video, zona)
        job_info = {j["id"]: (j["nombre"], "") for j in d["jobs"]}
        for n in d["nodos"]:
            for j in n["jobs"]:
                job_info[j["id"]] = (j["nombre"], n["nombre"])
        erows = [["Hora", "Criticidad", "Zona", "Video", "Evento", "Detalle"]]
        estilo = _estilo_tabla()
        for r, e in enumerate(imp, start=1):
            vnom, znombre = job_info.get(e["job_id"], ("—", "—"))
            erows.append([
                e["ini"], e["criticidad"], znombre, vnom[:30],
                e["titulo"], (e["descripcion"] or "")[:80],
            ])
        te = Table(erows,
                   colWidths=[1.6*cm, 1.8*cm, 2.4*cm, 3.2*cm, 3.6*cm, 3.8*cm],
                   repeatRows=1)
        for r, e in enumerate(imp, start=1):
            crit = e["criticidad"]
            if crit in CRIT_BG:
                estilo.append(("BACKGROUND", (1, r), (1, r),
                               colors.HexColor(CRIT_BG[crit])))
                estilo.append(("TEXTCOLOR", (1, r), (1, r),
                               colors.HexColor(CRIT_FG[crit])))
                estilo.append(("FONT", (1, r), (1, r), "Helvetica-Bold", 8))
        te.setStyle(TableStyle(estilo))
        elementos.append(te)
        elementos.append(Spacer(1, 10))

    # ── 6. Cronología consolidada de todos los eventos ─────────────────────
    if d["eventos"]:
        from reportlab.platypus import PageBreak
        elementos.append(PageBreak())
        elementos.append(Paragraph(
            "Cronología Consolidada de Eventos", h2_style))
        elementos.append(Paragraph(
            "Todos los eventos operacionales de los análisis del mapa, "
            "ordenados cronológicamente.", body_style))
        elementos.append(Spacer(1, 6))
        job_info2 = {j["id"]: (j["nombre"], "") for j in d["jobs"]}
        for n in d["nodos"]:
            for j in n["jobs"]:
                job_info2[j["id"]] = (j["nombre"], n["nombre"])
        cron = sorted(d["eventos"], key=lambda e: (e.get("ts") or 0))
        crows = [["Hora", "Criticidad", "Zona", "Tipo", "Evento", "Equipo"]]
        CRIT_FG3 = {
            "CRITICO": colors.HexColor("#8f1d1d"),
            "ALTO": colors.HexColor("#7a4a00"),
            "MEDIO": colors.HexColor("#6b5600"),
        }
        for e in cron[:250]:
            vnom, znombre = job_info2.get(e["job_id"], ("—", "—"))
            crows.append([
                e["ini"], e["criticidad"], znombre, e["tipo"],
                e["titulo"][:48], e.get("maquina") or "—",
            ])
        tc2 = Table(crows,
                    colWidths=[1.6*cm, 1.7*cm, 2.2*cm, 1.8*cm, 5.2*cm, 2.0*cm],
                    repeatRows=1)
        estilo_c2 = _estilo_tabla()
        for r, e in enumerate(cron[:250], start=1):
            crit = e["criticidad"]
            if crit in CRIT_FG3:
                estilo_c2.append(("TEXTCOLOR", (1, r), (1, r), CRIT_FG3[crit]))
                estilo_c2.append(("FONT", (1, r), (1, r), "Helvetica-Bold", 8))
        tc2.setStyle(TableStyle(estilo_c2))
        elementos.append(tc2)
        elementos.append(Spacer(1, 10))

    # ── 7. Transitos ───────────────────────────────────────────────────────
    if d["transitos"]:
        elementos.append(Paragraph("7. Transitos entre Zonas", h2_style))
        trows = [["Equipo", "Tipo", "Origen", "Destino", "Salida", "Llegada", "Duración"]]
        for t in d["transitos"][:100]:
            trows.append([
                t["equipo"], t["tipo"], t["origen"], t["destino"],
                str(t["salida"]), str(t["llegada"] or "—"),
                _fmt_dur(t["duracion"]),
            ])
        tt = Table(trows, colWidths=[2.4*cm, 1.8*cm, 2.6*cm, 2.6*cm, 2.2*cm, 2.2*cm, 1.8*cm],
                   repeatRows=1)
        tt.setStyle(TableStyle(_estilo_tabla()))
        elementos.append(tt)
        elementos.append(Spacer(1, 10))

    # ── Anexo A: Glosario ──────────────────────────────────────────────────
    from reportlab.platypus import PageBreak
    elementos.append(PageBreak())
    elementos.append(Paragraph("Anexo A. Glosario de Indicadores", h2_style))
    glosario = [
        ["Indicador", "Definición"],
        ["Zona operativa", "Área funcional de la mina modelada en el mapa "
         "(carguío, descarga, acarreo, patio de máquinas, etc.)."],
        ["Visita / estadía", "Periodo continuo en que una máquina fue "
         "detectada dentro de una zona durante el análisis de video."],
        ["Estadía promedio", "Tiempo medio de permanencia de los equipos "
         "en la zona; valores altos pueden indicar maniobras productivas "
         "o equipos detenidos."],
        ["Ocupación de zona", "Porcentaje del periodo con maquinaria "
         "presente (tiempo-máquina acumulado / duración analizada)."],
        ["Inactividad", "Brecha sin detecciones de maquinaria; brechas "
         "largas reducen la productividad del área."],
        ["Congestión", "Frames con 4 o más detecciones simultáneas; "
         "posible saturación de la zona."],
        ["Tránsito", "Desplazamiento registrado de un equipo entre dos "
         "zonas del mapa a través de un corredor modelado."],
    ]
    tg = Table(glosario, colWidths=[4.5*cm, 11.5*cm])
    tg.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elementos.append(tg)
    elementos.append(Spacer(1, 12))

    # ── Anexo B: Metodología y recomendaciones ─────────────────────────────
    elementos.append(Paragraph("Anexo B. Metodología y Recomendaciones", h2_style))
    elementos.append(Paragraph(
        "Este reporte fue generado automáticamente por Mining Dispatch. Los "
        "análisis de video se procesan con un modelo de visión por "
        "computadora que identifica y sigue la maquinaria en cada zona; "
        "los eventos, visitas y estadías se derivan por reglas "
        "deterministas sobre esas detecciones. Las conexiones entre zonas "
        "provienen del diseño topológico del mapa y los tránsitos de los "
        "registros de desplazamiento de la flota.", body_style))
    elementos.append(Spacer(1, 6))
    elementos.append(Paragraph("Recomendaciones de uso:", body_style))
    for rec in [
        "Contrastar los eventos CRÍTICOS/ALTOS con el video en los horarios "
        "indicados antes de adoptar medidas correctivas.",
        "Usar las estadías por zona para equilibrar la carga de trabajo "
        "entre puntos de carguío y descarga.",
        "Aprovechar los corredores (conexiones) para programar rutas de la "
        "flota y reducir tiempos de traslado improductivo.",
        "Zonas con ocupación baja sostenida son candidatas a revisión de "
        "asignación de equipos o de cobertura de cámaras.",
    ]:
        elementos.append(Paragraph(f"• {rec}", body_style))
        elementos.append(Spacer(1, 3))
    elementos.append(Spacer(1, 10))
    elementos.append(Paragraph(
        "Documento generado automáticamente — Mining Dispatch IA",
        ParagraphStyle("Pie", parent=normal_style, fontSize=8,
                       textColor=colors.grey, alignment=1),
    ))

    doc.build(elementos, onFirstPage=_header_footer, onLaterPages=_header_footer)

    # Registrar en la tabla reportes
    with get_session() as s:
        RepositorioDispatch(s).crear_reporte({
            "job_id": None,
            "nodo_id": None,
            "tipo": "mapa",
            "titulo": f"Reporte topológico {d['mapa']['nombre']}",
            "ruta_archivo": ruta,
            "formato": "pdf",
            "resumen_json": json.dumps({"mapa_id": mapa_id}),
        })

    return {"ruta": ruta, "mapa_id": mapa_id}
