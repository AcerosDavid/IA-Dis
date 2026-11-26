"""
Generación de reportes PDF y Excel a partir de datos reales del análisis.

No genera datos ficticios: todos los números provienen de la base de datos
o del Procesador tras un análisis completado.
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path

from src.database.db import get_session, migrate
from src.database.models import Evento


def _fmt_segundos(seg: float) -> str:
    """Convierte segundos a 'HH:MM:SS'."""
    if not seg or seg < 0:
        return "00:00:00"
    h = int(seg // 3600)
    m = int((seg % 3600) // 60)
    s = int(seg % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _obtener_detecciones_db(job_id: int | None = None) -> list[dict]:
    """Obtiene las detecciones de la DB (de un job concreto si se indica)."""
    try:
        with get_session() as session:
            q = session.query(Evento)
            if job_id is not None:
                q = q.filter(Evento.job_id == job_id)
            eventos = (
                q.order_by(Evento.numero_fotograma.asc())
                .limit(500)
                .all()
            )
            return [
                {
                    "id": e.id,
                    "timestamp": e.timestamp,
                    "tipo_maquina": e.tipo_maquina,
                    "clase_id": e.clase_id,
                    "confianza": e.confianza,
                    "numero_fotograma": e.numero_fotograma,
                    "tipo_evento_ciclo": e.tipo_evento_ciclo or "",
                    "zona_nombre": e.zona_nombre or "",
                }
                for e in eventos
            ]
    except Exception as e:
        print(f"[REPORTES] Error leyendo detecciones: {e}")
        return []


def _obtener_estadisticas_por_categoria(job_id: int | None = None) -> list[dict]:
    """Detecciones agrupadas por tipo de máquina (de un job si se indica)."""
    from sqlalchemy import func
    try:
        with get_session() as session:
            q = session.query(
                Evento.tipo_maquina,
                func.count(Evento.id).label("total"),
                func.avg(Evento.confianza).label("conf_promedio"),
            )
            if job_id is not None:
                q = q.filter(Evento.job_id == job_id)
            rows = q.group_by(Evento.tipo_maquina).all()
            return [
                {
                    "tipo": r.tipo_maquina,
                    "total": int(r.total),
                    "conf_promedio": round(float(r.conf_promedio or 0), 3),
                }
                for r in rows
            ]
    except Exception:
        return []


# ── PDF con reportlab ──────────────────────────────────────────────────────────

def generar_reporte_pdf(
    ruta: str,
    job_data: dict,
    stats: dict,
    eventos_contador: dict,
    elapsed: float,
) -> str:
    """Genera un reporte PDF con los resultados del análisis."""
    job_id = job_data.get("id")
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    )

    Path(os.path.dirname(ruta)).mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        ruta, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title=f"Reporte - {job_data['nombre']}",
    )

    styles = getSampleStyleSheet()
    titulo_style = ParagraphStyle(
        "TituloReporte", parent=styles["Title"],
        fontSize=18, textColor=colors.HexColor("#0a0e1a"),
        spaceAfter=10,
    )
    sub_style = ParagraphStyle(
        "Sub", parent=styles["Normal"], fontSize=9,
        textColor=colors.grey, spaceAfter=16,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=13,
        textColor=colors.HexColor("#0088aa"), spaceAfter=8, spaceBefore=14,
    )
    normal_style = styles["Normal"]
    # Texto narrativo justificado con interlineado amplio (menos espacio en blanco)
    body_style = ParagraphStyle(
        "BodyJust", parent=styles["Normal"], fontSize=9.5,
        leading=14, alignment=4, spaceAfter=7,
    )

    def _header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#8a93a3"))
        canvas.drawString(2*cm, 1.2*cm,
                          "MINING DISPATCH — Reporte de Análisis de Video")
        canvas.drawRightString(A4[0] - 2*cm, 1.2*cm,
                               f"Página {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#d0d5dd"))
        canvas.setLineWidth(0.5)
        canvas.line(2*cm, 1.5*cm, A4[0] - 2*cm, 1.5*cm)
        canvas.restoreState()

    elementos = []

    # Título
    elementos.append(Paragraph("MINING DISPATCH — Reporte de Análisis", titulo_style))
    elementos.append(Paragraph(
        f"Generado: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sub_style,
    ))
    elementos.append(Spacer(1, 10))

    # ── Información general ──────────────────────────────────────────────────
    elementos.append(Paragraph("1. Información General", h2_style))
    info_general = [
        ["Video analizado", job_data.get("nombre", "—")],
        ["Fecha de análisis", job_data.get("creado_en", "—")],
        ["Duración original", _fmt_segundos(job_data.get("duracion_seg", 0))],
        ["Tiempo de procesamiento", _fmt_segundos(elapsed)],
        ["Modelo IA", job_data.get("modelo", "—")],
        ["Dispositivo", job_data.get("dispositivo", "—")],
        ["Resolución", job_data.get("resolucion", "—")],
        ["FPS originales", f"{job_data.get('fps_originales', 0):.1f}"],
        ["Frames analizados", f"{stats.get('total_detecciones', 0)}"],
    ]
    t = Table(info_general, colWidths=[5*cm, 11*cm])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0088aa")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f4f8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elementos.append(t)
    elementos.append(Spacer(1, 14))

    # ── Narrativa del desempeño del despacho ──────────────────────────────────
    from src.reports.narrativa import analizar_desempeno
    narr = analizar_desempeno(job_id) if job_id else {"parrafos": [], "eventos_importantes": [], "metricas": {}}

    if narr.get("parrafos"):
        elementos.append(Paragraph("2. Desempeño del Despacho — Narrativa", h2_style))
        for p in narr["parrafos"]:
            elementos.append(Paragraph(p, body_style))
            elementos.append(Spacer(1, 4))
        elementos.append(Spacer(1, 8))

        # Métricas del desempeño
        m = narr.get("metricas", {})
        desempeno = [
            ["Indicador", "Valor"],
            ["Eventos totales", str(m.get("total", 0))],
            ["Críticos", str(m.get("critico", 0))],
            ["Altos", str(m.get("alto", 0))],
            ["Medios", str(m.get("medio", 0))],
            ["Informativos", str(m.get("informativo", 0))],
            ["Tiempo estimado inactivo", _fmt_segundos(m.get("tiempo_inactivo", 0))],
            ["% del video sin actividad", f"{m.get('pct_inactivo', 0):.0f}%"],
        ]
        td = Table(desempeno, colWidths=[8*cm, 8*cm])
        td.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elementos.append(td)
        elementos.append(Spacer(1, 10))

        # Puntos clave del análisis
        puntos = narr.get("puntos_clave", [])
        if puntos:
            elementos.append(Paragraph("Puntos clave del análisis", h2_style))
            pk = [["• " + p] for p in puntos]
            tpk = Table(pk, colWidths=[16*cm])
            tpk.setStyle(TableStyle([
                ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0a0e1a")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef2ff")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#8b5cf6")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            elementos.append(tpk)
        elementos.append(Spacer(1, 14))

    # ── Indicadores de despacho (visitas / estadías) ─────────────────────────
    visitas = narr.get("visitas", [])
    despacho = narr.get("despacho", {})
    if visitas:
        elementos.append(PageBreak())
        elementos.append(Paragraph("3. Indicadores de Despacho", h2_style))
        ocupacion = 0.0
        if job_data.get("duracion_seg"):
            ocupacion = min(100.0, sum(v["duracion_seg"] for v in visitas)
                            / float(job_data["duracion_seg"]) * 100)
        indicadores = [
            ["Indicador", "Valor"],
            ["Visitas / estadías registradas", str(len(visitas))],
            ["Tiempo promedio de estadía", _fmt_segundos(despacho.get("duracion_promedio", 0))],
            ["Estadía más larga", _fmt_segundos(despacho.get("duracion_max", 0))],
            ["Estadía más corta", _fmt_segundos(despacho.get("duracion_min", 0))],
            ["Equipo con más visitas", despacho.get("maquina_mas_visitas", "—")],
            ["Ocupación estimada de la zona", f"{ocupacion:.0f}%"],
            ["Equipos distintos en la zona", str(len({v['maquina_id'] for v in visitas}))],
        ]
        ti = Table(indicadores, colWidths=[9*cm, 7*cm])
        ti.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elementos.append(ti)
        elementos.append(Spacer(1, 14))

        # Análisis por equipo: visitas, tiempo en zona y desplazamiento
        por_eq: dict[str, dict] = {}
        for v in visitas:
            e = por_eq.setdefault(v["maquina_id"], {
                "tipo": v["tipo_maquina"], "n": 0, "seg": 0.0,
                "dist": 0.0, "max": 0.0,
            })
            e["n"] += 1
            e["seg"] += v["duracion_seg"]
            e["dist"] += v.get("distancia_rec", 0.0)
            e["max"] = max(e["max"], v["duracion_seg"])
        if por_eq:
            elementos.append(Paragraph("Análisis por Equipo", h2_style))
            eq_rows = [["Equipo", "Tipo", "Visitas", "Tiempo en zona",
                        "Estadía prom.", "Estadía máx.", "Distancia recorrida"]]
            for maq, e in sorted(por_eq.items(), key=lambda x: -x[1]["seg"]):
                eq_rows.append([
                    maq, e["tipo"], str(e["n"]), _fmt_segundos(e["seg"]),
                    _fmt_segundos(e["seg"] / e["n"] if e["n"] else 0),
                    _fmt_segundos(e["max"]), f"{e['dist']:.2f}",
                ])
            teq = Table(eq_rows, colWidths=[3.0*cm, 2.4*cm, 1.6*cm, 2.6*cm,
                                            2.4*cm, 2.4*cm, 2.6*cm],
                        repeatRows=1)
            teq.setStyle(TableStyle([
                ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            elementos.append(teq)
            elementos.append(Spacer(1, 14))

    # ── Cronología completa de eventos ────────────────────────────────────────
    todos_ev = narr.get("eventos_todos", [])
    if todos_ev:
        elementos.append(PageBreak())
        elementos.append(Paragraph("Cronología Completa de Eventos", h2_style))
        elementos.append(Paragraph(
            "Listado cronológico de todos los eventos operacionales "
            "detectados por la IA durante el análisis, ordenados por su "
            "aparición en el video.", body_style))
        elementos.append(Spacer(1, 6))
        cr_rows = [["Hora", "Criticidad", "Tipo", "Evento", "Equipo", "Detalle"]]
        CRIT_FG2 = {
            "CRITICO": colors.HexColor("#8f1d1d"),
            "ALTO": colors.HexColor("#7a4a00"),
            "MEDIO": colors.HexColor("#6b5600"),
            "INFORMATIVO": colors.HexColor("#155a8a"),
        }
        for ev in todos_ev[:200]:
            cr_rows.append([
                ev.get("ini", "—"), ev.get("criticidad", "—"),
                ev.get("tipo", "—"), ev.get("titulo", "—"),
                ev.get("maquina") or "—",
                (ev.get("descripcion") or "")[:90],
            ])
        tcr = Table(cr_rows, colWidths=[1.6*cm, 1.7*cm, 1.8*cm, 4.2*cm,
                                        2.2*cm, 4.0*cm], repeatRows=1)
        estilo_cr = [
            ("FONT", (0, 0), (-1, -1), "Helvetica", 7.5),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for r, ev in enumerate(todos_ev[:200], start=1):
            crit = ev.get("criticidad")
            if crit in CRIT_FG2:
                estilo_cr.append(("TEXTCOLOR", (1, r), (1, r), CRIT_FG2[crit]))
                estilo_cr.append(("FONT", (1, r), (1, r), "Helvetica-Bold", 7.5))
        tcr.setStyle(TableStyle(estilo_cr))
        elementos.append(tcr)
        elementos.append(Spacer(1, 14))

    # ── Eventos importantes narrados ──────────────────────────────────────────
    importantes = narr.get("eventos_importantes", [])
    if importantes:
        elementos.append(Paragraph("4. Eventos Importantes", h2_style))
        CRIT_FG = {
            "CRITICO": colors.HexColor("#8f1d1d"),
            "ALTO": colors.HexColor("#7a4a00"),
        }
        CRIT_BG = {
            "CRITICO": colors.HexColor("#fde8e8"),
            "ALTO": colors.HexColor("#fff3d6"),
        }
        ev_rows = [["Hora", "Criticidad", "Evento", "Maquinaria", "Detalle"]]
        for ev in importantes[:40]:
            ev_rows.append([
                ev.get("ini", "—"),
                ev.get("criticidad", "—"),
                ev.get("titulo", "—"),
                ev.get("maquina") or "—",
                (ev.get("descripcion") or "")[:110],
            ])
        te = Table(ev_rows, colWidths=[1.8*cm, 2.0*cm, 4.6*cm, 2.6*cm, 5.6*cm],
                   repeatRows=1)
        estilo_ev = [
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        for r, ev in enumerate(importantes[:40], start=1):
            crit = ev.get("criticidad")
            if crit in CRIT_BG:
                estilo_ev.append(("BACKGROUND", (1, r), (1, r), CRIT_BG[crit]))
                estilo_ev.append(("TEXTCOLOR", (1, r), (1, r), CRIT_FG[crit]))
                estilo_ev.append(("FONT", (1, r), (1, r), "Helvetica-Bold", 8))
        te.setStyle(TableStyle(estilo_ev))
        elementos.append(te)
        elementos.append(Spacer(1, 14))

    # ── Visitas y estadías por máquina ────────────────────────────────────────
    if visitas:
        elementos.append(PageBreak())
        elementos.append(Paragraph("5. Visitas y Estadías por Máquina", h2_style))
        vis_rows = [[
            "Equipo", "Tipo", "Entrada", "Salida", "Estadía",
            "Muestras", "Distancia recorrida",
        ]]
        for v in visitas[:120]:
            salida = _fmt_segundos(v.get("ts_salida") or 0) if v.get("ts_salida") else "—"
            vis_rows.append([
                v["maquina_id"], v["tipo_maquina"],
                v.get("ts_entrada_txt") or _fmt_segundos(v["ts_entrada"]),
                salida,
                _fmt_segundos(v["duracion_seg"]),
                str(v.get("puntos_muestra", 0)),
                f"{v.get('distancia_rec', 0):.2f}",
            ])
        tv = Table(vis_rows, colWidths=[2.6*cm, 2.4*cm, 1.9*cm, 1.9*cm,
                                        1.8*cm, 1.6*cm, 2.4*cm],
                   repeatRows=1)
        tv.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f8fafc")]),
            ("ALIGN", (4, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elementos.append(tv)
        elementos.append(Spacer(1, 14))

    # ── Estadísticas de detección ──────────────────────────────────────────────
    elementos.append(Paragraph("6. Estadísticas de Detección", h2_style))
    stats_data = [
        ["Métrica", "Valor"],
        ["Total de detecciones", str(stats.get("total_detecciones", 0))],
        ["Total de eventos", str(stats.get("total_eventos", 0))],
        ["Tipos de máquina detectados", str(stats.get("total_unicos", 0))],
        ["Confianza promedio", f"{stats.get('confianza_promedio', 0):.3f}"],
    ]
    t2 = Table(stats_data, colWidths=[8*cm, 8*cm])
    t2.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elementos.append(t2)
    elementos.append(Spacer(1, 10))

    # ── Por categoría ──────────────────────────────────────────────────────────
    por_categoria = _obtener_estadisticas_por_categoria(job_id)
    if por_categoria:
        elementos.append(Paragraph("7. Detecciones por Categoría", h2_style))
        cat_data = [["Tipo de Máquina", "Total", "Confianza Promedio"]]
        for c in por_categoria:
            cat_data.append([
                c["tipo"], str(c["total"]), f"{c['conf_promedio']:.3f}"
            ])
        t3 = Table(cat_data, colWidths=[6*cm, 4*cm, 6*cm])
        t3.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
        ]))
        elementos.append(t3)
        elementos.append(Spacer(1, 14))

    # ── Eventos ──────────────────────────────────────────────────────────────────
    elementos.append(Paragraph("8. Estadísticas de Eventos", h2_style))
    ev_data = [
        ["Tipo de Evento", "Cantidad"],
        ["Apariciones", str(eventos_contador.get("aparicion", 0))],
        ["Desapariciones", str(eventos_contador.get("desaparicion", 0))],
        ["Eventos de zona", str(eventos_contador.get("zona", 0))],
    ]
    t4 = Table(ev_data, colWidths=[8*cm, 8*cm])
    t4.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    elementos.append(t4)
    elementos.append(Spacer(1, 14))

    # ── Configuración utilizada ──────────────────────────────────────────────
    elementos.append(PageBreak())
    elementos.append(Paragraph("9. Configuración del Análisis", h2_style))
    config_data = [
        ["Parámetro", "Valor"],
        ["Umbral de confianza", f"{job_data.get('confianza_umbral', 0):.2f}"],
        ["Skip de frames", str(job_data.get("track_skip", 3))],
        ["Resolución de inferencia", str(job_data.get("track_imgsz", 320))],
    ]
    t5 = Table(config_data, colWidths=[8*cm, 8*cm])
    t5.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    elementos.append(t5)
    elementos.append(Spacer(1, 14))

    # ── Anexo A: Glosario de indicadores ─────────────────────────────────────
    elementos.append(PageBreak())
    elementos.append(Paragraph("Anexo A. Glosario de Indicadores", h2_style))
    glosario = [
        ["Indicador", "Definición"],
        ["Visita / estadía", "Periodo continuo en que una máquina fue "
         "detectada dentro de la zona analizada (entrada a salida)."],
        ["Estadía promedio", "Tiempo medio de permanencia de los equipos "
         "en la zona durante el análisis."],
        ["Ocupación de zona", "Porcentaje del periodo con maquinaria "
         "presente (tiempo-máquina acumulado / duración del video)."],
        ["Inactividad", "Brecha sin detecciones de una máquina "
         "(≥ 2 min = evento ALTO, ≥ 5 min = CRÍTICO)."],
        ["Congestión", "Frames con 4 o más detecciones simultáneas, "
         "indicativo de saturación operacional."],
        ["Distancia recorrida", "Recorrido acumulado de la máquina "
         "dentro de la zona, en coordenadas normalizadas del video."],
    ]
    tg = Table(glosario, colWidths=[4.5*cm, 11.5*cm])
    tg.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00d4ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c0c8d0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elementos.append(tg)
    elementos.append(Spacer(1, 14))

    # ── Anexo B: Metodología y puntos de revisión ────────────────────────────
    elementos.append(Paragraph("Anexo B. Metodología y Recomendaciones", h2_style))
    elementos.append(Paragraph(
        "Este análisis fue generado de forma automática por el sistema Mining "
        "Dispatch mediante visión por computadora. Las detecciones provienen "
        "de un modelo de IA entrenado para identificar maquinaria minera en "
        "video; los eventos inteligentes y los indicadores de despacho se "
        "derivan por reglas deterministas sobre esas detecciones.",
        normal_style,
    ))
    elementos.append(Spacer(1, 8))
    elementos.append(Paragraph(
        "Puntos recomendados para revisión operacional:", normal_style))
    elementos.append(Spacer(1, 4))
    for rec in [
        "Verificar las estadísticas de inactividad: periodos prolongados sin "
        "maquinaria pueden indicar esperas en cola o equipos fuera de cuadro.",
        "Revisar las visitas con estadía superior al promedio: pueden "
        "corresponder a maniobras de carga/descarga o a equipos detenidos.",
        "Comparar la ocupación de la zona con la demanda esperada del turno "
        "para detectar subutilización del área.",
        "Los eventos de criticidad CRÍTICA/ALTA deben contrastarse con el "
        "video en los horarios indicados antes de tomar decisiones.",
        "La distancia recorrida es una medida relativa (coordenadas del "
        "video); para análisis de productividad exacta se recomienda "
        "georreferenciar la zona del mapa topológico.",
    ]:
        elementos.append(Paragraph(f"• {rec}", normal_style))
        elementos.append(Spacer(1, 4))
    elementos.append(Spacer(1, 10))
    elementos.append(Paragraph(
        "Documento generado automáticamente — Mining Dispatch IA",
        ParagraphStyle("Pie", parent=normal_style, fontSize=8,
                       textColor=colors.grey, alignment=1),
    ))

    doc.build(elementos, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"[REPORTES] PDF generado: {ruta}")
    return ruta


# ── Excel con openpyxl ─────────────────────────────────────────────────────────

def generar_reporte_excel(
    ruta: str,
    job_data: dict,
    stats: dict,
    eventos_contador: dict,
) -> str:
    """Genera un reporte Excel con los datos del análisis."""
    job_id = job_data.get("id")
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    Path(os.path.dirname(ruta)).mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    # Estilos
    header_font = Font(name="Consolas", bold=True, size=11, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="0088AA")
    normal_font = Font(name="Consolas", size=10)
    bold_font = Font(name="Consolas", size=10, bold=True)
    thin_border = Border(
        left=Side(style="thin", color="C0C8D0"),
        right=Side(style="thin", color="C0C8D0"),
        top=Side(style="thin", color="C0C8D0"),
        bottom=Side(style="thin", color="C0C8D0"),
    )

    # ── Hoja 1: Resumen ───────────────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "Resumen"

    ws1["A1"] = "MINING DISPATCH — Reporte de Análisis"
    ws1["A1"].font = Font(name="Consolas", bold=True, size=14, color="0088AA")
    ws1.merge_cells("A1:C1")
    ws1["A2"] = f"Generado: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws1["A2"].font = Font(name="Consolas", size=9, color="666666")
    ws1.merge_cells("A2:C2")

    # Información general
    info_rows = [
        ("Video analizado", job_data.get("nombre", "—")),
        ("Fecha de análisis", job_data.get("creado_en", "—")),
        ("Duración original (s)", round(job_data.get("duracion_seg", 0), 1)),
        ("Resolución", job_data.get("resolucion", "—")),
        ("FPS originales", round(job_data.get("fps_originales", 0), 1)),
        ("Modelo IA", job_data.get("modelo", "—")),
        ("Dispositivo", job_data.get("dispositivo", "—")),
        ("Umbral de confianza", job_data.get("confianza_umbral", 0)),
        ("Skip de frames", job_data.get("track_skip", 3)),
        ("Resolución de inferencia", job_data.get("track_imgsz", 320)),
    ]
    start_row = 4
    ws1[f"A{start_row}"] = "Parámetro"
    ws1[f"B{start_row}"] = "Valor"
    for cell in (ws1[f"A{start_row}"], ws1[f"B{start_row}"]):
        cell.font = header_font
        cell.fill = header_fill
        cell.border = thin_border
        cell.alignment = Alignment(horizontal="left")

    for i, (k, v) in enumerate(info_rows, start=start_row + 1):
        ws1[f"A{i}"] = k
        ws1[f"B{i}"] = v
        ws1[f"A{i}"].font = bold_font
        ws1[f"B{i}"].font = normal_font
        ws1[f"A{i}"].border = thin_border
        ws1[f"B{i}"].border = thin_border

    # Estadísticas
    stats_start = start_row + len(info_rows) + 3
    ws1[f"A{stats_start}"] = "Estadísticas de Detección"
    ws1[f"A{stats_start}"].font = Font(name="Consolas", bold=True, size=12, color="0088AA")
    ws1.merge_cells(f"A{stats_start}:B{stats_start}")

    stat_rows = [
        ("Total de detecciones", stats.get("total_detecciones", 0)),
        ("Total de eventos", stats.get("total_eventos", 0)),
        ("Tipos de máquina detectados", stats.get("total_unicos", 0)),
        ("Confianza promedio", round(stats.get("confianza_promedio", 0), 3)),
        ("Apariciones", eventos_contador.get("aparicion", 0)),
        ("Desapariciones", eventos_contador.get("desaparicion", 0)),
        ("Eventos de zona", eventos_contador.get("zona", 0)),
    ]
    ws1[f"A{stats_start+1}"] = "Métrica"
    ws1[f"B{stats_start+1}"] = "Valor"
    for cell in (ws1[f"A{stats_start+1}"], ws1[f"B{stats_start+1}"]):
        cell.font = header_font
        cell.fill = header_fill
        cell.border = thin_border

    for i, (k, v) in enumerate(stat_rows, start=stats_start + 2):
        ws1[f"A{i}"] = k
        ws1[f"B{i}"] = v
        ws1[f"A{i}"].font = bold_font
        ws1[f"B{i}"].font = normal_font
        ws1[f"A{i}"].border = thin_border
        ws1[f"B{i}"].border = thin_border

    # ── Hoja 2: Detecciones por categoría ──────────────────────────────────────
    ws2 = wb.create_sheet("Por Categoría")
    ws2["A1"] = "Detecciones por Tipo de Máquina"
    ws2["A1"].font = Font(name="Consolas", bold=True, size=12, color="0088AA")
    ws2.merge_cells("A1:C1")

    headers = ["Tipo de Máquina", "Total", "Confianza Promedio"]
    for col, h in enumerate(headers, 1):
        cell = ws2.cell(row=3, column=col, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = thin_border

    por_categoria = _obtener_estadisticas_por_categoria(job_id)
    for i, c in enumerate(por_categoria, start=4):
        ws2.cell(row=i, column=1, value=c["tipo"]).font = normal_font
        ws2.cell(row=i, column=2, value=c["total"]).font = normal_font
        ws2.cell(row=i, column=3, value=round(c["conf_promedio"], 3)).font = normal_font
        for col in range(1, 4):
            ws2.cell(row=i, column=col).border = thin_border

    # ── Hoja 3: Eventos detallados ──────────────────────────────────────────────
    ws3 = wb.create_sheet("Eventos")
    ws3["A1"] = "Eventos Registrados (últimos 500)"
    ws3["A1"].font = Font(name="Consolas", bold=True, size=12, color="0088AA")
    ws3.merge_cells("A1:G1")

    headers_ev = ["ID", "Timestamp", "Tipo Máquina", "Clase", "Confianza", "Fotograma", "Tipo Evento"]
    for col, h in enumerate(headers_ev, 1):
        cell = ws3.cell(row=3, column=col, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = thin_border

    detecciones = _obtener_detecciones_db(job_id)
    for i, d in enumerate(detecciones, start=4):
        ws3.cell(row=i, column=1, value=d["id"]).font = normal_font
        ws3.cell(row=i, column=2, value=d["timestamp"]).font = normal_font
        ws3.cell(row=i, column=3, value=d["tipo_maquina"]).font = normal_font
        ws3.cell(row=i, column=4, value=d["clase_id"]).font = normal_font
        ws3.cell(row=i, column=5, value=round(d["confianza"], 3)).font = normal_font
        ws3.cell(row=i, column=6, value=d["numero_fotograma"]).font = normal_font
        ws3.cell(row=i, column=7, value=d["tipo_evento_ciclo"]).font = normal_font
        for col in range(1, 8):
            ws3.cell(row=i, column=col).border = thin_border

    # ── Hoja 4: Narrativa del desempeño ────────────────────────────────────────
    try:
        from src.reports.narrativa import analizar_desempeno
        narr = analizar_desempeno(job_id) if job_id else {}
        ws4 = wb.create_sheet("Narrativa")
        ws4["A1"] = "Desempeño del Despacho — Narrativa del Análisis"
        ws4["A1"].font = Font(name="Consolas", bold=True, size=12, color="0088AA")
        ws4.merge_cells("A1:D1")

        fila = 3
        for p in narr.get("parrafos", []):
            c = ws4.cell(row=fila, column=1, value=p)
            c.font = normal_font
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws4.merge_cells(start_row=fila, start_column=1,
                            end_row=fila, end_column=4)
            ws4.row_dimensions[fila].height = 30
            fila += 1

        fila += 1
        imp = narr.get("eventos_importantes", [])
        if imp:
            ws4.cell(row=fila, column=1,
                     value="Eventos importantes (criticidad alta/crítica)").font = \
                Font(name="Consolas", bold=True, size=11, color="AA3300")
            ws4.merge_cells(start_row=fila, start_column=1,
                            end_row=fila, end_column=4)
            fila += 1
            heads = ["Hora", "Criticidad", "Evento", "Detalle"]
            for col, h in enumerate(heads, 1):
                cell = ws4.cell(row=fila, column=col, value=h)
                cell.font = header_font
                cell.fill = header_fill
                cell.border = thin_border
            fila += 1
            for ev in imp[:200]:
                ws4.cell(row=fila, column=1, value=ev.get("ini")).font = normal_font
                ws4.cell(row=fila, column=2, value=ev.get("criticidad")).font = normal_font
                ws4.cell(row=fila, column=3, value=ev.get("titulo")).font = normal_font
                ws4.cell(row=fila, column=4,
                         value=ev.get("descripcion") or "").font = normal_font
                for col in range(1, 5):
                    ws4.cell(row=fila, column=col).border = thin_border
                    ws4.cell(row=fila, column=col).alignment = \
                        Alignment(wrap_text=True, vertical="top")
                fila += 1
        for col in range(1, 5):
            ws4.column_dimensions[get_column_letter(col)].width = 28
    except Exception as e:
        print(f"[REPORTES] Narrativa Excel omitida: {e}")

    # ── Hoja 5: Visitas / estadías por máquina ─────────────────────────────────
    try:
        visitas = narr.get("visitas", []) if 'narr' in dir() else []
        if not visitas:
            from src.pipeline.despacho import asegurar_visitas_job
            visitas = [v for v in asegurar_visitas_job(job_id)
                       if v["duracion_seg"] > 0] if job_id else []
        if visitas:
            ws5 = wb.create_sheet("Visitas")
            ws5["A1"] = "Visitas y Estadías de Maquinaria en la Zona"
            ws5["A1"].font = Font(name="Consolas", bold=True, size=12, color="0088AA")
            ws5.merge_cells("A1:H1")
            heads_v = ["Equipo", "Tipo", "Entrada (s)", "Salida (s)",
                       "Entrada (hora)", "Estadía (s)", "Muestras",
                       "Distancia recorrida"]
            for col, h in enumerate(heads_v, 1):
                cell = ws5.cell(row=3, column=col, value=h)
                cell.font = header_font
                cell.fill = header_fill
                cell.border = thin_border
            for i, v in enumerate(visitas, start=4):
                ws5.cell(row=i, column=1, value=v["maquina_id"]).font = normal_font
                ws5.cell(row=i, column=2, value=v["tipo_maquina"]).font = normal_font
                ws5.cell(row=i, column=3, value=round(v["ts_entrada"], 1)).font = normal_font
                ws5.cell(row=i, column=4,
                         value=round(v["ts_salida"], 1) if v.get("ts_salida") else None
                         ).font = normal_font
                ws5.cell(row=i, column=5, value=v.get("ts_entrada_txt") or "").font = normal_font
                ws5.cell(row=i, column=6, value=round(v["duracion_seg"], 1)).font = normal_font
                ws5.cell(row=i, column=7, value=v.get("puntos_muestra", 0)).font = normal_font
                ws5.cell(row=i, column=8, value=v.get("distancia_rec", 0)).font = normal_font
                for col in range(1, 9):
                    ws5.cell(row=i, column=col).border = thin_border
    except Exception as e:
        print(f"[REPORTES] Hoja Visitas omitida: {e}")

    # Ancho de columnas en todas las hojas
    for ws in (ws1, ws2, ws3):
        for col in range(1, ws.max_column + 1):
            max_len = 10
            for row in range(1, ws.max_row + 1):
                val = ws.cell(row=row, column=col).value
                if val and len(str(val)) > max_len:
                    max_len = len(str(val))
            ws.column_dimensions[get_column_letter(col)].width = min(max_len + 3, 40)

    wb.save(ruta)
    print(f"[REPORTES] Excel generado: {ruta}")
    return ruta
