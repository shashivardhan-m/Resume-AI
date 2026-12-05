"""
Professional PDF report generation for a resume analysis.

Uses only values present in the stored analysis. Missing values are rendered as
"Not available" -- nothing is invented. Long text wraps and tables split across
pages; page numbers are drawn on every page.
"""

import io
from datetime import datetime
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

from backend.database import loads

# ---------------------------------------------------------------------------
# Palette / typography
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#94a3b8")
LINE = colors.HexColor("#e2e8f0")
ACCENT = colors.HexColor("#6366f1")
GREEN = colors.HexColor("#10b981")
AMBER = colors.HexColor("#f59e0b")
ROSE = colors.HexColor("#f43f5e")

PAGE_W, PAGE_H = A4
MARGIN_X = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN_X

_styles = getSampleStyleSheet()


def _style(name, **kw):
    base = kw.pop("parent", _styles["Normal"])
    return ParagraphStyle(name, parent=base, **kw)


TITLE = _style("RTitle", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, spaceAfter=2)
SUBTITLE = _style("RSub", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED, spaceAfter=10)
H1 = _style("RH1", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=6)
BODY = _style("RBody", fontName="Helvetica", fontSize=9, leading=12.5, textColor=colors.HexColor("#1e293b"))
SMALL = _style("RSmall", fontName="Helvetica", fontSize=8, leading=11, textColor=SLATE)
CELL = _style("RCell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=colors.HexColor("#1e293b"))
CELL_B = _style("RCellB", parent=CELL, fontName="Helvetica-Bold")
GREEN_TXT = _style("RGreen", parent=BODY, textColor=GREEN)
MUTED_TXT = _style("RMuted", parent=BODY, textColor=MUTED)


def _score_color(value: Optional[float]) -> colors.Color:
    if value is None:
        return MUTED
    if value >= 70:
        return GREEN
    if value >= 50:
        return AMBER
    return ROSE


class HBar(Flowable):
    """A horizontal score bar that never overflows its allotted width."""

    def __init__(self, value: Optional[float], width: float = 110, height: float = 7, maxv: float = 100.0):
        super().__init__()
        self.value = value
        self.width = width
        self.height = height
        self.maxv = maxv

    def wrap(self, availWidth, availHeight):
        return (self.width, self.height)

    def draw(self):
        c = self.canv
        c.setFillColor(LINE)
        c.roundRect(0, 0, self.width, self.height, self.height / 2, stroke=0, fill=1)
        if self.value is not None:
            frac = max(0.0, min(1.0, self.value / self.maxv)) if self.maxv else 0.0
            if frac > 0:
                c.setFillColor(_score_color(self.value))
                c.roundRect(0, 0, max(self.height, self.width * frac), self.height,
                            self.height / 2, stroke=0, fill=1)


def _fmt(value: Optional[float], suffix: str = "") -> str:
    if value is None:
        return "Not available"
    return f"{value}{suffix}"


def _p(text: Any, style=CELL) -> Paragraph:
    return Paragraph("" if text is None else str(text), style)


def _kv_table(rows: List[tuple]) -> Table:
    data = [[_p(k, CELL_B), _p(v, CELL)] for k, v in rows]
    t = Table(data, colWidths=[38 * mm, CONTENT_W - 38 * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _section_scores_table(scores: Dict[str, Any]) -> Table:
    rows = []
    for label, value in scores.items():
        rows.append([
            _p(label.replace("_", " ").title(), CELL),
            HBar(value if isinstance(value, (int, float)) else None),
            _p(_fmt(value, "/100") if isinstance(value, (int, float)) else "Not available", CELL_B),
        ])
    t = Table(rows, colWidths=[52 * mm, 96 * mm, CONTENT_W - 148 * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _bullets(items: List[str], style=BODY) -> List[Flowable]:
    if not items:
        return [_p("None recorded.", MUTED_TXT)]
    return [Paragraph(f"&bull;&nbsp;{i}", style) for i in items]


def _roadmap(data: Dict[str, Any]) -> List[str]:
    items: List[str] = []
    for skill in data.get("missing_skills", [])[:6]:
        items.append(f"Gain demonstrable experience with {skill} and add a verified example.")
    for rw in data.get("rewrites", [])[:4]:
        sec = rw.get("section") or "experience"
        items.append(f"Rewrite the weak {sec} bullet to lead with impact and a measured result.")
    for label, value in (data.get("section_scores") or {}).items():
        if isinstance(value, (int, float)) and value < 60:
            items.append(f"Strengthen {label.replace('_', ' ')} (currently {value}/100).")
    if not items:
        items.append("No automated gaps detected; keep quantifying impact and tailoring to each role.")
    return items[:10]


def build_report_data(record, findings) -> Dict[str, Any]:
    """Assemble report data from a stored Analysis + its Findings (no invention)."""
    rewrites = []
    matched, missing = [], []
    for f in findings:
        if f.type == "weak_bullet":
            parts = f.suggestion.split(" || REASON: ") if f.suggestion else ["", ""]
            rewrites.append({
                "section": f.section or "Experience",
                "original": f.text,
                "rewrite": parts[0],
                "reason": parts[1] if len(parts) > 1 else "",
            })
        elif f.type == "skill_matched":
            matched.append(f.text)
        elif f.type == "skill_missing":
            missing.append(f.text)
    return {
        "filename": record.file_name,
        "job_title": record.job_desc.title if record.job_desc else None,
        "date": record.created_at.strftime("%b %d, %Y %I:%M %p") if record.created_at else None,
        "overall_score": record.score,
        "ats_score": record.ats_score,
        "keyword_match": record.keyword_match,
        "semantic_match": record.semantic_match,
        "matched_skills": matched,
        "missing_skills": missing,
        "recommended_skills": loads(record.recommended_skills) or [],
        "section_scores": loads(record.section_scores) or {},
        "key_strengths": loads(record.key_strengths) or [],
        "rewrites": rewrites,
        "demo_mode": bool(record.demo_mode),
        "scoring_method": record.scoring_method,
    }


def render_report(data: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=A4,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=20 * mm, bottomMargin=16 * mm,
        title=f"Resume Analysis Report - {data.get('filename') or ''}",
        author="AI Resume Analyzer",
    )
    frame = Frame(MARGIN_X, 16 * mm, CONTENT_W, PAGE_H - 20 * mm - 16 * mm, id="main")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=_decorate)])

    story: List[Flowable] = []
    story.append(Paragraph("Resume Analysis Report", TITLE))
    story.append(Paragraph(
        f"Generated {data.get('date') or 'Not available'} &nbsp;|&nbsp; "
        f"Scoring: {data.get('scoring_method') or 'Not available'}"
        + (" &nbsp;|&nbsp; Demo mode" if data.get("demo_mode") else ""),
        SUBTITLE,
    ))

    # 1-6: summary
    story.append(Paragraph("Overview", H1))
    story.append(_kv_table([
        ("Resume filename", data.get("filename") or "Not available"),
        ("Target job title", data.get("job_title") or "Not available"),
        ("Analysis date", data.get("date") or "Not available"),
        ("Overall job-match score", _fmt(data.get("overall_score"), "/100")),
        ("ATS keyword similarity", _fmt(data.get("ats_score"), "%")),
        ("Semantic similarity", _fmt(data.get("semantic_match"), "%")),
    ]))

    # 7-8: skills
    story.append(Paragraph("Skills", H1))
    story.append(Paragraph("Matched skills", H1))
    story.append(Paragraph(", ".join(data.get("matched_skills") or []) or "None recorded.", BODY))
    story.append(Paragraph("Missing skills", H1))
    story.append(Paragraph(", ".join(data.get("missing_skills") or []) or "None recorded.", BODY))
    if data.get("recommended_skills"):
        story.append(Paragraph("Recommended skills", H1))
        story.append(Paragraph(", ".join(data["recommended_skills"]), BODY))

    # 9: section scores
    story.append(Paragraph("Resume Section Scores", H1))
    if data.get("section_scores"):
        story.append(_section_scores_table(data["section_scores"]))
    else:
        story.append(_p("Not available", MUTED_TXT))

    # 10: strengths
    story.append(Paragraph("Resume Strengths", H1))
    for fl in _bullets(data.get("key_strengths") or []):
        story.append(fl)

    # 11: weak bullets
    story.append(Paragraph("Weak Resume Bullets", H1))
    if data.get("rewrites"):
        rows = [[_p("Section", CELL_B), _p("Bullet", CELL_B), _p("Why it is weak", CELL_B)]]
        for rw in data["rewrites"]:
            rows.append([_p(rw.get("section"), CELL), _p(rw.get("original"), CELL), _p(rw.get("reason"), CELL)])
        t = Table(rows, colWidths=[24 * mm, 70 * mm, CONTENT_W - 94 * mm], repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t)
    else:
        story.append(_p("None recorded.", MUTED_TXT))

    # 12: suggested improvements
    story.append(Paragraph("Suggested Bullet Improvements", H1))
    if data.get("rewrites"):
        for rw in data["rewrites"]:
            story.append(Paragraph(f"<b>{rw.get('section')}</b>", SMALL))
            story.append(Paragraph(f"Original: {rw.get('original')}", MUTED_TXT))
            story.append(Paragraph(f"Suggested: {rw.get('rewrite')}", GREEN_TXT))
            if rw.get("reason"):
                story.append(Paragraph(f"Why: {rw.get('reason')}", SMALL))
            story.append(Spacer(1, 4))
    else:
        story.append(_p("None recorded.", MUTED_TXT))

    # 13: roadmap
    story.append(Paragraph("Actionable Improvement Roadmap", H1))
    for i, item in enumerate(_roadmap(data), start=1):
        story.append(Paragraph(f"{i}.&nbsp;{item}", BODY))

    doc.build(story)
    return buf.getvalue()


def _decorate(canvas, doc):
    canvas.saveState()
    # Header
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN_X, PAGE_H - 14 * mm, PAGE_W - MARGIN_X, PAGE_H - 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN_X, PAGE_H - 12 * mm, "AI Resume Analyzer")
    canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 12 * mm, "Confidential")
    # Footer with page number
    canvas.line(MARGIN_X, 12 * mm, PAGE_W - MARGIN_X, 12 * mm)
    canvas.drawCentredString(PAGE_W / 2, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()