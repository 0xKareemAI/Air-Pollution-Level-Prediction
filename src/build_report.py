"""Build the comprehensive CRISP-DM technical report (reports/final_report.pdf).

Run from the repository root:
    python -m src.build_report
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Paths & Color Palette
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EVAL_JSON_PATH = REPORTS_DIR / "modeling_evaluation_report.json"
MODEL_CMP_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
INTEGRATION_JSON_PATH = PROJECT_ROOT / "data" / "final" / "integration_audit_report.json"
MISSING_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "missing_values_report.csv"
OUTPUT_PDF_PATH = REPORTS_DIR / "final_report.pdf"

NAVY = colors.HexColor("#0F172A")
SLATE_DARK = colors.HexColor("#1E293B")
SLATE_MID = colors.HexColor("#475569")
SLATE_LIGHT = colors.HexColor("#94A3B8")
TEAL = colors.HexColor("#0D9488")
TEAL_DARK = colors.HexColor("#0F766E")
TEAL_BG = colors.HexColor("#F0FDFA")
AMBER = colors.HexColor("#D97706")
AMBER_BG = colors.HexColor("#FFFBEB")
NAVY_BG = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F8FAFC")
WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN_L = 1.7 * cm
MARGIN_R = 1.7 * cm
MARGIN_T = 2.0 * cm
MARGIN_B = 1.9 * cm
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R


# ---------------------------------------------------------------------------
# Numbered Canvas for "Page X of Y" Footer + Styled Header
# ---------------------------------------------------------------------------
class NumberedReportCanvas(canvas.Canvas):
    """Canvas that tracks total pages to render 'Page X of Y' cleanly."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        self.saveState()
        if page_num == 1:
            # Cover page top accent bar & subtle bottom stripe
            self.setFillColor(NAVY)
            self.rect(0, PAGE_H - 1.15 * cm, PAGE_W, 1.15 * cm, stroke=0, fill=1)
            self.setFillColor(TEAL)
            self.rect(0, PAGE_H - 1.28 * cm, PAGE_W, 0.13 * cm, stroke=0, fill=1)
            self.setFont("Helvetica-Bold", 8.5)
            self.setFillColor(WHITE)
            self.drawString(
                MARGIN_L,
                PAGE_H - 0.76 * cm,
                "DIGITAL EGYPT PIONEERS INITIATIVE (DEPI)  |  FINAL GRADUATION TECHNICAL REPORT",
            )
            self.setFillColor(NAVY)
            self.rect(0, 0, PAGE_W, 0.85 * cm, stroke=0, fill=1)
            self.setFont("Helvetica", 8)
            self.setFillColor(SLATE_LIGHT)
            self.drawString(
                MARGIN_L,
                0.32 * cm,
                "Air Pollution Level Prediction — Rome Urban CO(GT) Forecasting System",
            )
            self.drawRightString(PAGE_W - MARGIN_R, 0.32 * cm, f"Page 1 of {total_pages}")
        else:
            # Running header
            self.setStrokeColor(BORDER_GRAY)
            self.setLineWidth(0.6)
            self.line(MARGIN_L, PAGE_H - 1.35 * cm, PAGE_W - MARGIN_R, PAGE_H - 1.35 * cm)
            self.setFillColor(TEAL)
            self.rect(MARGIN_L, PAGE_H - 1.35 * cm, 2.2 * cm, 0.06 * cm, stroke=0, fill=1)

            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(NAVY)
            self.drawString(MARGIN_L, PAGE_H - 1.15 * cm, "DEPI Graduation Project — Air Pollution Level Prediction")
            self.setFont("Helvetica", 8)
            self.setFillColor(SLATE_MID)
            self.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 1.15 * cm, "CRISP-DM Technical Report")

            # Running footer
            self.setStrokeColor(BORDER_GRAY)
            self.setLineWidth(0.5)
            self.line(MARGIN_L, 1.25 * cm, PAGE_W - MARGIN_R, 1.25 * cm)
            self.setFont("Helvetica", 8)
            self.setFillColor(SLATE_MID)
            self.drawString(
                MARGIN_L,
                0.85 * cm,
                "Team: Sama Amr · Kareem Soliman · Ahmed Wael · Mahmoud Alkhateeb · Abdelrahman  |  Target: CO(GT) mg/m³",
            )
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(NAVY)
            self.drawRightString(PAGE_W - MARGIN_R, 0.85 * cm, f"Page {page_num} of {total_pages}")
        self.restoreState()


# ---------------------------------------------------------------------------
# Styles & Layout Helpers
# ---------------------------------------------------------------------------
def build_styles() -> dict[str, ParagraphStyle]:
    """Create a cohesive stylesheet for the technical report."""
    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {
        "CoverEyebrow": ParagraphStyle(
            "CoverEyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=TEAL_DARK,
            spaceAfter=6,
        ),
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21.5,
            leading=25.5,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=5,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14.2,
            textColor=SLATE_MID,
            spaceAfter=8,
        ),
        "SectionH1": ParagraphStyle(
            "SectionH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.5,
            leading=18,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "SectionH2": ParagraphStyle(
            "SectionH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.2,
            leading=14.5,
            textColor=TEAL_DARK,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.5,
            textColor=SLATE_DARK,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=13,
            textColor=SLATE_DARK,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=3.2,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.3,
            leading=12.5,
            textColor=NAVY,
            spaceAfter=2.5,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.9,
            leading=12.5,
            textColor=SLATE_DARK,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11,
            textColor=SLATE_MID,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=7,
        ),
        "TblHeader": ParagraphStyle(
            "TblHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.1,
            leading=10.5,
            textColor=WHITE,
            alignment=TA_LEFT,
        ),
        "TblHeaderR": ParagraphStyle(
            "TblHeaderR",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.1,
            leading=10.5,
            textColor=WHITE,
            alignment=TA_RIGHT,
        ),
        "TblCell": ParagraphStyle(
            "TblCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=SLATE_DARK,
            alignment=TA_LEFT,
        ),
        "TblCellBold": ParagraphStyle(
            "TblCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10.5,
            textColor=NAVY,
            alignment=TA_LEFT,
        ),
        "TblCellR": ParagraphStyle(
            "TblCellR",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.5,
            textColor=SLATE_DARK,
            alignment=TA_RIGHT,
        ),
        "KpiValue": ParagraphStyle(
            "KpiValue",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "KpiLabel": ParagraphStyle(
            "KpiLabel",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=10,
            textColor=TEAL_DARK,
            alignment=TA_CENTER,
        ),
        "KpiSub": ParagraphStyle(
            "KpiSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.3,
            leading=9.5,
            textColor=SLATE_MID,
            alignment=TA_CENTER,
        ),
        "CodeBlock": ParagraphStyle(
            "CodeBlock",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=8.0,
            leading=11,
            textColor=NAVY,
            backColor=NAVY_BG,
            leftIndent=8,
            rightIndent=8,
            spaceBefore=3,
            spaceAfter=6,
        ),
    }
    return styles


def section_banner(title: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Return a clean section heading with an accent underline rule."""
    return [
        Paragraph(escape(title), styles["SectionH1"]),
        HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceBefore=0, spaceAfter=6),
    ]


def bullet(text_html: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    """Create a bulleted paragraph (caller controls inline bold/italic markup)."""
    return Paragraph(f"&bull;&nbsp;&nbsp;{text_html}", styles["Bullet"])


def callout_box(
    title: str,
    body_html: str,
    styles: dict[str, ParagraphStyle],
    accent: colors.Color = TEAL,
    bg: colors.Color = TEAL_BG,
) -> KeepTogether:
    """Build a styled left-accented callout box."""
    content = [
        Paragraph(escape(title), styles["CalloutTitle"]),
        Paragraph(body_html, styles["CalloutBody"]),
    ]
    tbl = Table([[content]], colWidths=[CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, accent),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return KeepTogether([tbl, Spacer(1, 6)])


def make_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    right_align_cols: set[int] | None = None,
    highlight_row_idx: int | None = None,
) -> Table:
    """Create a polished, repeating-header ReportLab table."""
    right_cols = right_align_cols or set()
    header_row = [
        Paragraph(escape(h), styles["TblHeaderR"] if idx in right_cols else styles["TblHeader"])
        for idx, h in enumerate(headers)
    ]
    body_rows = []
    for r_idx, row in enumerate(rows):
        cells = []
        for c_idx, val in enumerate(row):
            if c_idx in right_cols:
                st = styles["TblCellR"]
            elif highlight_row_idx is not None and r_idx == highlight_row_idx and c_idx == 0:
                st = styles["TblCellBold"]
            else:
                st = styles["TblCell"]
            cells.append(Paragraph(escape(str(val)), st))
        body_rows.append(cells)

    tbl = Table([header_row, *body_rows], colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
    ]
    for r_idx in range(len(rows)):
        bg = ROW_ALT if r_idx % 2 == 1 else WHITE
        if highlight_row_idx is not None and r_idx == highlight_row_idx:
            bg = TEAL_BG
        ts.append(("BACKGROUND", (0, r_idx + 1), (-1, r_idx + 1), bg))
    tbl.setStyle(TableStyle(ts))
    return tbl


def scaled_figure(
    filename: str,
    caption: str,
    styles: dict[str, ParagraphStyle],
    max_width: float = CONTENT_W,
    max_height: float = 7.4 * cm,
) -> KeepTogether:
    """Load an image from reports/figures/ and scale it cleanly preserving aspect ratio."""
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing required report figure: {img_path}")
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    draw_w = max_width
    draw_h = draw_w * aspect
    if draw_h > max_height:
        draw_h = max_height
        draw_w = draw_h / aspect
    img_flowable = Image(str(img_path), width=draw_w, height=draw_h)
    img_flowable.hAlign = "CENTER"
    return KeepTogether([img_flowable, Paragraph(escape(caption), styles["Caption"])])


def two_figures_row(
    left_file: str,
    left_cap: str,
    right_file: str,
    right_cap: str,
    styles: dict[str, ParagraphStyle],
    max_height: float = 5.4 * cm,
) -> KeepTogether:
    """Place two figures side-by-side in a two-column borderless layout."""
    col_w = (CONTENT_W - 0.4 * cm) / 2.0

    def _cell(fname: str, cap: str) -> list[Any]:
        p = FIGURES_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing required report figure: {p}")
        with PILImage.open(p) as im:
            w_px, h_px = im.size
        aspect = h_px / float(w_px)
        dw = col_w - 0.15 * cm
        dh = dw * aspect
        if dh > max_height:
            dh = max_height
            dw = dh / aspect
        im_flow = Image(str(p), width=dw, height=dh)
        im_flow.hAlign = "CENTER"
        return [im_flow, Paragraph(escape(cap), styles["Caption"])]

    tbl = Table(
        [[_cell(left_file, left_cap), _cell(right_file, right_cap)]],
        colWidths=[col_w, col_w],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return KeepTogether([tbl, Spacer(1, 4)])


def kpi_strip(cards: list[tuple[str, str, str]], styles: dict[str, ParagraphStyle]) -> Table:
    """Render a 4-card horizontal KPI highlight strip."""
    col_w = CONTENT_W / len(cards)
    row = []
    for label, value, sub in cards:
        cell = [
            Paragraph(escape(label), styles["KpiLabel"]),
            Spacer(1, 2),
            Paragraph(escape(value), styles["KpiValue"]),
            Spacer(1, 1),
            Paragraph(escape(sub), styles["KpiSub"]),
        ]
        row.append(cell)
    tbl = Table([row], colWidths=[col_w] * len(cards))
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


# ---------------------------------------------------------------------------
# Data Loaders (100% Factual Artifacts)
# ---------------------------------------------------------------------------
def load_project_artifacts() -> dict[str, Any]:
    """Load verified metrics from JSON and CSV artifacts generated by the pipeline."""
    with EVAL_JSON_PATH.open("r", encoding="utf-8") as f:
        eval_report = json.load(f)
    with INTEGRATION_JSON_PATH.open("r", encoding="utf-8") as f:
        integration_audit = json.load(f)
    with MISSING_CSV_PATH.open("r", encoding="utf-8") as f:
        missing_rows = list(csv.DictReader(f))
    with MODEL_CMP_CSV_PATH.open("r", encoding="utf-8") as f:
        model_cmp_rows = list(csv.DictReader(f))

    return {
        "eval": eval_report,
        "integration": integration_audit,
        "missing": missing_rows,
        "model_cmp": model_cmp_rows,
    }


# ---------------------------------------------------------------------------
# Report Sections
# ---------------------------------------------------------------------------
def build_story(data: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Assemble all Flowables for the 10-14 page technical report."""
    ev = data["eval"]
    integ = data["integration"]
    missing_rows = data["missing"]
    best = ev["best_model_test_metrics"]
    best_params = ev["tuning_summary"]["best_params"]
    ds_rows, ds_cols = ev["dataset_shape"]

    story: list[Any] = []

    # =======================================================================
    # PAGE 1: COVER & EXECUTIVE SUMMARY
    # =======================================================================
    story.append(Spacer(1, 0.1 * cm))
    story.append(Paragraph("DEPI FINAL GRADUATION PROJECT  |  TECHNICAL DOCUMENTATION", styles["CoverEyebrow"]))
    story.append(Paragraph("Air Pollution Level Prediction in Rome, Italy", styles["CoverTitle"]))
    story.append(
        Paragraph(
            "A Leak-Free CRISP-DM Multi-Source Machine Learning Pipeline Fusing Street-Level Chemical "
            "Multisensor Arrays, Open-Meteo ERA5 Reanalysis, and Timeanddate Meteorological Archives "
            "to Forecast Ground-Level Carbon Monoxide (CO(GT))",
            styles["CoverSubtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=NAVY, spaceBefore=0, spaceAfter=8))

    # Executive KPI Strip
    story.append(
        kpi_strip(
            [
                ("FINAL DATASET", f"{ds_rows:,} x {ds_cols}", "Hourly rows x features"),
                ("WINNING MODEL", "ExtraTrees", "Tuned (250 trees, depth 14)"),
                ("HOLD-OUT R2 / RMSE", f"{best['r2']:.4f} / {best['rmse']:.4f}", f"MAE {best['mae']:.4f} mg/m3"),
                ("OUTAGE RESILIENCE", "R2 = 0.8515", "76 onboard outage hours"),
            ],
            styles,
        )
    )
    story.append(Spacer(1, 7))

    story.append(Paragraph("1. Executive Summary", styles["SectionH1"]))
    story.append(
        Paragraph(
            "Urban Carbon Monoxide (CO) is a critical primary pollutant emitted mainly by vehicular combustion "
            "and trapped near street canyons during thermal inversions and low-wind episodes. Accurate hourly "
            "prediction of ground-level <b>CO(GT)</b> (in mg/m<super>3</super>) enables environmental agencies "
            "to issue early smog advisories, diagnose traffic bottlenecks, and maintain continuity even when "
            "physical sensor boards fail.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            f"Following the <b>CRISP-DM</b> methodology, our five-engineer team built an end-to-end, leak-free "
            f"forecasting system anchored on a road-level monitoring station in <b>Rome, Italy</b> "
            f"({integ['validation_report']['datetime_min']} to {integ['validation_report']['datetime_max']}). "
            f"We integrated three independent data streams: (1) the UCI Air Quality multisensor dataset cleaned "
            f"from raw semicolon-delimited logs into <b>{ds_rows:,}</b> validated hourly observations; "
            f"(2) historical daily weather summaries scraped ethically from <b>Timeanddate.com</b>; and "
            f"(3) gap-free hourly meteorological reanalysis from the <b>Open-Meteo Historical Weather API</b>. "
            f"On a strict chronological 80/20 split (<b>{ev['train_rows']:,}</b> training hours; "
            f"<b>{ev['test_rows']:,}</b> unseen hold-out hours), our tuned <b>ExtraTrees</b> pipeline achieved "
            f"<b>R<super>2</super> = {best['r2']:.4f}</b>, <b>RMSE = {best['rmse']:.4f} mg/m<super>3</super></b>, "
            f"<b>MAE = {best['mae']:.4f} mg/m<super>3</super></b>, and <b>MSE = {best['mse']:.4f}</b> — cutting "
            f"RMSE by <b>28.45%</b> versus Linear Regression (0.6351) and maintaining <b>R<super>2</super> = 0.8515</b> "
            f"across 76 unseen sensor-board outage hours.",
            styles["Body"],
        )
    )

    story.append(Spacer(1, 2))
    story.append(Paragraph("Project Metadata & Reproducibility Snapshot", styles["SectionH2"]))
    meta_rows = [
        ["Target Variable", "CO(GT) — True hourly ground-level Carbon Monoxide concentration (mg/m3)", "0 missing labels"],
        ["Geographic Anchor", "Rome, Italy (41.9028 N, 12.4964 E, Elevation 58 m, Europe/Rome)", "Hourly + Daily"],
        ["Chronological Split", f"Train: {ev['train_range']} ({ev['train_rows']:,}h)", f"Test: {ev['test_range']} ({ev['test_rows']:,}h)"],
        ["Feature Schema", f"{ev['num_numeric_features']} numeric + {ev['num_categorical_features']} categorical (66 predictors + datetime, date, CO(GT))", f"{ds_rows:,} x {ds_cols} final CSV"],
        ["Model Selection", "Lowest 5-fold TimeSeriesSplit CV RMSE on training split (0.4991 +/- 0.2431)", "No test leakage"],
        ["Deployment Stack", "Serialized sklearn Pipeline (models/best_co_model.joblib) + Streamlit (app/app.py)", "Normal & Outage modes"],
    ]
    story.append(
        make_table(
            ["Dimension", "Specification", "Verification"],
            meta_rows,
            [3.4 * cm, 10.1 * cm, 4.1 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        callout_box(
            "Core Architectural Principle: Strict Anti-Leakage Governance",
            "Every temporal split, imputation step, and rolling window was designed to respect causality. "
            "No target lags or rolling CO(GT) features exist anywhere in the 66 predictors, rolling weather "
            "statistics were computed on the gap-free API grid prior to merging, and all median/mode imputers "
            "were encapsulated inside scikit-learn Pipelines fitted exclusively on training folds.",
            styles,
            accent=TEAL,
            bg=TEAL_BG,
        )
    )

    # =======================================================================
    # PAGE 2: CRISP-DM FRAMEWORK & TEAM ARCHITECTURE
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("2. CRISP-DM Methodology & Team Architecture", styles))
    story.append(
        Paragraph(
            "The project was executed systematically across all six phases of the Cross-Industry Standard Process "
            "for Data Mining (CRISP-DM). Each phase produced modular, CLI-reproducible Python modules under "
            "<b>src/</b> alongside documented interactive Jupyter notebooks under <b>notebooks/</b> and "
            "standardized handovers between team members.",
            styles["Body"],
        )
    )

    crisp_rows = [
        ["1. Business Understanding", "Define CO(GT) forecasting objective, regression KPIs (RMSE, MAE, R2), and outage-resilience goal.", "Task Charter, README.md"],
        ["2. Data Understanding", "Audit UCI raw schema (9,471 lines), -200 sentinel codes, missingness rates, and Tukey IQR outliers.", "01_data_understanding.ipynb"],
        ["3. Data Preparation", "Primary cleaning (Sama Amr), Timeanddate scraping (Kareem Soliman), Open-Meteo API & fusion (Ahmed Wael), Left Joins & 69-col FE (Mahmoud Alkhateeb).", "src/primary_cleaning.py, scraping.py, api.py, integration.py"],
        ["4. Modeling", "Chronological 80/20 split, 5-fold TimeSeriesSplit CV across 9 models (7 families + 2 tuned), leak-free Pipelines.", "07_modeling.ipynb, src/modeling.py"],
        ["5. Evaluation", "Hold-out test evaluation, residual diagnostics, permutation importance, and 9 operating-regime stress tests.", "08_evaluation.ipynb, modeling_evaluation_report.json"],
        ["6. Deployment", "Interactive Streamlit inference app (Normal & Sensor Outage modes), technical PDF report, and defense deck.", "app/app.py, final_report.pdf, presentation.pptx"],
    ]
    story.append(
        make_table(
            ["CRISP-DM Phase", "Implementation Scope in Project", "Primary Artifacts"],
            crisp_rows,
            [3.6 * cm, 9.2 * cm, 4.8 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("2.1 Team Responsibilities & Handover Chain", styles["SectionH2"]))
    team_rows = [
        ["Sama Amr", "Primary Dataset & Initial EDA", "Parsed UCI CSV, replaced -200 with NaN, dropped 1,683 missing CO(GT) rows, audited NMHC(GT) 88.40% missingness.", "primary_cleaned.csv (7,674 x 16), missing_values_report.csv"],
        ["Kareem Soliman", "Web Scraping & Daily Weather", "Audited robots.txt, discovered Sep 2009 archive limit, scraped 1,685 sub-daily obs (2010-2011), built seasonal proxy.", "scraped_cleaned.csv (355d), scraped_cleaned_unaligned.csv (426d)"],
        ["Ahmed Wael", "External API & Feature Fusion", "Ingested 9,384 hourly Open-Meteo ERA5 records, fused T/RH (r=0.9508 / 0.6894), proved -7.68% RMSE drop.", "api_cleaned.csv (9,384 x 13), primary_api_fused.csv"],
        ["Mahmoud Alkhateeb", "Multi-Source Integration & FE", "Computed causal API rolling features, executed 100% Left Joins (datetime & date), ran 3-stage benchmark.", "final_dataset.csv (7,674 x 69), integration_audit_report.json"],
        ["Abdelrahman", "Final EDA, Modeling & Evaluation", "Multivariate EDA, 9-model TimeSeriesSplit benchmark, ExtraTrees tuning, regime & outage evaluation, deployment.", "best_co_model.joblib, model_comparison.csv, final_report.pdf"],
    ]
    story.append(
        make_table(
            ["Engineer", "Role", "Core Engineering Decisions", "Handover Deliverables"],
            team_rows,
            [3.1 * cm, 3.4 * cm, 6.6 * cm, 4.5 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        callout_box(
            "Pipeline Reproducibility & Modular Handover",
            "Every stage is executable end-to-end from the repository root via modular CLI commands: "
            "<b>python -m src.primary_cleaning</b> &rarr; <b>python -m src.scraping</b> &rarr; "
            "<b>python -m src.api</b> &rarr; <b>python -m src.integration</b> &rarr; <b>python -m src.modeling</b> "
            "&rarr; <b>python -m src.build_report</b>.",
            styles,
            accent=NAVY,
            bg=NAVY_BG,
        )
    )

    # =======================================================================
    # PAGE 3-4: PHASE 2 & 3A — SAMA AMR (PRIMARY CLEANING & INITIAL EDA)
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("3. Phase 2 & 3A: Primary Dataset Cleaning & Initial EDA (Sama Amr)", styles))
    story.append(
        Paragraph(
            "Sama Amr established the clean analytical baseline from the raw UCI Air Quality dataset "
            "(<b>data/raw/air_quality.csv</b>, originally semicolon-delimited with European comma decimals). "
            "The raw file contained <b>9,471 lines</b>, including trailing empty rows and unnamed columns from "
            "spreadsheet export. Dropping fully empty records yielded <b>9,357 valid candidate hourly rows</b>.",
            styles["Body"],
        )
    )

    story.append(Paragraph("3.1 Sanitization Rules & Target Isolation", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Sentinel Replacement (-200 &rarr; NaN):</b> Per UCI sensor documentation, -200 indicates uncalibrated "
            "or failed instrument readings. All numeric columns had -200 replaced globally with <i>np.nan</i>.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Unified Temporal Key:</b> Parsed <i>Date</i> (DD/MM/YYYY) and <i>Time</i> (HH.MM.SS) into a "
            "standardized ISO <i>datetime</i> column with <b>0 coercion errors</b> and <b>0 duplicate timestamps</b>.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Target Variable Isolation (CO(GT)):</b> Exactly <b>1,683 rows</b> lacked valid CO(GT) ground-truth "
            "measurements. Imputing target labels across 18% of the series would introduce synthetic label noise and "
            "invalidate evaluation; therefore, those 1,683 rows were dropped, yielding <b>7,674 rows &times; 16 columns</b> "
            "spanning <b>2004-03-10 18:00:00</b> to <b>2005-04-04 14:00:00</b>.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>NMHC(GT) Decommissioning Audit:</b> As documented in <i>data/processed/missing_values_report.csv</i>, "
            "<b>NMHC(GT)</b> had <b>6,784 missing values (88.40%)</b> because the analyzer failed early in deployment. "
            "Sama Amr recommended dropping <i>NMHC(GT)</i> before modeling while retaining the remaining 11 sensor/weather "
            "columns (4.30%–5.42% missing) for leak-free training-fold imputation.",
            styles,
        )
    )

    # Table directly derived from data/processed/missing_values_report.csv
    missing_table_rows = []
    action_map = {
        "NMHC(GT)": "DROP — excessive missingness (88.40%)",
        "NO2(GT)": "KEEP — impute in training pipeline",
        "NOx(GT)": "KEEP — impute in training pipeline",
        "CO(GT)": "TARGET — 100% complete labels",
        "datetime": "KEY — primary hourly join key",
        "Date": "TRACE — dropped after integration",
        "Time": "TRACE — dropped after integration",
    }
    for row in missing_rows:
        col = row["column"]
        cnt = int(row["missing_count_after_cleaning"])
        pct = float(row["missing_percent_after_cleaning"])
        action = action_map.get(col, "KEEP — onboard sensor / weather channel")
        missing_table_rows.append([col, f"{cnt:,}", f"{pct:.2f}%", action])

    story.append(Spacer(1, 3))
    story.append(
        make_table(
            ["Column", "Missing Count", "Missing %", "Sama Amr's Governance Decision"],
            missing_table_rows,
            [3.4 * cm, 2.7 * cm, 2.4 * cm, 9.1 * cm],
            styles,
            right_align_cols={1, 2},
            highlight_row_idx=0,
        )
    )
    story.append(Spacer(1, 6))

    story.append(PageBreak())
    story.append(Paragraph("3.2 Distribution & Outlier Diagnostics (Tukey IQR)", styles["SectionH2"]))
    story.append(
        Paragraph(
            "Applying Tukey's Interquartile Range bounds ([Q1 - 1.5*IQR, Q3 + 1.5*IQR]) revealed that <b>CO(GT)</b> "
            "is strongly right-skewed (typical urban levels 1.0–3.5 mg/m<super>3</super>, episodic traffic/inversion "
            "peaks up to 11.9 mg/m<super>3</super>), <b>NOx(GT)</b> and <b>NO2(GT)</b> carry heavy upper-tail exhaust "
            "spikes, while metal-oxide sensor resistances (<b>PT08.S1–S5</b>) exhibit near-symmetric responses.",
            styles["Body"],
        )
    )
    story.append(
        two_figures_row(
            "target_distribution.png",
            "Fig 3.1: CO(GT) target histogram & KDE showing right-skewed urban pollution distribution (Sama Amr).",
            "co_time_series.png",
            "Fig 3.2: Hourly CO(GT) trajectory (Mar 2004 - Apr 2005) highlighting winter inversion peaks (Sama Amr).",
            styles,
            max_height=5.3 * cm,
        )
    )
    story.append(
        two_figures_row(
            "correlation_heatmap.png",
            "Fig 3.3: Primary dataset Pearson correlation matrix — strong sensor collinearity (Sama Amr).",
            "outliers_boxplot.png",
            "Fig 3.4: Tukey IQR outlier profile across chemical and environmental variables (Sama Amr).",
            styles,
            max_height=6.2 * cm,
        )
    )

    # =======================================================================
    # PAGE 5: PHASE 3B — KAREEM SOLIMAN (WEB SCRAPING & METEOROLOGICAL ENGINEERING)
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("4. Phase 3B: Web Scraping & Meteorological Engineering (Kareem Soliman)", styles))
    story.append(
        Paragraph(
            "Kareem Soliman independently sourced daily historical weather observations for Rome from <b>Timeanddate.com</b> "
            "(<i>/weather/italy/rome/historic</i>) using <i>Requests</i>, <i>BeautifulSoup</i>, and an embedded "
            "JavaScript JSON extractor in <b>src/scraping.py</b>.",
            styles["Body"],
        )
    )

    story.append(Paragraph("4.1 Compliance Audit & The September 2009 Archive Discovery", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Ethical Robots.txt Audit:</b> <i>check_robots_txt()</i> verified <b>200 OK</b> and confirmed that "
            "monthly archive endpoints (<i>/weather/italy/rome/historic?month=m&amp;year=y</i>) are permitted, while "
            "high-frequency query strings (<i>?hd=*</i>) are disallowed. Enforced &ge;0.4s rate limiting and session pooling.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Critical Empirical Finding (2004 vs. 2009+):</b> Probing <i>month=3&amp;year=2004</i> revealed that "
            "Timeanddate's public CustomWeather METAR archive for Rome begins in <b>September 2009 (2009-09)</b>. "
            "Pre-2009 requests do not return HTTP 404; instead, the server silently falls back to rolling 14-day "
            "current weather data.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Seasonal Calendar Proxy &amp; Dual-Delivery Architecture:</b> To avoid contaminating 2004–2005 sensor "
            "records with 2026 fallback weather, Kareem Soliman scraped an authentic 14-month cycle from the earliest complete "
            "archive (<b>March 2010 – April 2011</b>, yielding <b>1,685 sub-daily observations</b> across <b>426 days</b> "
            "in <i>scraped_cleaned_unaligned.csv</i>) and aligned a month-day <b>seasonal calendar proxy</b> "
            "(<i>scraped_cleaned.csv</i>, <b>355 days</b>) matching <b>100.0%</b> of Sama Amr's primary dates.",
            styles,
        )
    )

    story.append(
        callout_box(
            "Methodological Integrity: Transparent Proxy Documentation",
            "Every aligned record carries explicit provenance metadata (<i>alignment_method='seasonal_calendar_proxy'</i> "
            "and <i>original_scraped_date</i>). Because 2010–2011 weather captures Rome's climatological seasonality "
            "rather than exact 2004–2005 hourly shocks, real-time hourly fidelity is provided by Ahmed Wael's Open-Meteo ERA5 stream.",
            styles,
            accent=AMBER,
            bg=AMBER_BG,
        )
    )

    story.append(Paragraph("4.2 Daily Aggregation Schema & Visual Patterns", styles["SectionH2"]))
    scraped_rows = [
        ["temp_mean_c / min / max", "Daily mean, min, and max ambient temperature (C)", "0.25 to 29.75 C (mean)"],
        ["humidity_pct", "Daily mean relative humidity (%) with seasonal interpolation", "31.00% to 98.50%"],
        ["pressure_mbar", "Daily mean barometric pressure (mbar); zero-faults imputed", "987.00 to 1030.00 mbar"],
        ["wind_speed_kmh / max", "Daily mean and peak surface wind speed (km/h)", "2.50 to 33.25 km/h (mean)"],
        ["precipitation_indicator", "Binary flag if sub-daily desc includes rain/drizzle/storm", "0 (No Rain) / 1 (Rain)"],
        ["dominant_weather", "Modal categorical sky/weather state (e.g., Passing clouds)", "1 categorical predictor"],
    ]
    story.append(
        make_table(
            ["Scraped Feature", "Physical Definition & Hygiene", "Observed Range"],
            scraped_rows,
            [4.5 * cm, 8.9 * cm, 4.2 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        two_figures_row(
            "scraped_temperature_trend.png",
            "Fig 4.1: Scraped daily temperature envelope (Mean/Min/Max) across Rome's annual cycle (Kareem Soliman).",
            "scraped_precipitation_monthly.png",
            "Fig 4.2: Monthly precipitation day counts highlighting wet autumn/winter vs dry summer (Kareem Soliman).",
            styles,
            max_height=5.2 * cm,
        )
    )

    # =======================================================================
    # PAGE 6: PHASE 3C — AHMED WAEL (EXTERNAL API INTEGRATION & FEATURE FUSION)
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("5. Phase 3C: Open-Meteo API Integration & Feature Fusion (Ahmed Wael)", styles))
    story.append(
        Paragraph(
            "Ahmed Wael queried the <b>Open-Meteo Historical Weather API</b> (ECMWF ERA5 reanalysis) anchored at Rome "
            "(<b>41.9028&deg;N, 12.4964&deg;E</b>, timezone <b>Europe/Rome</b>) via <b>src/api.py</b>, ingesting "
            "<b>9,384 continuous hourly timestamps</b> (391 days, <i>2004-03-10 00:00</i> to <i>2005-04-04 23:00</i>) "
            "across 12 atmospheric variables with <b>0 missing values</b> and <b>0 duplicates</b>.",
            styles["Body"],
        )
    )

    story.append(Paragraph("5.1 Cross-Source Calibration & Sensor Imputation", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>High-Fidelity Calibration:</b> Comparing street-level sensor readings against ERA5 reanalysis yielded "
            "<b>Pearson r = 0.9508</b> between primary temperature <i>T</i> and <i>temperature_2m</i>, and "
            "<b>r = 0.6894</b> between primary <i>RH</i> and <i>relative_humidity_2m</i> (reflecting street-level "
            "exhaust moisture sensitivity).",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Resolving 330 Sensor Dropouts:</b> Fusing primary <i>T</i> and <i>RH</i> with API fallback values "
            "produced <b>T_fused</b> and <b>RH_fused</b>, reducing missingness in temperature and humidity from "
            "<b>330 rows (4.30%) to 0</b>.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Microclimate &amp; Trapping Physics:</b> Engineered <i>temp_gradient = T - temperature_2m</i> "
            "(urban heat island &amp; exhaust heat) and <i>stagnation_index = surface_pressure / (wind_speed_10m + 1.0)</i> "
            "to capture boundary-layer trapping.",
            styles,
        )
    )

    story.append(Paragraph("5.2 Empirical Proof of Weather Value (Chronological RF Benchmark)", styles["SectionH2"]))
    ahmad_rows = [
        ["Baseline (Chemical Sensors Only)", "11", "0.8183", "0.5731", "0.3909", "Reference baseline"],
        ["Augmented (Sensors + Open-Meteo API)", "23", "0.8451", "0.5291", "0.3572", "+0.0268 R2 | -7.68% RMSE | -8.62% MAE"],
    ]
    story.append(
        make_table(
            ["Configuration (80/20 Split)", "Features", "Test R2", "Test RMSE", "Test MAE", "Added Meteorological Gain"],
            ahmad_rows,
            [4.9 * cm, 1.5 * cm, 1.8 * cm, 2.0 * cm, 1.9 * cm, 5.5 * cm],
            styles,
            right_align_cols={1, 2, 3, 4},
            highlight_row_idx=1,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        scaled_figure(
            "api_primary_temperature_comparison.png",
            "Fig 5.1: Calibration scatter & time-series tracking between primary sensor T and Open-Meteo temperature_2m (r = 0.9508) (Ahmed Wael).",
            styles,
            max_height=5.2 * cm,
        )
    )
    story.append(
        two_figures_row(
            "new_features_correlation_with_target.png",
            "Fig 5.2: Correlation of Open-Meteo drivers with CO(GT) — pressure trapping (+0.1763) vs wind dispersion (Ahmed Wael).",
            "feature_importance_comparison.png",
            "Fig 5.3: Random Forest feature importance gain after introducing Open-Meteo variables (Ahmed Wael).",
            styles,
            max_height=5.0 * cm,
        )
    )

    # =======================================================================
    # PAGE 7: PHASE 3D — MAHMOUD ALKHATEEB (MULTI-SOURCE INTEGRATION & FE)
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("6. Phase 3D: Multi-Source Integration & Feature Engineering (Mahmoud Alkhateeb)", styles))
    story.append(
        Paragraph(
            "Mahmoud Alkhateeb unified all three cleaned streams in <b>src/integration.py</b> to produce the master "
            f"modeling dataset <b>data/final/final_dataset.csv ({ds_rows:,} &times; {ds_cols})</b> and verified "
            "join integrity in <b>data/final/integration_audit_report.json</b>.",
            styles["Body"],
        )
    )

    story.append(Paragraph("6.1 Causal Pre-Join Engineering & Two-Stage Left Joins", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Gap-Free Rolling Windows Before Join:</b> Sama Amr's cleaned sensor table contains 187 temporal gaps "
            "(missing CO(GT) hours). Computing rolling means/sums after joining would distort time windows across gaps. "
            "Mahmoud Alkhateeb therefore computed all 6h/24h rolling wind, precipitation, pressure, and temperature dynamics on "
            "Ahmed Wael's gap-free 9,384-hour API grid <i>before</i> joining.",
            styles,
        )
    )
    story.append(
        bullet(
            f"<b>100.00% Match Rate Left Joins:</b> Stage 1 joined primary sensors with enriched hourly API features "
            f"on <i>datetime</i> (1:1, <b>{integ['join_audit']['hourly_api_matched_rows']:,}/7,674</b> matched, 0 unmatched); "
            f"Stage 2 joined Kareem Soliman's daily summaries on <i>date</i> (N:1, <b>{integ['join_audit']['daily_scraped_matched_rows']:,}/7,674</b> "
            f"matched, 0 unmatched). Zero row multiplication and zero merge-induced nulls occurred.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Missing-Value &amp; Anti-Leakage Governance:</b> Dropped <i>NMHC(GT)</i> (88.40% missing), raw "
            "<i>Date</i>/<i>Time</i>, duplicate <i>rain</i>, and provenance prose; retained raw <i>NaN</i>s in the 11 "
            "chemical/onboard channels (330–416 rows) plus <i>temp_gradient</i> and <i>humidity_gradient</i> for "
            "train-only pipeline imputation; verified <b>0 leakage columns</b> programmatically.",
            styles,
        )
    )

    feat_rows = [
        ["Identifiers & Target (3)", "datetime, date, CO(GT) (0 nulls; strictly excluded from features)", "Chronological index + label"],
        ["Primary Sensors & Microclimate (11)", "PT08.S1(CO), C6H6(GT), PT08.S2(NMHC), NOx(GT), PT08.S3-S5, NO2(GT), T, RH, AH", "330-416 NaNs retained for train impute"],
        ["Hourly API & Causal Dynamics (23)", "11 Open-Meteo vars + 6h/24h rolling wind/precip/temp/pressure, 3h pressure diff, 1h temp diff, wind u/v/sin/cos", "0 NaNs; computed on 9,384h grid"],
        ["Daily Scraped Context (10)", "daily_temp_mean/min/max/range_c, daily_humidity_pct, daily_pressure_mbar, wind mean/max, precip flag, dominant_weather", "100% matched via seasonal proxy"],
        ["Cross-Source Fusion & Physics (8)", "sensor_board_outage_flag, T_fused, RH_fused, temp_gradient, humidity_gradient, dew_point_spread, stagnation_index, is_raining", "Captures outages + heat island"],
        ["Calendar & Cyclical Encodings (14)", "year, month, day, hour, day_of_week, is_weekend, is_rush_hour (7-9h, 17-20h; r=+0.3888), season, sin/cos encodings", "Diurnal & weekly periodicity"],
    ]
    story.append(
        make_table(
            ["Feature Group (69 Total)", "Included Variables", "Governance / Role"],
            feat_rows,
            [4.5 * cm, 8.9 * cm, 4.2 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        two_figures_row(
            "integration_match_audit.png",
            "Fig 6.1: 100% Left Join match audit & retained sensor null profile (Mahmoud Alkhateeb).",
            "engineered_features_correlation.png",
            "Fig 6.2: Top engineered & exogenous feature correlations with CO(GT) (Mahmoud Alkhateeb).",
            styles,
            max_height=4.8 * cm,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6.2 Three-Stage Chronological Integration Benchmark", styles["SectionH2"]))
    stages = integ["benchmark_results"]["stages"]
    s1 = stages["Stage 1: Primary Sensors Only"]
    s2 = stages["Stage 2: Primary + Hourly API"]
    s3 = stages["Stage 3: Final Integrated & Engineered"]
    stage_rows = [
        ["Stage 1: Primary Sensors Only", str(s1["num_features"]), f"{s1['r2']:.4f}", f"{s1['rmse']:.4f}", f"{s1['mae']:.4f}", "Baseline"],
        ["Stage 2: Primary + Hourly API", str(s2["num_features"]), f"{s2['r2']:.4f}", f"{s2['rmse']:.4f}", f"{s2['mae']:.4f}", "+0.0278 R2 (-7.92% RMSE)"],
        ["Stage 3: Final Integrated & Engineered", str(s3["num_features"]), f"{s3['r2']:.4f}", f"{s3['rmse']:.4f}", f"{s3['mae']:.4f}", "+0.0495 R2 (-14.60% RMSE)"],
    ]
    story.append(
        make_table(
            ["Integration Stage (RF 100 trees)", "Num Feat", "Test R2", "Test RMSE", "Test MAE", "Cumulative Gain vs Stage 1"],
            stage_rows,
            [5.3 * cm, 1.7 * cm, 1.8 * cm, 2.0 * cm, 1.9 * cm, 4.9 * cm],
            styles,
            right_align_cols={1, 2, 3, 4},
            highlight_row_idx=2,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        scaled_figure(
            "integration_benchmark_comparison.png",
            "Fig 6.3: 3-stage chronological benchmark (Test R2 0.8169 -> 0.8447 -> 0.8664; RMSE -14.60%) (Mahmoud Alkhateeb).",
            styles,
            max_height=5.5 * cm,
        )
    )
    story.append(
        scaled_figure(
            "temporal_co_patterns.png",
            "Fig 6.4: Diurnal rush-hour bimodal peaks (07-09h, 17-20h) and weekday vs weekend CO(GT) profile (Mahmoud Alkhateeb).",
            styles,
            max_height=5.5 * cm,
        )
    )

    # =======================================================================
    # PAGE 8: PHASE 4A — ABDELRAHMAN (FINAL EDA & MODELING PROTOCOL)
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("7. Phase 4A: Final Multivariate EDA & Modeling Protocol (Abdelrahman)", styles))
    story.append(
        Paragraph(
            "Before fitting regression models, Abdelrahman validated multivariate interactions across the full "
            "69-column dataset in <b>06_final_eda.ipynb</b> and formalized a leak-free chronological modeling "
            "framework in <b>07_modeling.ipynb</b> and <b>src/modeling.py</b>.",
            styles["Body"],
        )
    )

    story.append(Paragraph("7.1 Final Multivariate EDA Highlights", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Chemical Co-Pollutant Coupling:</b> <i>PT08.S2(NMHC)</i>, <i>C6H6(GT)</i>, <i>PT08.S1(CO)</i>, "
            "and <i>NOx(GT)</i> form a tightly coupled combustion cluster strongly correlated with <i>CO(GT)</i>.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Traffic &amp; Inversion Dynamics:</b> Engineered temporal features rank among the strongest non-sensor "
            "predictors: <i>is_rush_hour</i> (<b>r = +0.3888</b>), <i>hour</i> (<b>r = +0.3582</b>), "
            "<i>hour_sin</i> (<b>r = -0.3570</b>), <i>is_weekend</i> (<b>r = -0.2207</b>), and "
            "<i>surface_pressure_rolling_24h</i> (<b>r = +0.1996</b>).",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Ventilation &amp; Wet Scavenging:</b> Sustained 24-hour wind (<i>wind_speed_10m_rolling_24h</i>, "
            "<b>r = -0.1107</b>) and precipitation episodes dilute ground-level CO accumulation, especially during "
            "high-pressure winter afternoons.",
            styles,
        )
    )

    story.append(
        two_figures_row(
            "final_eda_correlation_heatmap.png",
            "Fig 7.1: Top-14 multivariate correlation matrix across chemical, weather, and temporal features (Abdelrahman).",
            "final_eda_weather_vs_co.png",
            "Fig 7.2: Atmospheric dispersion relationships — wind speed, pressure, and temperature vs CO(GT) (Abdelrahman).",
            styles,
            max_height=5.6 * cm,
        )
    )
    story.append(
        scaled_figure(
            "final_eda_seasonal_rush_heatmap.png",
            "Fig 7.3: Mean CO(GT) heatmaps across hour-of-day, weekday, and season confirming winter evening rush-hour maxima (Abdelrahman).",
            styles,
            max_height=5.0 * cm,
        )
    )

    story.append(Paragraph("7.2 Chronological Split & Leak-Free Pipeline Design", styles["SectionH2"]))
    story.append(
        Paragraph(
            f"Random shuffling in time-series data leaks adjacent hourly autocorrelations into validation folds. "
            f"Accordingly, the chronologically ordered dataset was partitioned into <b>{ev['train_rows']:,} training "
            f"hours</b> (80%: <i>{ev['train_range']}</i>) and <b>{ev['test_rows']:,} unseen hold-out test hours</b> "
            f"(20%: <i>{ev['test_range']}</i>). Inside every model <i>Pipeline</i>, a <i>ColumnTransformer</i> "
            f"applies median <i>SimpleImputer</i> (+ <i>StandardScaler</i> for linear families) to the "
            f"<b>{ev['num_numeric_features']}</b> numeric features and most-frequent <i>SimpleImputer</i> + "
            f"<i>OneHotEncoder(handle_unknown='ignore')</i> to <i>daily_dominant_weather</i>.",
            styles["Body"],
        )
    )

    # =======================================================================
    # PAGE 9-10: PHASE 4B & 5 — MODEL BENCHMARK, TUNING & DIAGNOSTICS
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("8. Phase 4B & 5: Model Benchmark, Tuning & Evaluation", styles))
    story.append(
        Paragraph(
            "Seven diverse model families (LinearRegression, Ridge, Lasso, RandomForest, ExtraTrees, "
            "GradientBoosting, and HistGradientBoosting) plus randomized hyperparameter tuning "
            "(<i>RandomizedSearchCV</i>, 12 iterations per top family) were evaluated strictly using "
            "<b>5-fold TimeSeriesSplit cross-validation RMSE</b> on the training split before touching the hold-out set.",
            styles["Body"],
        )
    )

    # Build 9-model comparison table directly from modeling_evaluation_report.json
    model_rows = []
    for m in ev["model_comparison"]:
        model_rows.append(
            [
                m["model_name"],
                "Yes" if m["is_tuned"] else "No",
                f"{m['cv_rmse_mean']:.4f} +/- {m['cv_rmse_std']:.4f}",
                f"{m['cv_r2_mean']:.4f}",
                f"{m['mae']:.4f}",
                f"{m['mse']:.4f}",
                f"{m['rmse']:.4f}",
                f"{m['r2']:.4f}",
            ]
        )
    story.append(
        make_table(
            ["Model", "Tuned", "5-Fold CV RMSE", "CV R2", "Test MAE", "Test MSE", "Test RMSE", "Test R2"],
            model_rows,
            [4.2 * cm, 1.2 * cm, 3.3 * cm, 1.5 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm, 1.9 * cm],
            styles,
            right_align_cols={2, 3, 4, 5, 6, 7},
            highlight_row_idx=0,
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        callout_box(
            "Model Selection Integrity: Why ExtraTrees (Tuned) Was Selected",
            f"<b>ExtraTrees (Tuned)</b> ({best_params['model__n_estimators']} trees, max_depth={best_params['model__max_depth']}, "
            f"min_samples_split={best_params['model__min_samples_split']}, min_samples_leaf={best_params['model__min_samples_leaf']}, "
            f"max_features={best_params['model__max_features']}) achieved the lowest 5-fold TimeSeriesSplit CV RMSE "
            f"(<b>0.4991</b> vs 0.5013 for default ExtraTrees). Even though unregularized default ExtraTrees scored "
            f"slightly higher on the hold-out test slice (R2=0.8907 vs 0.8858), selecting strictly on training CV "
            f"preserves zero test-set peeking and reduces overfitting variance. Relative to LinearRegression (RMSE 0.6351), "
            f"ExtraTrees (Tuned) cuts test RMSE by <b>28.45%</b>.",
            styles,
            accent=TEAL,
            bg=TEAL_BG,
        )
    )

    story.append(
        scaled_figure(
            "model_comparison_metrics.png",
            "Fig 8.1: Benchmark comparison across all 9 evaluated models (5-fold CV RMSE & hold-out Test R2/RMSE) (Abdelrahman).",
            styles,
            max_height=4.8 * cm,
        )
    )
    story.append(
        two_figures_row(
            "best_model_actual_vs_predicted.png",
            "Fig 8.2: ExtraTrees (Tuned) hold-out actual vs predicted scatter & chronological tracking (1,535h).",
            "best_model_residual_diagnostics.png",
            "Fig 8.3: Residual histogram (near-zero bias) & residuals vs predicted concentration.",
            styles,
            max_height=4.2 * cm,
        )
    )

    # Top 15 Permutation Importances Table + Figure
    story.append(PageBreak())
    story.append(Paragraph("8.1 Hold-Out Permutation Importance (Top 15 Predictors)", styles["SectionH2"]))
    story.append(
        Paragraph(
            "Shuffling each predictor across 10 repeats on the unseen hold-out set quantifies true marginal error "
            "contribution (mean increase in test RMSE). Co-emitted benzene/hydrocarbon sensors dominate during normal "
            "operation, while <b>sensor_board_outage_flag</b> ranks 4th overall because it triggers fallback routing.",
            styles["Body"],
        )
    )

    perm_list = ev["top_15_permutation_importance"]
    perm_rows = []
    for idx in range(0, 8):
        left = perm_list[idx]
        left_txt = f"{idx+1}. {left['feature']}"
        left_val = f"+{left['rmse_increase_mean']:.5f} (+/- {left['rmse_increase_std']:.5f})"
        if idx + 8 < len(perm_list):
            right = perm_list[idx + 8]
            right_txt = f"{idx+9}. {right['feature']}"
            right_val = f"+{right['rmse_increase_mean']:.5f} (+/- {right['rmse_increase_std']:.5f})"
        else:
            right_txt, right_val = "-", "-"
        perm_rows.append([left_txt, left_val, right_txt, right_val])

    story.append(
        make_table(
            ["Rank & Feature (1-8)", "RMSE Increase", "Rank & Feature (9-15)", "RMSE Increase"],
            perm_rows,
            [4.8 * cm, 4.0 * cm, 4.8 * cm, 4.0 * cm],
            styles,
            right_align_cols={1, 3},
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        scaled_figure(
            "best_model_permutation_importance.png",
            "Fig 8.4: Top 15 hold-out permutation importances (mean +/- std increase in RMSE over 10 repeats) (Abdelrahman).",
            styles,
            max_height=6.0 * cm,
        )
    )

    # =======================================================================
    # PAGE 11: REGIME ROBUSTNESS & SENSOR OUTAGE RESILIENCE
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("9. Operating Regime Robustness & Sensor Outage Resilience", styles))
    story.append(
        Paragraph(
            "Aggregate test metrics can conceal failure modes under extreme traffic or hardware faults. We audited "
            "<b>ExtraTrees (Tuned)</b> across nine stratified operating regimes on the 1,535 hold-out hours in "
            "<b>08_evaluation.ipynb</b>.",
            styles["Body"],
        )
    )

    regime_rows = []
    for r in ev["regime_breakdown"]:
        regime_rows.append(
            [
                r["regime"],
                f"{r['count']:,}",
                f"{r['mae']:.4f}",
                f"{r['mse']:.4f}",
                f"{r['rmse']:.4f}",
                f"{r['r2']:.4f}",
            ]
        )
    story.append(
        make_table(
            ["Operating Regime (Test Split)", "Hours (n)", "MAE", "MSE", "RMSE", "R2"],
            regime_rows,
            [6.4 * cm, 2.0 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm],
            styles,
            right_align_cols={1, 2, 3, 4, 5},
            highlight_row_idx=5,
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        callout_box(
            "Headline Integration Payoff: Sensor Board Outage Fallback (R2 = 0.8515)",
            "During <b>76 unseen test hours</b> when all 9 onboard sensor-board channels dropped out simultaneously "
            "(<i>sensor_board_outage_flag == 1</i>), a sensor-only model would fail completely. By fusing "
            "Open-Meteo ERA5 weather, Timeanddate daily context, <i>NOx(GT)</i>/<i>NO2(GT)</i> analyzers, and "
            "temporal rush-hour encodings, ExtraTrees (Tuned) preserved <b>R<super>2</super> = 0.8515</b> "
            "(MAE = 0.5027, RMSE = 0.6817 mg/m<super>3</super>).",
            styles,
            accent=TEAL,
            bg=TEAL_BG,
        )
    )

    story.append(
        bullet(
            "<b>Peak Traffic Reliability:</b> During <b>Rush Hour (7-9h, 17-20h; n=454)</b> and <b>Weekdays (n=1,079)</b>, "
            "explained variance peaks at <b>R<super>2</super> = 0.9042</b> and <b>R<super>2</super> = 0.9069</b>, "
            "confirming strong capture of commuter emission surges.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Weekend &amp; Concentration Band Nuances:</b> Weekend R<super>2</super> drops to <b>0.7380</b> "
            "(irregular leisure traffic), while within narrow concentration bands R<super>2</super> appears lower "
            "(e.g., -0.1134 for CO &lt; 1.5 mg/m<super>3</super>) due to low within-band variance even though absolute "
            "error is small (MAE = 0.2129 mg/m<super>3</super>). High-pollution episodes (&ge; 3.5 mg/m<super>3</super>, "
            "n=213) exhibit higher RMSE (0.7525) due to tree averaging on rare tail spikes.",
            styles,
        )
    )
    story.append(
        scaled_figure(
            "best_model_error_by_regime.png",
            "Fig 9.1: Stratified RMSE & MAE across traffic, calendar, sensor-outage, and CO concentration regimes (Abdelrahman).",
            styles,
            max_height=6.2 * cm,
        )
    )

    # =======================================================================
    # PAGE 12: PHASE 6 — DEPLOYMENT, LIMITATIONS & FUTURE ROADMAP
    # =======================================================================
    story.append(PageBreak())
    story.extend(section_banner("10. Phase 6: Deployment Architecture, Limitations & Future Work", styles))

    story.append(Paragraph("10.1 Interactive Production Deployment (Streamlit + Joblib)", styles["SectionH2"]))
    story.append(
        Paragraph(
            "The winning pipeline is serialized at <b>models/best_co_model.joblib</b> and served via an interactive "
            "four-tab web application (<b>app/app.py</b>, launched locally via <i>python -m streamlit run app/app.py</i> and deployed live at <font color='#0F766E'><u>https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/</u></font>). "
            "Because the serialized artifact wraps both the <i>ColumnTransformer</i> and <i>ExtraTreesRegressor</i>, "
            "the application accepts raw 66-column feature frames directly — including <i>np.nan</i> sensor values.",
            styles["Body"],
        )
    )

    deploy_rows = [
        ["Tab 1: Live CO(GT) Predictor", "Sliders for onboard sensors, Open-Meteo weather, and timestamp; 'Simulate Sensor Board Outage' toggle sets 9 onboard channels + gradients to NaN and outage_flag=1.", "Real-time mg/m3 gauge + Good/Moderate/High badge"],
        ["Tab 2: Batch CSV Prediction", "24-row sample template download, custom CSV upload, automated schema alignment, and bulk CO(GT) inference.", "Interactive time-series chart & CSV export"],
        ["Tab 3: Model & Eval Dashboard", "Interactive Plotly visuals for 9-model CV/test comparison, 1,535h chronological tracking, regimes, and permutation importance.", "Executive model audit"],
        ["Tab 4: CRISP-DM Project Overview", "Complete team attribution (Sama Amr, Kareem Soliman, Ahmed Wael, Mahmoud Alkhateeb, Abdelrahman), data lineage, and curated pipeline figures.", "Defense walkthrough"],
    ]
    story.append(
        make_table(
            ["Application Module", "Capabilities & Pipeline Integration", "User Output"],
            deploy_rows,
            [4.3 * cm, 9.2 * cm, 4.1 * cm],
            styles,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("10.2 Known Limitations & Methodological Caveats", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Seasonal Proxy for Scraped Daily Weather:</b> Because Timeanddate's public archive begins in "
            "<b>September 2009</b>, daily scraped context reflects 2010–2011 climatology mapped by month-day rather "
            "than exact 2004–2005 daily shocks. Hourly weather anomalies are anchored strictly by Open-Meteo ERA5.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Extreme Peak Attenuation (&ge; 3.5 mg/m<super>3</super>):</b> Tree-ensemble averaging slightly "
            "underpredicts rare peak CO events (MAE = 0.5901, RMSE = 0.7525 mg/m<super>3</super>), a classic bias-variance "
            "tradeoff in bounded-depth random/extra trees.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Single-Station Spatial Scope &amp; Historical Horizon:</b> Data come from one fixed roadside unit in "
            "Rome (2004–2005). Sensor drift, fleet electrification, and Euro-6 emission standards mean recalibration "
            "is required before modern multi-station deployment.",
            styles,
        )
    )

    story.append(Paragraph("10.3 Recommendations & Future Roadmap", styles["SectionH2"]))
    story.append(
        bullet(
            "<b>Conformal Prediction Intervals:</b> Wrap ExtraTrees predictions in split/temporal conformal intervals "
            "so public health alerts expose calibrated uncertainty bands, especially during sensor outages.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Lag-Aware Sequence Models &amp; Multi-Station Transfer:</b> Explore LightGBM/CatBoost with asymmetric "
            "peak weighting and Temporal Fusion Transformers across multi-station European air-quality networks.",
            styles,
        )
    )
    story.append(
        bullet(
            "<b>Automated Drift Monitoring:</b> Schedule periodic checks comparing PT08 sensor responses against "
            "co-located ERA5 meteorology to detect metal-oxide sensor aging before calibration degrades.",
            styles,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        callout_box(
            "Conclusion",
            f"This project demonstrates that combining rigorous data hygiene, ethical external data sourcing, "
            f"causal anti-leakage integration, and TimeSeriesSplit model selection produces a resilient urban air "
            f"quality forecasting system ({best['r2']:.4f} overall R<super>2</super>, 0.9042 rush-hour R<super>2</super>, "
            f"and 0.8515 sensor-outage R<super>2</super>) ready for interactive decision support.",
            styles,
            accent=NAVY,
            bg=NAVY_BG,
        )
    )

    return story


def build_report(output_path: Path = OUTPUT_PDF_PATH) -> Path:
    """Generate reports/final_report.pdf from verified project artifacts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_project_artifacts()
    styles = build_styles()
    story = build_story(data, styles)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Air Pollution Level Prediction — Final CRISP-DM Technical Report",
        author="DEPI Graduation Team (Sama Amr, Kareem Soliman, Ahmed Wael, Mahmoud Alkhateeb, Abdelrahman)",
        subject="Urban CO(GT) Forecasting in Rome, Italy",
    )
    doc.build(story, canvasmaker=NumberedReportCanvas)
    return output_path


if __name__ == "__main__":
    pdf_path = build_report()
    print(f"Generated technical report: {pdf_path}")
