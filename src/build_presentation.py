"""Build the 16:9 widescreen graduation defense presentation for Air Pollution Level Prediction.

Usage:
    python -m src.build_presentation

Reads verified metrics from:
    - reports/modeling_evaluation_report.json
    - data/final/integration_audit_report.json
    - reports/model_comparison.csv
Embeds figures from reports/figures/ and writes presentation/presentation.pptx.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


# ---------------------------------------------------------------------------
# Paths & Palette
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
AUDIT_PATH = ROOT_DIR / "data" / "final" / "integration_audit_report.json"
MODEL_REPORT_PATH = REPORTS_DIR / "modeling_evaluation_report.json"
MODEL_CMP_PATH = REPORTS_DIR / "model_comparison.csv"
OUT_DIR = ROOT_DIR / "presentation"
OUT_PATH = OUT_DIR / "presentation.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 14
FONT_FAMILY = "Calibri"

NAVY_DARK = RGBColor(0x0B, 0x1D, 0x3A)
NAVY = RGBColor(0x13, 0x2F, 0x57)
NAVY_MID = RGBColor(0x1E, 0x40, 0x72)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_DARK = RGBColor(0x0F, 0x76, 0x6E)
TEAL_LIGHT = RGBColor(0xE6, 0xF4, 0xF1)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_BRIGHT = RGBColor(0xF5, 0x9E, 0x0B)
AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
SLATE_BG = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)
SUCCESS = RGBColor(0x05, 0x96, 0x69)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_project_metrics() -> dict:
    """Load factual project metrics from JSON/CSV reports."""
    with MODEL_REPORT_PATH.open("r", encoding="utf-8") as f:
        model_report = json.load(f)
    with AUDIT_PATH.open("r", encoding="utf-8") as f:
        audit_report = json.load(f)
    with MODEL_CMP_PATH.open("r", encoding="utf-8") as f:
        model_rows = list(csv.DictReader(f))
    return {
        "model": model_report,
        "audit": audit_report,
        "comparison_rows": model_rows,
    }


# ---------------------------------------------------------------------------
# Low-Level Slide & Shape Helpers
# ---------------------------------------------------------------------------
def new_blank_slide(prs: Presentation, bg_color: RGBColor = SLATE_BG):
    """Add a blank slide with a solid background fill."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = bg_color
    return slide


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor | None = WHITE,
    border_color: RGBColor | None = None,
    border_pt: float = 0.75,
    rounded: bool = False,
):
    """Create a rectangle or rounded rectangle shape."""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        shape.adjustments[0] = 0.04
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()

    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: int = 12,
    bold: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr: float = 0.05,
    margin_tb: float = 0.03,
):
    """Add a single-text text box with clean margins and wrapping."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_FAMILY
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[tuple[str, str] | str],
    font_size: int = 11,
    space_after: int = 5,
    bullet_char: str = "▸ ",
    accent_color: RGBColor = TEAL,
    text_color: RGBColor = TEXT_DARK,
):
    """Add formatted bullets where each item can be 'text' or ('Bold Lead:', 'rest')."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12

        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_FAMILY
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = accent_color

        if isinstance(item, tuple):
            lead, body = item
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_FAMILY
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = NAVY

            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_FAMILY
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = text_color
        else:
            r_body = p.add_run()
            r_body.text = item
            r_body.font.name = FONT_FAMILY
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = text_color
    return tb


def add_header_footer(
    slide,
    slide_num: int,
    section_tag: str,
    title: str,
    subtitle: str = "",
    tag_color: RGBColor = TEAL,
):
    """Standardized top header band and bottom footer bar."""
    # Top navy bar
    add_rect(slide, 0, 0, 13.333, 0.90, fill_color=NAVY)
    add_rect(slide, 0, 0.90, 13.333, 0.045, fill_color=TEAL)

    # Section pill
    pill_w = max(1.5, min(2.8, 0.12 * len(section_tag) + 0.4))
    add_rect(slide, 0.45, 0.14, pill_w, 0.24, fill_color=tag_color, rounded=True)
    add_textbox(
        slide,
        0.45,
        0.14,
        pill_w,
        0.24,
        section_tag.upper(),
        font_size=8,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02,
        margin_tb=0.0,
    )

    # Title & subtitle
    add_textbox(
        slide,
        0.45,
        0.40,
        9.2,
        0.44,
        title,
        font_size=21,
        bold=True,
        color=WHITE,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    if subtitle:
        add_textbox(
            slide,
            9.5,
            0.22,
            3.4,
            0.56,
            subtitle,
            font_size=10,
            bold=False,
            color=RGBColor(0xCB, 0xD5, 0xE1),
            align=PP_ALIGN.RIGHT,
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr=0.0,
            margin_tb=0.0,
        )

    # Footer separator & text
    add_rect(slide, 0.45, 7.12, 12.43, 0.015, fill_color=BORDER)
    add_textbox(
        slide,
        0.45,
        7.15,
        9.0,
        0.26,
        "DEPI Graduation Project  |  Air Pollution Level Prediction (Rome, Italy — CRISP-DM Pipeline)",
        font_size=9,
        color=TEXT_MUTED,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    add_textbox(
        slide,
        11.2,
        7.15,
        1.68,
        0.26,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        font_size=9,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
        margin_tb=0.0,
    )


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    sublabel: str = "",
    accent: RGBColor = TEAL,
    bg_color: RGBColor = WHITE,
    value_size: int = 22,
):
    """Draw a compact KPI metric card with a top accent stripe."""
    add_rect(slide, left, top, width, height, fill_color=bg_color, border_color=BORDER, rounded=True)
    add_rect(slide, left + 0.08, top + 0.04, width - 0.16, 0.05, fill_color=accent)
    add_textbox(
        slide,
        left + 0.12,
        top + 0.12,
        width - 0.24,
        0.44,
        value,
        font_size=value_size,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02,
        margin_tb=0.0,
    )
    add_textbox(
        slide,
        left + 0.12,
        top + 0.56,
        width - 0.24,
        0.28,
        label,
        font_size=10,
        bold=True,
        color=accent,
        margin_lr=0.02,
        margin_tb=0.0,
    )
    if sublabel:
        add_textbox(
            slide,
            left + 0.12,
            top + 0.83,
            width - 0.24,
            max(0.24, height - 0.88),
            sublabel,
            font_size=9,
            color=TEXT_MUTED,
            margin_lr=0.02,
            margin_tb=0.0,
        )


def add_card_with_header(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    header_title: str,
    header_color: RGBColor = NAVY,
    bg_color: RGBColor = WHITE,
):
    """Draw a bordered card with a solid colored header bar."""
    add_rect(slide, left, top, width, height, fill_color=bg_color, border_color=BORDER, rounded=True)
    add_rect(slide, left, top, width, 0.36, fill_color=header_color)
    add_textbox(
        slide,
        left + 0.12,
        top,
        width - 0.24,
        0.36,
        header_title,
        font_size=11,
        bold=True,
        color=WHITE,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02,
        margin_tb=0.0,
    )


def add_picture_fit(
    slide,
    filename: str,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    caption: str = "",
):
    """Embed a PNG preserving exact aspect ratio inside a white bordered container."""
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure required by presentation: {img_path}")

    # Card frame
    add_rect(slide, left, top, max_w, max_h, fill_color=WHITE, border_color=BORDER, rounded=True)

    cap_h = 0.26 if caption else 0.0
    pad_x = 0.08
    pad_top = 0.08
    pad_bot = 0.06
    avail_w = max_w - 2 * pad_x
    avail_h = max_h - pad_top - pad_bot - cap_h

    with Image.open(img_path) as im:
        px_w, px_h = im.size
    aspect = px_w / px_h

    if avail_w / avail_h >= aspect:
        draw_h = avail_h
        draw_w = draw_h * aspect
    else:
        draw_w = avail_w
        draw_h = draw_w / aspect

    img_x = left + pad_x + (avail_w - draw_w) / 2.0
    img_y = top + pad_top + (avail_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(img_x), Inches(img_y), Inches(draw_w), Inches(draw_h))

    if caption:
        add_textbox(
            slide,
            left + 0.08,
            top + max_h - cap_h - 0.02,
            max_w - 0.16,
            cap_h,
            caption,
            font_size=9,
            bold=True,
            color=TEXT_MUTED,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            margin_lr=0.02,
            margin_tb=0.0,
        )


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    font_size: int = 9,
    highlight_row: int | None = None,
    right_align_from: int = 99,
):
    """Add a formatted data table with navy header and optional highlighted row."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table

    if col_widths is not None:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx >= right_align_from else PP_ALIGN.LEFT
        run = p.add_run()
        run.text = h_text
        run.font.name = FONT_FAMILY
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = WHITE

    # Body
    for r_idx, row in enumerate(rows):
        is_hi = highlight_row is not None and r_idx == highlight_row
        bg = TEAL_LIGHT if is_hi else (WHITE if r_idx % 2 == 0 else ROW_ALT)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx >= right_align_from else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            run.font.name = FONT_FAMILY
            run.font.size = Pt(font_size)
            run.font.bold = is_hi or (c_idx == 0 and is_hi)
            run.font.color.rgb = TEAL_DARK if is_hi else TEXT_DARK
    return table_shape


# ---------------------------------------------------------------------------
# Individual Slide Builders (14 Slides)
# ---------------------------------------------------------------------------
def build_slide_01_cover(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs, bg_color=NAVY_DARK)
    # Geometric accent bands
    add_rect(slide, 0, 0, 0.22, 7.5, fill_color=TEAL)
    add_rect(slide, 0.22, 0, 0.06, 7.5, fill_color=AMBER_BRIGHT)
    add_rect(slide, 9.65, 0, 3.683, 7.5, fill_color=NAVY)

    # Badge
    add_rect(slide, 0.75, 0.72, 4.35, 0.34, fill_color=TEAL, rounded=True)
    add_textbox(
        slide,
        0.75,
        0.72,
        4.35,
        0.34,
        "DIGITAL EGYPT PIONEERS INITIATIVE (DEPI)  •  GRADUATION DEFENSE",
        font_size=9,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Main Title
    add_textbox(
        slide,
        0.75,
        1.32,
        8.6,
        1.55,
        "Urban Air Pollution\nLevel Prediction",
        font_size=44,
        bold=True,
        color=WHITE,
        margin_lr=0.0,
    )
    add_textbox(
        slide,
        0.75,
        3.05,
        8.5,
        0.85,
        "Multi-Source CRISP-DM Machine Learning Pipeline for Ground-Level Carbon Monoxide (CO(GT))\nForecasting & Sensor-Outage Resilience in Rome, Italy",
        font_size=15,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        margin_lr=0.0,
    )

    # Accent divider
    add_rect(slide, 0.75, 4.05, 2.4, 0.05, fill_color=AMBER_BRIGHT)

    # Team strip
    add_textbox(
        slide,
        0.75,
        4.30,
        8.5,
        0.30,
        "PROJECT TEAM",
        font_size=10,
        bold=True,
        color=AMBER_BRIGHT,
        margin_lr=0.0,
    )
    team = [
        ("Sama Amr", "Primary Cleaning & EDA"),
        ("Kareem Soliman", "Web Scraping"),
        ("Ahmed Wael", "Open-Meteo API & Fusion"),
        ("Mahmoud Alkhateeb", "Integration & Features"),
        ("Abdelrahman", "Modeling & Evaluation"),
    ]
    for idx, (name, role) in enumerate(team):
        bx = 0.75 + idx * 1.72
        add_rect(slide, bx, 4.65, 1.62, 1.12, fill_color=NAVY_MID, border_color=TEAL, border_pt=0.8, rounded=True)
        add_textbox(slide, bx + 0.07, 4.72, 1.48, 0.48, name, font_size=10, bold=True, color=WHITE, margin_lr=0.0)
        add_textbox(slide, bx + 0.07, 5.22, 1.48, 0.48, role, font_size=8.5, color=RGBColor(0xCB, 0xD5, 0xE1), margin_lr=0.0)

    # Footer metadata on dark cover
    add_textbox(
        slide,
        0.75,
        6.55,
        8.5,
        0.45,
        "Dataset Window: Mar 2004 – Apr 2005  |  Chronological 80/20 Split  |  Production Deployment: Streamlit + ExtraTrees",
        font_size=10,
        color=RGBColor(0x94, 0xA3, 0xB8),
        margin_lr=0.0,
    )

    # Right Hero KPI Panel
    best = m["model"]["best_model_test_metrics"]
    shape = m["model"]["dataset_shape"]
    outage = next(r for r in m["model"]["regime_breakdown"] if "Sensor Outage" in r["regime"])

    add_textbox(
        slide,
        9.95,
        0.75,
        3.1,
        0.35,
        "KEY DEFENSE METRICS",
        font_size=11,
        bold=True,
        color=AMBER_BRIGHT,
    )
    kpis = [
        (f"R² = {best['r2']:.4f}", "Winning Test Accuracy", f"ExtraTrees (Tuned) | RMSE {best['rmse']:.4f} mg/m³", TEAL),
        (f"{shape[0]:,} × {shape[1]}", "Master Integrated Dataset", "3 fused sources • 0 merge nulls • 0 leakage", AMBER_BRIGHT),
        (f"R² = {outage['r2']:.4f}", "Sensor-Outage Fallback", f"{outage['count']} unseen outage hours (weather + NOx)", TEAL),
        ("−28.45%", "RMSE vs Linear Baseline", f"0.6351 → {best['rmse']:.4f} mg/m³ (MAE {best['mae']:.4f})", AMBER_BRIGHT),
    ]
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        ky = 1.25 + i * 1.42
        add_rect(slide, 9.95, ky, 3.05, 1.22, fill_color=NAVY_DARK, border_color=acc, border_pt=1.0, rounded=True)
        add_textbox(slide, 10.10, ky + 0.10, 2.75, 0.42, val, font_size=22, bold=True, color=WHITE, margin_lr=0.0)
        add_textbox(slide, 10.10, ky + 0.54, 2.75, 0.24, lbl, font_size=10, bold=True, color=acc, margin_lr=0.0)
        add_textbox(slide, 10.10, ky + 0.79, 2.75, 0.34, sub, font_size=9, color=RGBColor(0xCB, 0xD5, 0xE1), margin_lr=0.0)


def build_slide_02_problem(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        2,
        "Business Understanding",
        "Problem Statement & Project Objectives",
        "Rome Road-Level Air Quality Challenge",
    )

    # Top KPI strip
    add_kpi_card(slide, 0.45, 1.12, 2.95, 1.22, "CO(GT) mg/m³", "Target Variable", "Ground-truth hourly carbon monoxide", TEAL)
    add_kpi_card(slide, 3.60, 1.12, 2.95, 1.22, "1,683 Dropped", "Missing Target Labels", "Excluded to avoid synthetic label noise", AMBER)
    add_kpi_card(slide, 6.75, 1.12, 2.95, 1.22, "330–416 hrs", "Sensor-Board Dropouts", "Simultaneous onboard chemical/weather outages", NAVY)
    add_kpi_card(slide, 9.90, 1.12, 2.98, 1.22, "11.9 mg/m³", "Peak Pollution Spike", "Severe winter stagnation & rush-hour events", AMBER)

    # Left Card: Problem Context
    add_card_with_header(slide, 0.45, 2.55, 6.05, 4.35, "Why Ground-Level CO Forecasting Matters", NAVY)
    add_bullets(
        slide,
        0.65,
        3.05,
        5.65,
        3.65,
        [
            ("Public Health Risk:", "Street-level Carbon Monoxide impairs oxygen delivery and spikes during commuter rush hours and thermal inversions."),
            ("Hardware Drift & Outages:", "Metal-oxide chemical sensors suffer periodic board dropouts (330 simultaneous NaN hours) and long-term decommissioning (NMHC 88.40% missing)."),
            ("Meteorological Blind Spot:", "Chemical sensors alone cannot observe regional pressure trapping, wind advection, or precipitation scavenging."),
            ("Leakage Hazard:", "Time-series pollution models require strict chronological splitting and causal lag computation—no random shuffling."),
        ],
        font_size=12,
        space_after=10,
    )

    # Right Card: Concrete Objectives
    add_card_with_header(slide, 6.80, 2.55, 6.08, 4.35, "Core Engineering Objectives & Success Criteria", TEAL)
    add_bullets(
        slide,
        7.00,
        3.05,
        5.68,
        3.65,
        [
            ("Multi-Source Fusion:", "Combine UCI chemical sensors with Open-Meteo ERA5 hourly reanalysis and Timeanddate.com daily weather (7,674 × 69)."),
            ("Zero Data Leakage:", "Enforce chronological 80/20 split (6,139 train / 1,535 test), train-only imputation inside sklearn Pipelines, and zero target lags."),
            ("Outage Resilience:", "Maintain high predictive accuracy when onboard sensor channels drop out simultaneously via weather + NOx fallback."),
            ("End-to-End Delivery:", "Deliver reproducible CLI modules (src/*.py), audited reports, defense deck, and a live Streamlit inference app."),
        ],
        font_size=12,
        space_after=10,
        accent_color=AMBER,
    )


def build_slide_03_crispdm(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        3,
        "Methodology & Data",
        "CRISP-DM Lifecycle & Multi-Source Ecosystem",
        "6 Phases • 3 Complementary Data Streams",
    )

    # Top row: 6 CRISP-DM Phase cards
    phases = [
        ("1. Business", "Define CO(GT) target, RMSE/MAE/R² KPIs, & outage resilience.", NAVY),
        ("2. Data Audit", "Inspect 9,471 UCI rows, -200 codes, & IQR outliers.", NAVY_MID),
        ("3. Preparation", "Cleaning, scraping, Open-Meteo API & 69-col Left Join.", TEAL),
        ("4. Modeling", "9 models, 5-fold TimeSeriesSplit CV & tuning.", TEAL_DARK),
        ("5. Evaluation", "Chronological hold-out, regime audit & permutation imp.", AMBER),
        ("6. Deployment", "Streamlit 4-tab app + serialized ExtraTrees pipeline.", SUCCESS),
    ]
    for idx, (ptitle, pdesc, pcol) in enumerate(phases):
        px = 0.45 + idx * 2.10
        add_rect(slide, px, 1.12, 1.95, 1.38, fill_color=WHITE, border_color=BORDER, rounded=True)
        add_rect(slide, px, 1.12, 1.95, 0.34, fill_color=pcol)
        add_textbox(slide, px + 0.08, 1.12, 1.79, 0.34, ptitle, font_size=10, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0)
        add_textbox(slide, px + 0.08, 1.50, 1.79, 0.92, pdesc, font_size=9.5, color=TEXT_DARK, margin_lr=0.02)

    # Bottom: 3 Data Sources -> Master Dataset flow
    add_textbox(
        slide,
        0.45,
        2.68,
        12.4,
        0.32,
        "THREE-SOURCE DATA ARCHITECTURE → MASTER DATASET (7,674 × 69)",
        font_size=11,
        bold=True,
        color=NAVY,
        margin_lr=0.0,
    )

    sources = [
        (
            "Source 1: UCI Air Quality (Primary)",
            TEAL,
            [
                ("Owner:", "Sama Amr (data/processed/primary_cleaned.csv)"),
                ("Granularity:", "Hourly street-level (7,674 rows × 16 cols)"),
                ("Span:", "2004-03-10 18:00 → 2005-04-04 14:00"),
                ("Signals:", "5 metal-oxide sensors, C6H6, NOx, NO2, T, RH, AH"),
            ],
        ),
        (
            "Source 2: Open-Meteo ERA5 API",
            NAVY,
            [
                ("Owner:", "Ahmed Wael (data/processed/api_cleaned.csv)"),
                ("Granularity:", "Gap-free hourly grid (9,384 rows × 13 cols)"),
                ("Anchor:", "Rome (41.9028°N, 12.4964°E), Europe/Rome"),
                ("Signals:", "Temp, RH, pressure, wind, gusts, precip, clouds"),
            ],
        ),
        (
            "Source 3: Timeanddate.com Scraping",
            AMBER,
            [
                ("Owner:", "Kareem Soliman (data/processed/scraped_cleaned.csv)"),
                ("Granularity:", "Daily summaries (355 aligned / 426 unaligned)"),
                ("Source:", "Mar 2010 – Apr 2011 archive (1,685 sub-daily obs)"),
                ("Signals:", "Daily temp min/max/mean, pressure, rain, condition"),
            ],
        ),
    ]
    for idx, (stitle, scol, sbullets) in enumerate(sources):
        sx = 0.45 + idx * 4.20
        add_card_with_header(slide, sx, 3.06, 4.00, 2.55, stitle, scol)
        add_bullets(slide, sx + 0.14, 3.50, 3.72, 2.00, sbullets, font_size=10.5, space_after=6, accent_color=scol)

    # Master output banner
    add_rect(slide, 0.45, 5.80, 12.43, 1.12, fill_color=TEAL_LIGHT, border_color=TEAL, border_pt=1.2, rounded=True)
    add_textbox(
        slide,
        0.65,
        5.88,
        12.0,
        0.30,
        "Stage 1 (Hourly Left Join on datetime, 100% match)  +  Stage 2 (Daily Left Join on date, 100% match)  →  data/final/final_dataset.csv",
        font_size=12,
        bold=True,
        color=NAVY,
        margin_lr=0.0,
    )
    add_textbox(
        slide,
        0.65,
        6.22,
        12.0,
        0.60,
        "Mahmoud Alkhateeb's integration pipeline produces 7,674 chronological hours × 69 columns (65 numeric + 1 categorical + 2 keys + 1 target) with 0 duplicate timestamps, 0 merge-induced nulls, and programmatic anti-leakage validation.",
        font_size=10.5,
        color=TEXT_DARK,
        margin_lr=0.0,
    )


def build_slide_04_team(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        4,
        "Team Governance",
        "Team Roles, Modules & Pipeline Ownership",
        "5 Dedicated Engineers • Modular CLI Architecture",
    )

    headers = ["Engineer", "CRISP-DM Role", "Core Responsibilities", "Code & Notebooks", "Primary Outputs"]
    rows = [
        [
            "Sama Amr (سما)",
            "Primary Data & Initial EDA",
            "Ingest semicolon CSV, replace -200 → NaN, build datetime, isolate valid CO(GT), audit NMHC (88.40%), IQR outliers.",
            "src/primary_cleaning.py\n01_data_understanding\n02_primary_cleaning",
            "primary_cleaned.csv (7,674×16)\nmissing_values_report.csv\n5 EDA figures",
        ],
        [
            "Kareem Soliman (كريم)",
            "Web Scraping & Daily Weather",
            "Audit robots.txt, uncover Sep 2009 archive limit, scrape 1,685 sub-daily obs, aggregate daily stats, seasonal proxy alignment.",
            "src/scraping.py\n03_web_scraping.ipynb",
            "scraped_weather.csv (1,685)\nscraped_cleaned.csv (355d)\nscraped_cleaned_unaligned (426d)",
        ],
        [
            "Ahmed Wael (أحمد)",
            "External API & Feature Fusion",
            "Query Open-Meteo ERA5 hourly API (9,384h, 0 NaNs), fuse T_fused & RH_fused (330 NaNs→0), microclimate gradients & RF check.",
            "src/api.py\n04_api_integration.ipynb",
            "api_cleaned.csv (9,384×13)\nprimary_api_fused.csv (7,674×34)\n5 API calibration figures",
        ],
        [
            "Mahmoud Alkhateeb (الخطيب)",
            "Integration & Feature Eng.",
            "Compute pre-join causal lags on gap-free grid, execute 2-stage Left Join (100% match), anti-leakage gate & 3-stage benchmark.",
            "src/integration.py\n05_data_integration.ipynb",
            "final_dataset.csv (7,674×69)\nintegration_audit_report.json\n4 integration figures",
        ],
        [
            "Abdelrahman (عبد الرحمن)",
            "Final EDA, Modeling & Eval.",
            "Multivariate EDA, 80/20 chronological split, 9-model benchmark, TimeSeriesSplit tuning, regime audit & joblib export.",
            "src/modeling.py\n06_final_eda / 07_modeling\n08_evaluation.ipynb",
            "best_co_model.joblib\nmodeling_evaluation_report.json\n8 modeling & eval figures",
        ],
    ]
    add_styled_table(
        slide,
        0.45,
        1.15,
        12.43,
        4.75,
        headers,
        rows,
        col_widths=[2.15, 1.85, 3.98, 2.20, 2.25],
        font_size=9.5,
    )

    add_rect(slide, 0.45, 6.08, 12.43, 0.88, fill_color=WHITE, border_color=TEAL, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        0.65,
        6.14,
        12.0,
        0.26,
        "HANDOVER CONTRACT & REPRODUCIBILITY",
        font_size=10,
        bold=True,
        color=TEAL_DARK,
        margin_lr=0.0,
    )
    add_textbox(
        slide,
        0.65,
        6.42,
        12.0,
        0.46,
        "Every stage runs deterministically via CLI (python -m src.primary_cleaning → scraping → api → integration → modeling → build_presentation) with strict file-ownership boundaries and automated JSON audits.",
        font_size=10.5,
        color=TEXT_DARK,
        margin_lr=0.0,
    )


def build_slide_05_sama(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        5,
        "Phase 2–3 • Sama Amr",
        "Sama Amr: Primary Cleaning & Initial EDA",
        "src/primary_cleaning.py  •  7,674 × 16 Clean Baseline",
    )

    # Left column: KPIs + bullets
    add_kpi_card(slide, 0.45, 1.12, 2.40, 1.18, "9,471 → 7,674", "Valid Target Rows", "1,683 null CO(GT) dropped", TEAL)
    add_kpi_card(slide, 2.98, 1.12, 2.42, 1.18, "88.40%", "NMHC(GT) Missing", "6,784 / 7,674 → Dropped", AMBER)

    add_card_with_header(slide, 0.45, 2.44, 4.95, 4.50, "Sanitization & Audit Decisions", NAVY)
    add_bullets(
        slide,
        0.60,
        2.90,
        4.65,
        3.90,
        [
            ("CSV Format & Parsing:", "Parsed semicolon-delimited UCI file with comma decimals; removed trailing empty rows/columns (9,357 valid candidate rows)."),
            ("Sensor Error Code (-200):", "Converted all documented -200 hardware error flags across numeric columns to np.nan."),
            ("Target Isolation:", "Dropped 1,683 rows missing CO(GT) instead of imputing labels, preventing synthetic ground-truth bias."),
            ("Timestamp Integrity:", "Merged Date + Time into unified ISO datetime with 0 invalid parses and 0 duplicate timestamps."),
            ("NMHC(GT) Removal:", "Recommended dropping NMHC(GT) (88.40% missing after sensor decommissioning); retained 11 remaining sensors (4.30%–5.42% NaN) for train-only imputation."),
            ("Tukey IQR Outliers:", "CO(GT) is right-skewed (typical 1.0–3.5 mg/m³, spikes to 11.9); PT08.S1–S5 are near-symmetric."),
        ],
        font_size=10.5,
        space_after=6,
    )

    # Right column: Two embedded figures
    add_picture_fit(
        slide,
        "target_distribution.png",
        5.60,
        1.12,
        7.28,
        2.62,
        "Figure: Target CO(GT) Distribution — Right-skewed urban emissions (Sama Amr)",
    )
    add_picture_fit(
        slide,
        "correlation_heatmap.png",
        5.60,
        3.88,
        7.28,
        3.06,
        "Figure: Primary Chemical Sensor Correlation Matrix (Sama Amr)",
    )


def build_slide_06_karim(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        6,
        "Phase 3 • Kareem Soliman",
        "Kareem Soliman: Web Scraping & Sep 2009 Archive Discovery",
        "src/scraping.py  •  Timeanddate.com Rome METAR",
    )

    # Left column: KPIs + bullets
    add_kpi_card(slide, 0.45, 1.12, 2.40, 1.18, "Sep 2009", "Earliest Archive", "Pre-2009 silently falls back", AMBER)
    add_kpi_card(slide, 2.98, 1.12, 2.42, 1.18, "1,685 Obs", "Sub-Daily Scraped", "100% match across 355 days", TEAL)

    add_card_with_header(slide, 0.45, 2.44, 4.95, 4.50, "Empirical Finding & Dual-Delivery Fix", NAVY)
    add_bullets(
        slide,
        0.60,
        2.90,
        4.65,
        3.90,
        [
            ("Ethical Compliance:", "Verified robots.txt (200 OK); avoided disallowed ?hd= endpoints and enforced >= 0.4s request delays."),
            ("Critical Sep 2009 Finding:", "Probing 2004–2005 returned silent fallback to rolling 14-day current weather; Rome archive begins 2009-09."),
            ("Authentic 14-Month Scrape:", "Extracted Mar 2010 – Apr 2011 (1,685 sub-daily JSON/DOM records) matching the primary March–April seasonal cycle."),
            ("Dual-Delivery Design:", "Saved authentic 426-day unaligned log (scraped_cleaned_unaligned.csv) + month-day seasonal_calendar_proxy (scraped_cleaned.csv, 355 days)."),
            ("10 Daily Features:", "Engineered temp_mean/min/max, humidity, pressure, wind mean/max, precipitation_indicator & dominant_weather (0 NaNs)."),
        ],
        font_size=10.5,
        space_after=6,
    )

    # Right column: Two embedded figures
    add_picture_fit(
        slide,
        "scraped_temperature_trend.png",
        5.60,
        1.12,
        7.28,
        2.85,
        "Figure: Scraped Daily Temperature Envelope in Rome (Mean / Min / Max)",
    )
    add_picture_fit(
        slide,
        "scraped_precipitation_monthly.png",
        5.60,
        4.10,
        7.28,
        2.84,
        "Figure: Monthly Precipitation Days — Wet Winter vs Dry Summer",
    )


def build_slide_07_ahmad(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        7,
        "Phase 3 • Ahmed Wael",
        "Ahmed Wael: Open-Meteo API & Atmospheric Fusion",
        "src/api.py  •  ECMWF ERA5 Reanalysis (Europe/Rome)",
    )

    # Top-left KPI cards
    add_kpi_card(slide, 0.45, 1.12, 2.40, 1.18, "r = 0.9508", "T vs temperature_2m", "RH correlation r = 0.6894", TEAL)
    add_kpi_card(slide, 2.98, 1.12, 2.42, 1.18, "−7.68%", "RMSE Drop (RF Check)", "R² 0.8183 → 0.8451 (+0.0268)", AMBER)

    add_card_with_header(slide, 0.45, 2.44, 4.95, 4.50, "API Ingestion, Imputation & Added Value", NAVY)
    add_bullets(
        slide,
        0.60,
        2.90,
        4.65,
        3.90,
        [
            ("Gap-Free Hourly Grid:", "Ingested 9,384 hourly rows × 13 cols (Mar 2004 – Apr 2005, Europe/Rome) with 0 NaNs and 0 duplicates."),
            ("Sensor Gap Imputation:", "Fused T → T_fused and RH → RH_fused using API reanalysis, reducing 330 onboard missing values to 0."),
            ("Microclimate Physics:", "Engineered temp_gradient (street exhaust heat island) and stagnation_index = pressure / (wind_speed + 1)."),
            ("Target Correlations:", "surface_pressure (+0.1763) & wind_direction (+0.1706) trap/advect CO; wind_speed (-0.0627) disperses it."),
            ("Empirical Proof:", "Chronological 80/20 Random Forest improved from R²=0.8183 (RMSE 0.5731) to R²=0.8451 (RMSE 0.5291, MAE -8.62%)."),
        ],
        font_size=10.5,
        space_after=6,
    )

    # Right column: Two embedded figures
    add_picture_fit(
        slide,
        "api_primary_temperature_comparison.png",
        5.60,
        1.12,
        7.28,
        2.68,
        "Figure: Onboard Sensor T vs Open-Meteo temperature_2m Calibration (r = 0.9508)",
    )
    add_picture_fit(
        slide,
        "feature_importance_comparison.png",
        5.60,
        3.93,
        7.28,
        3.01,
        "Figure: Feature Importance Gain from Open-Meteo Variables",
    )


def build_slide_08_alkhatib(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    stages = m["audit"]["benchmark_results"]["stages"]
    s1 = stages["Stage 1: Primary Sensors Only"]
    s2 = stages["Stage 2: Primary + Hourly API"]
    s3 = stages["Stage 3: Final Integrated & Engineered"]

    add_header_footer(
        slide,
        8,
        "Phase 3 • Mahmoud Alkhateeb",
        "Mahmoud Alkhateeb: Multi-Source Integration & 3-Stage Benchmark",
        "src/integration.py  •  data/final/final_dataset.csv",
    )

    # Top KPI Strip
    add_kpi_card(slide, 0.45, 1.12, 2.95, 1.16, "100.00%", "Left Join Match Rate", "7,674 rows in → 7,674 out (0 dupes)", TEAL)
    add_kpi_card(slide, 3.60, 1.12, 2.95, 1.16, f"{s1['r2']:.4f} → {s3['r2']:.4f}", "3-Stage R² Progression", f"Stage 1 ({s1['num_features']}f) → Stage 2 ({s2['num_features']}f) → Stage 3 ({s3['num_features']}f)", AMBER)
    add_kpi_card(slide, 6.75, 1.12, 2.95, 1.16, "−14.60%", "Benchmark RMSE Drop", f"{s1['rmse']:.4f} → {s2['rmse']:.4f} → {s3['rmse']:.4f} mg/m³", TEAL)
    add_kpi_card(slide, 9.90, 1.12, 2.98, 1.16, "0 Leakage", "Anti-Leakage Gate", "0 target lags • train-only imputation", NAVY)

    # Left Card: Architecture + 3-stage table
    add_card_with_header(slide, 0.45, 2.42, 5.20, 4.52, "Join Architecture & Feature Governance", NAVY)
    add_bullets(
        slide,
        0.60,
        2.86,
        4.90,
        2.35,
        [
            ("Pre-Join Causal Lags:", "Computed 6h/24h rolling wind, rain, pressure & temp diffs on the gap-free 9,384h API grid before joining across 187 primary gaps."),
            ("2-Stage Left Join:", "Stage 1 (1:1 on datetime) + Stage 2 (N:1 on date) yielded 0 unmatched rows and 0 merge-induced nulls."),
            ("69 Master Columns:", "3 keys/target + 11 primary sensors + 23 API/lags + 10 daily scraped + 8 fusion indices + 14 cyclical calendar features."),
            ("Governance:", "Dropped NMHC(GT) (88.40% missing); retained 330–416 sensor NaNs for fold-safe pipeline median imputation."),
        ],
        font_size=10,
        space_after=5,
    )
    add_styled_table(
        slide,
        0.60,
        5.32,
        4.90,
        1.45,
        ["Stage", "Feats", "Test R²", "RMSE", "MAE"],
        [
            ["1: Primary Only", str(s1["num_features"]), f"{s1['r2']:.4f}", f"{s1['rmse']:.4f}", f"{s1['mae']:.4f}"],
            ["2: + Hourly API", str(s2["num_features"]), f"{s2['r2']:.4f}", f"{s2['rmse']:.4f}", f"{s2['mae']:.4f}"],
            ["3: Final Engineered", str(s3["num_features"]), f"{s3['r2']:.4f}", f"{s3['rmse']:.4f}", f"{s3['mae']:.4f}"],
        ],
        col_widths=[1.85, 0.65, 0.80, 0.80, 0.80],
        font_size=9,
        highlight_row=2,
        right_align_from=1,
    )

    # Right column: Two embedded figures
    add_picture_fit(
        slide,
        "integration_benchmark_comparison.png",
        5.82,
        2.42,
        7.06,
        2.18,
        "Figure: 3-Stage Chronological Benchmark (0.8169 → 0.8447 → 0.8664 R²)",
    )
    add_picture_fit(
        slide,
        "integration_match_audit.png",
        5.82,
        4.72,
        7.06,
        2.22,
        "Figure: Multi-Source Join Coverage & Missingness Audit",
    )


def build_slide_09_eda(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    corrs = m["audit"]["benchmark_results"]["engineered_correlations_with_target"]
    add_header_footer(
        slide,
        9,
        "Phase 4 Prep • Abdelrahman",
        "Abdelrahman: Final Multivariate EDA (7,674 × 69)",
        "notebooks/06_final_eda.ipynb  •  Drivers of CO(GT)",
    )

    # Top KPI cards
    add_kpi_card(slide, 0.45, 1.12, 2.95, 1.12, f"r = +{corrs['is_rush_hour']:.4f}", "is_rush_hour (7–9, 17–20h)", "Strongest engineered correlation", AMBER)
    add_kpi_card(slide, 3.60, 1.12, 2.95, 1.12, f"r = +{corrs['hour']:.4f}", "Diurnal Hour Cycle", f"hour_sin r = {corrs['hour_sin']:.4f}", TEAL)
    add_kpi_card(slide, 6.75, 1.12, 2.95, 1.12, f"r = {corrs['is_weekend']:.4f}", "Weekend Traffic Drop", "Lower commuter load on Sat–Sun", NAVY)
    add_kpi_card(slide, 9.90, 1.12, 2.98, 1.12, f"r = +{corrs['surface_pressure_rolling_24h']:.4f}", "24h Rolling Pressure", f"24h Wind r = {corrs['wind_speed_10m_rolling_24h']:.4f}", TEAL)

    # Left: EDA Correlation Matrix
    add_picture_fit(
        slide,
        "final_eda_correlation_heatmap.png",
        0.45,
        2.38,
        5.75,
        4.58,
        "Figure: Top-14 Multivariate Correlation Matrix",
    )

    # Right top: Seasonal & Rush Heatmap
    add_picture_fit(
        slide,
        "final_eda_seasonal_rush_heatmap.png",
        6.38,
        2.38,
        6.50,
        2.65,
        "Figure: Season & Weekday vs Hour CO(GT) Heatmaps",
    )

    # Right bottom: Takeaways card
    add_card_with_header(slide, 6.38, 5.15, 6.50, 1.81, "Key Physical & Temporal Insights", NAVY)
    add_bullets(
        slide,
        6.52,
        5.56,
        6.22,
        1.32,
        [
            ("Co-Pollutant Coupling:", "PT08.S2(NMHC), C6H6(GT), PT08.S1(CO), and NOx(GT) track traffic exhaust combustion tightly."),
            ("Bimodal Commuter Peaks:", "Morning (08–09h) and evening (18–20h) peaks intensify on weekdays and in winter inversions."),
            ("Ventilation Signal:", "Sustained 24h wind speed (-0.1107) and rain hours disperse accumulated street-canyon CO."),
        ],
        font_size=10,
        space_after=4,
    )


def build_slide_10_benchmark(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    mod = m["model"]
    best = mod["best_model_test_metrics"]
    rows_raw = m["comparison_rows"]

    add_header_footer(
        slide,
        10,
        "Phase 4 • Modeling",
        "9-Model Benchmark & TimeSeriesSplit Tuning",
        f"Train: {mod['train_rows']:,}h  |  Hold-Out Test: {mod['test_rows']:,}h",
    )

    # Left: 9-Model Table
    headers = ["Model", "Tuned", "CV RMSE", "CV R²", "Test MAE", "Test RMSE", "Test R²"]
    table_rows = []
    for r in rows_raw:
        table_rows.append([
            r["model_name"],
            "Yes" if r["is_tuned"] == "True" else "No",
            f"{float(r['cv_rmse_mean']):.4f}",
            f"{float(r['cv_r2_mean']):.4f}",
            f"{float(r['mae']):.4f}",
            f"{float(r['rmse']):.4f}",
            f"{float(r['r2']):.4f}",
        ])
    add_styled_table(
        slide,
        0.45,
        1.12,
        6.35,
        3.90,
        headers,
        table_rows,
        col_widths=[1.95, 0.58, 0.78, 0.72, 0.78, 0.80, 0.74],
        font_size=8.8,
        highlight_row=0,
        right_align_from=1,
    )

    # Left bottom: Protocol & Selection Callout
    add_card_with_header(slide, 0.45, 5.14, 6.35, 1.82, "Leak-Free Validation & Selection Protocol", TEAL)
    add_bullets(
        slide,
        0.60,
        5.55,
        6.05,
        1.32,
        [
            ("Strict Chronological Split:", f"Train {mod['train_range']} ({mod['train_rows']:,}h) → Test {mod['test_range']} ({mod['test_rows']:,}h)."),
            ("Selection Rule:", f"ExtraTrees (Tuned) won strictly on lowest 5-fold TimeSeriesSplit CV RMSE ({float(rows_raw[0]['cv_rmse_mean']):.4f} vs {float(rows_raw[1]['cv_rmse_mean']):.4f}) without test peeking."),
            ("Gain Over Linear:", f"Cuts Test RMSE by 28.45% vs LinearRegression (0.6351 → {best['rmse']:.4f} mg/m³)."),
        ],
        font_size=10,
        space_after=4,
    )

    # Right: Benchmark Chart + Top KPI
    add_kpi_card(slide, 6.98, 1.12, 1.85, 1.15, f"{float(rows_raw[0]['cv_rmse_mean']):.4f}", "5-Fold CV RMSE", "Lowest across 9 models", TEAL, value_size=20)
    add_kpi_card(slide, 8.95, 1.12, 1.90, 1.15, f"{best['r2']:.4f}", "Hold-Out Test R²", f"MSE = {best['mse']:.4f}", AMBER, value_size=20)
    add_kpi_card(slide, 10.97, 1.12, 1.91, 1.15, f"{best['rmse']:.4f}", "Test RMSE (mg/m³)", f"MAE = {best['mae']:.4f}", NAVY, value_size=20)

    add_picture_fit(
        slide,
        "model_comparison_metrics.png",
        6.98,
        2.40,
        5.90,
        4.56,
        "Figure: 9-Model CV & Hold-Out Test Comparison (R² & RMSE)",
    )


def build_slide_11_winner(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    mod = m["model"]
    best = mod["best_model_test_metrics"]
    params = mod["tuning_summary"]["best_params"]
    imp = mod["top_15_permutation_importance"]

    add_header_footer(
        slide,
        11,
        "Phase 5 • Winning Model",
        "ExtraTrees (Tuned): Evaluation & Explainability",
        "models/best_co_model.joblib  •  1,535 Unseen Test Hours",
    )

    # Top KPI strip
    add_kpi_card(slide, 0.45, 1.12, 2.35, 1.14, f"{best['r2']:.4f}", "Test R² Score", "Unseen Jan–Apr 2005", TEAL)
    add_kpi_card(slide, 2.94, 1.12, 2.35, 1.14, f"{best['rmse']:.4f}", "Test RMSE (mg/m³)", f"MSE = {best['mse']:.4f}", NAVY)
    add_kpi_card(slide, 5.43, 1.12, 2.35, 1.14, f"{best['mae']:.4f}", "Test MAE (mg/m³)", "Sub-0.30 mg/m³ error", AMBER)
    add_kpi_card(
        slide,
        7.92,
        1.12,
        4.96,
        1.14,
        f"n_est={params['model__n_estimators']} • depth={params['model__max_depth']}",
        "Optimal RandomizedSearchCV Hyperparameters",
        f"min_split={params['model__min_samples_split']} | min_leaf={params['model__min_samples_leaf']} | max_features={params['model__max_features']}",
        TEAL,
        value_size=18,
    )

    # Bottom left: Actual vs Predicted
    add_picture_fit(
        slide,
        "best_model_actual_vs_predicted.png",
        0.45,
        2.40,
        6.50,
        3.25,
        "Figure: Hold-Out Actual vs Predicted Scatter & Chronological Tracking",
    )
    add_rect(slide, 0.45, 5.76, 6.50, 1.18, fill_color=WHITE, border_color=BORDER, rounded=True)
    add_bullets(
        slide,
        0.60,
        5.84,
        6.20,
        1.05,
        [
            ("Tight Trajectory Tracking:", "Captures both winter peaks and spring troughs across 1,535 continuous unseen hours."),
            ("Top Drivers (RMSE Gain):", f"1. {imp[0]['feature']} (+{imp[0]['rmse_increase_mean']:.4f}), 2. {imp[1]['feature']} (+{imp[1]['rmse_increase_mean']:.4f}), 3. {imp[2]['feature']} (+{imp[2]['rmse_increase_mean']:.4f})."),
            ("Regime Switching Signal:", f"4th most important feature is {imp[3]['feature']} (+{imp[3]['rmse_increase_mean']:.4f}), routing outage fallbacks."),
        ],
        font_size=10,
        space_after=3,
    )

    # Bottom right: Permutation Importance
    add_picture_fit(
        slide,
        "best_model_permutation_importance.png",
        7.12,
        2.40,
        5.76,
        4.54,
        "Figure: Top-15 Hold-Out Permutation Importances (10 Repeats)",
    )


def build_slide_12_regimes(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    regimes = {r["regime"]: r for r in m["model"]["regime_breakdown"]}
    rush = regimes["Rush Hour (7–9h, 17–20h)"]
    wkday = regimes["Weekday"]
    norm = regimes["Sensor Normal (All Onboard OK)"]
    outage = regimes["Sensor Outage (Weather Fallback)"]

    add_header_footer(
        slide,
        12,
        "Phase 5 • Robustness",
        "Operating Regime Robustness & Sensor Outage Resilience",
        "Stress-Tested Across Traffic, Day Type & Hardware Failure",
    )

    # KPI Row
    add_kpi_card(slide, 0.45, 1.12, 2.95, 1.14, f"R² = {rush['r2']:.4f}", f"Rush Hour ({rush['count']}h)", f"RMSE {rush['rmse']:.4f} | MAE {rush['mae']:.4f}", AMBER)
    add_kpi_card(slide, 3.60, 1.12, 2.95, 1.14, f"R² = {wkday['r2']:.4f}", f"Weekday ({wkday['count']}h)", f"RMSE {wkday['rmse']:.4f} | MAE {wkday['mae']:.4f}", TEAL)
    add_kpi_card(slide, 6.75, 1.12, 2.95, 1.14, f"R² = {norm['r2']:.4f}", f"Sensor Normal ({norm['count']:,}h)", f"RMSE {norm['rmse']:.4f} | MAE {norm['mae']:.4f}", NAVY)
    add_kpi_card(slide, 9.90, 1.12, 2.98, 1.14, f"R² = {outage['r2']:.4f}", f"Sensor Outage ({outage['count']}h)", f"Weather + NOx fallback | RMSE {outage['rmse']:.4f}", TEAL, bg_color=TEAL_LIGHT)

    # Left: Regime Table + Outage narrative
    table_keys = [
        "Rush Hour (7–9h, 17–20h)",
        "Non-Rush Hour",
        "Weekday",
        "Weekend",
        "Sensor Normal (All Onboard OK)",
        "Sensor Outage (Weather Fallback)",
        "CO Low (< 1.5 mg/m³)",
        "CO Moderate (1.5–3.5 mg/m³)",
        "CO High (>= 3.5 mg/m³)",
    ]
    t_rows = []
    for k in table_keys:
        r = regimes[k]
        t_rows.append([r["regime"], str(r["count"]), f"{r['mae']:.4f}", f"{r['rmse']:.4f}", f"{r['r2']:.4f}"])

    add_styled_table(
        slide,
        0.45,
        2.40,
        5.90,
        3.20,
        ["Operating Regime", "Hours", "MAE", "RMSE", "R²"],
        t_rows,
        col_widths=[2.75, 0.65, 0.80, 0.85, 0.85],
        font_size=8.8,
        highlight_row=5,
        right_align_from=1,
    )

    add_card_with_header(slide, 0.45, 5.72, 5.90, 1.24, "Why Sensor-Outage Fallback Works (76 Unseen Hours)", TEAL)
    add_bullets(
        slide,
        0.58,
        6.12,
        5.64,
        0.80,
        [
            ("Graceful Degradation:", "When all 9 onboard sensor-board channels drop out simultaneously, R² stays at 0.8515 using NOx(GT), NO2(GT), Open-Meteo/scraped weather, and rush-hour flags."),
        ],
        font_size=10,
        space_after=2,
    )

    # Right: Two evaluation figures
    add_picture_fit(
        slide,
        "best_model_error_by_regime.png",
        6.52,
        2.40,
        6.36,
        2.22,
        "Figure: Hold-Out RMSE & MAE Across Operating Regimes",
    )
    add_picture_fit(
        slide,
        "best_model_residual_diagnostics.png",
        6.52,
        4.74,
        6.36,
        2.22,
        "Figure: Residual Distribution & Residuals vs Predicted",
    )


def build_slide_13_deployment(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs)
    add_header_footer(
        slide,
        13,
        "Phase 6 • Deployment",
        "Interactive Streamlit Web Application (app/app.py)",
        "Live Demo: https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/",
    )

    # Architecture Flow Strip
    steps = [
        ("User / CSV Input", "Sliders, Weather, Time & Outage Toggle", NAVY),
        ("Feature Builder", "66-col DataFrame + Cyclical & Fused Physics", TEAL),
        ("Joblib Pipeline", "Median/Mode Imputer + OHE + ExtraTrees", NAVY_MID),
        ("Live CO(GT) UI", "mg/m³ Gauge, Risk Badge & Batch Charts", AMBER),
    ]
    for i, (st, sd, sc) in enumerate(steps):
        sx = 0.45 + i * 3.18
        add_rect(slide, sx, 1.12, 2.90, 0.92, fill_color=WHITE, border_color=sc, border_pt=1.2, rounded=True)
        add_textbox(slide, sx + 0.12, 1.18, 2.66, 0.30, st, font_size=12, bold=True, color=sc, margin_lr=0.0)
        add_textbox(slide, sx + 0.12, 1.50, 2.66, 0.46, sd, font_size=9.5, color=TEXT_DARK, margin_lr=0.0)
        if i < 3:
            add_textbox(slide, sx + 2.91, 1.36, 0.26, 0.40, "→", font_size=16, bold=True, color=TEAL, align=PP_ALIGN.CENTER, margin_lr=0.0)

    # 4 Tab Cards (2x2 Grid)
    tabs = [
        (
            "Tab 1: Live CO(GT) Predictor & Outage Simulator",
            TEAL,
            [
                ("Interactive Inputs:", "Chemical sensor controls, Open-Meteo weather sliders, and timestamp selectors (hour, month, day of week)."),
                ("Sensor Outage Toggle:", "Sets all 9 onboard sensor-board channels + gradients to NaN and sets sensor_board_outage_flag = 1 live."),
                ("Dynamic Feature Engineering:", "Auto-computes sin/cos cycles, is_rush_hour, T_fused, RH_fused, stagnation_index, wind_u/v, and training medians."),
                ("Decision Output:", "Displays predicted CO(GT) in mg/m³, Good/Moderate/High air-quality badge, and Plotly risk gauge."),
            ],
        ),
        (
            "Tab 2: Batch CSV Prediction",
            NAVY,
            [
                ("24-Hour Sample Download:", "One-click export of a ready-to-run 24-row template matching the exact schema."),
                ("Bulk Inference:", "Upload custom hourly sensor/weather CSVs for instant batch scoring via best_co_model.joblib."),
                ("Visual Diagnostics:", "Interactive Plotly time-series chart comparing predicted hourly trajectories and risk thresholds."),
                ("Exportable Results:", "Download scored CSV predictions with timestamps and air-quality classification labels."),
            ],
        ),
        (
            "Tab 3: Model & Evaluation Dashboard",
            AMBER,
            [
                ("9-Model Comparison:", "Interactive Plotly bars comparing CV RMSE and hold-out R² across all 9 benchmarked models."),
                ("Hold-Out Tracking:", "Explore actual vs predicted CO(GT) across the 1,535 unseen test hours from reports/test_predictions.csv."),
                ("Regime Breakdown:", "Inspect MAE/RMSE/R² across Rush Hour, Weekend, and Sensor Outage operating modes."),
                ("Explainability:", "Top-15 permutation importance chart highlighting PT08.S2(NMHC), C6H6(GT), NOx(GT), and outage flag."),
            ],
        ),
        (
            "Tab 4: CRISP-DM Project Overview",
            NAVY_MID,
            [
                ("End-to-End Traceability:", "Documents all 6 CRISP-DM phases and 5 team members' engineering contributions."),
                ("Curated Visual Gallery:", "Displays high-resolution pipeline figures from reports/figures/ directly in the browser."),
                ("Run Command:", "python -m streamlit run app/app.py (with @st.cache_resource & @st.cache_data)."),
                ("Verified Smoke Tests:", "Validated in both Normal and Sensor Outage modes with 66-column schema alignment."),
            ],
        ),
    ]
    coords = [(0.45, 2.22), (6.78, 2.22), (0.45, 4.66), (6.78, 4.66)]
    for (tt, tc, tb_items), (cx, cy) in zip(tabs, coords):
        add_card_with_header(slide, cx, cy, 6.10, 2.30, tt, tc)
        add_bullets(slide, cx + 0.14, cy + 0.44, 5.82, 1.78, tb_items, font_size=10, space_after=4, accent_color=tc)


def build_slide_14_closing(prs: Presentation, m: dict) -> None:
    slide = new_blank_slide(prs, bg_color=SLATE_BG)
    add_header_footer(
        slide,
        14,
        "Conclusion & Q&A",
        "Limitations, Future Roadmap & Graduation Defense Q&A",
        "Honest Engineering Scope & Next Steps",
    )

    # Left: Limitations
    add_card_with_header(slide, 0.45, 1.15, 4.05, 4.30, "Current Limitations & Scope", AMBER)
    add_bullets(
        slide,
        0.60,
        1.62,
        3.75,
        3.70,
        [
            ("Single-Station Geography:", "Trained on one Rome road-level monitoring station (2004–2005); spatial generalization requires multi-city calibration."),
            ("Timeanddate Archive Gap:", "Pre-2009 daily web records were unavailable; daily context uses a 2010–2011 seasonal proxy alongside true 2004–2005 ERA5 hourly API data."),
            ("Extreme Peak Tail (>=3.5 mg/m³):", "Rare severe pollution spikes (213 test hours) exhibit higher MAE (0.5901 vs 0.2129 at low CO)."),
            ("Point Predictions Only:", "Current ExtraTrees pipeline outputs point estimates without calibrated prediction intervals."),
        ],
        font_size=10.5,
        space_after=8,
        accent_color=AMBER,
    )

    # Middle: Future Work
    add_card_with_header(slide, 4.68, 1.15, 4.05, 4.30, "Future Engineering Roadmap", TEAL)
    add_bullets(
        slide,
        4.83,
        1.62,
        3.75,
        3.70,
        [
            ("Live Telemetry Streaming:", "Connect Streamlit inference to real-time IoT sensor MQTT streams and live Open-Meteo forecasts."),
            ("Uncertainty Quantification:", "Add conformal prediction or quantile regression intervals for regulatory alert thresholds."),
            ("Multi-Station Transfer:", "Retrain on multi-site European EEA air-quality networks with spatial embeddings."),
            ("Drift Monitoring:", "Automate PSI/KS-test data-drift alerts and scheduled monthly retraining via CI/CD."),
        ],
        font_size=10.5,
        space_after=8,
        accent_color=TEAL,
    )

    # Right: Defense Q&A Dark Panel
    add_rect(slide, 8.91, 1.15, 3.97, 4.30, fill_color=NAVY_DARK, border_color=TEAL, border_pt=1.5, rounded=True)
    add_textbox(slide, 9.15, 1.40, 3.50, 0.55, "Thank You!", font_size=28, bold=True, color=WHITE, margin_lr=0.0)
    add_textbox(slide, 9.15, 1.98, 3.50, 0.40, "Questions & Discussion", font_size=16, bold=True, color=AMBER_BRIGHT, margin_lr=0.0)
    add_rect(slide, 9.15, 2.48, 1.50, 0.04, fill_color=TEAL)

    best = m["model"]["best_model_test_metrics"]
    outage = next(r for r in m["model"]["regime_breakdown"] if "Sensor Outage" in r["regime"])
    add_bullets(
        slide,
        9.15,
        2.70,
        3.50,
        2.55,
        [
            ("Master Dataset:", "7,674 × 69 (0 merge nulls)"),
            ("Winning Model:", f"ExtraTrees (Tuned), R²={best['r2']:.4f}"),
            ("Test Error:", f"RMSE={best['rmse']:.4f}, MAE={best['mae']:.4f}"),
            ("Outage Resilience:", f"{outage['count']}h fallback R²={outage['r2']:.4f}"),
            ("Live App:", "https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/"),
        ],
        font_size=10.5,
        space_after=8,
        accent_color=AMBER_BRIGHT,
        text_color=WHITE,
    )
    # Fix bold lead color on dark card by overriding lead runs to amber-tinted light cyan
    for shape in slide.shapes:
        if shape.has_text_frame and shape.left == Inches(9.15) and shape.top == Inches(2.70):
            for p in shape.text_frame.paragraphs:
                if len(p.runs) >= 2:
                    p.runs[1].font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    # Bottom Summary Banner
    add_rect(slide, 0.45, 5.62, 12.43, 1.30, fill_color=TEAL_LIGHT, border_color=TEAL, border_pt=1.0, rounded=True)
    add_textbox(
        slide,
        0.65,
        5.72,
        12.0,
        0.28,
        "DEPI FINAL GRADUATION PROJECT — COMPLETE CRISP-DM DELIVERY",
        font_size=11,
        bold=True,
        color=NAVY,
        margin_lr=0.0,
    )
    add_textbox(
        slide,
        0.65,
        6.04,
        12.0,
        0.78,
        "Team: Sama Amr (Primary Cleaning)  •  Kareem Soliman (Web Scraping)  •  Ahmed Wael (Open-Meteo API)  •  Mahmoud Alkhateeb (Integration & Features)  •  Abdelrahman (Modeling & Evaluation)\nAll artifacts verified: src/*.py  |  data/final/final_dataset.csv  |  models/best_co_model.joblib  |  app/app.py  |  reports/final_report.pdf  |  presentation/presentation.pptx",
        font_size=10.5,
        color=TEXT_DARK,
        margin_lr=0.0,
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def build_presentation() -> Path:
    """Generate the 14-slide graduation defense PowerPoint presentation."""
    metrics = load_project_metrics()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    builders = [
        build_slide_01_cover,
        build_slide_02_problem,
        build_slide_03_crispdm,
        build_slide_04_team,
        build_slide_05_sama,
        build_slide_06_karim,
        build_slide_07_ahmad,
        build_slide_08_alkhatib,
        build_slide_09_eda,
        build_slide_10_benchmark,
        build_slide_11_winner,
        build_slide_12_regimes,
        build_slide_13_deployment,
        build_slide_14_closing,
    ]
    for fn in builders:
        fn(prs, metrics)

    prs.save(str(OUT_PATH))
    return OUT_PATH


if __name__ == "__main__":
    out_file = build_presentation()
    print(f"Saved presentation to: {out_file}")
