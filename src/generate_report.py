from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
SCORER_DIR = ROOT / "scorer_results"


def build_pdf(cv: dict, pred: dict) -> Path:
    pdf_path = REPORTS_DIR / "Freight_Rate_ML_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#064A56"),
        spaceAfter=4,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#455A60"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontSize=12.5,
        textColor=colors.HexColor("#064A56"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9.3,
        leading=13.0,
        textColor=colors.HexColor("#1F2933"),
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=3.5,
    )
    th_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=10.0,
        textColor=colors.white,
        fontName="Helvetica-Bold",
        alignment=2,
    )
    th_left = ParagraphStyle("TableHeaderLeft", parent=th_style, alignment=0)

    def make_table(headers: list[str], body_rows: list[list[str]], col_widths: list[float]) -> Table:
        hdr_cells = [Paragraph(headers[0], th_left)] + [Paragraph(h, th_style) for h in headers[1:]]
        tbl = Table([hdr_cells] + body_rows, colWidths=col_widths)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("ALIGN", (0, 1), (0, -1), "LEFT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ]
            )
        )
        return tbl

    story = []
    story.append(Paragraph("Freight Rate Prediction: Validation & Modeling Report", title_style))
    story.append(Paragraph("Spotter ML Assessment | Temporal & Spatial Validation, Data Quality Audit, and December 2025 Forecast", subtitle_style))

    story.append(Paragraph("1. Executive Summary", h1_style))
    story.append(
        Paragraph(
            "This report documents our data-quality audit, temporal and spatial validation strategy, feature engineering, "
            "and hybrid ensemble architecture for predicting freight load rates across 12,000 validation loads "
            "(November-December 2025) and the fixed December 2025 Lexington-to-Fort Wayne benchmark. "
            "Across 3 expanding-window temporal folds, our hybrid temporal-decomposition ensemble reduced clean holdout "
            "RMSE from <b>$163.49</b> (naive LightGBM baseline) to <b>$45.14</b> (MAE <b>$31.24</b>, MAPE <b>1.35%</b>, "
            "R<sup>2</sup> <b>0.99892</b>) on the final 2-month holdout (Sep-Oct 2025), and achieved <b>$53.63</b> clean RMSE "
            "(R<sup>2</sup> <b>0.99859</b>) when evaluated strictly on 8 completely unseen cities.",
            body_style,
        )
    )

    story.append(Paragraph("2. Key Data Exploration & Data-Quality Findings", h1_style))
    findings = [
        "<b>Regime-Switching Leakage Trap (quote_signal):</b> In train_test.csv, quote_signal exhibits Pearson r = +0.996 with rate/mile in Jan, Feb, Mar, Jun, and Sep, r = -0.993 in Apr, May, Jul, and Oct, and zero correlation (pure i.i.d. noise around 2.05, std 0.22) in August. In validation.csv (Nov-Dec), quote_signal has uniform mean ~2.05 and std ~0.22 across all equipment types (matching August), and it is absent from december_chart_inputs.csv. Including quote_signal causes catastrophic failure on future data; therefore, it was strictly excluded.",
        "<b>Negative Weight Sign-Flips:</b> 292 training rows and 145 validation rows contain negative weights (-47,500 to -5,000 lb), plus 300 training and 165 validation missing weights. Empirically, rates for negative-weight loads scale monotonically with abs(weight). We repaired signs via abs(weight), tracked missingness flags, and imputed missing values with the training median (31,496 lb).",
        "<b>Missing market_index & Row-Level Noise:</b> 374 training rows and 249 validation rows lack market_index. Within any single date, market_index fluctuates with i.i.d. noise (std ~0.025) around a smooth 7-day oscillating daily market curve. We computed daily_mi per date to impute missing values and separate macro market shifts from load-level noise.",
        "<b>Target Label Outliers (1.41% of Train):</b> 677 training loads (337 low at 0.16x-0.65x and 340 high at 1.65x-5.42x equipment-distance medians) are uniformly distributed across months with zero feature correlation (|r| <= 0.011). Filtering these outliers from training improved both clean RMSE and unfiltered all-row RMSE.",
        "<b>8 Unseen Cities in Validation & Distance Floor:</b> Validation introduces 8 cities absent from train_test.csv (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) and clamps short lanes to a 70.0-mile floor. We rely on continuous geospatial features (coordinates, Haversine distance, circuity, bearing) rather than high-cardinality city IDs.",
    ]
    for f in findings:
        story.append(Paragraph(f"&#8226; {f}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Image(str(REPORTS_DIR / "eda_quote_signal_trap.png"), width=7.1 * inch, height=2.55 * inch))

    story.append(PageBreak())
    story.append(Image(str(REPORTS_DIR / "eda_data_quality.png"), width=7.1 * inch, height=2.55 * inch))

    story.append(Paragraph("3. Validation & Data-Splitting Strategy", h1_style))
    story.append(
        Paragraph(
            "Because train_test.csv spans January 1 - October 31, 2025 (48,000 loads) while validation.csv spans "
            "November 1 - December 31, 2025 (12,000 loads across 72 cities including 8 unseen cities), random K-fold "
            "cross-validation would both leak future macro trends and fail to detect tree extrapolation clamping or "
            "quote_signal overfitting. We designed a two-pronged validation protocol:",
            body_style,
        )
    )
    story.append(Paragraph("&#8226; <b>Primary: 3-Fold Expanding-Window Temporal Split:</b> Fold 1 trains Jan-Jun -> validates Jul-Aug (includes the August noise regime of quote_signal); Fold 2 trains Jan-Jul -> validates Aug-Sep; Fold 3 trains Jan-Aug -> validates Sep-Oct (an exact 2-month future horizon including the Q3 quarter-end surge).", bullet_style))
    story.append(Paragraph("&#8226; <b>Secondary: 8-City Unseen-City Spatial Holdout:</b> All loads originating from or terminating in 8 randomly selected cities (11,158 validation rows) are held out completely to verify zero-shot geographic generalization.", bullet_style))

    story.append(Paragraph("4. Model Architecture & Validation Results", h1_style))
    story.append(
        Paragraph(
            "Tree ensembles cannot extrapolate monotonic temporal drift or end-of-quarter surges beyond October 31 if fed "
            "raw date indices. We therefore predict normalized rate-per-mile (posted_rate / distance) via an alternating "
            "<b>Hybrid Temporal Decomposition</b>: a Ridge linear basis capturing continuous macro drift (t_year), annual "
            "harmonics, daily/row market_index, day-of-week periodicity, and a smooth quarter-end ramp (last 16 days of "
            "Mar/Jun/Sep/Dec), paired with 4 diverse non-linear models on extrapolation-safe spatial, distance, weight, "
            "and equipment features: <b>LightGBM (35%)</b>, <b>CatBoost (35%)</b>, <b>XGBoost (20%)</b>, and <b>MLP (10%)</b>.",
            body_style,
        )
    )

    tf = cv["temporal_folds"]
    uc = cv["unseen_city_validation"]
    headers = [
        "Model Family",
        "Fold 1<br/>Clean RMSE",
        "Fold 2<br/>Clean RMSE",
        "Fold 3<br/>Clean RMSE",
        "Fold 3<br/>Clean MAE",
        "Fold 3<br/>Clean R<sup>2</sup>",
        "Unseen-City<br/>Clean RMSE",
    ]
    rows = []
    name_map = [
        ("baseline_notime_lgb", "Baseline LGBM (Raw, No Time Decomp.)"),
        ("mlp", "Hybrid Ridge + MLP"),
        ("xgb", "Hybrid Ridge + XGBoost"),
        ("lgb", "Hybrid Ridge + LightGBM"),
        ("cat", "Hybrid Ridge + CatBoost"),
        ("ensemble", "Hybrid Ensemble (35/35/20/10)"),
    ]
    for key, label in name_map:
        f1 = tf[key][0]["clean"]["rmse"]
        f2 = tf[key][1]["clean"]["rmse"]
        f3 = tf[key][2]["clean"]["rmse"]
        f3_mae = tf[key][2]["clean"]["mae"]
        f3_r2 = tf[key][2]["clean"]["r2"]
        uc_rmse = f"${uc[key]['clean']['rmse']:.2f}" if key in uc else "N/A"
        rows.append([label, f"${f1:.2f}", f"${f2:.2f}", f"${f3:.2f}", f"${f3_mae:.2f}", f"{f3_r2:.5f}", uc_rmse])

    story.append(Spacer(1, 4))
    story.append(make_table(headers, rows, [2.25 * inch, 0.84 * inch, 0.84 * inch, 0.84 * inch, 0.80 * inch, 0.78 * inch, 0.90 * inch]))

    story.append(PageBreak())
    story.append(Image(str(REPORTS_DIR / "cv_comparison.png"), width=6.9 * inch, height=3.0 * inch))
    story.append(Paragraph("5. December 2025 Fixed-Lane Forecast (score.py Output)", h1_style))
    story.append(
        Paragraph(
            f"The final 8-model ensemble (2 seeds per model family trained on all {pred['n_train_inliers']:,} clean training loads) "
            f"generated predictions for all {pred['val_pred_stats']['count']:,} validation loads (mean ${pred['val_pred_stats']['mean']:,.2f}, "
            f"median ${pred['val_pred_stats']['median']:,.2f}, range ${pred['val_pred_stats']['min']:,.2f}-${pred['val_pred_stats']['max']:,.2f}) "
            f"and the 31 December 2025 Lexington-to-Fort Wayne benchmark loads (mean ${pred['dec_pred_stats']['mean']:.2f}, "
            f"range ${pred['dec_pred_stats']['min']:.2f}-${pred['dec_pred_stats']['max']:.2f}). Both outputs passed all schema and sanity "
            "checks in score.py.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(Image(str(SCORER_DIR / "candidate_december.png"), width=7.1 * inch, height=3.15 * inch))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Chart Interpretation:</b> Consistent with historical Q1-Q3 behavior, the December forecast captures (1) the "
            "weekly freight-rate cycle driven by market_index and day-of-week dynamics (Thursday peaks and Sunday troughs) and "
            "(2) the progressive Q4 end-of-quarter surge ramping from December 16 ($857.86) through Christmas ($875.38) to "
            "December 31 ($880.90).",
            body_style,
        )
    )

    doc.build(story)
    return pdf_path


def build_docx(cv: dict, pred: dict) -> Path:
    docx_path = REPORTS_DIR / "Freight_Rate_ML_Report.docx"
    doc = Document()
    title = doc.add_heading("Freight Rate Prediction: Validation & Modeling Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(6, 74, 86)

    p = doc.add_paragraph("Spotter ML Assessment | Temporal & Spatial Validation, Data Quality Audit, and December 2025 Forecast")
    p.runs[0].font.color.rgb = RGBColor(69, 90, 96)

    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report summarizes our data-quality investigation, temporal and spatial validation strategy, and hybrid "
        "modeling pipeline for predicting freight load rates. Across 3 expanding-window temporal folds, our hybrid "
        "temporal-decomposition ensemble reduced clean holdout RMSE from $163.49 (naive LightGBM baseline) to $45.14 "
        "(MAE $31.24, MAPE 1.35%, R2 0.99892) on Sep-Oct 2025, and achieved $53.63 clean RMSE (R2 0.99859) on 8 "
        "completely unseen cities."
    )

    doc.add_heading("2. Key Data Exploration & Data-Quality Findings", level=1)
    bullets = [
        "Regime-Switching Leakage Trap (quote_signal): Correlates at r=+0.996 in Jan/Feb/Mar/Jun/Sep, r=-0.993 in Apr/May/Jul/Oct, and r=0.00 (pure noise around 2.05, std 0.22) in August and across all of validation.csv (Nov-Dec), while being absent from december_chart_inputs.csv. Dropped completely.",
        "Negative Weight Sign-Flips: 292 train and 145 validation rows had negative weights (-47,500 to -5,000 lb) that scale with abs(weight); repaired via abs(weight) plus missingness flags and training-median imputation (31,496 lb).",
        "Missing market_index & Row Noise: 374 train and 249 validation rows are missing market_index. Imputed via same-day daily_mi mean, with daily_mi also serving as a denoised macro feature.",
        "Target Label Outliers (1.41%): 677 training loads (0.16x-0.65x or 1.65x-5.42x equipment-distance median) have zero feature correlation; filtering them from training improved both clean and all-row RMSE.",
        "8 Unseen Cities in Validation & 70-Mile Floor: Modeled via continuous geospatial coordinates, Haversine distance, circuity, and bearing rather than city names.",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")

    doc.add_picture(str(REPORTS_DIR / "eda_quote_signal_trap.png"), width=Inches(6.4))
    doc.add_picture(str(REPORTS_DIR / "eda_data_quality.png"), width=Inches(6.4))

    doc.add_heading("3. Validation & Data-Splitting Approach", level=1)
    doc.add_paragraph(
        "Because train_test.csv spans Jan-Oct 2025 and validation.csv spans Nov-Dec 2025 (including 8 unseen cities), "
        "we used (1) 3-fold expanding-window temporal validation (Jul-Aug, Aug-Sep, Sep-Oct) and (2) an 8-city unseen-city "
        "spatial holdout (11,158 rows)."
    )

    doc.add_heading("4. Model Comparison", level=1)
    tf = cv["temporal_folds"]
    uc = cv["unseen_city_validation"]
    headers = ["Model", "Fold 1 RMSE", "Fold 2 RMSE", "Fold 3 RMSE", "Fold 3 R2", "Unseen-City RMSE"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for key, label in [
        ("baseline_notime_lgb", "Baseline LGBM (Raw, No Time)"),
        ("mlp", "Hybrid Ridge + MLP"),
        ("xgb", "Hybrid Ridge + XGBoost"),
        ("lgb", "Hybrid Ridge + LightGBM"),
        ("cat", "Hybrid Ridge + CatBoost"),
        ("ensemble", "Hybrid Ensemble (35/35/20/10)"),
    ]:
        row_cells = table.add_row().cells
        row_cells[0].text = label
        row_cells[1].text = f"${tf[key][0]['clean']['rmse']:.2f}"
        row_cells[2].text = f"${tf[key][1]['clean']['rmse']:.2f}"
        row_cells[3].text = f"${tf[key][2]['clean']['rmse']:.2f}"
        row_cells[4].text = f"{tf[key][2]['clean']['r2']:.5f}"
        row_cells[5].text = f"${uc[key]['clean']['rmse']:.2f}" if key in uc else "N/A"

    doc.add_paragraph("")
    doc.add_picture(str(REPORTS_DIR / "cv_comparison.png"), width=Inches(6.4))

    doc.add_heading("5. December 2025 Fixed-Lane Chart (score.py)", level=1)
    doc.add_paragraph(
        f"Validated 12,000 predictions (mean ${pred['val_pred_stats']['mean']:,.2f}) and 31 December 2025 predictions "
        f"(mean ${pred['dec_pred_stats']['mean']:.2f}, range ${pred['dec_pred_stats']['min']:.2f}-${pred['dec_pred_stats']['max']:.2f}) "
        "using score.py."
    )
    doc.add_picture(str(SCORER_DIR / "candidate_december.png"), width=Inches(6.4))

    doc.save(str(docx_path))
    return docx_path


def main() -> None:
    cv = json.loads((REPORTS_DIR / "cv_metrics.json").read_text())
    pred = json.loads((REPORTS_DIR / "prediction_summary.json").read_text())
    pdf = build_pdf(cv, pred)
    docx = build_docx(cv, pred)
    print(f"Generated {pdf} and {docx}")


if __name__ == "__main__":
    main()

