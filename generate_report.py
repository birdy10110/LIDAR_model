"""Generate a professional PDF report explaining the underwater LiDAR survey analysis."""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, white, black
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

# ── Colour palette ────────────────────────────────────────────────────────────
C_DARK   = HexColor("#03080f")
C_NAVY   = HexColor("#060e1c")
C_CYAN   = HexColor("#00c8f0")
C_BLUE   = HexColor("#5ab4e0")
C_WHITE  = HexColor("#e8f4ff")
C_GREY   = HexColor("#8090A8")
C_AMBER  = HexColor("#C87A32")

OUT_PATH = Path(__file__).parent / "LIDAR_Survey_Report.pdf"


def build_styles():
    base = getSampleStyleSheet()

    styles = {}

    styles["cover_title"] = ParagraphStyle(
        "cover_title",
        fontName="Helvetica-Bold",
        fontSize=28,
        textColor=C_CYAN,
        alignment=TA_CENTER,
        spaceAfter=6,
        leading=34,
    )
    styles["cover_sub"] = ParagraphStyle(
        "cover_sub",
        fontName="Helvetica",
        fontSize=12,
        textColor=C_WHITE,
        alignment=TA_CENTER,
        spaceAfter=4,
        leading=16,
    )
    styles["cover_meta"] = ParagraphStyle(
        "cover_meta",
        fontName="Helvetica-Oblique",
        fontSize=10,
        textColor=C_BLUE,
        alignment=TA_CENTER,
        spaceAfter=2,
    )
    styles["section"] = ParagraphStyle(
        "section",
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=C_CYAN,
        spaceBefore=18,
        spaceAfter=6,
        borderPad=2,
    )
    styles["subsection"] = ParagraphStyle(
        "subsection",
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=C_BLUE,
        spaceBefore=10,
        spaceAfter=4,
    )
    styles["body"] = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=10,
        textColor=HexColor("#d0e8f8"),
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    styles["bullet"] = ParagraphStyle(
        "bullet",
        fontName="Helvetica",
        fontSize=10,
        textColor=HexColor("#d0e8f8"),
        leading=14,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=3,
    )
    styles["caption"] = ParagraphStyle(
        "caption",
        fontName="Helvetica-Oblique",
        fontSize=8,
        textColor=C_GREY,
        alignment=TA_CENTER,
        spaceAfter=4,
    )
    styles["footer"] = ParagraphStyle(
        "footer",
        fontName="Helvetica",
        fontSize=8,
        textColor=C_GREY,
        alignment=TA_CENTER,
    )
    return styles


def hr(color=C_CYAN, thickness=1):
    return HRFlowable(width="100%", thickness=thickness, color=color, spaceAfter=6, spaceBefore=2)


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUT_PATH),
        pagesize=A4,
        leftMargin=2.2*cm, rightMargin=2.2*cm,
        topMargin=2.0*cm,  bottomMargin=2.0*cm,
        title="Underwater LiDAR Survey — Analysis Report",
        author="GeoScan Marine",
    )

    S = build_styles()
    story = []

    # ── Cover block ───────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.2*cm))
    story.append(Paragraph("UNDERWATER LiDAR SURVEY", S["cover_title"]))
    story.append(Paragraph("Analysis Report — Mediterranean Shipwreck Site", S["cover_sub"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(hr(C_CYAN, 2))
    story.append(Paragraph("GeoScan Marine  ·  Synthetic Survey Dataset  ·  2nd Century CE Galley", S["cover_meta"]))
    story.append(Paragraph("Survey Depth: 18.5 m  ·  Total Points: 66,874  ·  Accuracy: 91.0 %", S["cover_meta"]))
    story.append(hr(C_CYAN, 2))
    story.append(Spacer(1, 0.6*cm))

    # ── 1. What is an Underwater LiDAR Survey ────────────────────────────────
    story.append(Paragraph("1. What Is an Underwater LiDAR Survey?", S["section"]))
    story.append(hr(C_BLUE, 0.5))
    story.append(Paragraph(
        "LiDAR (Light Detection and Ranging) is an active remote-sensing technology that emits "
        "rapid laser pulses and measures the time each pulse takes to return after bouncing off a "
        "surface. In underwater applications, green-wavelength lasers (≈ 532 nm) penetrate the "
        "water column and illuminate submerged structures with millimetre-to-centimetre precision.",
        S["body"]))
    story.append(Paragraph(
        "Each return pulse is recorded as a 3-D point (X, Y, Z) together with a radiometric "
        "<b>intensity</b> value that encodes how strongly the surface reflected the laser beam. "
        "Millions of such points form a <b>point cloud</b> — a dense, georeferenced digital twin "
        "of the seabed and any objects resting on it.",
        S["body"]))
    story.append(Paragraph(
        "For maritime archaeology, underwater LiDAR enables non-invasive, high-resolution mapping "
        "of shipwrecks, coral structures, and sediment layers — information that previously required "
        "time-consuming manual diving surveys.",
        S["body"]))

    # ── 2. The Dataset ────────────────────────────────────────────────────────
    story.append(Paragraph("2. The Dataset", S["section"]))
    story.append(hr(C_BLUE, 0.5))

    story.append(Paragraph("2.1  Scene Description", S["subsection"]))
    story.append(Paragraph(
        "This analysis uses a <b>high-fidelity synthetic dataset</b> modelling a Mediterranean "
        "merchant galley from approximately the 2nd century CE, resting at 18.5 m depth on a "
        "sandy seabed. The synthetic approach allows controlled ground-truth labels for every "
        "point — essential for training and evaluating the classifier.",
        S["body"]))

    # Scene table
    scene_data = [
        ["Parameter", "Value"],
        ["Scene footprint",   "40 m × 30 m"],
        ["Water depth",       "18.5 m"],
        ["Ship length (keel)","26 m"],
        ["Ship beam",         "5.8 m"],
        ["Hull height",       "2.4 m  (partially collapsed)"],
        ["Ship heading",      "15° CCW from East"],
        ["Starboard list",    "7°"],
        ["Total points",      "66,874"],
        ["Rendered in viewer","49,996  (stratified subsample)"],
    ]
    t = Table(scene_data, colWidths=[7*cm, 9*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  C_NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  C_CYAN),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  10),
        ("BACKGROUND",  (0, 1), (-1, -1), HexColor("#050b18")),
        ("TEXTCOLOR",   (0, 1), (-1, -1), HexColor("#d0e8f8")),
        ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#050b18"), HexColor("#070f20")]),
        ("GRID",        (0, 0), (-1, -1), 0.4, C_GREY),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",(0, 0), (-1, -1), 8),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("2.2  Semantic Classes &amp; Point Distribution", S["subsection"]))

    class_data = [
        ["Class", "Label ID", "Points", "% of Scene", "Key Characteristics"],
        ["Seafloor",           "0", "30,000", "44.9 %", "Sandy ripples, hull scour depression"],
        ["Hull Structure",     "1", "13,376", "20.0 %", "Ribs, keelson, stempost, deck beams"],
        ["Cargo (Amphorae)",   "2",  "6,000",  "9.0 %", "Prolate-spheroid amphora geometry"],
        ["Coral / Biofouling", "3",  "9,000", "13.5 %", "Clustered on hull surfaces"],
        ["Sediment Mound",     "4",  "4,000",  "6.0 %", "Interior fill, low intensity"],
        ["Metal Artifacts",    "5",  "1,300",  "1.9 %", "Anchors with flukes and rings"],
        ["Anchor Chain",       "6",  "1,200",  "1.8 %", "Catenary curves along seabed"],
        ["Decayed Timber",     "7",  "1,998",  "3.0 %", "Collapsed fragments, low reflectance"],
    ]
    ct = Table(class_data, colWidths=[3.8*cm, 1.8*cm, 2.0*cm, 2.2*cm, 6.2*cm])
    ct.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  C_NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  C_CYAN),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  9),
        ("BACKGROUND",  (0, 1), (-1, -1), HexColor("#050b18")),
        ("TEXTCOLOR",   (0, 1), (-1, -1), HexColor("#d0e8f8")),
        ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#050b18"), HexColor("#070f20")]),
        ("GRID",        (0, 0), (-1, -1), 0.4, C_GREY),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",(0, 0), (-1, -1), 6),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("ALIGN",       (1, 0), (3, -1),  "CENTER"),
    ]))
    story.append(ct)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("2.3  Where to Download the Data", S["subsection"]))
    story.append(Paragraph(
        "The synthetic point cloud is generated deterministically from the pipeline and saved "
        "locally as a compressed NumPy archive:",
        S["body"]))
    story.append(Paragraph(
        "• <b>Point cloud archive:</b>  <font color='#00c8f0'>data/synthetic/shipwreck_cloud.npz</font>  "
        "(arrays: <i>points</i> [N×3 float32], <i>labels</i> [N int32], <i>intensity</i> [N float32])",
        S["bullet"]))
    story.append(Paragraph(
        "• <b>Interactive 3-D viewer:</b>  <font color='#00c8f0'>shipwreck_3d.html</font>  "
        "— open in any modern browser, no installation required.",
        S["bullet"]))
    story.append(Paragraph(
        "• <b>Static figures:</b>  classification_map.png  ·  depth_profile.png  ·  "
        "feature_importance.png  ·  class_distribution.png",
        S["bullet"]))
    story.append(Paragraph(
        "To regenerate all outputs from scratch, run:",
        S["body"]))
    story.append(Paragraph(
        "<font color='#00c8f0' fontName='Courier'>python run_pipeline.py  [--seed 42]</font>",
        S["bullet"]))

    # ── 3. Processing Techniques ──────────────────────────────────────────────
    story.append(Paragraph("3. Processing Techniques", S["section"]))
    story.append(hr(C_BLUE, 0.5))

    story.append(Paragraph("3.1  Geometric Feature Extraction", S["subsection"]))
    story.append(Paragraph(
        "For each point, a <b>K-Nearest Neighbour (KNN) neighbourhood</b> of K = 30 points is "
        "retrieved via a KD-Tree (scipy). The local covariance matrix of those neighbours is "
        "decomposed by eigenanalysis (λ₁ ≥ λ₂ ≥ λ₃) to derive shape descriptors:",
        S["body"]))

    feat_data = [
        ["Feature",      "Formula / Definition",                         "What It Captures"],
        ["Z (height)",   "Raw Z coordinate",                             "Elevation above seabed"],
        ["Intensity",    "Raw laser return amplitude",                   "Surface reflectance"],
        ["Roughness",    "σ of residuals from local plane",              "Surface texture"],
        ["Planarity",    "(λ₂ − λ₃) / λ₁",                             "Flat surfaces (hull planks)"],
        ["Linearity",    "(λ₁ − λ₂) / λ₁",                             "Linear edges (chain, ribs)"],
        ["Sphericity",   "λ₃ / λ₁",                                     "Rounded objects (amphorae)"],
        ["Verticality",  "1 − |n̂ · ẑ|  (n̂ = local normal)",           "Vertical faces (hull sides)"],
        ["Density",      "K / volume of local sphere",                   "Point spacing"],
    ]
    ft = Table(feat_data, colWidths=[3.2*cm, 5.0*cm, 7.8*cm])
    ft.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  C_NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  C_CYAN),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  9),
        ("BACKGROUND",  (0, 1), (-1, -1), HexColor("#050b18")),
        ("TEXTCOLOR",   (0, 1), (-1, -1), HexColor("#d0e8f8")),
        ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#050b18"), HexColor("#070f20")]),
        ("GRID",        (0, 0), (-1, -1), 0.4, C_GREY),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",(0, 0), (-1, -1), 6),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
    ]))
    story.append(ft)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("3.2  Random Forest Classification", S["subsection"]))
    story.append(Paragraph(
        "A <b>Random Forest</b> (ensemble of decision trees) was trained on the 8-feature vectors "
        "to assign each point one of the 8 semantic labels. Key configuration choices:",
        S["body"]))
    story.append(Paragraph("• 300 decision trees  (n_estimators = 300)", S["bullet"]))
    story.append(Paragraph("• Maximum tree depth = 18 levels", S["bullet"]))
    story.append(Paragraph("• class_weight = 'balanced'  — compensates for class imbalance (Seafloor dominates at 45 %)", S["bullet"]))
    story.append(Paragraph("• 75 / 25 % train / test split, stratified by class", S["bullet"]))
    story.append(Paragraph("• Random seed = 42 for full reproducibility", S["bullet"]))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "The model achieved <b>91.0 % overall accuracy</b>. Seafloor and Anchor Chain reached "
        "near-perfect scores (F1 ≈ 1.00) due to distinctive geometry. Metal Artifacts scored "
        "lower (F1 = 0.62) because the small anchor point count overlaps in feature space with "
        "Hull Structure.",
        S["body"]))

    story.append(Paragraph("3.3  Archaeological Analysis", S["subsection"]))
    story.append(Paragraph(
        "Post-classification analysis derives structural measurements directly from the labelled "
        "point cloud:",
        S["body"]))
    story.append(Paragraph(
        "• <b>Hull dimensions</b> — Principal Component Analysis (PCA) on hull points identifies "
        "the ship's long axis; projections onto the principal and perpendicular axes give length "
        "and beam. Estimated: <b>26.0 m × 6.6 m × 2.6 m</b>.",
        S["bullet"]))
    story.append(Paragraph(
        "• <b>Sediment fill volume</b> — Convex Hull (scipy) of sediment-class points: <b>55.7 m³</b>.",
        S["bullet"]))
    story.append(Paragraph(
        "• <b>Cargo scatter extent</b> — Bounding box of amphora-class points: <b>25.3 m × 10.6 m</b>, "
        "indicating significant spill across the seabed.",
        S["bullet"]))
    story.append(Paragraph(
        "• <b>Preservation index</b> — Ratio of detected hull fraction vs. expected fraction: "
        "<b>74.3 / 100</b>, suggesting the wreck retains approximately three-quarters of its "
        "original structural mass.",
        S["bullet"]))

    story.append(Paragraph("3.4  3-D Visualisation", S["subsection"]))
    story.append(Paragraph(
        "The interactive viewer is built with <b>Plotly</b> (WebGL Scatter3D), embedded as a "
        "self-contained HTML file. A stratified subsample of 50,000 points (proportional per "
        "class) is used to maintain smooth browser performance. Each class is rendered as a "
        "separate trace with individual colour, marker size, and hover tooltip showing coordinates, "
        "depth below surface, and laser intensity.",
        S["body"]))

    # ── 4. Key Results ────────────────────────────────────────────────────────
    story.append(Paragraph("4. Key Results at a Glance", S["section"]))
    story.append(hr(C_BLUE, 0.5))

    res_data = [
        ["Metric",                    "Result"],
        ["Overall classification accuracy", "91.0 %"],
        ["Estimated hull length",           "26.0 m"],
        ["Estimated hull beam",             "6.6 m"],
        ["Estimated hull height",           "2.6 m"],
        ["Sediment fill volume",            "55.7 m³"],
        ["Cargo scatter (L × W)",           "25.3 m × 10.6 m"],
        ["Preservation index",              "74.3 / 100"],
        ["Best-classified class",           "Seafloor  (F1 = 1.00)"],
        ["Most challenging class",          "Metal Artifacts  (F1 = 0.62)"],
    ]
    rt = Table(res_data, colWidths=[9*cm, 7*cm])
    rt.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  C_NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  C_CYAN),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  10),
        ("BACKGROUND",  (0, 1), (-1, -1), HexColor("#050b18")),
        ("TEXTCOLOR",   (0, 1), (-1, -1), HexColor("#d0e8f8")),
        ("FONTNAME",    (0, 1), (0, -1),  "Helvetica-Bold"),
        ("FONTNAME",    (1, 1), (1, -1),  "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#050b18"), HexColor("#070f20")]),
        ("GRID",        (0, 0), (-1, -1), 0.4, C_GREY),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",(0, 0), (-1, -1), 8),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    story.append(rt)

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.0*cm))
    story.append(hr(C_CYAN, 0.5))
    story.append(Paragraph(
        "GeoScan Marine  ·  Underwater LiDAR Shipwreck Survey  ·  Confidential — For Client Use Only",
        S["footer"]))

    doc.build(story)
    print(f"  PDF saved: {OUT_PATH}")


if __name__ == "__main__":
    build_pdf()
