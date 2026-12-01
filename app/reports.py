import io
import uuid
import hashlib

from datetime import datetime, timezone
from xml.sax.saxutils import escape

import numpy as np

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4

from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)

from reportlab.graphics.shapes import (
    Drawing,
    Rect,
    String
)

from src.gradcam import create_heatmap_overlay


# --------------------------------------------------
# 1. Report configuration
# --------------------------------------------------

NAVY = colors.HexColor("#123E51")
TEAL = colors.HexColor("#0D9488")
LIGHT = colors.HexColor("#F1F5F9")
GRAY = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
ORANGE = colors.HexColor("#9A3412")

PAGE_WIDTH, PAGE_HEIGHT = A4

DISCLAIMER = (
    "This report is an experimental academic research "
    "output. It is not clinically validated and must "
    "not be used for medical diagnosis, screening, "
    "treatment or clinical decision-making."
)


# --------------------------------------------------
# 2. Report styles
# --------------------------------------------------

def create_styles():

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        textColor=NAVY,
        spaceAfter=10
    ))

    styles.add(ParagraphStyle(
        name="ReportSection",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=NAVY,
        spaceBefore=13,
        spaceAfter=8,
        keepWithNext=True
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=NAVY,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="ReportCaption",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=GRAY,
        alignment=TA_CENTER
    ))

    styles.add(ParagraphStyle(
        name="ReportWarning",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=ORANGE
    ))

    return styles


# --------------------------------------------------
# 3. Image conversion utility
# --------------------------------------------------

def create_report_image(
    source,
    max_width=155,
    max_height=155
):

    if isinstance(source, np.ndarray):

        image = PILImage.fromarray(source)

    elif isinstance(source, bytes):

        with PILImage.open(
            io.BytesIO(source)
        ) as loaded:

            image = loaded.convert("RGB")

    else:

        raise TypeError("Unsupported report image.")

    image = image.convert("RGB")

    width, height = image.size

    scale = min(
        max_width / width,
        max_height / height
    )

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    buffer.seek(0)

    return Image(
        buffer,
        width=width * scale,
        height=height * scale
    )


# --------------------------------------------------
# 4. Report table utility
# --------------------------------------------------

def create_table(rows, col_widths=None):

    table = Table(
        rows,
        colWidths=col_widths,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0), NAVY),

        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),

        ("FONTSIZE", (0, 0), (-1, -1), 9),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

        ("TOPPADDING", (0, 0), (-1, -1), 7),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),

        ("LINEBELOW", (0, 0), (-1, 0), 1, TEAL),

        ("LINEBELOW", (0, 1), (-1, -1), 0.3, BORDER)

    ]))

    return table


# --------------------------------------------------
# 5. Probability distribution chart
# --------------------------------------------------

def create_probability_chart(probabilities):

    drawing = Drawing(490, 195)

    records = sorted(
        probabilities,
        key=lambda row: row["probability"],
        reverse=True
    )

    bar_x = 135
    bar_width = 290

    for index, row in enumerate(records):

        y = 175 - index * 19

        probability = float(row["probability"])

        drawing.add(String(
            0,
            y + 2,
            row["class_name"],
            fontName="Helvetica",
            fontSize=8,
            fillColor=NAVY
        ))

        drawing.add(Rect(
            bar_x,
            y,
            bar_width,
            10,
            fillColor=LIGHT,
            strokeColor=None
        ))

        drawing.add(Rect(
            bar_x,
            y,
            bar_width * probability,
            10,
            fillColor=NAVY if index == 0 else TEAL,
            strokeColor=None
        ))

        drawing.add(String(
            bar_x + bar_width + 8,
            y + 2,
            f"{probability:.2%}",
            fontName="Helvetica",
            fontSize=8,
            fillColor=NAVY
        ))

    return drawing


# --------------------------------------------------
# 6. Page header and footer
# --------------------------------------------------

def draw_page_frame(canvas, document):

    canvas.saveState()

    canvas.setFillColor(NAVY)

    canvas.rect(
        0,
        PAGE_HEIGHT - 45,
        PAGE_WIDTH,
        45,
        fill=1,
        stroke=0
    )

    canvas.setFillColor(colors.white)

    canvas.setFont("Helvetica-Bold", 16)

    canvas.drawString(
        35,
        PAGE_HEIGHT - 28,
        "RetinaAI"
    )

    canvas.setFont("Helvetica", 8)

    canvas.drawRightString(
        PAGE_WIDTH - 35,
        PAGE_HEIGHT - 27,
        "ACADEMIC RESEARCH PLATFORM"
    )

    canvas.setStrokeColor(BORDER)

    canvas.line(
        35, 40,
        PAGE_WIDTH - 35, 40
    )

    canvas.setFillColor(GRAY)

    canvas.setFont("Helvetica", 8)

    canvas.drawString(
        35,
        26,
        "Research use only - Not for clinical diagnosis"
    )

    canvas.drawRightString(
        PAGE_WIDTH - 35,
        26,
        f"Page {document.page}"
    )

    canvas.restoreState()


# --------------------------------------------------
# 7. Generate complete research report
# --------------------------------------------------

def generate_research_report(
    prediction,
    image_bytes,
    image_name,
    explanation=None,
    overlay_alpha=0.40,
    research_metrics=None
):

    styles = create_styles()

    report_id = (
        "RAI-" + uuid.uuid4().hex[:10].upper()
    )

    generated_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    input_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    probabilities = prediction["probabilities"]

    assert len(probabilities) == 9

    assert np.isclose(
        sum(row["probability"]
            for row in probabilities),
        1.0,
        atol=1e-6
    )

    if explanation is not None:

        if (
            explanation["experiment"]
            != prediction["experiment"]
        ):

            raise ValueError(
                "Prediction and explanation model mismatch."
            )

        if (
            explanation["predicted_label"]
            != prediction["predicted_label"]
        ):

            raise ValueError(
                "Prediction and explanation class mismatch."
            )

        if not np.array_equal(
            explanation["processed_image"],
            prediction["preprocessed_image"]
        ):

            raise ValueError(
                "Prediction and explanation image mismatch."
            )

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=65,
        bottomMargin=55,
        title="RetinaAI Research Report",
        author="RetinaAI",
        subject="Experimental retinal image classification"
    )

    story = []

    body = styles["ReportBody"]

    heading = styles["ReportSection"]

    caption = styles["ReportCaption"]

    # --------------------------------------------------
    # PAGE 1: Prediction results
    # --------------------------------------------------

    story.append(Paragraph(
        "Retinal Image Analysis Report",
        styles["ReportTitle"]
    ))

    story.append(Paragraph(
        f"<b>Report ID:</b> {report_id}<br/>"
        f"<b>Generated:</b> {generated_at}",
        body
    ))

    story.append(Paragraph(
        "<b>RESEARCH USE ONLY</b><br/>" + DISCLAIMER,
        styles["ReportWarning"]
    ))

    story.append(Paragraph(
        "01. Image and model information",
        heading
    ))

    image_info = prediction["image_info"]

    metadata_rows = [
        ["Property", "Value"],
        [
            "Image filename",
            Paragraph(escape(str(image_name)), body)
        ],
        [
            "Original dimensions",
            f"{image_info['width']} x {image_info['height']}"
        ],
        ["Image format", image_info["format"]],
        ["Selected model", prediction["model"]],
        ["Architecture", prediction["architecture"]],
        [
            "Selected training epoch",
            str(prediction["best_epoch"])
        ],
        [
            "Model input size",
            f"{prediction['model_input_size']} x "
            f"{prediction['model_input_size']}"
        ],
        ["Inference device", prediction["device"].upper()]
    ]

    story.append(create_table(
        metadata_rows,
        [160, 350]
    ))

    story.append(Paragraph(
        "02. Model prediction",
        heading
    ))

    story.append(Paragraph(
        "<b>Predicted class:</b> "
        + escape(prediction["predicted_class"])
        + "<br/><b>Top model probability:</b> "
        + f"{prediction['top_probability']:.2%}",
        body
    ))

    story.append(create_probability_chart(
        probabilities
    ))

    story.append(Paragraph(
        "Softmax probabilities are not calibrated "
        "clinical confidence estimates.",
        caption
    ))

    # --------------------------------------------------
    # PAGE 2: Image visualization
    # --------------------------------------------------

    story.append(PageBreak())

    story.append(Paragraph(
        "03. Retinal image visualization",
        heading
    ))

    image_table = Table([

        [
            create_report_image(
                image_bytes,
                max_width=225,
                max_height=190
            ),

            create_report_image(
                prediction["preprocessed_image"],
                max_width=225,
                max_height=190
            )
        ],

        [
            Paragraph("Uploaded image", caption),

            Paragraph("Preprocessed model input", caption)
        ]

    ], colWidths=[255, 255])

    image_table.setStyle(TableStyle([

        ("ALIGN", (0, 0), (-1, -1), "CENTER"),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")

    ]))

    story.append(image_table)

    story.append(Paragraph(
        "04. Grad-CAM explainability",
        heading
    ))

    if explanation is None:

        story.append(Paragraph(
            "No Grad-CAM explanation was generated "
            "for this report.",
            body
        ))

    else:

        story.append(Paragraph(
            "<b>Target class:</b> "
            + escape(explanation["target_class"])
            + "<br/><b>Target probability:</b> "
            + f"{explanation['target_probability']:.2%}"
            + "<br/><b>Target layer:</b> "
            + escape(explanation["target_layer"])
            + "<br/><b>Overlay opacity:</b> "
            + f"{overlay_alpha:.2f}",
            body
        ))

        overlay = create_heatmap_overlay(
            rgb_image=explanation["processed_image"],
            heatmap=explanation["heatmap"],
            alpha=overlay_alpha
        )

        cam_table = Table([

            [
                create_report_image(
                    explanation["processed_image"]
                ),

                create_report_image(
                    explanation["colored_heatmap"]
                ),

                create_report_image(overlay)
            ],

            [
                Paragraph("Processed image", caption),

                Paragraph("Grad-CAM heatmap", caption),

                Paragraph("Activation overlay", caption)
            ]

        ], colWidths=[170, 170, 170])

        cam_table.setStyle(TableStyle([

            ("ALIGN", (0, 0), (-1, -1), "CENTER"),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")

        ]))

        story.append(cam_table)

        story.append(Spacer(1, 10))

        if explanation["degenerate_heatmap"]:

            story.append(Paragraph(
                "Warning: The selected target generated "
                "a degenerate activation map.",
                styles["ReportWarning"]
            ))

        story.append(Paragraph(
            "Grad-CAM uses a native 7 x 7 spatial map "
            "interpolated to 224 x 224. The visualization "
            "is not a clinically validated lesion map.",
            body
        ))

    # --------------------------------------------------
    # PAGE 3: Technical and research information
    # --------------------------------------------------

    story.append(PageBreak())

    story.append(Paragraph(
        "05. Computational performance",
        heading
    ))

    timing_rows = [
        ["Processing stage", "Latency"],
        [
            "Preprocessing",
            f"{prediction['preprocessing_ms']:.2f} ms"
        ],
        [
            "Model loading",
            f"{prediction['model_loading_ms']:.2f} ms"
        ],
        [
            "Model inference",
            f"{prediction['inference_ms']:.2f} ms"
        ],
        [
            "Total prediction processing",
            f"{prediction['total_ms']:.2f} ms"
        ]
    ]

    if explanation is not None:

        timing_rows.append([
            "Grad-CAM computation",
            f"{explanation['gradcam_ms']:.2f} ms"
        ])

        timing_rows.append([
            "Total explanation processing",
            f"{explanation['total_ms']:.2f} ms"
        ])

    story.append(create_table(
        timing_rows,
        [340, 170]
    ))

    story.append(Paragraph(
        "06. Historical research performance",
        heading
    ))

    if research_metrics is None:

        story.append(Paragraph(
            "Historical research metrics were unavailable "
            "when this report was generated.",
            body
        ))

    else:

        performance_rows = [
            ["Evaluation metric", "Observed result"],
            [
                "Internal accuracy",
                f"{research_metrics['internal_accuracy']:.2%}"
            ],
            [
                "Internal macro F1-score",
                f"{research_metrics['internal_macro_f1']:.2%}"
            ],
            [
                "External primary accuracy",
                f"{research_metrics['external_accuracy']:.2%}"
            ],
            [
                "External primary macro F1-score",
                f"{research_metrics['external_macro_f1']:.2%}"
            ]
        ]

        story.append(create_table(
            performance_rows,
            [340, 170]
        ))

        story.append(Spacer(1, 8))

        story.append(Paragraph(
            "Historical internal evaluation: 655 images "
            "across nine reference classes. External primary "
            "evaluation: 4,615 images across four reference "
            "classes, retaining nine model output classes. "
            "These historical metrics do not measure the "
            "accuracy of the current uploaded image.",
            body
        ))

    story.append(Paragraph(
        "07. Research limitations",
        heading
    ))

    limitations = [
        "Substantial external generalization limitations.",
        "Clinical annotation equivalence is unestablished.",
        "Model probabilities are not calibrated disease risks.",
        "Grad-CAM does not establish lesion localization.",
        "CPU and GPU inference may differ numerically.",
        "Independent training-run variability was not evaluated."
    ]

    for item in limitations:

        story.append(Paragraph(
            "- " + escape(item),
            body
        ))

    story.append(Paragraph(
        "08. Input integrity",
        heading
    ))

    story.append(Paragraph(
        "<b>Input image SHA-256:</b><br/>"
        + input_hash[:32]
        + "<br/>"
        + input_hash[32:],
        body
    ))

    story.append(Paragraph(
        DISCLAIMER,
        styles["ReportWarning"]
    ))

    # --------------------------------------------------
    # Build PDF
    # --------------------------------------------------

    document.build(
        story,
        onFirstPage=draw_page_frame,
        onLaterPages=draw_page_frame
    )

    pdf_bytes = buffer.getvalue()

    assert pdf_bytes.startswith(b"%PDF-")

    return pdf_bytes, report_id