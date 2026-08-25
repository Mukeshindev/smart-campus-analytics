from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER


def generate_report(
    filename,
    total_entries,
    total_exits,
    peak_occupancy,
    average_occupancy,
    peak_time,
    capacity,
    capacity_percentage,
    status
):

    document = SimpleDocTemplate(
        filename,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    title_style = styles["Title"]
    title_style.alignment = TA_CENTER

    content = []

    content.append(
        Paragraph(
            "Smart Campus Occupancy Analytics Report",
            title_style
        )
    )

    content.append(
        Spacer(1, 20)
    )

    content.append(
        Paragraph(
            "This report summarizes campus occupancy "
            "and crowd analytics generated using "
            "YOLO11 and ByteTrack.",
            styles["BodyText"]
        )
    )

    content.append(
        Spacer(1, 20)
    )

    data = [
        ["Metric", "Value"],
        ["Total Entries", str(total_entries)],
        ["Total Exits", str(total_exits)],
        ["Peak Occupancy", str(peak_occupancy)],
        ["Average Occupancy", f"{average_occupancy:.2f}"],
        ["Peak Time", peak_time],
        ["Maximum Capacity", str(capacity)],
        ["Capacity Usage", f"{capacity_percentage:.1f}%"],
        ["Overall Status", status]
    ]

    table = Table(
        data,
        colWidths=[250, 150]
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.grey
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                1,
                colors.black
            ),
            (
                "ALIGN",
                (1, 1),
                (1, -1),
                "CENTER"
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            )
        ])
    )

    content.append(table)

    content.append(
        Spacer(1, 25)
    )

    if status == "CRITICAL":

        message = (
            "The monitored area exceeded the defined "
            "capacity. Immediate crowd management "
            "action is recommended."
        )

    elif status == "HIGH":

        message = (
            "The monitored area is approaching its "
            "maximum capacity."
        )

    else:

        message = (
            "The monitored area remained within the "
            "defined capacity."
        )

    content.append(
        Paragraph(
            message,
            styles["BodyText"]
        )
    )

    document.build(content)