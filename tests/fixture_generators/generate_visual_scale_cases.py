"""Create scan-gated synthetic visual and mixed-page benchmark inputs."""

from email.message import EmailMessage
from pathlib import Path
import sys

import fitz

from generate_pdf_analysis_cases import add_page


def visual_pages(pdf):
    chart = pdf.new_page(width=560, height=390)
    chart.insert_text((55, 38), "Regional shipments", fontsize=22)
    chart.insert_text((55, 68), "Unit: tonnes", fontsize=15)
    colors = ((0.13, 0.35, 0.68), (0.77, 0.30, 0.13))
    for index, label in enumerate(("Actual", "Plan")):
        y = 42 + 24 * index
        chart.draw_rect((365, y-12, 385, y+2), color=None, fill=colors[index])
        chart.insert_text((392, y), label, fontsize=15)
    chart.draw_line((54, 295), (515, 295))
    for index, (label, values) in enumerate((("North", (18, 15)), ("Central", (26, 24)), ("South", (21, 28)))):
        x = 92 + index * 148
        chart.insert_text((x+9, 326), label, fontsize=15)
        for series, value in enumerate(values):
            left, top = x + series * 39, 295 - value * 5
            chart.draw_rect((left, top, left+31, 295), color=None, fill=colors[series])
            chart.insert_text((left+6, top-8), str(value), fontsize=15)

    table = pdf.new_page(width=560, height=390)
    table.insert_text((60, 38), "Service volumes (thousands)", fontsize=20)
    for x, top in ((55, 70), (210, 70), (350, 111), (495, 70)):
        table.draw_line((x, top), (x, 275))
    for y in (70, 111, 152, 193, 234, 275):
        table.draw_line((55, y), (495, y))
    for x, y, label in [(70, 96, "Service"), (300, 96, "Reporting year"),
                        (245, 137, "2024"), (385, 137, "2025")]:
        table.insert_text((x, y), label, fontsize=15)
    for y, row in zip((179, 220, 261), (("Standard", "10.5", "14.0"),
                                       ("Priority", "4.2", "5.1"), ("Adjustment", "-1.0", "0.2")), strict=True):
        for x, label in zip((70, 245, 385), row, strict=True):
            table.insert_text((x, y), label, fontsize=15)

    diagram = pdf.new_page(width=560, height=300)
    diagram.insert_text((55, 45), "Order review", fontsize=23)
    for x, text in ((52, "Received"), (216, "Verified"), (380, "Released")):
        diagram.draw_rect((x, 108, x+123, 160), fill=(0.85, 0.92, 0.96))
        diagram.insert_text((x+16, 141), text, fontsize=17)
    for x in (175, 339):
        diagram.draw_line((x, 133), (x+41, 133), width=2)
        diagram.draw_polyline([(x+32, 126), (x+41, 133), (x+32, 140)], width=2)


def write_eml(folder, name, pdf):
    message = EmailMessage()
    message["From"] = "synthetic@example.test"
    message["To"] = "evaluator@example.test"
    message["Subject"] = name
    message["Date"] = "Fri, 11 Dec 2026 10:00:00 +0000"
    message["Message-ID"] = f"<{name}@example.test>"
    message.set_content("Synthetic benchmark material for extraction validation.")
    message.add_attachment(pdf.tobytes(deflate=True, no_new_id=True), maintype="application",
                           subtype="pdf", filename=name + ".pdf")
    (folder / (name + ".eml")).write_bytes(message.as_bytes())


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    with fitz.open() as document:
        visual_pages(document)
        write_eml(output, "visual-reference-control", document)
    with fitz.open() as document:
        cases = ("native", "scan", "mixed", "rotated", "skew", "columns", "table", "chart", "blank", "unknown")
        for _ in range(2):
            for case in cases:
                add_page(document, case)
        write_eml(output, "mixed-twenty-page-control", document)
