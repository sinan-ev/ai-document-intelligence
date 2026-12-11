"""Build separate synthetic Step 03 PDFs using the existing Paddle environment."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz


def raster(skew=0, low_contrast=False):
    background, foreground = (218, 187) if low_contrast else (255, 30)
    image = np.full((720, 600, 3), background, dtype=np.uint8)
    for index in range(6):
        y = 105 + index*74
        cv2.putText(image, "Warehouse inventory count", (45, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (foreground,) * 3, 2, cv2.LINE_AA)
        if skew:
            cv2.line(image, (45, y+9), (520, y+9), (foreground,) * 3, 2)
    if skew:
        image = cv2.warpAffine(image, cv2.getRotationMatrix2D((300, 360), -skew, 1), (600, 720),
                               borderValue=(background,) * 3)
    return cv2.imencode(".png", image)[1].tobytes()


def add_page(document, case):
    page = document.new_page(width=300, height=360)
    if case in {"native", "rotated"}:
        page.insert_text((40, 62), "Warehouse inventory report", fontsize=14)
        page.insert_text((40, 92), "Counts refer to individual units.", fontsize=11)
        if case == "rotated":
            page.set_cropbox(fitz.Rect(12, 20, 288, 340))
            page.set_rotation(90)
    elif case in {"scan", "skew", "mixed"}:
        rect = page.rect if case != "mixed" else fitz.Rect(30, 74, 270, 350)
        page.insert_image(rect, stream=raster(5 if case == "skew" else 0, case == "skew"))
        if case == "mixed":
            page.insert_text((33, 40), "Inventory", fontsize=12)
    elif case == "columns":
        for x in (25, 170):
            for index in range(5):
                page.insert_text((x, 85 + index*22), f"Stock entry number {index + 1}", fontsize=9)
    elif case == "table":
        for x in (35, 153, 265):
            page.draw_line((x, 90), (x, 207))
        for y in (90, 129, 168, 207):
            page.draw_line((35, y), (265, y))
        for y, row in zip((113, 152, 191), (("Item", "Quantity"), ("Pencils", "24"), ("Notebooks", "16"))):
            for x, value in zip((49, 168), row):
                page.insert_text((x, y), value)
    elif case == "chart":
        page.insert_text((38, 57), "Units shipped", fontsize=13)
        page.draw_line((42, 90), (42, 247))
        page.draw_line((42, 247), (255, 247))
        for x, height in ((75, 44), (132, 84), (189, 117)):
            page.draw_rect((x, 247-height, x+33, 247), fill=(.2, .45, .7))
    elif case == "unknown":
        page.draw_circle((150, 150), 25)
    elif case != "blank":
        raise ValueError(case)


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    cases = ("native", "scan", "mixed", "rotated", "skew", "columns", "table", "chart", "blank", "unknown")
    for name, pages in [(case, (case,)) for case in cases] + [("multipage", cases), ("encrypted", ("native",))]:
        with fitz.open() as pdf:
            for case in pages:
                add_page(pdf, case)
            options = {"encryption": fitz.PDF_ENCRYPT_AES_256, "user_pw": "synthetic-password",
                       "owner_pw": "synthetic-owner"} if name == "encrypted" else {}
            pdf.save(output / f"{name}.pdf", deflate=True, no_new_id=True, **options)
    (output / "corrupt.pdf").write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Pages >>\nendobj\n%%EOF\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
