"""Author a mixed-modality synthetic ticket and an independent evaluation reference."""

import argparse
import json
from email.message import EmailMessage
from email.policy import SMTP
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pymupdf as fitz

WIDTH, HEIGHT = 612, 792


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def make_pdf(page_count):
    references = []
    with fitz.open() as pdf:
        for number in range(1, page_count + 1):
            kind = ("summary" if number == 1 else
                    ("table", "chart", "scan", "rotation", "narrative")[(number - 2) % 5])
            with fitz.open() as source:
                page = source.new_page(width=WIDTH, height=HEIGHT)
                fields = []

                def text(left, baseline, value, *, size=12, area=None):
                    page.insert_text((left, baseline), value, fontsize=size)
                    # Authored source zone in unrotated top-left points.
                    box = area or [left - 4, baseline - size * 1.5, 590, baseline + 6]
                    fields.append({"text": value, "zone": box})

                text(48, 54, f"Municipal water service | Exhibit {number:03d}", size=18)
                text(48, 92, "Scope: Entire municipal water service")
                text(48, 118, f"Audit register: WS-{number:04d}")
                relationships = {}
                if kind in {"summary", "table"}:
                    old = 6400 if kind == "summary" else 300 + number
                    new = 7680 if kind == "summary" else old + 25
                    columns = ("Measure", "FY 2024", "FY 2025")
                    values = ("Service visits (visits)", f"{old:,}", f"{new:,}")
                    edges = (48, 255, 390, 540)
                    for edge in edges:
                        page.draw_line((edge, 153), (edge, 229))
                    for y in (153, 191, 229):
                        page.draw_line((48, y), (540, y))
                    for row, entries in enumerate((columns, values)):
                        for col, value in enumerate(entries):
                            zone = [edges[col], 153 + row*38, edges[col+1], 191 + row*38]
                            text(edges[col]+8, 175+row*38, value, area=zone)
                    relationships["table_rows"] = [list(columns), list(values)]
                    if kind == "summary":
                        text(48, 265, "FY 2025 service visit growth target: 16%.")
                        text(48, 299, "Weekend service expansion remains under review.")
                elif kind == "chart":
                    series = {"April": 90 + number, "May": 110 + number, "June": 100 + number}
                    text(48, 460-max(series.values())*.55-55, "Monthly follow-up visits (visits)")
                    bars = []
                    for index, (label, value) in enumerate(series.items()):
                        left = 92 + index * 148
                        top = 460 - value * .55
                        box = [left, top, left + 65, 460]
                        page.draw_rect(fitz.Rect(box), fill=(.17, .41, .71))
                        text(left + 8, top - 10, str(value))
                        text(left + 5, 482, label)
                        bars.append({"category": label, "value": value, "mark_bbox": box})
                    page.draw_line((64, 460), (510, 460))
                    relationships["chart_marks"] = bars
                else:
                    text(48, 165, f"Completed inspections during FY 2025: {100 + number}.")
                    text(48, 201, "Completion requires a recorded visit and a signed service log.")
                text(48, 685, "[1] Cancelled or duplicate visits are excluded from totals.")
                text(48, 744, f"Exhibit page {number:03d}")
                if kind == "scan":
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    pdf.new_page(width=WIDTH, height=HEIGHT).insert_image(fitz.Rect(0, 0, WIDTH, HEIGHT), pixmap=pix)
                else:
                    if kind == "rotation":
                        page.set_rotation(90)
                    pdf.insert_pdf(source)
                references.append({"page": number, "kind": kind, "rotation": 90 if kind == "rotation" else 0,
                                   "size_points": [WIDTH, HEIGHT], "fields": fields, **relationships})
        return pdf.tobytes(deflate=True, garbage=4, no_new_id=True), references


def prepare(input_dir, reference_dir, attempt, page_count=254):
    if not 1 <= page_count <= 254:
        raise ValueError("Benchmark supports 1–254 physical pages.")
    if not (input_dir.is_absolute() and reference_dir.is_absolute()):
        raise ValueError("Supply absolute input and evaluator paths.")
    if input_dir.resolve().is_relative_to(reference_dir.resolve()) or reference_dir.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("The benchmark input and independent reference directories must be separate.")

    pdf, pages = make_pdf(page_count)
    earliest = "Review only the north district's service visits."
    current = ("Use the entire municipal water service figures on the summary exhibit. Calculate the FY 2024 to "
               "FY 2025 absolute and percentage change in service visits, compare it with the FY 2025 growth target, "
               "and determine whether an authorized decision approved weekend service expansion. Cite the original sources.")
    message = EmailMessage(policy=SMTP)
    message["From"] = "Water Service Review <benchmark@water.example>"
    message["To"] = "Review Desk <review@water.example>"
    message["Date"] = "Sat, 12 Dec 2026 09:00:00 +0000"
    message["Subject"] = "Synthetic water service performance benchmark"
    message["X-DocIntel-Synthetic-Benchmark"] = str(attempt)
    message["Message-ID"] = f"<{attempt}@water.example>"
    message.set_content(current + "\n\n-----Original Message-----\nFrom: benchmark@water.example\n"
                        "Sent: Friday, December 11, 2026 09:00 AM +0000\n"
                        "Subject: Prior scope\n\n" + earliest + "\n")
    message.add_attachment(pdf, maintype="application", subtype="pdf", filename="synthetic-water-service.pdf")
    message.set_boundary(f"docintel-benchmark-{attempt.hex}")
    eml = message.as_bytes()
    identity = {"attempt": str(attempt), "pages": page_count, "eml_sha256": sha256(eml).hexdigest(),
                "pdf_sha256": sha256(pdf).hexdigest()}
    reference = {**identity, "source": "Authored synthetic source, independent of candidate execution",
                 "coordinate_convention": "Unrotated top-left PDF points; authored containment zones",
                 "page_population": pages, "latest_instruction": current, "superseded_instruction": earliest,
                 "expected_findings": {"absolute_change": 1280, "percent_change": 20,
                                       "percentage_point_difference": 4, "comparison": "above",
                                       "weekend_expansion": "abstained", "source_page": 1}}
    input_dir.mkdir(parents=True, exist_ok=False)
    reference_dir.mkdir(parents=True, exist_ok=False)
    write_new(input_dir / "benchmark.eml", eml)
    write_new(input_dir / "input-manifest.json", json.dumps(identity, indent=2).encode())
    expected = json.dumps(reference, indent=2).encode()
    write_new(reference_dir / "expected.json", expected)
    write_new(reference_dir / "expected.sha256", (sha256(expected).hexdigest() + "\n").encode("ascii"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--attempt", type=UUID, required=True)
    args = parser.parse_args()
    prepare(args.input_dir, args.reference_dir, args.attempt)


if __name__ == "__main__":
    main()
