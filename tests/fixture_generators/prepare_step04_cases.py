"""Stage authorized synthetic EMLs with a live ClamAV before heavy extraction."""

import argparse
import json
import subprocess
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.config import PROJECT_ROOT, Settings
from app.ingestion.service import IntakeService


def raster_table():
    image = Image.new("RGB", (1050, 800), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=30)
    draw.text((85, 70), "Synthetic inventory", font=font, fill="black")
    for y in (295, 365, 435, 505):
        draw.line((85, y, 950, y), fill="black", width=4)
    for x in (85, 535, 950):
        draw.line((x, 295, x, 505), fill="black", width=4)
    for y, row in zip((310, 380, 450), (("Item", "Quantity"), ("Pencils", "-24.50"), ("Notebooks", "16"))):
        for x, value in zip((108, 555), row):
            draw.text((x, y), value, fill="black", font=font)
    buffer = BytesIO()
    image.save(buffer, "PDF", resolution=120)
    return buffer.getvalue()


def mail(name, pdf):
    message = EmailMessage()
    message["From"] = "Synthetic <sender@example.test>"
    message["To"] = "Synthetic <recipient@example.test>"
    message["Subject"] = "Step 04 authorized synthetic"
    message["Message-ID"] = f"<{name}-step04@example.test>"
    message["Date"] = "Fri, 11 Dec 2026 00:00:00 +0000"
    message.set_content("Synthetic test only.")
    message.add_attachment(pdf, maintype="application", subtype="pdf", filename=f"{name}.pdf")
    return message.as_bytes()


def prepare(root):
    root = root.resolve()
    files = root / "generated"
    subprocess.run(
        [str(PROJECT_ROOT / ".venv-paddle/Scripts/python.exe"),
         str(PROJECT_ROOT / "tests/fixture_generators/generate_pdf_analysis_cases.py"), str(files)],
        check=True, timeout=60,
    )
    service = IntakeService(Settings(_env_file=None, data_dir=root / "data"))
    inputs = {
        "business": (PROJECT_ROOT / "tests/fixtures/synthetic/business_review.eml").read_bytes(),
        "multipage": mail("multipage", (files / "multipage.pdf").read_bytes()),
        "encrypted": mail("encrypted", (files / "encrypted.pdf").read_bytes()),
        "scan": mail("scan", (files / "scan.pdf").read_bytes()),
        "raster-table": mail("raster-table", raster_table()),
    }
    receipts = {}
    for name, data in inputs.items():
        result = service.ingest(BytesIO(data), f"{name}.eml")
        expected = "held" if name == "encrypted" else "accepted"
        if result.status != expected:
            raise RuntimeError(f"{name}: {result.status}, {result.reason}")
        attachment, = result.attachments
        receipts[name] = {"run_id": str(result.run_id), "document_id": str(attachment.attachment_id)}
        print(name, result.status, attachment.integrity.sha256)
    (root / "receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
