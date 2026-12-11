"""Generate the test-only business review EML. Requires pypdf."""

import argparse
from email import policy
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "fixtures" / "synthetic" / "business_review.eml"
)
PDF_FILENAME = "company_performance.pdf"
EARLIER_ID = "<business-review-01@finance.example>"
LATEST_ID = "<business-review-02@finance.example>"


def text(x, y, value, size=12, font="F1"):
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({escaped}) Tj ET"


def add_page(writer, commands):
    page = writer.add_blank_page(width=612, height=792)
    fonts = DictionaryObject()
    for alias, base_font in (("/F1", "/Helvetica"), ("/F2", "/Helvetica-Bold")):
        fonts[NameObject(alias)] = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject(base_font),
        })
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("ascii"))
    page.replace_contents(stream)


def build_pdf():
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Company performance review"})
    add_page(writer, [
        "0.09 0.16 0.23 rg",
        text(54, 730, "Company performance review", 24, "F2"),
        text(54, 697, "Scope: entire company"),
        text(54, 675, "Reporting periods: FY 2024 and FY 2025"),
        text(54, 653, "Currency: GBP. Figures in whole pounds, except percentages."),
        "0.90 0.94 0.96 rg 54 592 504 33 re f",
        "0.09 0.16 0.23 rg 0.42 0.49 0.55 RG 0.6 w",
        "54 493 504 132 re S 54 592 m 558 592 l S 54 559 m 558 559 l S",
        "54 526 m 558 526 l S 330 493 m 330 625 l S 444 493 m 444 625 l S",
        text(64, 604, "Metric", font="F2"),
        text(342, 604, "FY 2024", font="F2"),
        text(456, 604, "FY 2025", font="F2"),
        text(64, 571, "Company revenue [1]"),
        text(342, 571, "1,000"),
        text(456, 571, "1,200"),
        text(64, 538, "Company profit"),
        text(342, 538, "200"),
        text(456, 538, "250"),
        text(64, 505, "Revenue growth target"),
        text(342, 505, "N/A"),
        text(456, 505, "15%"),
        text(54, 457, "[1] Revenue excludes VAT and intercompany sales in both periods.", 11),
        text(54, 48, "Company performance review  |  1 of 2", 9),
    ])
    add_page(writer, [
        "0.09 0.16 0.23 rg",
        text(54, 730, "Expansion proposal status", 24, "F2"),
        text(54, 690, "Planning committee discussion record"),
        text(54, 661, "The proposal was circulated for comment on 17 March 2026."),
        text(54, 638, "Next action: collect feedback before the next committee meeting."),
        "q 0.90 0.94 0.96 rg 469 288 89 320 re f Q",
        "q 0 1 -1 0 558 288 cm 0.09 0.16 0.23 rg",
        text(16, 61, "Packet provenance", font="F2"),
        text(16, 39, "The review packet contains a discussion memo only.", 11),
        "Q",
        text(54, 48, "Company performance review  |  2 of 2", 9),
    ])
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def build_eml():
    message = EmailMessage(policy=policy.SMTP)
    message["From"] = "Avery Morgan <avery.morgan@directors.example>"
    message["To"] = "Jordan Lee <jordan.lee@finance.example>"
    message["Date"] = "Wed, 18 Mar 2026 10:20:00 +0000"
    message["Subject"] = "Re: FY 2025 performance review"
    message["Message-ID"] = LATEST_ID
    message["In-Reply-To"] = EARLIER_ID
    message["References"] = EARLIER_ID
    message.set_content(
        "Hi Jordan,\n\n"
        "Please review the entire company instead. Calculate annual revenue growth, "
        "compare it with the target and determine whether expansion has been approved.\n\n"
        "The performance review packet is attached.\n\n"
        "Avery Morgan\nOperations Director\n\n"
        "----- Original Message -----\n"
        "From: Jordan Lee <jordan.lee@finance.example>\n"
        "Sent: Tuesday, 17 March 2026 16:05 UTC\n"
        "To: Avery Morgan <avery.morgan@directors.example>\n"
        "Subject: FY 2025 performance review\n\n"
        "> Hi Avery,\n"
        "> Please review the sales performance of Region A.\n"
        "> Thanks,\n"
        "> Jordan Lee, Finance Analyst\n"
    )
    message.add_attachment(build_pdf(), maintype="application", subtype="pdf", filename=PDF_FILENAME)
    message.set_boundary("synthetic-business-review-v1")
    return message.as_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(build_eml())


if __name__ == "__main__":
    main()
