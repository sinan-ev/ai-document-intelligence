from types import SimpleNamespace
from uuid import uuid4

from app.reconstruction.document import reconstruct
from app.schemas.extracted_pdf import ExtractedPage, ExtractedPdf, ExtractionRegion, SourceElement
from app.schemas.intake import IntakeManifest, Integrity


def test_merged_headers_and_cross_page_continuation():
    doc, run = uuid4(), uuid4()
    pages = []
    for page_number, top in [(1, 700), (2, 30)]:
        elements = []
        values = (
            ("Period", 0, 0, 2, "column_header"), ("FY 2024", 1, 0, 1, "column_header"),
            ("FY 2025", 1, 1, 1, "column_header"), ("-24.50", 2, 0, 1, "value"),
            ("26.00", 2, 1, 1, "value"),
        )
        for text, row, col, span, role in values:
            x = 40+col*90
            y = top+row*12
            elements.append(SourceElement(
                element_id=f"p{page_number}:{row}:{col}", kind="text", bbox=(x,y,x+span*90,y+12),
                raw_text=text, attributes={"row": row, "column": col, "row_span": 1, "column_span": span,
                                           "column_header": role == "column_header"},
            ))
        table = SourceElement(element_id=f"t{page_number}", kind="table", bbox=(40,top,220,top+36), cells=elements)
        page_id = f"{doc.hex}:{page_number}"
        region = ExtractionRegion(region_id=page_id+":1", status="extracted", reason="fixture", elements=[table])
        pages.append(ExtractedPage(page_id=page_id, page_number=page_number, status="extracted", regions=[region]))
    extracted = ExtractedPdf(run_id=run, document_id=doc, sha256="0"*64, analysis_sha256="1"*64,
                             page_count=2, status="extracted", pages=pages, duration_ms=0)
    analysis = SimpleNamespace(pages=[SimpleNamespace(source_box=(0,0,600,800), multi_column=False)]*2)
    intake = IntakeManifest(run_id=run,status="accepted",email=Integrity(sha256="2"*64,size_bytes=1),
                            submitted_name="synthetic.eml")
    report = reconstruct(extracted, analysis, intake, "3"*64)
    units = {unit.id: unit for unit in report.units}
    assert units["p1:0:0"].column_span == 2
    assert units["p1:2:1"].links["column_headers"] == ["p1:0:0", "p1:1:1"]
    assert units["p1:2:1"].attributes["periods"] == ["FY 2025"]
    assert units["t2"].links["continues_candidate"] == ["t1"]
    assert units["p1:2:0"].attributes["sign"] == "negative"


def test_joined_ocr_narrative_is_accounted_as_supporting():
    doc, run = uuid4(), uuid4()
    page_id = f"{doc.hex}:1"
    first = SourceElement(element_id="first",kind="text",label="native_line",bbox=(0,0,100,20),
                          raw_text="A first sentence.")
    second = SourceElement(element_id="second",kind="text",label="native_line",bbox=(0,20,100,40),
                           raw_text="A second sentence.")
    merged = SourceElement(element_id="ocr",kind="text",bbox=(0,0,100,40),
                           raw_text="A first sentence.A second sentence.")
    region = ExtractionRegion(region_id=page_id+":1",status="extracted",reason="fixture",
                              elements=[first,second,merged])
    history = ExtractedPdf(run_id=run,document_id=doc,sha256="0"*64,analysis_sha256="1"*64,
                           page_count=1,status="extracted",duration_ms=0,pages=[
                               ExtractedPage(page_id=page_id,page_number=1,status="extracted",regions=[region])
                           ])
    analysis = SimpleNamespace(pages=[SimpleNamespace(source_box=(0,0,600,800),multi_column=False)])
    intake = IntakeManifest(run_id=run,status="accepted",email=Integrity(sha256="2"*64,size_bytes=1),
                            submitted_name="synthetic.eml")
    rec = reconstruct(history, analysis, intake, "3"*64)
    assert [u.text for u in rec.units] == [first.raw_text, second.raw_text]
    assert next(o for o in rec.source_outcomes if o.source_id == "ocr").reason == "native_lines_preserve_spacing"
