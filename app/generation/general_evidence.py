"""Bounded documentary statements and independently reviewed monthly counts."""
import re
from decimal import Decimal
from datetime import datetime
from math import isfinite

from app.calculations.decimal_ops import Operand, calculate
from app.storage.document import digest

COUNTS = re.compile(r"\b(visits|visitors|employees|orders|tickets|students|deliveries|incidents|requests|patients|participants|attendees|enrolments|applications)\b", re.I)
DECISION = re.compile(
    r"(?:the )?([a-z]+(?: [a-z]+){0,4}) (approved|rejected) (?:the )?([a-z]+(?: [a-z]+){0,4})"
    r" on (\d{1,2} [a-z]+ \d{4})[.]", re.I)
RISK = re.compile(r"\b(signed|formal|certified|legally|resolution|authorization|binding|proof|signature|pending|conditional|unless|if|never|not|allegedly|reportedly|only)\b", re.I)


PENDING_DECISION = re.compile(
    r"(?:the )?(?P<actor>[a-z]+(?: [a-z]+){0,4}) "
    r"discussed (?:the )?(?P<subject>[a-z]+(?: [a-z]+){0,5})[.] "
    r"The proposal awaits a decision[.]",
    re.I,
)

APPROVAL_REQUEST = re.compile(
    r"does (?:the )?(?P<actor>[a-z]+(?: [a-z]+){0,4}) "
    r"record establish approval of (?:the )?"
    r"(?P<subject>[a-z]+(?: [a-z]+){0,5})[?]?",
    re.I,
)


COMPILED_APPROVAL_REQUEST = re.compile(
    r"(?:determine|check|confirm|verify) whether "
    r"(?:the )?(?P<actor>[a-z]+(?: [a-z]+){0,4}) "
    r"record(?: included in the thread)? "
    r"(?:formally records|establishes) approval of "
    r"(?:the )?(?P<subject>[a-z]+(?: [a-z]+){0,5})[.]?",
    re.I,
)


def valid_evidence_box(box):
    """Reject malformed or degenerate source geometry."""
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(
            type(value) in (int, float)
            and isfinite(value)
            for value in box
        )
        and box[0] < box[2]
        and box[1] < box[3]
    )


def pending_approval_request(question):
    """Recognize bounded documentary approval requests."""
    question = question.strip()

    if RISK.search(question):
        return None

    return (
        APPROVAL_REQUEST.fullmatch(question)
        or COMPILED_APPROVAL_REQUEST.fullmatch(question)
    )


DECISION_SIGNAL = re.compile(
    r"\b(?:approv\w*|reject\w*|revok\w*|withdraw\w*|"
    r"withdrew|rescind\w*|denied|revers\w*|"
    r"authoriz\w*|authoris\w*|ratif\w*|"
    r"decision|pending|discuss\w*|resolution|"
    r"accepted|declined|endorsed|adopted)\b",
    re.I,
)



COUNT_ALIASES = {
    "visit": "visits",
    "visitor": "visitors",
    "employee": "employees",
    "order": "orders",
    "ticket": "tickets",
    "student": "students",
    "delivery": "deliveries",
    "incident": "incidents",
    "request": "requests",
    "patient": "patients",
    "participant": "participants",
    "attendee": "attendees",
    "enrolment": "enrolments",
    "application": "applications",
}


def requested_count_metrics(question):
    """Normalize bounded count terminology without modifying source evidence."""
    question = question.casefold()
    metrics = set(COUNTS.findall(question))

    for singular, plural in COUNT_ALIASES.items():
        if re.search(
            r"\b" + re.escape(singular) + r" counts?\b",
            question
        ):
            metrics.add(plural)

    return metrics


def requested_count_metric(question):
    metrics = requested_count_metrics(question)
    return next(iter(metrics)) if len(metrics) == 1 else None


def explicit_monthly_baseline(question, periods):
    """Require one unambiguous baseline matching the first period."""
    from app.calculations.decimal_ops import MONTHS

    if len(periods) != 2:
        return False

    month = r"(" + "|".join(MONTHS) + r")"

    patterns = (
        rf"\b{month} (?:as (?:the )?)?baseline\b",
        rf"\brelative to {month}\b",
        rf"\bbaseline (?:of|is) {month}\b",
        rf"\b{month} as (?:the )?base month\b",
    )

    matches = {
        match.lower()
        for pattern in patterns
        for match in re.findall(pattern, question, re.I)
    }

    return matches == {periods[0].lower()}



def evidence_request_text(task):
    """Select one grounded request for bounded evidence reasoning."""
    requests = task.get("source_requests")

    if requests is None or requests == []:
        objective = task.get("objective", "")
        return objective.strip() if isinstance(objective, str) else ""

    if not isinstance(requests, list) or len(requests) != 1:
        return ""

    request = requests[0]

    if not isinstance(request, str):
        return ""

    request = re.sub(
        r"^\s*\d+[.)]\s+",
        "",
        request.strip(),
        count=1,
    )

    return request.strip()


def verified_monthly_request(task):
    """Accept only complete supported monthly count requests."""
    from app.planning.temporal_operations import (
        grounded_monthly_change_periods,
        MONTH_PATTERN,
    )

    question = " ".join(
        evidence_request_text(task).casefold().split()
    )

    periods = task.get("periods") or []

    if (
        len(periods) != 2
        or not all(isinstance(p, str) for p in periods)
    ):
        return False

    expected_periods = [
        p.casefold().strip() for p in periods
    ]

    metric = requested_count_metric(question)

    if metric is None:
        return False

    phrases = {metric}

    phrases.update(
        singular + suffix
        for singular, plural in COUNT_ALIASES.items()
        if plural == metric
        for suffix in (" count", " counts")
    )

    metric_pattern = "(?:" + "|".join(
        re.escape(phrase)
        for phrase in sorted(phrases)
    ) + ")"

    requests = task.get("source_requests")

    if requests is not None and requests != []:
        direction = grounded_monthly_change_periods(
            requests
        )

        if direction != expected_periods:
            return False

        return bool(re.match(
            rf"^how did {metric_pattern} change from ",
            question,
        ))

    before, after = map(
        re.escape, expected_periods
    )

    baseline = (
        rf"(?:using {before} as (?:the )?baseline"
        rf"|relative to {before}"
        rf"|with a baseline of {before}"
        rf"|using {before} as the base month)"
    )

    patterns = (
        rf"report {before} and {after} "
        rf"{metric_pattern} and calculate "
        rf"absolute and percentage change "
        rf"{baseline}[.]?",

        rf"calculate the change in {metric_pattern} "
        rf"from {before} to {after}, "
        rf"providing both raw counts, "
        rf"the absolute difference, "
        rf"and the percentage change "
        rf"relative to {before}[.]?",
    )

    return any(
        re.fullmatch(pattern, question)
        for pattern in patterns
    )


def request_kind(task):
    q = evidence_request_text(task).lower()

    if not q:
        return None

    if (
        task.get("kind") == "verify_decision"
        and pending_approval_request(q)
    ):
        return "pending_decision"

    if task.get("kind") == "verify_decision" and not RISK.search(q) and re.fullmatch(
            r"(?:(?:determine|check|confirm|verify) (?:whether|if) .+ (?:approved|rejected) .+|"
            r"did .+ (?:approve|reject) .+)", q):
        return "statement"
    periods = task.get("periods") or []
    ops = task.get("required_operations") or []
    if (task.get("kind") == "compound" and len(periods) == 2
            and {x["operation"] for x in ops} == {"retrieve", "absolute_change", "percent_change"}
            and all(x.get("periods") == periods for x in ops)
            and not re.search(r"\b(?:and also|why|explain|compare with|median|maximum|minimum|highest|lowest|ratio|costs|breakdown)\b", q)
            and requested_count_metric(q) is not None and all(p.lower() in q for p in periods)
            and explicit_monthly_baseline(q, periods)
            and verified_monthly_request(task)
            and not re.search(r"\b(?:annual|target|budget|forecast|revenue|cost|region|branch|department|per|average|total|excluding|only|by site)\b|\d", q)):
        return "counts"


def compatible_monthly_context(row, task, data, rev, context_metric=None):
    """Recognize verified non-qualifying monthly context."""
    payload = row["payload"]
    kind = payload.get("kind")
    text = row.get("raw_text")

    if not isinstance(text, str):
        return False

    if payload.get("text") != text:
        return False

    if not valid_evidence_box(payload.get("bbox")):
        return False

    if not payload.get("evidence"):
        return False

    if not any(
        data[rev, "raw:" + raw].get("raw_text") == text
        for raw in payload["evidence"]
    ):
        return False

    if payload.get("links"):
        return False

    attrs = payload.get("attributes", {})

    if not isinstance(attrs, dict):
        return False

    if any(
        attrs.get(key) is not None
        for key in (
            "scope", "currency", "reported_scale",
            "unit", "periods"
        )
    ):
        return False

    if attrs.get("unit_context_conflict"):
        return False

    normalized = " ".join(text.casefold().split())

    metric = context_metric or requested_count_metric(
        evidence_request_text(task)
    )

    if metric is None:
        return False

    phrases = {metric}

    phrases.update(
        singular + " counts"
        for singular, plural in COUNT_ALIASES.items()
        if plural == metric
    )

    pattern = "(?:" + "|".join(
        re.escape(phrase)
        for phrase in sorted(phrases)
    ) + ")"

    if kind == "heading":
        return bool(re.fullmatch(
            rf"(?:{pattern}|monthly {pattern}|monthly report)",
            normalized
        ))

    if kind == "text":
        if re.fullmatch(
            rf"the table shows monthly {pattern}[.]?",
            normalized
        ):
            return True

        # Bounded document identification, not reporting scope.
        if (
            attrs.get("reading_order") == 1
            and re.fullmatch(
                r"(?:synthetic|sample|test) / "
                r"(?:project brief|document|report) "
                r"[a-z]{1,8}-[0-9]{1,8}",
                normalized
            )
        ):
            return True

        return False

    if kind == "footer":
        match = re.fullmatch(
            r"(?:(?:test document|sample document) / )?"
            r"page ([1-9][0-9]*)"
            r"(?: of ([1-9][0-9]*))?",
            normalized
        )

        if not match or int(match[1]) != row["page"]:
            return False

        if match[2] and int(match[2]) < int(match[1]):
            return False

        return True

    return False


def monthly_metric_discrepancy(row, task, data, rev):
    """Recognize a bounded heading discrepancy without merging metrics."""
    payload = row["payload"]

    if payload.get("kind") != "heading":
        return False

    metric = requested_count_metric(evidence_request_text(task))

    if metric != "visits":
        return False

    text = row.get("raw_text")

    if not isinstance(text, str):
        return False

    if " ".join(text.casefold().split()) not in {
        "visitors", "visitor counts", "monthly visitor counts"
    }:
        return False

    if not task.get("source_requests"):
        return False

    return compatible_monthly_context(
        row, task, data, rev, context_metric="visitors"
    )


def project_title_candidate(row):
    """Recognize a bounded, unqualified project-title format."""
    p = row["payload"]
    attrs = p.get("attributes", {})
    text = row.get("raw_text")

    if not isinstance(text, str):
        return False

    if p.get("kind") != "heading":
        return False

    if p.get("text") != text:
        return False

    if not valid_evidence_box(p.get("bbox")):
        return False

    if not isinstance(attrs, dict):
        return False

    if (
        attrs.get("reading_order") != 2
        or attrs.get("native_block") != 1
        or attrs.get("rotated") is not False
    ):
        return False

    if p.get("links") or not p.get("evidence"):
        return False

    if any(
        attrs.get(key) is not None
        for key in (
            "scope", "currency", "reported_scale",
            "unit", "periods"
        )
    ):
        return False

    if attrs.get("unit_context_conflict"):
        return False

    normalized = " ".join(text.casefold().split())

    if not re.fullmatch(
        r"[a-z]+ (?:pilot|project|programme|program)",
        normalized
    ):
        return False

    if normalized.split()[0] in {
        "paid", "unpaid", "regional", "provisional",
        "cancelled", "excluded", "restricted",
        "domestic", "international", "online",
        "offline", "unaudited", "estimated",
        "approved", "rejected", "draft"
    }:
        return False

    return True


def matching_project_title(first, second):
    from app.generation.source_reporting import _same_box

    if not (
        project_title_candidate(first)
        and project_title_candidate(second)
    ):
        return False

    if first["revision_id"] != second["revision_id"]:
        return False

    if first["page"] == second["page"]:
        return False

    if first["raw_text"] != second["raw_text"]:
        return False

    return _same_box(
        first["payload"]["bbox"],
        second["payload"]["bbox"]
    )


def verified_project_title(row, context_rows, data, rev):
    from app.generation.source_reporting import _same_box

    if not project_title_candidate(row):
        return False

    matches = [
        other for other in context_rows
        if matching_project_title(row, other)
    ]

    if not matches:
        return False

    for candidate in [row, *matches]:
        p = candidate["payload"]

        for raw_id in p["evidence"]:
            raw = data.get((rev, "raw:" + raw_id))

            if raw is None:
                return False

            if (
                raw.get("kind") != "raw_reading"
                or raw.get("page") != candidate["page"]
                or raw.get("raw_text") != candidate["raw_text"]
            ):
                return False

            box = raw["payload"].get("bbox")

            if not valid_evidence_box(box):
                return False

            if not _same_box(box, p["bbox"]):
                return False

    return True


def monthly_context_candidates(table, units):
    """Collect potentially relevant context on the table page."""
    page = table.get("page")

    context = [
        row for row in units
        if row.get("page") == page
        and row["payload"].get("kind") in {
            "heading", "text", "footnote", "footer"
        }
    ]

    titles = [
        row for row in context
        if project_title_candidate(row)
    ]

    context.extend(
        row for row in units
        if row.get("page") != page
        and any(
            matching_project_title(title, row)
            for title in titles
        )
    )

    return context


def supplement(result, tasks, catalog):
    """Expand the same revision only. Refuse ambiguous tables and oversized sets."""
    for item, task in zip(result["results"], tasks, strict=True):
        kind = request_kind(task)
        if not kind:
            continue
        units = [r for r in catalog.values() if r["kind"] == "unit" and r["page"]]
        if kind == "counts":
            metric = requested_count_metric(evidence_request_text(task))
            parents = {r["payload"].get("parent_table") for r in units
                       if (r["raw_text"] or "").strip().lower() == metric and r["payload"].get("parent_table")}
            if len(parents) != 1:
                continue
            parent = parents.pop()
            rows = [r for r in units if r["payload"].get("parent_table") == parent]
            if not 6 <= len(rows) <= 26 or "unit:" + parent not in catalog:
                continue
            table_record = catalog["unit:" + parent]

            context = monthly_context_candidates(
                table_record, units
            )

            rows.append(table_record)
            rows.extend(context)

        elif kind == "pending_decision":
            rows = [
                r for r in units
                if r["payload"].get("kind") != "heading"
                and DECISION_SIGNAL.search(r["raw_text"] or "")
            ]

            if len(rows) != 1:
                continue

        else:
            rows = [r for r in units if re.search(
                r"\b(?:approv\w*|reject\w*|revok\w*|withdraw\w*|withdrew|rescind\w*|denied|revers\w*)\b",
                r["raw_text"] or "", re.I)]
            if len(rows) != 1:
                continue
        ids = {r["id"] for r in rows}
        ids.update("raw:" + raw for r in rows for raw in r["payload"].get("evidence", []))
        if not ids <= catalog.keys() or len(ids) > 200:
            continue
        added = ids - {r["id"] for r in item["evidence"]}
        item["evidence"].extend(dict(catalog[k]) for k in sorted(added))
        item["supplemental_record_ids"] = sorted(set(item.get("supplemental_record_ids", [])) | added)
        item["general_review_ids"] = sorted(ids)


def derive(task_id, task, documents, identities, blocked):
    from app.generation.verdict import citation
    from app.generation.source_reporting import row_provenance

    kind = request_kind(task)
    if not kind or len(documents) != 1:
        return None
    doc = documents[0]
    rev = doc["revision_id"]
    index = int(task_id[1:]) - 1
    if index >= len(doc["results"]):
        return None
    item = doc["results"][index]
    ids = set(item.get("general_review_ids", []))
    if not ids:
        return None
    data = {(rev, r["id"]): r for r in item["evidence"] if r["id"] in ids and r["revision_id"] == rev}
    rows = [r for r in data.values() if r["kind"] == "unit" and r["payload"]["kind"] != "table"]
    if not rows or len(data) != len(ids):
        return None
    for r in rows:
        if not row_provenance((rev, r["id"]), r, data, blocked):
            return None
        for raw in r["payload"]["evidence"]:
            source = data[rev, "raw:" + raw]
            if source["kind"] != "raw_reading" or source["page"] != r["page"]:
                return None
    if kind == "pending_decision":
        if len(rows) != 1:
            return None

        row = rows[0]
        payload = row["payload"]

        if payload["kind"] != "text":
            return None

        text = (row["raw_text"] or "").strip()

        if payload.get("text") != row["raw_text"]:
            return None

        question = pending_approval_request(
            evidence_request_text(task)
        )

        statement = PENDING_DECISION.fullmatch(text)

        if not question or not statement:
            return None

        for field in ("actor", "subject"):
            if (
                question.group(field).casefold()
                != statement.group(field).casefold()
            ):
                return None

        if not any(
            data[rev, "raw:" + raw]["raw_text"]
            == row["raw_text"]
            for raw in payload["evidence"]
        ):
            return None

        return dict(
            status="reported",
            reason=None,
            calculations=[],
            answer=(
                "Approval is not established by the supplied record. "
                "The document states: " + text + " "
                "The recorded decision status is pending."
            ),
            approval={
                "status": "not_established",
                "basis": row["id"]
            },
            citations=[citation(row, identities[rev])],
            reasoning_method="reported_pending_decision"
        )

    if kind == "statement":
        if len(rows) != 1 or rows[0]["payload"]["kind"] != "text":
            return None
        text = rows[0]["raw_text"].strip()
        match = DECISION.fullmatch(text)
        if not match or RISK.search(text) or RISK.search(re.sub(r"statement or signature", "statement", task.get("scope") or "", flags=re.I)):
            return None
        actor, action, subject, date = match.groups()
        try:
            datetime.strptime(date, "%d %B %Y")
        except ValueError:
            return None
        q = evidence_request_text(task).lower().rstrip(".?")
        q = re.sub(r" and cite (?:the )?(?:decision|source|evidence)$", "", q)
        verb = "approve(?:d)?" if action.lower() == "approved" else "reject(?:ed)?"
        if not re.fullmatch(r"(?:(?:determine|check|confirm|verify) (?:whether|if)|did) (?:the )?"
                            + re.escape(actor.lower()) + rf" {verb} (?:the )?"
                            + re.escape(subject.lower()), q):
            return None
        if not any(data[rev, "raw:" + raw]["raw_text"] == rows[0]["raw_text"]
                   for raw in rows[0]["payload"]["evidence"]):
            return None
        return dict(status="reported", reason=None, calculations=[],
                    answer="The document states “" + text + "” Evidence strength is limited to a direct statement. A signature is unverified.",
                    citations=[citation(rows[0], identities[rev])], reasoning_method="reported_decision_statement")
    tables = [r for r in data.values() if r["payload"].get("kind") == "table" and r["kind"] == "unit"]
    if len(tables) != 1:
        return None
    table = tables[0]["payload"]
    if (rev, table["id"]) in blocked or (rev, tables[0]["id"]) in blocked:
        return None

    table_attrs = table.get("attributes", {})
    table_links = table.get("links", {})

    if not isinstance(table_attrs, dict):
        return None

    if not isinstance(table_links, dict):
        return None

    if any(
        table_attrs.get(key) is not None
        for key in (
            "currency",
            "reported_scale",
            "scope",
            "unit",
            "periods",
        )
    ):
        return None

    if table_attrs.get("unit_context_conflict"):
        return None

    if any(
        targets
        for relation, targets in table_links.items()
        if relation != "cells"
    ):
        return None
    context_rows = [
        r for r in rows
        if r["payload"].get("kind") in {
            "heading", "text", "footnote", "footer"
        }
    ]

    discrepancies = []
    project_titles = []

    for row in context_rows:
        if verified_project_title(
            row, context_rows, data, rev
        ):
            project_titles.append(row)
            continue

        if compatible_monthly_context(row, task, data, rev):
            continue

        if monthly_metric_discrepancy(row, task, data, rev):
            discrepancies.append(row)
            continue

        return None

    rows = [
        row for row in rows
        if row["payload"].get("kind") == "cell"
    ]

    if set(table["links"].get("cells", [])) != {r["payload"]["id"] for r in rows}:
        return None
    grid = {}
    for r in rows:
        p = r["payload"]
        attrs = p["attributes"]
        coord = p["row"], p["column"]
        if (p["kind"] != "cell" or p["parent_table"] != table["id"] or r["page"] != table["page"]
                or type(p["row"]) is not int or type(p["column"]) is not int or coord in grid or p["row_span"] != 1 or p["column_span"] != 1
                or attrs.get("dual_cell_review") is not True or p["text"] != r["raw_text"]
                or any(attrs.get(k) for k in ("currency", "reported_scale", "scope"))
                or any(p["links"].get(k) for k in ("unit_context", "footnotes"))):
            return None
        from app.generation.source_reporting import (
            _same_box, _contains_box,
        )

        tools = set()
        artifact_hashes = set()
        cell_box = p.get("bbox")
        pdf_hash = identities[rev].get("pdf_sha256")

        if not valid_evidence_box(cell_box):
            return None

        if (
            not isinstance(pdf_hash, str)
            or not re.fullmatch(r"[a-f0-9]{64}", pdf_hash)
        ):
            return None

        expected = " ".join(p["text"].split())

        if not expected:
            return None

        for raw in p["evidence"]:
            reading = data[rev, "raw:" + raw]
            a = reading["payload"].get("attributes", {})
            attempt = a.get("ocr_attempt") or {}
            tool = attempt.get("tool")

            if tool not in {"Tesseract", "PaddleOCR"}:
                continue

            if (
                attempt.get("status") != "extracted"
                or attempt.get("error")
                or a.get("source_pdf_sha256")
                != identities[rev]["pdf_sha256"]
                or attempt.get("scope_id")
                not in (p["id"], p["id"] + ":paddle")
            ):
                return None

            scope_box = attempt.get("scope_bbox")
            raw_box = reading["payload"].get("bbox")
            artifact_hash = attempt.get(
                "input_artifact_sha256"
            )

            expected_scope = (
                p["id"] if tool == "Tesseract"
                else p["id"] + ":paddle"
            )

            if (
                attempt.get("scope_id") != expected_scope
                or reading.get("page") != r["page"]
                or not valid_evidence_box(scope_box)
                or not valid_evidence_box(raw_box)
                or not _same_box(scope_box, cell_box)
                or not _contains_box(cell_box, raw_box)
                or not isinstance(artifact_hash, str)
                or not re.fullmatch(
                    r"[a-f0-9]{64}", artifact_hash
                )
            ):
                return None

            artifact_hashes.add(artifact_hash)

            actual = reading.get("raw_text")

            if not isinstance(actual, str):
                return None

            if " ".join(actual.split()) != expected:
                return None

            tools.add(tool)

        if (
            tools != {"Tesseract", "PaddleOCR"}
            or len(artifact_hashes) != 1
        ):
            return None
        grid[coord] = r
    finding = monthly_change(task, grid, identities[rev])

    if finding is None:
        return None

    if project_titles:
        titles = {
            row["raw_text"] for row in project_titles
        }

        if len(titles) != 1:
            return None

        title = next(iter(titles))

        finding["answer"] += (
            " These figures are reported in the document titled "
            + repr(title)
            + "; they do not establish counts outside that document's scope."
        )

        for row in project_titles:
            finding["citations"].append(
                citation(row, identities[rev])
            )

    for row in discrepancies:
        finding["answer"] += (
            " The section heading reads "
            + repr(row["raw_text"])
            + ", but the verified table labels the metric Visits."
            " These figures do not establish unique visitor counts."
        )
        finding["citations"].append(
            citation(row, identities[rev])
        )

    return finding


def monthly_change(task, grid, identity):
    from app.generation.verdict import citation
    from app.calculations.decimal_ops import MONTHS
    metric = requested_count_metric(evidence_request_text(task))
    if not 6 <= len(grid) <= 26:
        return None

    def label(i, j):
        return grid[i, j]["raw_text"].strip().lower()

    by_month = {}
    horizontal = False
    width = len(grid) // 2

    if (
        len(grid) % 2 == 0
        and set(grid) == {(i, j) for i in range(2) for j in range(width)}
        and label(0, 0) in ("measure", "metric")
        and label(1, 0) == metric
    ):
        horizontal = True

        if any(grid[0, j]["payload"]["role"] != "column_header"
               for j in range(width)):
            return None

        h = grid[1, 0]["payload"]

        if h["role"] != "row_header":
            return None

        for j in range(1, width):
            month = label(0, j)
            v = grid[1, j]["payload"]

            if (
                month not in MONTHS
                or month in by_month
                or v["role"] != "value"
                or v["links"].get("row_headers") != [h["id"]]
                or v["links"].get("column_headers") != [
                    grid[0, j]["payload"]["id"]
                ]
                or v["attributes"].get("numeric_literal") != label(1, j)
                or not re.fullmatch(r"[0-9]{1,16}", label(1, j))
            ):
                return None

            by_month[month] = j

    else:
        if set(grid) != {
            (i, j) for i in range(len(grid)//2) for j in range(2)
        }:
            return None

        if label(0, 0) != "month" or label(0, 1) != metric:
            return None

        if any(grid[0, j]["payload"]["role"] != "column_header"
               for j in range(2)):
            return None

        for i in range(1, len(grid)//2):
            h, v = (grid[i, j]["payload"] for j in range(2))
            month = label(i, 0)

            if (
                month not in MONTHS
                or month in by_month
                or h["role"] != "row_header"
                or v["role"] != "value"
                or v["links"].get("row_headers") != [h["id"]]
                or v["links"].get("column_headers") != [
                    grid[0, 1]["payload"]["id"]
                ]
                or v["attributes"].get("numeric_literal") != label(i, 1)
                or not re.fullmatch(r"[0-9]{1,16}", label(i, 1))
            ):
                return None

            by_month[month] = i

    periods = [p.lower() for p in task["periods"]]
    if not all(p in by_month for p in periods) or MONTHS.index(periods[0]) >= MONTHS.index(periods[1]):
        return None
    operands, inputs = [], []
    cited = [grid[0, 0], grid[1, 0] if horizontal else grid[0, 1]]

    for period in periods:
        i = by_month[period]

        if horizontal:
            row = grid[1, i]
            cited.extend([grid[0, i], row])
            value = label(1, i)
        else:
            row = grid[i, 1]
            cited.extend([grid[i, 0], row])
            value = label(i, 1)
        scope = row["payload"]["parent_table"]
        operands.append(Operand(Decimal(value), (row["id"],), (period.title(),), scope, metric, "count", None, None))
        inputs.append(dict(source_id=row["id"], revision_id=row["revision_id"], value=value, literal=row["raw_text"],
                           periods=[period.title()], unit="count", currency=None, scale=None, sign="unsigned",
                           precision_decimal_places=0, metric=metric, scope=scope))
    if not operands[0].value:
        return None
    calculations = []
    for op in ("absolute_change", "percent_change"):
        out, rounded = calculate(op, operands, monthly_counts=True)
        calc = dict(operation=op, inputs=inputs, value=format(out.value, "f"), periods=list(out.periods),
                    currency=None, unit=out.unit, scale=None, scope=scope, metric=metric, rounded=rounded,
                    precision_decimal_places=max(0, -out.value.as_tuple().exponent))
        calculations.append(dict(calc, id=digest(calc)))
    before, after = operands
    pct = Decimal(calculations[1]["value"])
    answer = (f"{before.periods[0]} (baseline) {before.value} {metric}, {after.periods[0]} {after.value} {metric}. "
              f"Change {after.value-before.value:+} {metric} ({pct:+.2f}%). "
              "Both OCR readings agree. This assumes both months refer to the same year.")
    return dict(status="calculated", reason=None, answer=answer, calculations=calculations,
                citations=[citation(r, identity) for r in cited], reasoning_method="dual_reviewed_monthly_counts")
