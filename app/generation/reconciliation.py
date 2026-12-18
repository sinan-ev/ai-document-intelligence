"""Bind established balance-sheet relationships to verified reported rows."""

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext

from app.calculations.decimal_ops import VerificationError, require_compatible_operands


LABELS = {
    "total assets": "assets",
    "total current assets": "current_assets",
    "total non current assets": "non_current_assets",
    "total noncurrent assets": "non_current_assets",
    "total liabilities": "liabilities",
    "total current liabilities": "current_liabilities",
    "total non current liabilities": "non_current_liabilities",
    "total noncurrent liabilities": "non_current_liabilities",
    "net assets": "net_assets",
    "total net assets": "net_assets",
    "assets less liabilities": "net_assets",
    "total assets less total liabilities": "net_assets",
    "total assets less liabilities": "net_assets",
    "total equity": "net_assets",
}

# Equity is the residual after deducting liabilities (IFRS Conceptual Framework 4.63).
# Current and non-current components are separate classifications (7.7).
RELATIONSHIPS = {
    ("net_assets", frozenset({"assets", "liabilities"})): {"assets": 1, "liabilities": -1},
    ("net_assets", frozenset({"assets", "current_liabilities", "non_current_liabilities"})):
        {"assets": 1, "current_liabilities": -1, "non_current_liabilities": -1},
    ("liabilities", frozenset({"current_liabilities", "non_current_liabilities"})):
        {"current_liabilities": 1, "non_current_liabilities": 1},
    ("assets", frozenset({"current_assets", "non_current_assets"})):
        {"current_assets": 1, "non_current_assets": 1},
}

STATEMENT = re.compile(
    r"((?:consolidated |group )?(?:statement of financial position|balance sheet))"
    r"(?:\s*\(continued\))?", re.I,
)
SIGN_NOTE = re.compile(
    r"(?:\[?\d+\]?\s*[.)]?\s+)?(?:(total|current|non[ -]?current) )?liabilities "
    r"are (?:shown|presented|reported) as (negative amounts|deductions|positive amounts)\.?", re.I,
)
LIABILITY_QUALIFIERS = {
    "total": "liabilities", "current": "current_liabilities", "noncurrent": "non_current_liabilities",
}
EQUATION = re.compile(r"(.{1,120}?)(?:\s*=\s*|\s+equals\s+)", re.I)
HYPHENS = str.maketrans({char: " " for char in "-\u2010\u2011\u2012\u2013\u2014"})


@dataclass(frozen=True)
class EstablishedReconciliation:
    relationship: str
    roles: tuple[str, ...]
    directions: tuple[int, ...]
    evidence: tuple[tuple[str, str], ...]
    liability_presentation: str | None


def label_role(text):
    return LABELS.get(" ".join((text or "").casefold().translate(HYPHENS).split()))


def row_header(key, row, sources):
    payload = row["payload"]
    labels = payload.get("links", {}).get("row_headers", ())
    table = payload.get("parent_table")
    if (row["kind"] != "reported_fact" or payload.get("kind") != "cell"
            or payload.get("role") != "value" or len(labels) != 1 or not table
            or not payload["links"].get("column_headers") or not payload["links"].get("unit_context")):
        return None
    header_key = key[0], "unit:" + labels[0]
    header = sources.get(header_key)
    if not header or header["kind"] != "unit" or not header["page"]:
        return None
    label = header["payload"]
    if (label.get("kind") != "cell" or label.get("role") != "row_header"
            or label.get("parent_table") != table or not label.get("bbox")):
        return None
    role = label_role(header["raw_text"])
    return (header_key, role) if role else None


def statement_anchors(revision, pages, sources):
    titles = {}
    for key, row in sources.items():
        if (key[0] != revision or row["kind"] != "unit" or row["page"] not in pages
                or row["payload"].get("kind") not in {"heading", "text"} or not row["payload"].get("bbox")):
            continue
        match = STATEMENT.fullmatch(" ".join((row["raw_text"] or "").split()))
        if match:
            titles.setdefault(row["page"], {})[key] = match[1].casefold()
    if (titles.keys() != pages or any(len(matches) != 1 for matches in titles.values())
            or len({name for matches in titles.values() for name in matches.values()}) != 1):
        raise VerificationError("reconciliation_statement_unverified")
    return {next(iter(matches)) for matches in titles.values()}


def liability_signs(keys, operands, roles, sources):
    notes = set()
    signs = set()
    for key, operand, role in zip(keys, operands, roles, strict=True):
        if not role.endswith("liabilities"):
            if role != "net_assets" and operand.value < 0:
                raise VerificationError("reconciliation_sign_unverified")
            continue
        sign = "signed_deductions" if operand.value < 0 else "positive_magnitudes"
        if operand.value:
            signs.add(sign)
        linked = {}
        for note_id in sources[key]["payload"]["links"].get("footnotes", ()):
            note_key = key[0], "unit:" + note_id
            row = sources.get(note_key)
            if not row or row["kind"] != "unit" or not row["page"] or not row["payload"].get("bbox"):
                continue
            if row["payload"].get("kind") in {"footnote", "text"} and (match := SIGN_NOTE.fullmatch(
                    " ".join((row["raw_text"] or "").split()))):
                qualifier = (match[1] or "").casefold().replace(" ", "").replace("-", "")
                if qualifier and LIABILITY_QUALIFIERS[qualifier] != role:
                    continue
                value = "positive_magnitudes" if match[2].casefold() == "positive amounts" else "signed_deductions"
                linked[note_key] = value
        conventions = set(linked.values())
        # A correctly parsed signed source literal is itself sign provenance.
        # Require the stored literal and sign annotation to agree; any linked
        # convention must also agree. This avoids inferring sign from arithmetic.
        attrs = sources[key]["payload"].get("attributes", {})
        literal = attrs.get("numeric_literal")
        literal_sign = attrs.get("sign")
        source_sign_verified = bool(literal and literal == sources[key]["raw_text"]
                                    and ((operand.value < 0 and literal_sign == "negative"
                                          and literal.strip().startswith(("(", "-", "−")))
                                         or (operand.value > 0 and literal_sign in {"positive", "unsigned"}
                                             and not literal.strip().startswith(("(", "-", "−")))))
        if (len(conventions) > 1 or (operand.value and conventions and sign not in conventions)
                or (operand.value < 0 and not conventions and not source_sign_verified)):
            raise VerificationError("reconciliation_sign_unverified")
        signs.update(conventions)
        if operand.value < 0 and not conventions and source_sign_verified:
            signs.add("signed_deductions")
        notes.update(linked)
    if len(signs) > 1:
        raise VerificationError("reconciliation_sign_unverified")
    return next(iter(signs), None), notes


def check_role_conflicts(keys, operands, roles, sources, scopes, verify_operand):
    selected = dict(zip(roles, operands, strict=True))
    revision = keys[-1][0]
    target = operands[-1]
    liability_roles = {"liabilities", "current_liabilities", "non_current_liabilities"}
    alternatives = {}
    tables = {sources[key]["payload"]["parent_table"] for key in keys}
    for key, row in sources.items():
        if key[0] != revision or key in keys or row["kind"] != "reported_fact" or row["numeric_value"] is None:
            continue
        attrs = row["payload"]["attributes"]
        scope = scopes.get((revision, row["page"]))
        currency = attrs.get("currency")
        dimensions = attrs.get("unit") or ("currency" if currency else None), currency, attrs.get("reported_scale")
        if (not scope or target.scope != f"{revision}:{scope[1].casefold()}"
                or tuple(attrs.get("periods", ())) != target.periods or dimensions != target.dimensions()):
            continue
        header = row_header(key, row, sources)
        if not header:
            continue
        header_key, role = header
        if role in selected:
            if Decimal(row["numeric_value"]) != selected[role].value:
                raise VerificationError("conflicting_reconciliation_role")
        elif (roles[-1] == "net_assets" and role in liability_roles
              and row["payload"]["parent_table"] in tables):
            value, context = verify_operand(key)
            if role in alternatives and alternatives[role][1].value != value.value:
                raise VerificationError("conflicting_reconciliation_role")
            if role not in alternatives or key < alternatives[role][0]:
                alternatives[role] = (key, value, [header_key, *context])
    known = {role: (key, operand) for key, operand, role in zip(keys, operands, roles, strict=True)}
    known.update({role: pair[:2] for role, pair in alternatives.items()})
    if roles[-1] != "net_assets" or not liability_roles <= known.keys():
        return set()
    total, current, non_current = ("liabilities", "current_liabilities", "non_current_liabilities")
    checked = (total, current, non_current)
    sign_keys, sign_values = zip(*(known[role] for role in checked), strict=True)
    _, notes = liability_signs(sign_keys, sign_values, checked, sources)
    with localcontext() as context:
        context.prec = 160
        if sign_values[0].value != sign_values[1].value + sign_values[2].value:
            raise VerificationError("conflicting_reconciliation_role")
    return notes | {source for key, _, context in alternatives.values() for source in (key, *context)}


def established_reconciliation(operands, inputs, sources, scopes, verify_operand):
    if any("source_id" not in item for item in inputs):
        raise VerificationError("reconciliation_basis_unverified")
    require_compatible_operands(operands)
    if any(operand.periods != operands[-1].periods for operand in operands):
        raise VerificationError("incompatible_comparison_periods")
    keys = tuple((item["revision_id"], item["source_id"]) for item in inputs)
    headers = [row_header(key, sources[key], sources) for key in keys]
    if any(not header or header[1] != label_role(operand.metric)
           for header, operand in zip(headers, operands, strict=True)):
        raise VerificationError("reconciliation_basis_unverified")
    roles = tuple(header[1] for header in headers)
    coefficients = RELATIONSHIPS.get((roles[-1], frozenset(roles[:-1])))
    if not coefficients or len(set(roles)) != len(roles):
        raise VerificationError("reconciliation_relationship_unverified")
    revision, control_page = keys[-1][0], sources[keys[-1]]["page"]
    # A model may not sidestep a printed control equation by leaving its basis blank.
    if any(key[0] == revision and row["page"] == control_page and row["kind"] == "unit"
           and row["payload"].get("kind") != "email" and (match := EQUATION.match(row["raw_text"] or ""))
           and label_role(match[1]) == roles[-1] for key, row in sources.items()):
        raise VerificationError("reconciliation_basis_unverified")
    pages = {sources[key]["page"] for key in keys}
    tables = {sources[key]["payload"]["parent_table"] for key in keys}
    evidence = {header[0] for header in headers}
    if len(pages) > 1 or len(tables) > 1:
        evidence.update(statement_anchors(revision, pages, sources))
    evidence.update(check_role_conflicts(keys, operands, roles, sources, scopes, verify_operand))
    presentation, notes = liability_signs(keys, operands, roles, sources)
    evidence.update(notes)
    directions = tuple(
        -coefficients[role] if roles[-1] == "net_assets" and role.endswith("liabilities")
        and presentation == "signed_deductions" else coefficients[role]
        for role in roles[:-1]
    )
    return EstablishedReconciliation(roles[-1], roles, directions, tuple(sorted(evidence)), presentation)
