"""Admit verbatim email statements for thread questions with limited source authority."""

import re
from typing import Literal

from pydantic import Field

from app.planning.service import StrictModel


ThreadFactKind = Literal["chronology", "reporting_scope", "superseded_instruction", "deadline", "missing_item"]
EMAIL_INTENT = re.compile(r"\b(?:e-?mail|thread|conversation|message|sender)\b", re.I)
PDF_ONLY = re.compile(
    r"\b(?:from|in|on) (?:the )?(?:attached )?(?:pdf|attachment|financial statements?|page\s+\d+)\b"
    r"|\b(?:printed|shown|reported) (?:in|on)\b", re.I,
)
INTENT = {
    "chronology": re.compile(r"\b(?:chronology|message order|first|latest|earlier|prior|follow.up|sequence)\b", re.I),
    "reporting_scope": re.compile(
        r"\b(?:reporting (?:scope|period|basis)|review scope|comparat(?:ive|or)s?|scope|period)\b", re.I,
    ),
    "superseded_instruction": re.compile(r"\b(?:supersed\w*|withdraw\w*|supplant\w*|replac\w*|overrid\w*)\b", re.I),
    "deadline": re.compile(r"\b(?:deadline|due date|due by|when is .* due)\b", re.I),
    "missing_item": re.compile(r"\b(?:missing|outstanding|not (?:yet )?(?:been )?(?:provided|received|submitted))\b", re.I),
}
CHRONOLOGY = re.compile(
    r"\b(?:first|latest|earlier|prior|later) (?:message|email|request|instruction|response)\b"
    r"|\b(?:message|email|request|instruction|response)\b.{0,45}"
    r"\b(?:came first|came later|was earlier|was prior|followed|preceded)\b", re.I,
)
SCOPE = re.compile(
    r"\b(?:reporting (?:scope|period|basis)|review scope|comparat(?:ive|or)s?|"
    r"comparative (?:basis|period)|(?:the )?prior[- ]year as (?:the )?(?:denominator|baseline)|"
    r"year ended|period ended|(?:use|review|cover|include|exclude)\b.{0,90}"
    r"\b(?:figures|group|departments?|divisions?|consolidated|scope|period|operations|sites?|branches?))\b", re.I,
)
SUPERSESSION = re.compile(
    r"\b(?:supersed\w*|withdraw\w*|replac\w*|overrid\w*|disregard|ignore)\b", re.I,
)
INSTRUCTION = re.compile(r"\b(?:request|instruction|direction|earlier|previous|prior|original)\b", re.I)
PAST_INSTRUCTION = re.compile(r"\b(?:earlier|previously|originally|initially)\b.{0,55}"
                              r"\b(?:asked|requested|instructed|wanted)\b", re.I)
DISREGARD = re.compile(r"\b(?:disregard|ignore)\b", re.I)
DEADLINE = re.compile(r"\b(?:deadline|due date|due (?:on|by)|submit by|send by)\b", re.I)
TIME = re.compile(r"\d|\b(?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
OLD_DEADLINE = re.compile(r"\b(?:earlier|previous|prior|original|old|no) (?:review )?(?:deadline|due date)\b", re.I)
MISSING = re.compile(
    r"\b(?:missing|outstanding)\s*:|\b(?:still|is|are|remains?) (?:still )?(?:missing|outstanding)\b"
    r"|\b(?:missing|outstanding) (?:items?|documents?|information|evidence|approval|reconciliation)\b"
    r"|\b(?:no|not|never|neither)\b.{0,140}"
    r"\b(?:provided|received|supplied|submitted|attached|included|available|completed)\b", re.I,
)
MISSING_APPROVAL = re.compile(
    r"\b(?:no|neither)\s+(?:(?:signed|formal|written|documented|internal|required)\s+)*approval\b"
    r"(?:(?![.;]|\b(?:required|necessary)\b).){0,100}\b(?:provided|received|submitted|granted|obtained)\b"
    r"|\bapproval\s+(?:has|have|was|is)\s+not\s+(?:yet\s+)?(?:been\s+)?"
    r"(?:provided|received|submitted|granted|obtained)\b", re.I,
)
POSITIVE_APPROVAL = re.compile(
    r"(?:^|[.;]|\b(?:but|however)\s+)\s*(?:(?:the|a|signed|formal|internal|written)\s+)*"
    r"approval\s+(?:has been|was|is)\s+(?:granted|received|signed|recorded|obtained)\b", re.I,
)
CONDITIONAL = re.compile(r"^(?:if|unless|whether|please (?:confirm|check|ask)|can you|could you)\b", re.I)
REQUESTED = re.compile(r"^(?:please )?(?:confirm|identify|state|list|determine|tell me|report what)\b", re.I)
SCOPE_DIRECTIVE = re.compile(r"^(?:please )?(?:use|prepare|base|cover|include|exclude|review)\b", re.I)
UNCONFIRMED = re.compile(r"\b(?:unknown|tentative|proposed|tbd|to be confirmed|not (?:yet )?(?:confirmed|set))\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
QUESTION_LINE = re.compile(r"^\s*(?:Q\s*\d+|Question\s+\d+)\s*[.):]", re.I)
QUOTED_HEADER = re.compile(r"^\s*(?:-{2,}|(?:From|Sent|Date|To|Cc|Subject):)", re.I)
MAX_THREAD_QUOTE = 360


class ProposedThreadFact(StrictModel):
    kind: ThreadFactKind
    source: str
    quote: str = Field(min_length=1, max_length=MAX_THREAD_QUOTE)


def approval_is_outstanding(quote):
    return bool(MISSING_APPROVAL.search(quote) and not POSITIVE_APPROVAL.search(quote))


def requested_thread_facts(task):
    if task.get("kind") not in {"retrieve", "verify_decision"}:
        return set()
    objective = task.get("objective", "")
    email = EMAIL_INTENT.search(objective + " " + task.get("scope", ""))
    if PDF_ONLY.search(objective) and not EMAIL_INTENT.search(objective):
        return set()
    kinds = {kind for kind, marker in INTENT.items() if marker.search(objective)}
    if not email:
        if not re.search(r"\b(?:reporting|review) (?:scope|period|basis)\b|\bcomparat(?:ive|or)s?\b",
                         objective, re.I):
            kinds.discard("reporting_scope")
        if "superseded_instruction" not in kinds:
            kinds.discard("chronology")
    return kinds


def thread_quotes(row, kinds):
    """Return bounded selectable excerpts, without treating quoted history as current."""
    payload = row["payload"]
    if (not kinds or row["kind"] != "unit" or payload.get("kind") != "email"
            or row["page"] is not None or not row["raw_text"]):
        return {}
    metadata = payload["attributes"]
    current = metadata.get("kind") == "current"
    lines = [line for line in row["raw_text"].splitlines() if not QUESTION_LINE.match(line)
             and not (metadata.get("quoted_from") and QUOTED_HEADER.match(line))]
    valid = list(dict.fromkeys(quote for part in SENTENCE.split("\n".join(lines)) if (quote := part.strip())
                               and len(quote) <= MAX_THREAD_QUOTE and not quote.endswith("?")
                               and not CONDITIONAL.search(quote) and not REQUESTED.search(quote)))
    rules = {
        "chronology": lambda quote: CHRONOLOGY.search(quote),
        "reporting_scope": lambda quote: current and SCOPE.search(quote)
        and not (SUPERSESSION.search(quote) or PAST_INSTRUCTION.search(quote)),
        "superseded_instruction": lambda quote: current and SUPERSESSION.search(quote) and INSTRUCTION.search(quote)
        and (not DISREGARD.search(quote) or SCOPE.search(quote)),
        "deadline": lambda quote: current and DEADLINE.search(quote) and TIME.search(quote)
        and not (UNCONFIRMED.search(quote) or OLD_DEADLINE.search(quote)),
        "missing_item": lambda quote: current and MISSING.search(quote)
        and not re.search(r"\b(?:if|whether|unless|might|may|would|could)\b", quote, re.I),
    }
    selected = {kind: [quote for quote in valid if rules[kind](quote)][:6 if kind == "reporting_scope" else 2]
                for kind in INTENT if kind in kinds}
    if ("chronology" in kinds and not selected["chronology"] and valid
            and (current and metadata.get("envelope_date")
                 or metadata.get("relative_to_envelope") == "earlier" and metadata.get("observed_dates"))):
        instructions = []
        if metadata.get("quoted_from"):
            instructions = [quote for quote in valid if SCOPE_DIRECTIVE.search(quote) and SCOPE.search(quote)]
        selected["chronology"] = (instructions or valid)[:1]
    return {kind: quotes for kind, quotes in selected.items() if quotes}
