"""Normalize only request bindings recoverable from committed email text."""

from collections import Counter
import re
import unicodedata


QUESTION = re.compile(r"(?im)^[ \t]*q(?:uestion)?[ \t]*(?P<number>\d{1,3})[.):][ \t]+")
HISTORY_KINDS = {"quoted_history", "forwarded_history"}


def normalize_source_text(value):
    value = unicodedata.normalize("NFC", value)
    value = value.translate(str.maketrans(dict.fromkeys("‐‑‒–—−", "-")))
    return " ".join(value.casefold().split())


def request_key(value):
    return normalize_source_text(unlabel(value)).rstrip(".?!")


def unlabel(value):
    value = value.strip()
    prefix = QUESTION.match(value)
    return value[prefix.end():] if prefix else value


def source_contains(original, value):
    value = normalize_source_text(value)
    return bool(value and re.search(rf"(?<!\w){re.escape(value)}(?!\w)", normalize_source_text(original)))


def question_catalog(segments):
    # Limit deterministic coverage to explicit question labels. A general numbered
    # list can be background facts or instructions from an older message.
    catalog = []
    for segment in segments:
        if segment.get("metadata", {}).get("kind") != "current":
            continue
        alias, text = segment["source_id"], segment["text"]
        markers = list(QUESTION.finditer(text))
        counts = Counter(int(marker["number"]) for marker in markers)
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            quote = re.split(r"\r?\n[ \t]*\r?\n", text[marker.end():end], maxsplit=1)[0].strip()
            number = int(marker["number"])
            if source_contains(text, quote):
                ref = f"{alias}:Q{number}" if counts[number] == 1 else None
                catalog.append((ref, alias, quote))
    return catalog


def match_request(value, candidates):
    key = request_key(value)
    if not key:
        return []
    exact = [candidate for candidate in candidates if request_key(candidate[1]) == key]
    if exact:
        return exact
    # A uniquely quoted complete opening sentence can recover a dropped qualifier.
    prefix = normalize_source_text(unlabel(value))
    if prefix[-1:] not in ".?!":
        return []
    return [candidate for candidate in candidates if normalize_source_text(candidate[1]).startswith(prefix + " ")]


def normalize_draft(draft, segments, audit, disposition_model, inventory):
    sources = {item["source_id"]: item for item in segments}
    catalog = list(dict.fromkeys((alias, quote) for _, alias, quote in inventory))
    references = {ref.casefold(): (alias, quote) for ref, alias, quote in inventory if ref}
    changes = []
    for disposition in draft.requests:
        reference = references.get(disposition.request.strip().casefold())
        if reference is not None:
            if disposition.source_id == reference[0]:
                disposition.request = reference[1]
                changes.append("resolved_disposition_reference")
            continue
        locally_grounded = source_contains(sources.get(disposition.source_id, {}).get("text", ""), disposition.request)
        matched = match_request(disposition.request, catalog)
        if len(matched) == 1 and (not locally_grounded or matched[0][0] == disposition.source_id):
            alias, quote = matched[0]
            if (disposition.source_id, disposition.request) != (alias, quote):
                disposition.source_id, disposition.request = alias, quote
                changes.append("canonical_disposition")

    distinct = {}
    for item in draft.requests:
        key = item.source_id, normalize_source_text(item.request), item.status
        if key in distinct:
            changes.append("duplicate_disposition_removed")
        distinct.setdefault(key, item)
    draft.requests = list(distinct.values())
    represented = {(item.source_id, request_key(item.request)) for item in draft.requests}
    for alias, quote in catalog:
        if (alias, request_key(quote)) not in represented:
            draft.requests.append(disposition_model(source_id=alias, request=quote, status="applicable"))
            changes.append("explicit_question_coverage")
    aliases = {item.source_id for item in draft.requests}
    for alias, segment in sources.items():
        if alias not in aliases and segment.get("metadata", {}).get("kind") in HISTORY_KINDS:
            draft.requests.append(disposition_model(source_id=alias, request=segment["text"], status="uncertain"))
            changes.append("unclassified_quoted_context")

    # Retain separately grounded model dispositions, including requests without a
    # question label. The compiler still checks disposition conflicts and coverage.
    applicable = list(dict.fromkeys((item.source_id, item.request) for item in draft.requests
                     if item.status == "applicable"
                     and source_contains(sources.get(item.source_id, {}).get("text", ""), item.request)))
    for task in draft.tasks:
        if any(alias not in sources for alias in task.source_ids):
            continue
        local = [item for item in applicable if item[0] in task.source_ids]
        objective = match_request(task.objective, local or applicable)
        bound = []
        for quote in task.source_requests:
            reference = references.get(quote.strip().casefold())
            if reference is not None:
                matches = [reference] if reference in (local if task.source_ids else applicable) else []
            else:
                matches = match_request(quote, local)
                if not matches and not local:
                    matches = match_request(quote, applicable)
            if len(matches) != 1:
                break
            bound.append(matches[0])
        else:
            if not bound and len(objective) == 1:
                bound = objective
            elif not bound and len(local) == 1 and len(task.source_ids) == 1:
                bound = local
            if bound:
                if len(bound) != len(set(bound)):
                    continue
                labels = list(dict.fromkeys(alias for alias, _ in bound))
                quotes = [quote for _, quote in bound]
                if (labels, quotes) != (task.source_ids, task.source_requests):
                    task.source_ids, task.source_requests = labels, quotes
                    changes.append("canonical_task_binding")
                continue
        # An exact objective can resolve a shorter excerpt from the same question.
        if len(task.source_requests) == len(objective) == 1 and objective[0][0] in task.source_ids:
            claimed = match_request(task.source_requests[0], applicable)
            if not claimed and source_contains(objective[0][1], unlabel(task.source_requests[0])):
                task.source_ids, task.source_requests = [objective[0][0]], [objective[0][1]]
                changes.append("exact_objective_binding")
    if changes:
        audit["source_normalizations"] = changes
    return draft
