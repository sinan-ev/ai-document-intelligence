"""Add exact, independently verified comparative operands from the same revision.

This is a bounded relational evidence supplement, not a replacement for the
hybrid retrieval or the independent calculation/citation verifier.
"""
import re

from app.calculations.decimal_ops import period_bounds
from app.retrieval.service import read_evidence, serialize_numeric


def normalize(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


def requested_label(label, spec):
    """Identify an exact source label inside the objective, even with longer search phrases."""
    return bool(label and (f" {label} " in f" {normalize(spec.get('objective'))} "
                           or label in {normalize(term) for term in spec.get("search_terms", [])}))


def combined_row_request(spec):
    return (spec.get("kind") == "retrieve" and any(
        "combined total" in normalize(item) and "row" in normalize(item)
        for item in spec.get("evidence_requirements", [])))


def observed_period_bounds(period):
    try:
        return period_bounds(period)
    except ValueError:
        return None


def enrich_financial_evidence(result, tasks, catalog, edges):
    """Retain search ranks; attach task-local, source-addressable fact bundles."""
    from app.generation.rounding_reasoning import requested_comparison, caption_context

    for spec, item in zip(tasks, result["results"], strict=True):
        combined = combined_row_request(spec)
        comparison = requested_comparison(spec)
        reconciliation = any(operation.get("operation") == "reconcile"
                             for operation in spec.get("required_operations") or [])
        if not combined and len(spec.get("periods", [])) < 2 and not reconciliation:
            continue
        requested_periods = set(spec.get("periods", ()))
        windows = {bound for p in requested_periods if (bound := observed_period_bounds(p)) is not None}
        statement_dates = {(end, end) for start, end in windows if comparison and start < end}
        request = normalize(spec["objective"] + " " + spec["scope"])
        selected = []
        for identifier, row in catalog.items():
            if row["kind"] != "reported_fact":
                continue
            payload = row["payload"]
            attrs = payload.get("attributes", {})
            if comparison and attrs.get("relationship_verification") == "same_figure_geometry_and_cross_engine_value":
                captions = payload.get("links", {}).get("unit_context", [])
                if len(captions) == 1:
                    caption = catalog.get("unit:" + captions[0], {}).get("raw_text")
                    try:
                        if caption_context(caption, comparison[0], comparison[1]):
                            selected.append(identifier)
                    except ValueError:
                        pass
                continue
            if attrs.get("verification_state") != "independently_verified":
                continue
            actual = attrs.get("periods", ())
            if len(actual) != 1:
                continue
            if (requested_periods and actual[0] not in requested_periods
                    and observed_period_bounds(actual[0]) not in windows | statement_dates):
                continue
            # When the request explicitly asks for group-level figures, a
            # subsidiary/core-only fact is not a comparable operand.
            if not combined and " group " in f" {request} " and "group" not in normalize(attrs.get("scope")):
                continue
            headers = {
                normalize(catalog.get(f"unit:{key}", {}).get("raw_text"))
                for key in payload.get("links", {}).get("row_headers", [])
            }
            if any(requested_label(label, spec) or (reconciliation and label.startswith("total ")
                   and requested_label(label.removeprefix("total "), spec)) for label in headers):
                selected.append(identifier)

        # Do not narrow an ambiguous population by an arbitrary first-N cutoff.
        if not selected or len(selected) > 24:
            continue

        visible = {row["id"]: row for row in item["evidence"]}
        additions = set()

        def include(identifier):
            if identifier in additions or identifier not in catalog:
                return
            additions.add(identifier)
            row = catalog[identifier]
            if row["kind"] == "reported_fact":
                include("unit:" + row["payload"]["id"])
            if row["kind"] != "unit":
                return
            payload = row["payload"]
            if combined and (table := payload.get("parent_table")):
                include("unit:" + table)
            for relation, targets in payload.get("links", {}).items():
                if relation in {
                    "row_headers", "column_headers", "unit_context", "footnotes",
                    "chart_category", "chart_period_context",
                }:
                    for target in targets:
                        include("unit:" + target)
            for raw_id in payload.get("evidence", []):
                include("raw:" + raw_id)

        for identifier in selected:
            include(identifier)
        visible.update({identifier: catalog[identifier] for identifier in additions})
        item["evidence"] = list(visible.values())
        relevant = [
            tuple(edge) for edge in edges
            if (edge[0] in additions or edge[1] in additions)
            and all(key in visible for key in (edge[0], edge[1], edge[3]))
        ]
        item["links"] = [list(edge) for edge in dict.fromkeys([
            *(tuple(edge) for edge in item["links"]), *relevant,
        ])]
        item["supplemental_record_ids"] = sorted(
            set(item.get("supplemental_record_ids", [])) | additions
        )
        item["verified_financial_context_ids"] = sorted(selected)
    return result


def supplement_comparative_evidence(engine, revision, result, tasks):
    """Read the immutable relational catalog only when a comparison is needed."""
    from app.retrieval.narrative_supplement import (
        narrative_requirements, enrich_narrative_evidence, final_page_contact, enrich_final_page_contact,
    )
    from app.retrieval.visual_supplement import visual_terms, enrich_visual_evidence

    from app.generation.general_evidence import request_kind, supplement
    if not tasks or not any(
        request_kind(spec)
        or len(spec.get("periods", [])) >= 2 or any(narrative_requirements(spec))
        or combined_row_request(spec)
        or any(op.get("operation") == "reconcile" for op in spec.get("required_operations", []))
        or visual_terms(spec) or final_page_contact(spec)
        for spec in tasks
    ):
        return result
    if len(tasks) != len(result["results"]):
        raise ValueError("comparative_retrieval_task_population_mismatch")
    catalog, edges = read_evidence(engine, revision)
    serialize_numeric(catalog)
    supplement(result, tasks, catalog)
    enrich_financial_evidence(result, tasks, catalog, edges)
    enrich_narrative_evidence(result, tasks, catalog, edges)
    enrich_final_page_contact(result, tasks, catalog)
    return enrich_visual_evidence(result, tasks, catalog, edges)
