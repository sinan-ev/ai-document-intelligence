"""Select task-local evidence without narrowing the verifier's evidence catalog."""

import json
import re
from collections import defaultdict
from functools import lru_cache
from itertools import zip_longest

from app.calculations.decimal_ops import metric_terms
from app.planning.budget import TOKEN_LIMIT, request_tokens, token_count


def task_retrieval_order(documents):
    orders = defaultdict(dict)
    for document in documents:
        revision = document["revision_id"]
        for index, result in enumerate(document["results"], 1):
            order = orders[f"T{index}"]
            chunks = dict.fromkeys([*(result.get("reranked") or ()), *result.get("rrf", ())])
            ranks = {chunk: rank for rank, chunk in enumerate(chunks)}
            linked = {}
            for chunk, unit, relation, _ in result.get("links", ()):
                if chunk in ranks and relation in {"owns_text_fragment", "includes_context_reference"}:
                    # Context is explicit, but the chunk's own text has priority.
                    rank = ranks[chunk] + (len(ranks) if relation == "includes_context_reference" else 0)
                    linked[unit] = min(linked.get(unit, rank), rank)
            exact = set(result.get("exact_record_ids", ()))
            for row in result["evidence"]:
                source = row["id"]
                owner = "unit:" + row["payload"]["id"] if row["kind"] == "reported_fact" else source
                if owner in linked or source in exact or owner in exact:
                    order[revision, source] = (linked.get(owner, float("inf")), source in exact or owner in exact)
            # Stored, source-addressable context supplements are ranked after retrieved
            # chunks while remaining inside the same task and revision boundary.
            for offset, source in enumerate(result.get("supplemental_record_ids", ())):
                order[revision, source] = (len(ranks) + offset, False)
            for offset, source in enumerate(result.get("narrative_context_ids", ())):
                order[revision, source] = (-1000 + offset, True)
            for offset, source in enumerate(result.get("verified_financial_context_ids", ())):
                order[revision, source] = (-500 + offset, True)
    return orders


def operand_dependencies(candidates, presentable, task, evidence, aliases):
    if task.get("kind") == "compound":
        windows = [set(item["periods"] or task["periods"]) for item in task["required_operations"]
                   if item["operation"] in {"retrieve", "absolute_change", "percent_change"}]
    else:
        windows = [set(task.get("periods", ()))]
    companions = {}
    for periods in windows:
        if len(periods) < 2 or task.get("kind") not in {"calculate", "compare", "retrieve", "compound"}:
            continue
        groups = defaultdict(dict)
        for identifier in dict.fromkeys([*candidates, *sorted(presentable)]):
            item = evidence[identifier]
            actual = item.get("attributes", {}).get("periods", ())
            if (group := item.get("operand_group")) and len(actual) == 1 and actual[0] in periods:
                groups[group].setdefault(actual[0], identifier)
        for identifier in candidates:
            group = groups.get(evidence[identifier].get("operand_group"), {})
            if periods <= group.keys():
                companions[identifier] = (*companions.get(identifier, ()), *group.values())
    if re.search(r"\b(?:highest|lowest|greatest|smallest|maximum|minimum)\b", task["objective"], re.I):
        figures = defaultdict(list)
        for identifier in sorted(presentable):
            bar = evidence[identifier].get("attributes", {}).get("verified_bar", {})
            if isinstance(bar, dict) and bar.get("figure"):
                figures[aliases[identifier][0], bar["figure"]].append(identifier)
        for bars in figures.values():
            for identifier in bars:
                companions[identifier] = (*companions.get(identifier, ()), *bars)
    return companions


def balanced_roots(task, roots, indexed, aliases, priority, spec):
    """Prioritize explicit metric phrases and diversify within a retrieved rank."""
    from collections import Counter

    def normalize(value):
        return " ".join(re.findall(r"\w+", (value or "").casefold()))

    local = (priority or {}).get(task, {})
    positions = {root: i for i, root in enumerate(roots)}
    labels = {}
    for root in roots:
        row = indexed[root]
        context = [
            indexed[key].get("text", "")
            for key in row.get("dependencies", [])
            if key in indexed and indexed[key].get("kind") != "email"
        ]
        labels[root] = normalize(" ".join([
            row.get("text", ""), *(h or "" for h in row.get("headers", [])),
            *context,
        ]))

    groups = []
    for term in spec.get("search_terms", []):
        phrase = normalize(term)
        if not any(c.isalpha() for c in phrase):
            continue
        matches = [
            root for root in roots
            if indexed[root].get("kind") not in {"footer", "email"}
            and f" {phrase} " in f" {labels[root]} "
        ]
        matches.sort(key=lambda root: (
            not (indexed[root].get("numeric") is not None and indexed[root].get("headers")),
            positions[root],
        ))
        unique, seen = [], set()
        for root in matches:
            row = indexed[root]
            signature = (row.get("page"), row.get("text"), tuple(row.get("headers", [])))
            if signature not in seen:
                seen.add(signature)
                unique.append(root)
            if len(unique) == 3:
                break
        if unique:
            groups.append(unique)

    focused = [root for group in zip_longest(*groups) for root in group if root is not None]
    seen, diversified = Counter(), []
    for root in roots:
        rank = local.get(aliases[root], (float("inf"), False))[0]
        diversified.append((
            indexed[root].get("kind") == "footer",
            rank + 2 * seen[rank], positions[root], root,
        ))
        seen[rank] += 1
    return list(dict.fromkeys([
        *(root for root in roots if indexed[root].get("kind") == "email"),
        *(root for root in roots if local.get(aliases[root], (0, False))[0] < 0),
        *focused,
        *(item[-1] for item in sorted(diversified)),
    ]))


def bounded_evidence(request, tasks, evidence, aliases, eligible, rejected, *, priority=None, diagnostics=None):
    """Admit whole bundles with a budget share for each task, then reuse spare capacity."""
    payload = {"tasks": tasks, "evidence": [], "evidence_order": {task: [] for task in tasks},
               "prior_validation_codes": rejected}

    def serialize():
        request["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    indexed = {item["id"]: item for item in evidence}
    presentable = {task: {identifier for identifier in indexed if aliases[identifier] in eligible.get(task, ())}
                   for task in tasks}
    ranked, incomplete = {}, {}
    for task, identifiers in presentable.items():
        search_terms = tasks[task]["search_terms"]
        terms = metric_terms(tasks[task]["objective"] + " " + " ".join(search_terms))
        phrases = [" ".join(re.findall(r"\w+", term.casefold())) for term in search_terms]
        rankings = []
        for identifier in identifiers:
            item = indexed[identifier]
            email = item.get("kind") == "email"
            local = (priority or {}).get(task, {}).get(aliases[identifier])
            if priority is not None and local is None and not email:
                continue
            rank, exact = local or (float("inf"), bool(item.get("exact")))
            label = " ".join([item["text"], *(header or "" for header in item["headers"])])
            relevance = len(metric_terms(label) & terms)
            normalized_label = " ".join(re.findall(r"\w+", label.casefold()))
            phrase_relevance = sum(bool(phrase) and phrase in normalized_label for phrase in phrases)
            rankings.append((
                not email,
                rank,
                not exact,
                -phrase_relevance,
                -relevance,
                item["numeric"] is None,
                identifier
            ))
        ranked[task] = [item[-1] for item in sorted(rankings)]
        incomplete[task] = set()
    companions = {task: operand_dependencies(identifiers, presentable[task], tasks[task], indexed, aliases)
                  for task, identifiers in ranked.items()}

    @lru_cache(maxsize=None)
    def bundle(task, root):
        visited, pending = {}, [root, *companions[task].get(root, ())]
        while pending:
            identifier = pending.pop()
            if identifier in visited:
                continue
            if identifier not in presentable[task] or indexed[identifier].get("missing_dependency"):
                return ()
            visited[identifier] = None
            pending.extend(reversed(indexed[identifier].get("dependencies", ())))
        return (root, *(identifier for identifier in visited if identifier != root))

    @lru_cache(maxsize=None)
    def prompt_row(identifier):
        row = {name: value for name, value in indexed[identifier].items()
               if name not in {"operand_group", "missing_dependency"}}
        if row.get("kind") == "email":
            del row["text"]  # The selectable excerpts already carry the exact text.
        return row

    @lru_cache(maxsize=None)
    def cost(task, identifier):
        return token_count({**prompt_row(identifier), "allowed_tasks": [task]}) + 9

    def report(selected, *, input_limit=False):
        if diagnostics is None:
            return
        for task, identifiers in presentable.items():
            shown = selected[task]
            local = set(ranked[task])
            missing = incomplete[task] - shown
            budget = local - shown - missing
            diagnostics[task] = {
                "verifier_catalog": len(eligible.get(task, ())),
                "task_candidates": len(local), "admitted": len(shown),
                "omitted": {
                    "outside_task_retrieval": len(identifiers - local - shown),
                    "incomplete_bundle": len(missing),
                    "input_limit" if input_limit else "token_budget": len(budget),
                    "not_prompt_material": len(eligible.get(task, ())) - len(identifiers),
                },
                "admitted_root_sample": [root for root in ranked[task] if root in shown][:4],
                "omitted_root_sample": [
                    {"alias": root, "reason": "incomplete_bundle" if root in missing else
                     "input_limit" if input_limit else "token_budget"}
                    for root in ranked[task] if root not in shown
                ][:4],
            }

    serialize()
    cap = TOKEN_LIMIT - request["max_completion_tokens"]
    available = cap - request_tokens(request)
    selected = {task: set() for task in tasks}
    if available < 0:
        report(selected, input_limit=True)
        return None
    share = available // max(1, sum(bool(roots) for roots in ranked.values()))
    admission_ranked = {
        task: balanced_roots(
            task, roots, indexed, aliases, priority, tasks[task]
        )
        for task, roots in ranked.items()
    }
    admissions = []
    wire_rows = set()
    for fair in (True, False):
        reserved = set()
        for roots in zip_longest(*admission_ranked.values()):
            for task, root in zip(tasks, roots, strict=True):
                if root is None or task in reserved or root in selected[task] or root in incomplete[task]:
                    continue
                complete = bundle(task, root)
                if not complete:
                    incomplete[task].add(root)
                    continue
                added = [identifier for identifier in complete if identifier not in selected[task]]
                logical_tokens = sum(cost(task, identifier) for identifier in added)
                wire_tokens = sum(9 if identifier in wire_rows else cost(task, identifier) for identifier in added)
                if wire_tokens <= available and (not fair or logical_tokens <= share):
                    selected[task].update(added)
                    admissions.append((task, added))
                    wire_rows.update(added)
                    available -= wire_tokens
                    if fair:
                        reserved.add(task)

    while True:
        memberships = defaultdict(list)
        for task, identifiers in admissions:
            for identifier in identifiers:
                memberships[identifier].append(task)
        payload["evidence"] = [{**prompt_row(identifier), "allowed_tasks": members}
                               for identifier, members in memberships.items()]
        payload["evidence_order"] = {
            task: list(dict.fromkeys(identifier for root in ranked[task] if root in selected[task]
                                     for identifier in bundle(task, root) if identifier in selected[task]))
            for task in tasks
        }
        for task, identifiers in admissions:
            order = payload["evidence_order"][task]
            order.extend(identifier for identifier in identifiers if identifier not in order)
        serialize()
        if request_tokens(request) <= cap:
            report(selected)
            return {task: {aliases[identifier] for identifier in identifiers}
                    for task, identifiers in selected.items()}
        # Estimates can differ from exact serialization. Remove a whole admission.
        task, identifiers = admissions.pop()
        selected[task].difference_update(identifiers)
