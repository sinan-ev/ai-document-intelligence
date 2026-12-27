"""Read one committed revision through hybrid search and retain evidence outside ranking."""

import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal
from math import isfinite

from neo4j.exceptions import DriverError, Neo4jError
from sqlalchemy import case, exists, func, literal, literal_column, or_, select, union_all

from app.core.config import PROJECT_ROOT
from app.core.exceptions import IndexingError
from app.core.performance import record
from app.indexing.graph import open_graph
from app.indexing.vector_index import embed_local, run_model, validate_vectors
from app.planning.service import ProposedPlan, validate_plan
from app.storage.schema_v1 import chunks, embeddings, jobs, links, records, revisions
from scripts.fetch_bge_m3_tokenizer import REVISION as EMBEDDING_REVISION
from scripts.fetch_bge_reranker import REVISION as RERANKER_REVISION

LIMIT = 16
EXACT_LIMIT = LIMIT * 2
CANDIDATE_TASK_BATCH = 2
RETRIEVAL_FETCH_BATCH = 128
MIN_INDEXED_EDGES = 4096
MAX_INDEXED_EDGES = 500_000
MODEL_RESOURCE_FIELDS = (
    "requested_device", "compute_device", "fallback_reason", "launch_available_ram_bytes",
    "launch_free_vram_bytes", "peak_reserved_vram_bytes", "peak_process_commit_bytes",
    "launch_system_commit_bytes", "launch_system_commit_limit_bytes", "system_commit_bytes",
)
CONTEXT_LINKS = {
    "owns_text_fragment", "includes_context_reference", "supported_by", "reported_at", "row_headers",
    "column_headers", "footnotes", "referenced_by", "cells", "unit_context",
    "chart_series", "diagram_connects_to",
}


@contextmanager
def retrieval_read(engine):
    with engine.begin() as db:
        # Large revision scans and hybrid unions must fit a local server's DSM.
        # The setting expires when this transaction returns the pooled connection.
        db.exec_driver_sql("SET LOCAL max_parallel_workers_per_gather = 0")
        yield db


def rrf(channels):
    scores = defaultdict(float)
    for candidates in channels:
        for position, identifier in enumerate(dict.fromkeys(candidates), 1):
            scores[identifier] += 1 / (60 + position)
    return sorted(scores, key=lambda item: (-scores[item], item))


def graph_edges(settings, revision_id, seeds):
    if not seeds:
        return set()
    from app.storage.document import digest

    keys = [digest([revision_id, seed]) for seed in sorted(seeds)]
    with open_graph(settings) as driver, driver.session(database="neo4j") as session:
        record("graph_search_queries")
        return {tuple(row.values()) for row in session.run("""
            UNWIND $keys AS key
            MATCH (a:DIEntity {key:key, revision:$revision})
                  -[r:DI_EVIDENCE {revision:$revision}]->(b:DIEntity {revision:$revision})
            RETURN a.record_id AS source, b.record_id AS target, r.kind AS kind, r.evidence_id AS evidence
            UNION ALL
            UNWIND $keys AS key
            MATCH (b:DIEntity {key:key, revision:$revision})
                  <-[r:DI_EVIDENCE {revision:$revision}]-(a:DIEntity {revision:$revision})
            RETURN a.record_id AS source, b.record_id AS target, r.kind AS kind, r.evidence_id AS evidence
        """, revision=revision_id, keys=keys)}


def search_inputs(task):
    terms = list(dict.fromkeys(term.strip().strip('"').strip() for term in task.search_terms))
    terms = [term for term in terms if term]
    literals = set(terms)
    for text in [task.objective, *terms, *task.periods, *task.evidence_requirements]:
        literals.update(re.findall(r"(?<!\w)[\w.-]*\d[\w.,%+-]*", text))
    numeric = set()
    for item in literals:
        candidate = item.replace("?", "-").rstrip("%")
        if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", candidate):
            numeric.add(Decimal(candidate.replace(",", "")))
    words = tuple(dict.fromkeys(re.findall(r"\w+", " ".join(terms))))[:96]
    return words, tuple(sorted(literals)), tuple(sorted(numeric)), tuple(terms)


def candidate_statement(index, revision_id, inputs, vector):
    words, literals, numeric, search_terms = inputs
    if words:
        query = func.to_tsquery(literal_column("'simple'::regconfig"), " | ".join(words))
        rank = -func.ts_rank_cd(chunks.c.lexical, query)
        coverage = sum((case((chunks.c.lexical.op("@@")(
            func.plainto_tsquery(literal_column("'simple'::regconfig"), term)), 1), else_=0)
            for term in search_terms), literal(0))
        yield select(literal(index).label("task"), literal(0).label("channel"), chunks.c.id.label("id"),
                     rank.label("priority")).where(chunks.c.revision_id == revision_id,
                     chunks.c.lexical.op("@@")(query)).order_by(coverage.desc(), rank, chunks.c.id).limit(LIMIT)
    if vector is not None:
        rank = embeddings.c.value.cosine_distance(list(vector))
        yield select(literal(index).label("task"), literal(1).label("channel"), embeddings.c.chunk_id.label("id"),
                     rank.label("priority")).where(embeddings.c.revision_id == revision_id,
                     embeddings.c.model_revision == EMBEDDING_REVISION).order_by(rank, embeddings.c.chunk_id).limit(LIMIT)
    if numeric:
        yield select(literal(index).label("task"), literal(2).label("channel"), records.c.id.label("id"),
                     literal(0).label("priority")).where(records.c.revision_id == revision_id,
                     records.c.numeric_value.in_(numeric))
    if literals:
        matches = [(records.c.raw_text.icontains(item, autoescape=True), len(item)) for item in literals]
        specificity = sum((case((match, size), else_=0) for match, size in matches), literal(0))
        yield select(literal(index).label("task"), literal(2).label("channel"), records.c.id.label("id"),
                     literal(0).label("priority")).where(records.c.revision_id == revision_id,
                     or_(*(match for match, _ in matches))).order_by(specificity.desc(), records.c.id).limit(EXACT_LIMIT)


def batch_candidates(engine, revision_id, tasks, vectors):
    # The signature includes all SQL inputs. IDs and graph seeds are resolved per task below.
    keys = [(search_inputs(task), tuple(vector) if vector is not None else None)
            for task, vector in zip(tasks, vectors, strict=True)]
    unique = list(dict.fromkeys(keys))
    collected = [([], [], set()) for _ in unique]
    if unique:
        record("relational_searches_reused", len(keys) - len(unique))
        with retrieval_read(engine) as db:
            for start in range(0, len(unique), CANDIDATE_TASK_BATCH):
                batch = unique[start:start + CANDIDATE_TASK_BATCH]
                parts = [statement for index, (inputs, vector) in enumerate(batch, start)
                         for statement in candidate_statement(index, revision_id, inputs, vector)]
                if not parts:
                    continue
                combined = union_all(*parts).subquery()
                statement = select(combined).order_by(
                    combined.c.task, combined.c.channel, combined.c.priority, combined.c.id,
                ).execution_options(yield_per=RETRIEVAL_FETCH_BATCH)
                with db.execute(statement) as rows:
                    for index, channel, key, _ in rows:
                        if channel == 2:
                            collected[index][channel].add(key)
                        else:
                            collected[index][channel].append(key)
    by_key = dict(zip(unique, collected, strict=True))
    return [by_key[key] for key in keys]


def relational_candidates(engine, revision_id, task, vector):
    return batch_candidates(engine, revision_id, [task], [vector])[0]


def read_evidence(engine, revision_id):
    with retrieval_read(engine) as db:
        statement = select(records).where(records.c.revision_id == revision_id)
        with db.execute(statement.execution_options(yield_per=RETRIEVAL_FETCH_BATCH)) as rows:
            evidence = {row["id"]: dict(row) for row in rows.mappings()}
        statement = select(
            links.c.source_id, links.c.target_id, links.c.kind, links.c.evidence_id)
        statement = statement.where(links.c.revision_id == revision_id).order_by(
            links.c.source_id, links.c.target_id, links.c.kind, links.c.evidence_id)
        with db.execute(statement.execution_options(yield_per=RETRIEVAL_FETCH_BATCH)) as rows:
            edges = [tuple(row) for row in rows]
    return evidence, edges


def read_evidence_records(engine, revision_id, source_ids):
    """Read report anchors without loading the revision's graph."""
    keys = sorted(set(source_ids))
    out = {}
    with retrieval_read(engine) as db:
        for start in range(0, len(keys), RETRIEVAL_FETCH_BATCH):
            rows = db.execute(select(records).where(
                records.c.revision_id == revision_id, records.c.id.in_(keys[start:start+RETRIEVAL_FETCH_BATCH]),
            )).mappings()
            out.update((row["id"], dict(row)) for row in rows)
    return out


def serialize_numeric(evidence):
    for row in evidence.values():
        if isinstance(row["numeric_value"], Decimal):
            row["numeric_value"] = str(row["numeric_value"])


class EvidenceEdges:
    """Index immutable edge positions and preserve committed read order."""

    def __init__(self, edges):
        self.edges = edges
        self.outgoing = defaultdict(list)
        self.inbound = defaultdict(list)
        for index, (source, target, _, _) in enumerate(edges):
            self.outgoing[source].append(index)
            self.inbound[target].append(index)

    def __iter__(self):
        return iter(self.edges)

    def incoming(self, keys):
        positions = sorted(index for key in keys for index in self.inbound.get(key, ()))
        return (self.edges[index] for index in positions)

    def incident(self, keys):
        positions = {index for key in keys for index in self.outgoing.get(key, ())}
        positions.update(index for key in keys for index in self.inbound.get(key, ()))
        return (self.edges[index] for index in sorted(positions))


def incoming_edges(edges, keys):
    if isinstance(edges, EvidenceEdges):
        return edges.incoming(keys)
    return (edge for edge in edges if edge[1] in keys)


def incident_edges(edges, keys):
    if isinstance(edges, EvidenceEdges):
        return edges.incident(keys)
    return (edge for edge in edges if edge[0] in keys or edge[1] in keys)


def can_index_edges(task_count, edge_count):
    if task_count < 4 or not MIN_INDEXED_EDGES <= edge_count <= MAX_INDEXED_EDGES:
        return False
    import psutil
    from app.core.compute import windows_commit_bytes

    floor = 1536 * 1024**2
    try:
        charge, limit = windows_commit_bytes()
        return psutil.virtual_memory().available >= floor and (charge is None or limit - charge >= floor)
    except (OSError, psutil.Error):
        return False


def rank_linked_chunks(edges, anchors, chunk_ids):
    support = {(left, right) for left, right, _, _ in incoming_edges(edges, anchors) if left in chunk_ids}
    support.update((key, key) for key in anchors & chunk_ids)
    counts = Counter(left for left, _ in support)
    return sorted(counts, key=lambda key: (-counts[key], key))


SUMMARY_REFERENCE = re.compile(r"\bsummary\s+(?:exhibit|table|section|page)\b", re.I)
EXHIBIT_TITLE = re.compile(r"^(.+?)[|:??-]\s*(exhibit|schedule|appendix)\s+(\d{1,5})\s*$", re.I)


def summary_locator(task, evidence, edges, chunks, exact):
    """Resolve an explicit summary request against committed source headings."""
    if getattr(task, "kind", None) not in {"calculate", "compare", "retrieve", "compound"}:
        return None
    request_text = " ".join([
        task.objective,
        task.scope,
        *task.evidence_requirements,
        *getattr(task, "search_terms", []),
        *(
            evidence[source_id].get("raw_text") or ""
            for source_id in getattr(task, "source_ids", [])
            if source_id in evidence
            and evidence[source_id].get("kind") == "unit"
            and evidence[source_id].get("page") is None
        ),
    ])
    if not SUMMARY_REFERENCE.search(request_text):
        return None
    headings = [(key, row["page"], (row["raw_text"] or "").strip()) for key, row in evidence.items()
                if row["kind"] == "unit" and row["page"] and row["payload"].get("kind") in {"heading", "text"}
                and len(row.get("raw_text") or "") <= 110 and row["payload"].get("bbox")
                and row["payload"]["bbox"][1] <= 150]
    explicit = [(key, page) for key, page, title in headings
                if re.fullmatch(r"(?:(?:executive|financial|performance|operational) )?summary"
                                r"(?: (?:exhibit|table|section|page))?", title, re.I)]
    if not explicit:
        numbered = [(key, page, match[1].strip().casefold(), match[2].casefold(), int(match[3]))
                    for key, page, title in headings if (match := EXHIBIT_TITLE.fullmatch(title))]
        explicit = [(key, page) for key, page, prefix, kind, number in numbered
                    if number == 1 and page == 1 and any(
                        p > page and n > number and group == prefix and label == kind
                        for _, p, group, label, n in numbered)]
    if len(explicit) != 1:
        return None
    heading, page = explicit[0]
    owners = {left for left, right, kind, _ in edges if left in chunks and kind == "owns_text_fragment"
              and evidence.get(right, {}).get("page") == page}
    anchors = {key for key in exact if evidence.get(key, {}).get("page") == page}
    ordered = rank_linked_chunks(edges, anchors | {heading}, owners)
    if ordered:
        return {"heading_id": heading, "page": page, "chunk_ids": ordered[:2]}
    return None


def promote_locator(order, locator):
    anchors = set(locator["chunk_ids"])
    return [key for key in order if key in anchors] + [key for key in order if key not in anchors]


def candidate_context(candidates, edges, chunk_ids, task):
    lexical, vector_rank, exact = candidates
    exact_chunks = rank_linked_chunks(edges, exact, chunk_ids)
    initial = rrf([vector_rank, lexical, exact_chunks])
    # Keep the strongest channel-local hits as relational seeds even when fusion
    # pushes a precise lexical match below the combined top-K cutoff.
    seeds = set(exact_chunks[:LIMIT]) | set(lexical[:LIMIT]) | set(vector_rank[:LIMIT])
    return exact_chunks, initial, seeds | set(task.source_ids)


def request_candidates(engine, settings, revision_id, tasks, vectors, snapshot, use_graph):
    missing = exists(select(chunks.c.id).where(chunks.c.revision_id == revision_id, or_(
        chunks.c.lexical.is_(None), ~exists(select(embeddings.c.chunk_id).where(
            embeddings.c.revision_id == chunks.c.revision_id, embeddings.c.chunk_id == chunks.c.id,
            embeddings.c.model_revision == EMBEDDING_REVISION, embeddings.c.input_sha256 == chunks.c.body_sha256,
        )),
    )))
    with engine.connect() as db:
        ready = db.scalar(select(exists().where(
            jobs.c.revision_id == revision_id, jobs.c.stage == "vector", jobs.c.status == "complete", ~missing,
        )))
    if not ready:
        raise IndexingError("committed_vector_index_incomplete")
    candidates = batch_candidates(engine, revision_id, tasks, vectors)
    chunk_ids = {key for key, row in snapshot[0].items() if row["kind"] == "chunk"}
    contexts = []
    for task, found in zip(tasks, candidates, strict=True):
        exact_chunks, initial, seeds = candidate_context(found, snapshot[1], chunk_ids, task)
        locator = summary_locator(task, snapshot[0], snapshot[1], chunk_ids, found[2])
        if locator:
            seeds.update(locator["chunk_ids"])
        contexts.append((exact_chunks, initial, seeds, locator))
    graph = None
    if use_graph:
        try:
            graph = graph_edges(settings, revision_id, set().union(*(item[2] for item in contexts)))
        except (DriverError, Neo4jError, IndexingError, OSError):
            pass
    incident = defaultdict(set)
    for edge in graph or ():
        if edge[2] in CONTEXT_LINKS:
            incident[edge[0]].add(edge)
            incident[edge[1]].add(edge)
    return [(found, context, None if graph is None else set().union(*(incident[key] for key in context[2])))
            for found, context in zip(candidates, contexts, strict=True)]


def retrieve_task(engine, settings, revision_id, task, vector, *, use_graph=True, snapshot=None, prepared=None):
    evidence, edges = snapshot if snapshot is not None else read_evidence(engine, revision_id)
    candidates = prepared[0] if prepared is not None else relational_candidates(engine, revision_id, task, vector)
    lexical, vector_rank, exact = candidates
    is_chunk = {key for key, row in evidence.items() if row["kind"] == "chunk"}
    # Preserve exact hits, then retain financial values, headers, footnotes and
    # alternatives through the selected chunks' local evidence relationships.
    # Protecting every such record globally made each task retrieve the whole PDF.
    protected = set(exact)
    if prepared is not None:
        exact_chunks, initial, seeds, locator = prepared[1]
    else:
        exact_chunks, initial, seeds = candidate_context(candidates, edges, is_chunk, task)
        locator = summary_locator(task, evidence, edges, is_chunk, exact)
        if locator:
            seeds.update(locator["chunk_ids"])
    relational_edges = {edge for edge in incident_edges(edges, seeds) if edge[2] in CONTEXT_LINKS}
    relational_context = {endpoint for edge in relational_edges for endpoint in edge[:2]}
    graph_status = "disabled"
    graph_context = set()
    if use_graph:
        try:
            graph = (prepared[2] if prepared is not None else
                     {edge for edge in graph_edges(settings, revision_id, seeds) if edge[2] in CONTEXT_LINKS})
            graph_status = ("unavailable" if graph is None else
                            "complete" if graph == relational_edges else "projection_mismatch")
            if graph_status == "complete":
                graph_context = {endpoint for edge in graph for endpoint in edge[:2]}
        except (DriverError, Neo4jError, IndexingError, OSError):
            graph_status = "unavailable"
    graph_chunks = rank_linked_chunks(edges, graph_context, is_chunk)
    fused = rrf([vector_rank, lexical, exact_chunks, graph_chunks])
    if locator:
        # Reserve explicitly scoped hits while keeping all original candidates.
        fused = list(dict.fromkeys([*fused, *locator["chunk_ids"]]))
        protected = protected | {locator["heading_id"]}
    focus = protected | relational_context | graph_context | set(fused) | set(task.source_ids)
    # Expand scoped tables and all directly related evidence, including raw alternatives and original sources.
    context_links = list(incident_edges(edges, focus))
    headers = {edge[1] for edge in context_links
               if edge[2] in {"row_headers", "column_headers", "unit_context", "footnotes",
                              "chart_category", "chart_axis", "chart_series", "chart_period_context"}}
    if headers:
        context_links.extend(edge for edge in incoming_edges(edges, headers) if edge[2] in CONTEXT_LINKS)
        context_links = list(dict.fromkeys(context_links))
    visible = focus | {key for edge in context_links for key in (edge[0], edge[1], edge[3])}
    selected = {key: dict(evidence[key]) for key in sorted(visible & evidence.keys())}
    if prepared is None:
        serialize_numeric(selected)
    return {
        "channels": {"vector": list(vector_rank), "fts": list(lexical), "exact_sql": exact_chunks, "neo4j": graph_chunks},
        "relational_only_rrf": initial, "rrf": fused, "graph_status": graph_status,
        "relational_context_ids": sorted(relational_context), "graph_context_ids": sorted(graph_context),
        "exact_record_ids": sorted(exact), "protected_ids": sorted(protected),
        "evidence": list(selected.values()), "links": context_links,
        **({"summary_locator": locator} if locator else {}),
    }


def retrieve_plan(engine, settings, revision_id, plan, *, use_graph=True, use_reranker=True):
    from sqlalchemy import cast
    from sqlalchemy.dialects.postgresql import JSONPATH

    plan = ProposedPlan.model_validate(plan)
    reconstruction = revisions.c.manifests["reconstruction"]
    email_ids = func.jsonb_path_query_array(
        reconstruction["units"], cast('$[*] ? (@.kind == "email").id', JSONPATH))
    with retrieval_read(engine) as db:
        source_ids, unresolved, exceptions, failures = db.execute(select(
            email_ids, reconstruction["unresolved"], revisions.c.manifests["chunking"]["source_exceptions"],
            revisions.c.manifests["chunking"]["failures"],
        ).where(revisions.c.id == revision_id)).one()
    validate_plan(plan, {"unit:" + identifier for identifier in source_ids})
    manifests = {"reconstruction": {"unresolved": unresolved},
                 "chunking": {"source_exceptions": exceptions, "failures": failures}}
    return retrieve_tasks(engine, settings, revision_id, plan.tasks, manifests,
                          use_graph=use_graph, use_reranker=use_reranker)


def retrieve_tasks(engine, settings, revision_id, tasks, manifests, *, use_graph=True, use_reranker=True):
    """Retrieve validated tasks from one committed index without changing it."""
    if len(tasks) > 24:
        raise IndexingError("too_many_retrieval_tasks")
    queries = [task.objective + "\n" + "\n".join(task.search_terms) for task in tasks]
    with engine.connect() as db:
        vector_state = db.execute(select(jobs.c.status).where(
            jobs.c.revision_id == revision_id, jobs.c.stage == "vector")).scalar_one_or_none()
    if vector_state != "complete":
        raise IndexingError("committed_vector_index_incomplete")
    rows = [dict(id=str(index), body=query) for index, query in enumerate(queries)]
    vectors, timing = {}, {}
    if rows:
        result = embed_local(settings, rows)
        vectors = {row["chunk_id"]: row["value"] for row in validate_vectors(
            result, {row["id"]: "" for row in rows}, revision_id)}
        timing["embedding_ms"] = result["duration_ms"]
        timing["embedding_peak_bytes"] = result["peak_working_set_bytes"]
        for field in MODEL_RESOURCE_FIELDS:
            if result.get(field) is not None:
                timing[f"embedding_{field}"] = result[field]
    snapshot = read_evidence(engine, revision_id) if tasks else None
    if snapshot is not None:
        serialize_numeric(snapshot[0])
        if can_index_edges(len(tasks), len(snapshot[1])):
            snapshot = snapshot[0], EvidenceEdges(snapshot[1])
    inputs = [vectors[str(index)] for index in range(len(tasks))]
    prepared = request_candidates(engine, settings, revision_id, tasks, inputs, snapshot, use_graph) if tasks else []
    results = [retrieve_task(engine, settings, revision_id, task, vector,
                             use_graph=use_graph, snapshot=snapshot, prepared=item)
               for task, vector, item in zip(tasks, inputs, prepared, strict=True)]
    # Each result owns its selected evidence and links. The full-database catalog
    # and candidate preparation are no longer needed by the model worker.
    del snapshot, prepared, inputs, vectors
    if rows:
        del result
    reranker_status = "disabled" if not use_reranker else "no_candidates"
    if use_reranker and any(result["rrf"] for result in results):
        batches = []
        for query, result in zip(queries, results, strict=True):
            bodies = {row["id"]: row["payload"]["text"] for row in result["evidence"] if row["kind"] == "chunk"}
            keys = dict.fromkeys([*result["rrf"][:LIMIT], *result.get("summary_locator", {}).get("chunk_ids", [])])
            candidates = [{"id": key, "body": bodies[key]} for key in keys]
            batches.append({"query": query, "chunks": candidates})
        path = PROJECT_ROOT / ".cache/bge-reranker" / RERANKER_REVISION
        if not (path / "model.safetensors").is_file():
            reranker_status = "weights_unavailable"
        else:
            try:
                output = run_model(settings, "reranker_worker.py", {
                    "model": str(path), "batches": batches, "batch_size": settings.reranking_batch_size,
                }, "reranking.json")
                apply_reranking(results, batches, output)
                timing["reranker_ms"] = output["duration_ms"]
                timing["reranker_peak_bytes"] = output["peak_working_set_bytes"]
                for field in MODEL_RESOURCE_FIELDS:
                    if output.get(field) is not None:
                        timing[f"reranker_{field}"] = output[field]
                reranker_status = "partial" if any(item["reranker_unscored"] for item in results) else "complete"
            except (IndexingError, TypeError, KeyError, ValueError):
                reranker_status = "failed"
                for result in results:
                    for field in ("reranked", "reranker_scores", "reranker_unscored"):
                        result.pop(field, None)
    return {"revision_id": revision_id, "results": results, "model_timing": timing,
            "reranker_status": reranker_status,
            "source_exceptions": manifests["chunking"]["source_exceptions"],
            "chunk_failures": manifests["chunking"]["failures"],
            "reconstruction_unresolved": manifests["reconstruction"]["unresolved"]}


def apply_reranking(results, batches, output):
    if (output["revision"] != RERANKER_REVISION or not isinstance(output["batches"], list)
            or len(output["batches"]) != len(batches) or len(results) != len(batches)):
        raise IndexingError("invalid_reranker_population")
    ranked = []
    for result, batch, ranking in zip(results, batches, output["batches"], strict=True):
        scores, unscored = ranking["scores"], ranking["unscored"]
        candidates = [row["id"] for row in batch["chunks"]]
        if (not isinstance(scores, dict) or not isinstance(unscored, list)
                or not all(isinstance(key, str) for key in unscored)
                or len(candidates) != len(set(candidates))
                or set(scores) & set(unscored) or set(scores) | set(unscored) != set(candidates)
                or len(set(unscored)) != len(unscored)
                or not all(type(score) in (float, int) and isfinite(score) for score in scores.values())):
            raise IndexingError("invalid_reranker_scores")
        order = sorted((key for key in candidates if key in scores), key=lambda key: -scores[key])
        order.extend(key for key in result["rrf"] if key not in scores)
        if locator := result.get("summary_locator"):
            order = promote_locator(order, locator)
        ranked.append(dict(reranker_scores=scores, reranker_unscored=unscored, reranked=order))
    for result, ranking in zip(results, ranked, strict=True):
        result.update(ranking)
