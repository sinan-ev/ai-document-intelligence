"""Project evidence-backed PostgreSQL relationships into Neo4j and reconcile the result."""

from neo4j import GraphDatabase
from sqlalchemy import select

from app.core.exceptions import IndexingError
from app.core.performance import measured, record
from app.indexing.vector_index import mark_job
from app.storage.document import digest
from app.storage.schema_v1 import jobs, links, records


def open_graph(settings):
    if not settings.neo4j_password:
        raise IndexingError("neo4j_credentials_unavailable")
    return GraphDatabase.driver(
        f"bolt://{settings.neo4j_host}:{settings.neo4j_bolt_port}",
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        connection_timeout=8,
    )


def graph_snapshot(engine, revision_id):
    with engine.connect() as db:
        source = db.execute(select(records.c.id, records.c.kind, records.c.page, records.c.payload).where(
            records.c.revision_id == revision_id)).mappings().all()
        relationships = db.execute(select(links).where(links.c.revision_id == revision_id,
                                                       links.c.kind != "continues_candidate")).mappings().all()
    identities = {item["id"]: digest([revision_id, item["id"]]) for item in source}
    nodes = [dict(key=identities[item["id"]], record_id=item["id"], kind=item["kind"],
                  page=item["page"], fingerprint=digest(item["payload"])) for item in source]
    edges = [
        dict(key=digest([revision_id, item["source_id"], item["target_id"], item["kind"], item["evidence_id"]]),
             source=identities[item["source_id"]], target=identities[item["target_id"]],
             kind=item["kind"], evidence_id=item["evidence_id"])
        for item in relationships
    ]
    return nodes, edges


def project(tx, revision_id, nodes, edges):
    for start in range(0, len(nodes), 300):
        record("graph_write_batches")
        tx.run("""
            UNWIND $rows AS row
            MERGE (n:DIEntity {key: row.key})
            SET n.revision = $revision, n.record_id = row.record_id, n.kind = row.kind,
                n.page = row.page, n.fingerprint = row.fingerprint
        """, rows=nodes[start:start+300], revision=revision_id).consume()
    for start in range(0, len(edges), 300):
        record("graph_write_batches")
        tx.run("""
            UNWIND $rows AS row
            MATCH (a:DIEntity {key: row.source}), (b:DIEntity {key: row.target})
            MERGE (a)-[r:DI_EVIDENCE {key: row.key}]->(b)
            SET r.revision = $revision, r.kind = row.kind, r.evidence_id = row.evidence_id
        """, rows=edges[start:start+300], revision=revision_id).consume()


@measured(None, "graph_readback")
def reconcile(tx, revision_id, nodes, edges):
    actual_nodes = tx.run("""
        MATCH (n:DIEntity {revision: $revision})
        RETURN n.key AS key, n.record_id AS record_id, n.kind AS kind, n.page AS page, n.fingerprint AS fingerprint
    """, revision=revision_id).data()
    actual_edges = tx.run("""
        MATCH (a:DIEntity)-[r:DI_EVIDENCE {revision: $revision}]->(b:DIEntity)
        RETURN r.key AS key, a.key AS source, b.key AS target, r.kind AS kind, r.evidence_id AS evidence_id
    """, revision=revision_id).data()
    if sorted(map(digest, actual_nodes)) != sorted(map(digest, nodes)) or sorted(map(digest, actual_edges)) != sorted(map(digest, edges)):
        raise IndexingError("graph_population_or_provenance_mismatch")
    return {"nodes": len(nodes), "edges": len(edges), "complete": True}


@measured(8, "graph_projection")
def sync_graph(engine, settings, revision_id):
    nodes, edges = graph_snapshot(engine, revision_id)
    if not nodes:
        raise IndexingError("unknown_graph_revision")
    with engine.connect() as db:
        complete = db.scalar(select(jobs.c.status).where(
            jobs.c.revision_id == revision_id, jobs.c.stage == "graph",
        )) == "complete"
    try:
        with open_graph(settings) as driver, driver.session(database="neo4j") as session:
            if complete:
                try:
                    return session.execute_read(reconcile, revision_id, nodes, edges)
                except IndexingError:
                    # Repair only when committed provenance no longer matches.
                    pass
            session.run("CREATE CONSTRAINT di_entity_key IF NOT EXISTS FOR (n:DIEntity) REQUIRE n.key IS UNIQUE").consume()
            session.run("CREATE INDEX di_entity_revision IF NOT EXISTS FOR (n:DIEntity) ON (n.revision)").consume()
            for start in range(0, len(nodes), 300):
                session.execute_write(
                    project, revision_id, nodes[start:start+300], []
                )

            for start in range(0, len(edges), 300):
                session.execute_write(
                    project, revision_id, [], edges[start:start+300]
                )
            result = session.execute_read(reconcile, revision_id, nodes, edges)
    except Exception as exc:
        code = str(exc) if isinstance(exc, IndexingError) else "neo4j_projection_failed"
        mark_job(engine, revision_id, "graph", "failed", {"error": code})
        raise IndexingError(code) from None
    mark_job(engine, revision_id, "graph", "complete", result)
    return result


def compare_evidence_neighbors(engine, settings, revision_id, source_id):
    """Compare the same evidence neighborhood through the two storage paths."""
    with engine.connect() as db:
        relational = sorted(db.execute(select(links.c.target_id, links.c.kind, links.c.evidence_id).where(
            links.c.revision_id == revision_id, links.c.source_id == source_id,
            links.c.kind != "continues_candidate")).all())
    with open_graph(settings) as driver, driver.session(database="neo4j") as session:
        graph = sorted(tuple(row.values()) for row in session.run("""
            MATCH (:DIEntity {revision:$revision, record_id:$source})-[r:DI_EVIDENCE {revision:$revision}]
                  ->(n:DIEntity {revision:$revision})
            RETURN n.record_id, r.kind, r.evidence_id
        """, revision=revision_id, source=source_id))
    return {"relational": [tuple(row) for row in relational], "graph": graph, "match": relational == graph}
