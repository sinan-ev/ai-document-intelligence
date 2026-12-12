"""Use Docling HybridChunker to group source units and BGE-M3 to enforce the exact limit."""

import json
import sys
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from time import perf_counter

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument
from transformers import AutoTokenizer

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.fetch_bge_m3_tokenizer import FILES, REVISION, verify


def split_exact(text, budget, tokenizer, count):
    if count(text) <= budget:
        yield 0, len(text)
        return
    tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False)
    boundaries = sorted({0, len(text), *(end for _, end in tokens["offset_mapping"] if end)})
    begin = 0
    while begin < len(boundaries)-1:
        end = min(len(boundaries)-1, begin+budget-2)
        while end > begin and count(text[boundaries[begin]:boundaries[end]]) > budget:
            end = begin+(end-begin)//2
        if end <= begin:
            raise ValueError("Single tokenizer boundary exceeds budget")
        yield boundaries[begin], boundaries[end]
        begin = end


def hybrid_windows(units, chunker):
    """Use HybridChunker group boundaries while holding raw source text separately."""
    document = DoclingDocument(name="source units")
    by_ref = {}
    for unit in units:
        label = DocItemLabel.SECTION_HEADER if unit["kind"] == "heading" else DocItemLabel.PARAGRAPH
        item = document.add_text(label=label, text=unit["text"])
        by_ref[item.self_ref] = unit["id"]
    seen = set()
    for chunk in chunker.chunk(dl_doc=document):
        group = []
        for item in chunk.meta.doc_items:
            identity = by_ref.get(item.self_ref)
            if identity is not None and identity not in seen:
                seen.add(identity)
                group.append(identity)
        if group:
            yield group
    # Some serializers use headings only as context. Keep ownership of those units.
    for unit in units:
        if unit["id"] not in seen:
            yield [unit["id"]]


def partition(units, budget, tokenizer, reconstruction_hash):
    started = perf_counter()
    chunker = HybridChunker(tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=budget),
                            merge_peers=True)
    by_id = {u["id"]: u for u in units}
    ordinal = {u["id"]: number for number, u in enumerate(units)}
    table_ids = {u["id"] for u in units if u["kind"] == "table"}
    emitted_tables = set()
    failures = []
    chunks = []
    candidates = 0

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))

    def emit(owned, parent):
        text = "\n".join(fragment[3] for fragment in owned)
        references = [{"unit_id": identity, "start": a, "end": b} for identity, a, b, _ in owned]
        contexts = dict.fromkeys(
            target for identity, *_ in owned for name, targets in by_id[identity]["links"].items()
            if name in {"column_headers", "row_headers", "unit_context", "footnotes"}
            for target in targets
        )
        if parent:
            emitted_tables.add(parent)
            contexts[parent] = None
            for prior in by_id[parent]["links"].get("continues_candidate", ()):
                contexts[prior] = None
        owned_ids = {ref["unit_id"] for ref in references}
        context_ids = [identity for identity in contexts if identity not in owned_ids]
        key = json.dumps([REVISION, budget, references, text, context_ids], ensure_ascii=False)
        return dict(id=sha256(key.encode()).hexdigest(), text=text, tokens=count(text),
                    fragments=references, context_ids=context_ids, parent_table=parent)

    for u in units:
        if not u["text"].strip() and u["kind"] != "table":
            failures.append(dict(source_id=u["id"], reason="empty_text"))
    textual = (u for u in units if u["text"].strip())
    def scope(unit):
        return (unit["parent_table"], unit["page"], unit["id"] if unit["kind"] == "email" else None)

    for (parent, _, _), group in groupby(textual, key=scope):
        group = list(group)
        proposed = [sorted(window, key=ordinal.__getitem__) for window in hybrid_windows(group, chunker)]
        candidates += len(proposed)
        # Preserve known source order if a candidate puts heading context after its body.
        if [key for window in proposed for key in window] != [u["id"] for u in group]:
            sizes = [len(w) for w in proposed]
            ordered = iter(u["id"] for u in group)
            proposed = [[next(ordered) for _ in range(size)] for size in sizes]
        for window in proposed:
            owned = []
            for identity in window:
                text = by_id[identity]["text"]
                try:
                    spans = list(split_exact(text, budget, tokenizer, count))
                except ValueError:
                    failures.append(dict(source_id=identity, reason="token_boundary_failure"))
                    continue
                for begin, end in spans:
                    fragment = (identity, begin, end, text[begin:end])
                    if owned and count("\n".join([*(part[3] for part in owned), fragment[3]])) > budget:
                        chunks.append(emit(owned, parent))
                        owned = []
                    owned.append(fragment)
            if owned:
                chunks.append(emit(owned, parent))
    failures.extend(dict(source_id=identity, reason="no_chunked_table_cells")
                    for identity in sorted(table_ids-emitted_tables))
    return dict(chunks=chunks, failures=failures, hybrid_candidates=candidates,
                duration_ms=(perf_counter()-started)*1000, tokenizer_revision=REVISION,
                reconstruction_sha256=reconstruction_hash, token_budget=budget)


def main():
    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    tokenizer_root = Path(request["tokenizer_root"])
    for name in FILES:
        verify(name, (tokenizer_root / name).read_bytes())
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True, use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast or tokenizer.model_max_length < request["token_budget"]:
        raise ValueError("Tokenizer cannot verify the requested budget")
    init_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    output = partition(request["units"], request["token_budget"], tokenizer, request["reconstruction_sha256"])
    output["performance"] = dict(tokenizer_init_ms=init_ms, partition_ms=(perf_counter() - started) * 1000)
    Path("chunks.json").write_text(json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
