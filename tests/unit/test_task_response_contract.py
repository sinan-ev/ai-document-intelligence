import json
import pytest
from app.generation.verdict import task_response_contract

@pytest.mark.parametrize('kind,thread,modes', [
    ('retrieve', set(), {'quote','abstain'}),
    ('retrieve', {'deadline'}, {'quote','abstain','thread'}),
    ('calculate', set(), {'calculate','abstain'}),
    ('compare', set(), {'calculate','abstain'}),
    ('compound', set(), {'compound','abstain'}),
    ('verify_decision', {'missing_item'}, {'decision','abstain','thread'}),
])
def test_active_task_contract(kind, thread, modes):
    instruction, raw = task_response_contract('T7', {'kind':kind}, thread)
    schema = json.loads(raw)
    fields = schema['$defs']['ProposedFinding']['properties']
    assert fields['task']['const'] == 'T7'
    assert set(fields['mode']['enum']) == modes
    assert schema['properties']['findings']['maxItems'] == 1
    assert 'T7' in instruction
    if not modes & {'calculate','compound'}:
        assert fields['calculations']['maxItems'] == 0
    if 'thread' not in modes:
        assert fields['thread_facts']['maxItems'] == 0
    if 'decision' not in modes:
        assert fields['decision']['type'] == 'null'
