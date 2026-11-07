import json
import subprocess
from pathlib import Path

import pytest

from harness.context import retrieve
from harness.gate import Gate
from harness.graph import build
from harness.tools import Runtime, execute


def repository(tmp_path):
    (tmp_path / 'pricing.py').write_text('def total():\n    return 1\n')
    (tmp_path / 'checkout.py').write_text('from pricing import total\ndef checkout():\n    return total()\n')
    return str(tmp_path), str(tmp_path / '.gatekeeper' / 'graph.db')


def test_reopen_unchanged_and_incremental(tmp_path, monkeypatch):
    root, db = repository(tmp_path)
    graph = build(root, db)
    edges = list(graph.edges)
    graph.close()
    import harness.graph as module
    original = module.ast.parse
    parsed = []
    def track(source, *args, **kw):
        parsed.append(source)
        return original(source, *args, **kw)
    monkeypatch.setattr(module.ast, 'parse', track)
    graph = build(root, db)
    assert parsed == []
    assert graph.edges == edges
    (tmp_path / 'pricing.py').write_text('def price():\n    return 2\n')
    assert graph.sync() == ['pricing.py']
    assert parsed and all('checkout' not in src for src in parsed)
    assert not any(k == 'calls' for s, d, k in graph.edges)
    (tmp_path / 'pricing.py').unlink()
    assert graph.sync() == ['pricing.py']
    assert not any(m['file'] == 'pricing.py' for m in graph.nodes.values())
    graph.close()


def test_reasoning_validation_and_staleness_on_restart(tmp_path):
    root, db = repository(tmp_path)
    graph = build(root, db)
    graph.record('checkout uses a positive total', refs=['checkout.py::checkout', '../fake'])
    graph.record('keep pricing separate', 'decision', ['pricing.py'])
    assert graph.records()[0]['refs'] == ['checkout.py::checkout']
    graph.close()
    (tmp_path / 'pricing.py').write_text('def total():\n    return 0\n')
    graph = build(root, db)
    assert [r['status'] for r in graph.records()] == ['STALE', 'STALE']
    graph.close()


def test_pending_references_link_only_when_present(tmp_path):
    root, db = repository(tmp_path)
    graph = build(root, db)
    graph.record('new function returns an integer', refs=['new.py::new'])
    assert graph.records()[0]['refs'] == []
    (tmp_path / 'new.py').write_text('def new(): return 1\n')
    graph.sync()
    assert graph.records()[0]['refs'] == ['new.py::new']
    assert graph.records()[0]['status'] == 'PROPOSED'
    graph.close()


def test_retrieval_budget_and_history(tmp_path):
    root, db = repository(tmp_path)
    graph = build(root, db)
    rid = graph.record('checkout must use discounted pricing', refs=['pricing.py::total'], falsifier='wrong_total')
    graph.event('probe', claim_id=rid, falsifier='wrong_total', status='reproduced')
    graph.event('verification', evidence_version=2, records=[rid], passed=True,
                selector='tests/test_discount.py',
                record_tests={rid: ['tests/test_discount.py::test_discount']},
                tests=[dict(nodeid='tests/test_discount.py::test_discount', outcome='passed')])
    graph.close()
    graph = build(root, db)
    context, metrics = retrieve(graph, 'discounted pricing', 8000)
    assert rid in context and 'test_discount.py' in context
    assert graph.records()[0]['falsifier'] == 'wrong_total'
    assert 'Probe evidence:' in context
    assert 'checkout.py::checkout' in context
    assert 'PROPOSED' in context
    assert metrics['retrieved_entities']
    for budget in [0, 1, 25, 100]:
        text, metrics = retrieve(graph, 'pricing', budget)
        assert len(text.encode()) <= budget
    assert rid not in retrieve(graph, 'pricing', 8000, reasoning=False)[0]
    graph.close()


def test_bridge_edits_evidence_and_checkpoint(tmp_path):
    root, db = repository(tmp_path)
    rt = Runtime(root, Gate(), memory_mode='reasoning')
    assert execute({'tool': 'record_decision', 'args': {
        'text': 'keep total pure', 'refs': ['pricing.py::total']}}, rt)[0]
    assert execute({'tool': 'edit_file', 'args': {
        'path': 'pricing.py', 'old': 'return 1', 'new': 'return 2'}}, rt)[0]
    assert rt.memory.records()[0]['status'] == 'STALE'
    rt.verification(True, 'tests/test_total.py', source='independent_final_suite')
    rows = list(rt.memory.con.execute("SELECT payload FROM events WHERE kind='verification'"))
    assert json.loads(rows[0][0])['passed'] is True
    rt.memory.close()
    rt = Runtime(root, Gate(), memory_mode='reasoning')
    execute({'tool': 'finish_subtask', 'args': {'summary': 'preserve pure pricing',
                                               'refs': ['pricing.py']}}, rt)
    assert rt.memory.records()[-1]['kind'] == 'summary'
    assert rt.memory.records()[-1]['status'] == 'PROPOSED'
    rt.memory.close()


def test_benchmark_copy_excludes_memory(tmp_path, monkeypatch):
    from harness.benchmark import _prepare_workspace
    source = tmp_path / 'source'
    source.mkdir()
    repository(source)
    graph = build(str(source), str(source / '.gatekeeper' / 'graph.db'))
    graph.record('secret history', refs=['pricing.py'])
    graph.close()
    for arm in ['baseline', 'gated']:
        dest = tmp_path / arm
        _prepare_workspace(str(source), str(dest), {'bug': []})
        assert not (dest / '.gatekeeper').exists()
        rt = Runtime(str(dest), Gate(), memory_mode='reasoning')
        assert rt.memory.records() == []
        rt.memory.record(arm, refs=['pricing.py'])
        rt.memory.close()
    assert build(str(tmp_path / 'baseline'), str(tmp_path / 'baseline/.gatekeeper/graph.db')).records()[0]['text'] == 'baseline'


@pytest.mark.parametrize('runner', ['opencode', 'codex', 'ollama'])
def test_external_runner_receives_context(tmp_path, monkeypatch, runner):
    root, db = repository(tmp_path)
    rt = Runtime(root, Gate(), memory_mode='reasoning')
    rt.memory.record('pricing remembers prior decisions', refs=['pricing.py'])
    calls = []
    def fake(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 1, '', '')
    if runner == 'ollama':
        # Ollama uses HTTP; inspect the actual request at its transport boundary.
        from harness.task_benchmark import _run_ollama
        def fail(request, **kwargs):
            calls.append(request.data.decode())
            raise OSError('offline test')
        monkeypatch.setattr('urllib.request.urlopen', fail)
        try:
            _run_ollama(root, 'mock', 'pricing', 1, rt, 1, 'low')
        except OSError:
            pass
    else:
        monkeypatch.setattr('subprocess.run', fake)
        if runner == 'opencode':
            from harness.benchmark import _run_opencode
            _run_opencode(root, 'mock', 'pricing', 1, rt, 1)
        else:
            from harness.task_benchmark import _run_codex
            _run_codex(root, None, 'pricing', 1, rt, 1)
    assert calls
    assert 'pricing remembers prior decisions' in str(calls)
    rt.memory.close()


def test_independent_tests_support_only_current_reachable_assumptions(tmp_path):
    root, db = repository(tmp_path)
    (tmp_path / 'test_pricing.py').write_text('from pricing import total\ndef test_total(): assert total() == 1\n')
    rt = Runtime(root, Gate(), memory_mode='reasoning')
    rt.memory.record('total is positive', refs=['pricing.total'])
    rt.memory.record('total is pure', 'decision', ['pricing.total'])
    rt.verification(True, source='agent_test_tool')
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    from harness.failure import run_pytest
    test_results = []
    rc, _ = run_pytest(root, test_results=test_results)
    rt.verification(rc == 0, test_results=test_results, source='independent_final_suite')
    assert [r['status'] for r in rt.memory.records()] == ['SUPPORTED', 'PROPOSED']
    rt.memory.close()


def test_two_sessions_receive_memory_and_verify_independently(tmp_path, monkeypatch):
    import shutil
    import harness.loop as loop
    from harness.llm import ScriptedProvider
    project = Path(__file__).resolve().parents[2]
    shutil.copytree(project / 'demoapp', tmp_path / 'demoapp')
    received = []
    class RecordingScript(ScriptedProvider):
        def step(self, messages):
            if not self.used:
                received.append(messages[1]['content'])
            return super().step(messages)
    monkeypatch.setattr(loop, 'build_provider', lambda _provider, script, model: RecordingScript(script))
    cfg = loop.Config(root=str(tmp_path), memory='reasoning', quiet=True)
    first = loop.run_build('discount', cfg)
    second = loop.run_build('discount', cfg)
    assert first['verified'] and second['verified']
    assert first['status'] == second['status'] == 'closed'
    assert '[GateKeeper Context]' in received[0]
    assert 'the discounted total is never negative' in received[1]
    assert 'STALE' in received[1]
    import sqlite3
    con = sqlite3.connect(tmp_path / '.gatekeeper/build/gated/discount/graph.db')
    evidence = [json.loads(p) for p, in con.execute("SELECT payload FROM events WHERE kind='verification'")]
    assert len(evidence) == 2
    assert all(e['source'] == 'independent_final_suite' and e['passed'] for e in evidence)
    assert con.execute('SELECT count(DISTINCT session) FROM reasoning').fetchone()[0] == 2
    con.close()


def test_memory_off_keeps_existing_tool_schema_and_prompt(tmp_path):
    from harness.task_benchmark import _ollama_tools
    root, db = repository(tmp_path)
    rt = Runtime(root, Gate(), memory_mode='off')
    assert rt.context('pricing') == ''
    assert not Path(db).exists()
    assert 'record_decision' not in [t['function']['name'] for t in _ollama_tools()]
    assert 'record_decision' in [t['function']['name'] for t in _ollama_tools(True)]


def test_context_expansion_is_limited_to_two_hops(tmp_path):
    root, db = repository(tmp_path)
    graph = build(root, db)
    graph.nodes = {name: {'name': name, 'kind': 'function', 'file': 'x.py'}
                   for name in ['needle', 'b', 'c', 'd', 'e']}
    graph.edges = [('needle', 'b', 'calls'), ('b', 'c', 'calls'),
                   ('c', 'd', 'calls'), ('d', 'e', 'calls')]
    graph.claims = []
    text, metrics = retrieve(graph, 'needle', 8000)
    assert set(metrics['retrieved_entities']) == {'needle', 'b', 'c'}
    graph.close()


def test_benchmark_report_retains_memory_metrics(tmp_path, monkeypatch):
    from harness.benchmark import _evaluate
    root, db = repository(tmp_path)
    rt = Runtime(root, Gate(), memory_mode='reasoning')
    rt.memory.record('retain pricing rationale', refs=['pricing.py'])
    rt.context('pricing')
    rt.memory.close()
    monkeypatch.setattr('harness.benchmark.failure_mod.run_pytest', lambda root, **kwargs: (0, 'passed'))
    result = _evaluate(root, {})
    assert result['accepted']
    assert result['memory']['contexts'][0]['retrieved_entities']
    assert result['memory']['reasoning'][0]['text'] == 'retain pricing rationale'
    assert result['memory']['graph_update_seconds'] >= 0


def test_ollama_direct_cloud_request(tmp_path, monkeypatch):
    from harness.task_benchmark import _run_ollama
    root, _ = repository(tmp_path)
    rt = Runtime(root, Gate(), memory_mode='off')
    monkeypatch.setenv('OLLAMA_HOST', 'https://ollama.com')
    monkeypatch.setenv('OLLAMA_API_KEY', 'test-key')
    captured = []
    def fake(request, **kwargs):
        captured.append(request)
        raise OSError('offline transport test')
    monkeypatch.setattr('urllib.request.urlopen', fake)
    with pytest.raises(OSError):
        _run_ollama(root, 'beam:cloud', 'pricing', 1, rt, 1, 'low')
    assert captured[0].full_url == 'https://ollama.com/api/chat'
    assert captured[0].get_header('Authorization') == 'Bearer test-key'
    assert json.loads(captured[0].data)['model'] == 'beam:cloud'


def test_ollama_direct_cloud_requires_credentials(tmp_path, monkeypatch):
    from harness.task_benchmark import _run_ollama
    monkeypatch.setenv('OLLAMA_HOST', 'https://ollama.com')
    monkeypatch.delenv('OLLAMA_API_KEY', raising=False)
    rt = Runtime(str(tmp_path), Gate(), memory_mode='off')
    with pytest.raises(ValueError, match='OLLAMA_API_KEY'):
        _run_ollama(str(tmp_path), 'beam:cloud', 'pricing', 1, rt, 1, 'low')
