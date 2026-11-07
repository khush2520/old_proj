"""Regressions for executed-test evidence and claim lifecycle transitions."""
import json

import pytest

from harness.context import retrieve
from harness.failure import run_pytest
from harness.gate import Gate
from harness.graph import build
from harness.tools import Runtime, execute


def runtime(tmp_path, test_source):
    (tmp_path / 'service.py').write_text('def value(): return 1\n')
    (tmp_path / 'unrelated.py').write_text('def other(): return 42\n')
    (tmp_path / 'test_service.py').write_text(test_source)
    return Runtime(str(tmp_path), Gate(), memory_mode='reasoning')


def verify(rt, selector=None):
    results = []
    code, output = run_pytest(rt.ws, selector, test_results=results)
    rt.verification(code == 0, selector, test_results=results,
                    source='independent_final_suite', output=output[-4000:])
    return code, results


def verification_event(rt):
    return json.loads(rt.memory.con.execute(
        "SELECT payload FROM events WHERE kind='verification' ORDER BY id DESC LIMIT 1").fetchone()[0])


@pytest.mark.parametrize('body,outcome', [
    ('pytest.skip("not exercised")\n    assert value() == 2', 'skipped'),
    ('assert value() == 2', 'failed'),
    ('assert value() == 1', 'passed'),
])
def test_only_actual_passes_support_assumptions(tmp_path, body, outcome):
    rt = runtime(tmp_path, 'import pytest\nfrom service import value\ndef test_value():\n    ' + body + '\n')
    rid = rt.memory.record('value is correct', refs=['service.py::value'])
    code, results = verify(rt)
    assert results[0]['outcome'] == outcome
    assert rt.memory.records()[0]['status'] == ('SUPPORTED' if outcome == 'passed' else 'PROPOSED')
    evidence = verification_event(rt)
    assert evidence['record_tests'] == {rid: ['test_service.py::test_value']}
    assert evidence['tests'][0]['outcome'] == outcome
    rt.memory.close()


def test_edited_claim_revalidated_but_historical_claim_stays_stale(tmp_path):
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 2\n')
    old = rt.memory.record('historical value contract', refs=['service.py::value'])
    rt.memory.close()
    rt = Runtime(str(tmp_path), Gate(), memory_mode='reasoning')
    execute({'tool': 'declare_claim', 'args': {'text': 'value now returns two',
             'anchor': 'service.py::value'}}, rt)
    decision = rt.memory.record('keep value pure', 'decision', ['service.py::value'])
    summary = rt.memory.record('change the return value', 'summary', ['service.py::value'])
    unrelated = rt.memory.record('other returns forty two', refs=['unrelated.py::other'])
    ok, _ = execute({'tool': 'edit_file', 'args': {'path': 'service.py',
                    'old': 'return 1', 'new': 'return 2'}}, rt)
    assert ok
    assert rt.memory.records()[1]['status'] == 'STALE'
    code, _ = verify(rt)
    assert code == 0
    records = {r['id']: r for r in rt.memory.records()}
    current = rt.memory.records()[1]['id']
    assert records[current]['status'] == 'SUPPORTED'
    assert records[old]['status'] == 'STALE'
    assert records[decision]['status'] == records[summary]['status'] == 'STALE'
    assert records[unrelated]['status'] == 'PROPOSED'
    evidence = verification_event(rt)
    assert set(evidence['records']) == {current, decision, summary}
    assert old not in evidence['record_tests'] and unrelated not in evidence['record_tests']
    assert set(evidence['file_hashes']) == {'test_service.py', 'service.py'}
    rt.memory.close()
    reopened = build(str(tmp_path), str(tmp_path / '.gatekeeper/graph.db'))
    assert {r['id']: r['status'] for r in reopened.records()}[current] == 'SUPPORTED'
    reopened.close()


def test_boolean_and_agent_tests_cannot_promote_claims(tmp_path):
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 1\n')
    rt.memory.record('value returns one', refs=['service.py::value'])
    rt.verification(True, source='independent_final_suite')
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    assert verification_event(rt)['records'] == []
    ok, output = execute({'tool': 'run_tests', 'args': {}}, rt)
    assert ok and output.startswith('PASS')
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    assert verification_event(rt)['tests'][0]['outcome'] == 'passed'
    rt.memory.close()


@pytest.mark.parametrize('fixture,outcome', [
    ('raise RuntimeError("setup failed")\n    yield', 'error'),
    ('yield\n    raise RuntimeError("teardown failed")', 'error'),
    ('pytest.skip("setup skipped")\n    yield', 'skipped'),
])
def test_setup_and_teardown_results_prevent_false_support(tmp_path, fixture, outcome):
    rt = runtime(tmp_path, 'import pytest\nfrom service import value\n'
                 '@pytest.fixture\ndef setup_value():\n    ' + fixture + '\n'
                 'def test_value(setup_value): assert value() == 1\n')
    rt.memory.record('value is valid', refs=['service.py::value'])
    _, results = verify(rt)
    assert results[0]['outcome'] == outcome
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    rt.memory.close()


def test_parameterized_class_tests_keep_exact_ids_and_skips(tmp_path):
    rt = runtime(tmp_path, 'import pytest\nfrom service import value\n'
                 'class TestService:\n'
                 '    @pytest.mark.parametrize("expected", [1, pytest.param(2, marks=pytest.mark.skip)])\n'
                 '    def test_value(self, expected): assert value() == expected\n')
    rt.memory.record('value has expected value', refs=['service.py::value'])
    code, results = verify(rt)
    assert code == 0
    assert [(r['nodeid'], r['outcome']) for r in results] == [
        ('test_service.py::TestService::test_value[1]', 'passed'),
        ('test_service.py::TestService::test_value[2]', 'skipped')]
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    # A selected passing instance is bounded evidence for that invocation only.
    code, results = verify(rt, 'test_service.py::TestService::test_value[1]')
    assert code == 0 and len(results) == 1
    assert rt.memory.records()[0]['status'] == 'SUPPORTED'
    rt.memory.close()


def test_context_scopes_evidence_and_labels_old_snapshot(tmp_path):
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 1\n')
    rid = rt.memory.record('value contract', refs=['service.py::value'], falsifier='shared')
    other = rt.memory.record('other contract', refs=['unrelated.py::other'], falsifier='shared')
    verify(rt)
    # Old blanket associations and shared falsifier names are not claim evidence.
    rt.memory.event('verification', records=[other], output='UNRELATED LEGACY EVIDENCE')
    rt.memory.event('probe', claim_id='unrelated.py::other#1', falsifier='shared', detail='UNRELATED PROBE')
    text, _ = retrieve(rt.memory, 'value contract', 16000)
    assert 'test_service.py::test_value' in text
    assert 'UNRELATED LEGACY EVIDENCE' not in text and 'UNRELATED PROBE' not in text
    (tmp_path / 'service.py').write_text('def value(): return 3\n')
    rt.memory.sync()
    text, _ = retrieve(rt.memory, 'value contract', 16000)
    assert '"historical": true' in text
    assert rt.memory.records()[0]['id'] == rid
    rt.memory.close()


def test_benchmark_collects_evidence_and_does_not_support_test_edits(tmp_path):
    from harness.benchmark import _evaluate, _protected_snapshot
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 1\n')
    rid = rt.memory.record('value returns one', refs=['service.py::value'])
    rt.context('value')
    before = _protected_snapshot(str(tmp_path))
    first = _evaluate(str(tmp_path), before)
    assert first['accepted']
    assert first['memory']['reasoning'][0]['status'] == 'SUPPORTED'
    rt.memory.con.execute("UPDATE reasoning SET status='STALE' WHERE id=?", (rid,))
    rt.memory.con.commit()
    (tmp_path / 'test_service.py').write_text('from service import value\ndef test_value(): assert value() > 0\n')
    second = _evaluate(str(tmp_path), before)
    assert second['tests_passed'] and not second['accepted']
    assert second['memory']['reasoning'][0]['status'] == 'STALE'
    rt.memory.close()


def test_report_paths_are_relative_to_workspace_not_parent_pytest_root(tmp_path):
    (tmp_path / 'pytest.ini').write_text('[pytest]\n')
    repo = tmp_path / 'nested'
    repo.mkdir()
    rt = runtime(repo, 'from service import value\ndef test_value(): assert value() == 1\n')
    rt.memory.record('value returns one', refs=['service.py::value'])
    code, results = verify(rt)
    assert code == 0 and results[0]['nodeid'] == 'test_service.py::test_value'
    assert rt.memory.records()[0]['status'] == 'SUPPORTED'
    rt.memory.close()


@pytest.mark.parametrize('marker,expectation', [
    ('@pytest.mark.xfail', '2'),
    ('@pytest.mark.xfail', '1'),
    ('@pytest.mark.xfail(strict=True)', '1'),
])
def test_expected_failures_and_unexpected_passes_do_not_support_claims(tmp_path, marker, expectation):
    rt = runtime(tmp_path, 'import pytest\nfrom service import value\n' + marker + '\n'
                 'def test_value(): assert value() == ' + expectation + '\n')
    rt.memory.record('value has expected value', refs=['service.py::value'])
    verify(rt)
    assert rt.memory.records()[0]['status'] == 'PROPOSED'
    rt.memory.close()


def test_later_linked_failure_invalidates_current_support(tmp_path):
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 1\n')
    rt.memory.record('value matches the current contract', refs=['service.py::value'])
    verify(rt)
    assert rt.memory.records()[0]['status'] == 'SUPPORTED'
    (tmp_path / 'test_service.py').write_text('from service import value\ndef test_value(): assert value() == 2\n')
    code, _ = verify(rt)
    assert code != 0
    assert rt.memory.records()[0]['status'] == 'STALE'
    rt.memory.close()


def test_verification_uses_current_source_with_identical_size_and_mtime(tmp_path):
    import os
    rt = runtime(tmp_path, 'from service import value\ndef test_value(): assert value() == 1\n')
    rt.memory.record('value returns one', refs=['service.py::value'])
    source = tmp_path / 'service.py'
    before = source.stat()
    assert verify(rt)[0] == 0
    source.write_text('def value(): return 2\n')
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert source.stat().st_size == before.st_size
    assert verify(rt)[0] != 0
    assert rt.memory.records()[0]['status'] == 'STALE'
    rt.memory.close()
