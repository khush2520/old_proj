"""Offline regressions for native and textual Ollama tool responses."""
import io
import json

import pytest

from harness.evaluation import compare_pair
from harness.gate import Gate
from harness.task_benchmark import _ollama_action, _run_ollama, _task_prompt
from harness.tools import Runtime


def test_native_and_exact_json_normalize_to_same_action():
    action = {"tool": "read_file", "args": {"path": "source.py"}}
    native = {"tool_calls": [{"function": {
        "name": "read_file", "arguments": json.dumps(action["args"])}}]}
    assert _ollama_action(native, {"read_file"}) == _ollama_action(
        {"content": json.dumps(action)}, {"read_file"})


@pytest.mark.parametrize("message", [
    {"content": '{"tool":"read_file","args":{}}\n</rfl:parameter>'},
    {"content": '{"tool":"read_file","args":{},"extra":true}'},
    {"content": '{"tool":"bash","args":{}}'},
    {"content": '{"tool":"read_file","args":[]}'},
    {"tool_calls": [{"function": {}}, {"function": {}}]},
])
def test_malformed_actions_are_not_repaired(message):
    with pytest.raises(ValueError):
        _ollama_action(message, {"read_file"})


def run_mock(tmp_path, monkeypatch, responses, turns=30):
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    requests = []
    replies = iter(responses)

    def request(req, **kwargs):
        requests.append(json.loads(req.data))
        return io.StringIO(json.dumps({"message": next(replies)}))

    monkeypatch.setattr("urllib.request.urlopen", request)
    runtime = Runtime(str(tmp_path), Gate(), memory_mode="off")
    prompt = _task_prompt("Fix the shop", {}, str(tmp_path), None)
    result = _run_ollama(str(tmp_path), "mock", prompt, 1, runtime, turns, "low")
    return result, requests


def test_protocol_failure_stops_after_three_attempts(tmp_path, monkeypatch):
    result, requests = run_mock(tmp_path, monkeypatch, [{"content": "bad"}] * 3)
    assert len(requests) == 3
    assert result["termination_reason"] == "protocol_failure"
    assert result["returncode"] != 0
    assert result["tool_calls"] == 0
    assert result["protocol_errors"] == 3
    prompt = requests[0]["messages"][1]["content"]
    assert "Return exactly one JSON object per turn" not in prompt
    assert "Invoke exactly one native function per turn" in prompt


def test_exact_json_recovers_through_executor_and_completes(tmp_path, monkeypatch):
    executed = []

    def execute(action, runtime):
        executed.append(action)
        return True, "done"

    monkeypatch.setattr("harness.task_benchmark.execute", execute)
    monkeypatch.setattr("harness.task_benchmark.failure_mod.run_pytest", lambda *a, **k: (0, "PASS"))
    result, _ = run_mock(tmp_path, monkeypatch, [
        {"content": "bad"},
        {"content": json.dumps({"tool": "finish_subtask", "args": {"summary": "fixed"}})},
    ])
    assert result["termination_reason"] == "completed"
    assert result["returncode"] == 0
    assert result["protocol_errors"] == 1
    assert executed == [{"tool": "finish_subtask", "args": {"summary": "fixed"}}]


def test_budget_exhaustion_is_not_success(tmp_path, monkeypatch):
    (tmp_path / "source.py").write_text("x = 1\n")
    result, _ = run_mock(tmp_path, monkeypatch, [
        {"content": '{"tool":"read_file","args":{"path":"source.py"}}'},
    ], turns=1)
    assert result["tool_calls"] == 1
    assert result["termination_reason"] == "budget_exhausted"
    assert result["returncode"] != 0


def test_text_fallback_still_enforces_gatekeeper(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    message = {"content": json.dumps({"tool": "write_file", "args": {
        "path": "new.py", "content": "x = 1\n"}})}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k:
                        io.StringIO(json.dumps({"message": message})))
    runtime = Runtime(str(tmp_path), Gate(enforce_claims=True),
                      state="BUILD", memory_mode="off")
    result = _run_ollama(str(tmp_path), "mock", "Task", 1, runtime, 1, "low")
    assert result["tool_calls"] == 1
    assert result["actions"][0]["ok"] is False
    assert not (tmp_path / "new.py").exists()


@pytest.mark.parametrize("reason", ["protocol_failure", "budget_exhausted"])
def test_comparison_identifies_execution_failure(reason):
    def arm(passed):
        return dict(status="PASS" if passed == 5 else "FAIL",
                    baseline={"counts": {"passed": 0, "failed": 5, "error": 0}},
                    tests={"fail_to_pass": {"counts": {"passed": passed, "failed": 5-passed, "error": 0}},
                           "pass_to_pass": {"passed": True}},
                    protected_tests_unchanged=True, infrastructure_error=False)
    a, b = arm(5), arm(0)
    b["termination_reason"] = reason
    result = compare_pair({"without_gatekeeper": a, "with_gatekeeper": b})
    assert result["positive_effect"] is None
    assert reason in result["effect"]
    assert result["arms"]["with_gatekeeper"]["passing_cases"] == 0
