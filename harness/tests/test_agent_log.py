import io
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from harness.agent_log import AgentLog
from harness.gate import Gate
from harness.task_benchmark import run_agent
from harness.tools import Runtime


def events(log):
    return [json.loads(line) for line in Path(log.paths["events"]).read_text().splitlines()]


def test_log_is_readable_immediately_and_preserves_full_observations(tmp_path):
    log = AgentLog(tmp_path / "logs")
    assert all(Path(path).is_file() for path in log.paths.values())
    observation = "source line\n" * 500
    log("tool_call", turn=0, action={"tool": "read_file"}, ok=True, observation=observation)
    assert events(log)[0]["observation"] == observation
    log("agent_error", stdout=b"partial response", stderr=b"timeout detail")
    assert Path(log.paths["stdout"]).read_text() == "partial response\n"
    assert "timeout detail" in Path(log.paths["stderr"]).read_text()


@pytest.mark.parametrize("agent", ["codex", "opencode", "claude", "ollama"])
def test_each_agent_persists_requests_responses_and_tool_results(tmp_path, monkeypatch, agent):
    (tmp_path / "source.py").write_text("x" * 4000)
    log = AgentLog(tmp_path / "logs" / agent)
    runtime = Runtime(str(tmp_path), Gate(), memory_mode="off", log=log, agent_log=log)
    action = {"tool": "read_file", "args": {"path": "source.py"}}
    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.com")
    monkeypatch.setenv("OLLAMA_API_KEY", "test-credential-not-for-logs")

    def cli(command, **kwargs):
        assert events(log)[-1]["kind"] == "agent_request"
        if agent == "claude":
            output = json.dumps({"result": json.dumps(action), "usage": {}})
        elif agent == "opencode":
            output = json.dumps({"type": "text", "part": {"text": json.dumps(action)}})
        else:
            output = json.dumps({"type": "item.completed", "item": {
                "type": "agent_message", "text": json.dumps(action)}})
        return SimpleNamespace(returncode=0, stdout=output, stderr="CLI diagnostic")

    def cloud(request, **kwargs):
        assert events(log)[-1]["kind"] == "agent_request"
        return io.StringIO(json.dumps({"message": {"role": "assistant", "content": "",
            "thinking": "not part of the saved transcript",
            "tool_calls": [{"function": {"name": "read_file", "arguments": action["args"]}}]}}))

    monkeypatch.setattr("subprocess.run", cli)
    monkeypatch.setattr("urllib.request.urlopen", cloud)
    result = run_agent(agent, str(tmp_path), "mock", "Task prompt", 1, runtime, 1, "medium")
    saved = events(log)
    kinds = [event["kind"] for event in saved]
    for kind in ("agent_start", "agent_prompt", "agent_request", "agent_response",
                 "tool_request", "tool_call", "agent_end"):
        assert kind in kinds
    assert kinds.index("agent_request") < kinds.index("agent_response") < kinds.index("tool_call")
    assert len(next(event["observation"] for event in saved if event["kind"] == "tool_call")) > 3000
    assert result["agent_logs"] == log.paths
    assert Path(log.paths["prompt"]).read_text().strip() == "Task prompt"
    for path in log.paths.values():
        text = Path(path).read_text()
        assert "test-credential-not-for-logs" not in text
        assert "not part of the saved transcript" not in text


def test_timeout_keeps_partial_cli_output_and_error(tmp_path, monkeypatch):
    log = AgentLog(tmp_path / "logs")
    runtime = Runtime(str(tmp_path), Gate(), memory_mode="off", log=log, agent_log=log)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1, output=b"partial model output", stderr=b"timeout stderr")

    monkeypatch.setattr("subprocess.run", timeout)
    result = run_agent("codex", str(tmp_path), "mock", "Task prompt", 1, runtime, 1, "medium")
    assert result["timed_out"]
    assert "partial model output" in Path(log.paths["stdout"]).read_text()
    assert "timeout stderr" in Path(log.paths["stderr"]).read_text()
    assert any(event["kind"] == "agent_error" for event in events(log))


def test_unexpected_runner_error_is_recorded_before_propagation(tmp_path, monkeypatch):
    log = AgentLog(tmp_path / "logs")
    runtime = Runtime(str(tmp_path), Gate(), memory_mode="off", log=log, agent_log=log)

    def failure(*args, **kwargs):
        raise RuntimeError("agent failed before completion")

    monkeypatch.setattr("harness.task_benchmark._run_codex", failure)
    with pytest.raises(RuntimeError, match="before completion"):
        run_agent("codex", str(tmp_path), "mock", "Task prompt", 1, runtime, 1, "medium")
    assert events(log)[-1]["kind"] == "agent_error"
    assert "before completion" in Path(log.paths["stderr"]).read_text()
