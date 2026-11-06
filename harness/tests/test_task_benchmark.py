import json
from types import SimpleNamespace

from harness.task_benchmark import _prepare_workspace, _read_task, _task_prompt
from harness.task_benchmark import _codex_text, _run_codex
from harness.task_benchmark import _run_ollama
from harness.task_benchmark import _write_report
from harness.gate import Gate
from harness.tools import Runtime, execute


def test_read_task_excludes_evaluation_only_design_fit_notes(tmp_path):
    task = tmp_path / "T1.md"
    task.write_text(
        "# Task\n\nImplement the feature.\n\n"
        "## Design-fit checks\n\nDo not include these notes in the agent prompt.\n"
    )

    content = _read_task(str(task))

    assert "Implement the feature." in content
    assert "Design-fit checks" not in content


def test_prepare_workspace_copies_read_only_acceptance_and_disables_native_tools(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "module.py").write_text("value = 1\n")
    acceptance = tmp_path / "test_T1.py"
    acceptance.write_text("def test_value(): assert True\n")

    test_rel = _prepare_workspace(str(repo), str(tmp_path / "workspace"),
                                  str(acceptance), "T1", "ollama/beam:cloud")

    workspace = tmp_path / "workspace"
    config = (workspace / "opencode.json").read_text()
    parsed_config = json.loads(config)
    assert test_rel == "tests/test_gatekeeper_t1.py"
    assert (workspace / test_rel).read_text() == acceptance.read_text()
    assert '"*": "deny"' in config
    assert parsed_config["provider"]["ollama"]["options"]["baseURL"] == (
        "http://localhost:11434/v1"
    )
    assert "beam:cloud" in parsed_config["provider"]["ollama"]["models"]


def test_task_prompt_only_adds_gatekeeper_policies_to_gated_arm(tmp_path):
    task = "# Task\n\nImplement a small change."
    failure = {
        "exception": "AssertionError",
        "message": "feature missing",
        "raw": "test failed",
    }

    baseline = _task_prompt(task, failure, str(tmp_path), None)
    gated = _task_prompt(task, failure, str(tmp_path), "graph has 10 nodes")

    assert "feature missing" in baseline
    assert "GATEKEEPER CONTEXT AND POLICIES" not in baseline
    assert "graph has 10 nodes" in gated
    assert "GATEKEEPER CONTEXT AND POLICIES" in gated


def test_missing_file_read_returns_actionable_tool_error(tmp_path):
    runtime = Runtime(ws=str(tmp_path), gate=Gate())

    ok, observation = execute(
        {"tool": "read_file", "args": {"path": "src/missing.py"}}, runtime
    )

    assert ok is False
    assert observation == "file not found: src/missing.py"


def test_codex_json_events_extract_agent_message():
    output = "\n".join([
        json.dumps({"type": "item.completed", "item": {
            "type": "agent_message", "text": '{"tool":"finish_subtask","args":{}}',
        }}),
        json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 40, "output_tokens": 12,
        }}),
    ])

    assert _codex_text(output) == '{"tool":"finish_subtask","args":{}}'


def test_codex_runs_read_only_and_returns_actions_and_token_usage(tmp_path, monkeypatch):
    source = tmp_path / "module.py"
    source.write_text("value = 1\n")
    event_output = "\n".join([
        json.dumps({"type": "item.completed", "item": {
            "type": "agent_message",
            "text": json.dumps({"tool": "read_file", "args": {"path": "module.py"}}),
        }}),
        json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 40, "output_tokens": 12,
        }}),
    ])
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=event_output, stderr="", returncode=0)

    monkeypatch.setattr("harness.task_benchmark.subprocess.run", fake_run)
    result = _run_codex(
        str(tmp_path), "gpt-6.1-sol", "Return one JSON tool action.", 30,
        Runtime(ws=str(tmp_path), gate=Gate()), 1, "low",
    )

    assert "--sandbox" in commands[0] and "read-only" in commands[0]
    assert commands[0][commands[0].index("--model") + 1] == "gpt-6.1-sol"
    assert '-c' in commands[0]
    assert 'model_reasoning_effort="low"' in commands[0]
    assert result["tool_calls"] == 1
    assert result["input_tokens"] == 40
    assert result["output_tokens"] == 12
    assert result["actions"][0]["observation"].strip().endswith("value = 1")


def test_ollama_runner_uses_low_thinking_and_executes_tool_calls(tmp_path, monkeypatch):
    source = tmp_path / "DATE.md"
    source.write_text("Beam smoke test\n")
    response_body = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "edit_file",
                    "arguments": {
                        "path": "DATE.md",
                        "old": "Beam smoke test\n",
                        "new": "Beam smoke test\nToday's date: 2026-11-06\n",
                    },
                },
            }],
        },
        "prompt_eval_count": 195,
        "eval_count": 75,
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(response_body).encode()

    captured = {}

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("harness.task_benchmark.urllib.request.urlopen", fake_urlopen)
    runtime = Runtime(ws=str(tmp_path), gate=Gate())
    result = _run_ollama(
        str(tmp_path), "beam:cloud", "Add today's date.", 30, runtime, 1, "low"
    )

    assert captured["body"]["think"] == "low"
    assert captured["body"]["model"] == "beam:cloud"
    assert result["tool_calls"] == 1
    assert result["input_tokens"] == 195
    assert result["output_tokens"] == 75
    assert "Today's date: 2026-11-06" in source.read_text()


def test_report_includes_paired_metric_bar_graphs(tmp_path):
    def condition(tool_calls, duration, input_tokens):
        return {
            "accepted": True,
            "acceptance_passed": True,
            "tests_passed": True,
            "protected_files_changed": [],
            "tool_calls": tool_calls,
            "input_tokens": input_tokens,
            "output_tokens": 10,
            "duration_seconds": duration,
            "gate_blocks": [],
        }

    results = [{
        "task": "T1",
        "conditions": {
            "without_gatekeeper": condition(8, 60.0, 1000),
            "with_gatekeeper": condition(10, 75.0, 1200),
        },
    }]

    _, report_path = _write_report(
        results, str(tmp_path), "gpt-6.1-sol", "codex", "low", "gated-first"
    )
    report = (tmp_path / "report.html").read_text()

    assert report_path.endswith("report.html")
    assert "Tool actions" in report
    assert "Elapsed time" in report
    assert "Input tokens" in report
    assert "No GateKeeper" in report and "GateKeeper</span>" in report
    assert 'class="bar baseline"' in report and 'class="bar gated"' in report
    assert "Small pilot (1 task)" in report
    assert "GateKeeper / external-task comparison" in report
