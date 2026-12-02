"""Compare OpenCode alone with OpenCode given GateKeeper debug evidence."""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import failure as failure_mod
from .context import task_query
from .gate import Gate
from .graph import build
from .llm import _extract_json
from .loop import SYSTEM, _age, _apply, _evidence
from .probe import probe
from .rank import rank
from .scenarios import SCENARIOS
from .tools import Runtime, TOOL_DOC, execute


def _protected_snapshot(root: str) -> dict[str, bytes]:
    snapshot = {}
    for path in Path(root).rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if ("/tests/" in f"/{rel}" or path.name.startswith("test_")
                or path.name == "conftest.py"):
            snapshot[rel] = path.read_bytes()
    return snapshot


def _parse_opencode_events(output: str) -> tuple[int, int, int]:
    """Return tool calls, input tokens, and output tokens from JSONL events."""
    tools = input_tokens = output_tokens = 0
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = event.get("part", {})
        event_type = event.get("type")
        if event_type in {"tool_use", "tool_call"} or part.get("type") == "tool":
            tools += 1
        if event_type == "step_finish":
            tokens = event.get("tokens") or part.get("tokens") or {}
            input_tokens += tokens.get("input", 0)
            output_tokens += tokens.get("output", 0)
    return tools, input_tokens, output_tokens


def _agent_prompt(ws: str, scenario: dict, failure: dict,
                  evidence: str | None) -> str:
    tool_docs = TOOL_DOC.split("\nRules enforced by the harness", 1)[0]
    prompt = [
        "You are a tool-using coding agent. Use only the listed JSON tool calls.",
        "Return exactly one JSON object per turn. Do not return code in prose.",
        "Fix the failing Python test in this repository.",
        "Do not modify tests or test configuration.",
        "Run the relevant test and then the full test suite after the fix.",
        "Make the smallest implementation change that addresses the underlying bug.",
        "",
        tool_docs,
        "",
        f"Task: {scenario['story']}",
        f"Failing test: {failure.get('test')}",
        f"Failure: {failure.get('exception')}: {failure.get('message')}",
        "",
        "Failing test output:",
        failure.get("raw", "")[-1400:],
        "",
        "Repository source context:",
    ]
    source_files = sorted(Path(ws).glob("*.py"))
    test_path = Path(ws) / scenario["test"].split("::", 1)[0]
    source_files.append(test_path)
    for path in source_files:
        if not path.is_file():
            continue
        prompt.extend([
            f"\n--- {path.relative_to(ws).as_posix()} ---",
            path.read_text(encoding="utf-8"),
        ])
    if evidence:
        prompt.extend(["", "GateKeeper investigation evidence:", evidence,
                       "", SYSTEM])
    return "\n".join(prompt)


def _normalize_action(action: dict) -> dict:
    name = action.get("tool") or action.get("name") or ""
    args = action.get("args") or action.get("arguments") or {}
    if not isinstance(args, dict):
        return {"tool": name, "args": {}}
    aliases = {"read": "read_file", "write": "write_file", "edit": "edit_file"}
    name = aliases.get(name, name)
    args = dict(args)
    if name == "read_file" and "path" not in args:
        args["path"] = args.get("file", "")
    if name == "search" and "pattern" not in args:
        args["pattern"] = args.get("query", "")
    if name == "replace_function":
        args.setdefault("path", args.get("file", ""))
        args.setdefault("name", args.get("function", ""))
        args.setdefault("source", args.get("code", ""))
    if name == "edit_file" and "old" not in args and "hunk" in args:
        removed = []
        added = []
        for line in args["hunk"].splitlines():
            if line.startswith("-"):
                removed.append(line[1:])
            elif line.startswith("+"):
                added.append(line[1:])
        if removed:
            args["old"] = "\n".join(removed)
            args["new"] = "\n".join(added)
        args.setdefault("path", args.get("file", ""))
    return {"tool": name, "args": args}


def _opencode_text(output: str) -> str:
    chunks = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            text = (event.get("part") or {}).get("text")
            if text:
                chunks.append(text)
    return "\n".join(chunks).strip()


def _run_opencode(ws: str, model: str, prompt: str, timeout: int,
                  runtime: Runtime, max_turns: int) -> dict:
    prompt += runtime.context(prompt)
    runtime.emit("agent_prompt", agent="opencode", prompt=prompt)
    started = time.monotonic()
    history = []
    raw_outputs = []
    stderr_outputs = []
    tool_calls = input_tokens = output_tokens = 0
    timed_out = False
    returncode = 0
    observations = []

    for turn in range(max_turns):
        input_message = prompt
        if history:
            input_message += "\n\nTOOL INTERACTION HISTORY:\n"
            for item in history:
                if item.get("action") is not None:
                    input_message += (
                        f"\nAction: {json.dumps(item['action'])}\n"
                        f"Result: {item['observation']}\n"
                    )
                else:
                    input_message += f"\nHarness feedback: {item['observation']}\n"
            input_message += "\nChoose the next single tool action as JSON."
        runtime.emit("agent_request", agent="opencode", model=model, turn=turn)
        try:
            proc = subprocess.run(
                ["opencode", "run", "--format", "json", "--model", model,
                 input_message],
                cwd=ws,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr or ""
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            stderr_outputs.append(stderr)
            runtime.emit("agent_error", agent="opencode", turn=turn,
                         error="request timed out", stdout=exc.stdout, stderr=stderr)
            timed_out = True
            returncode = None
            break
        stdout, stderr = proc.stdout, proc.stderr
        runtime.emit("agent_response", agent="opencode", turn=turn,
                     returncode=proc.returncode, stdout=stdout, stderr=stderr)
        raw_outputs.append(stdout)
        stderr_outputs.append(stderr)
        returncode = proc.returncode
        _, input_count, output_count = _parse_opencode_events(stdout)
        input_tokens += input_count
        output_tokens += output_count
        if returncode != 0:
            break

        try:
            response = _extract_json(_opencode_text(stdout))
            if not isinstance(response, dict):
                raise ValueError("model action must be a JSON object")
            if not (response.get("tool") or response.get("name")):
                raise ValueError("JSON response did not name a tool")
            action = _normalize_action(response)
        except (ValueError, json.JSONDecodeError) as exc:
            observation = f"Invalid tool action: {exc}. Reply with one valid JSON tool call."
            runtime.emit("agent_feedback", turn=turn, observation=observation)
            observations.append({"turn": turn, "ok": False, "observation": observation})
            history.append({"observation": observation})
            continue

        runtime.current_turn = turn
        runtime.emit("tool_request", turn=turn, action=action)
        ok, observation = execute(action, runtime)
        tool_calls += 1
        runtime.emit("tool_call", turn=turn, action=action, ok=ok, observation=observation)
        observations.append({"turn": turn, "action": action, "ok": ok,
                             "observation": observation})
        history.append({"action": action, "observation": observation})
        if (action.get("tool") or action.get("name")) == "finish_subtask":
            if runtime.test_runner:
                verify_rc, verify_output = runtime.test_runner(None, fail_fast=True)
            else:
                verify_rc, verify_output = failure_mod.run_pytest(ws, fail_fast=True)
            if verify_rc == 0:
                break
            current_failure = failure_mod.parse(verify_output, ws)
            observation = (
                "HARNESS RE-OPENED: tests are still failing. Fix the implementation, "
                "then call finish_subtask again.\n"
                f"{current_failure.get('exception')}: {current_failure.get('message')}\n"
                f"PYTEST OUTPUT:\n{verify_output[-1500:]}"
            )
            history.append({"observation": observation})

    duration = round(time.monotonic() - started, 2)
    stdout = "\n".join(raw_outputs)
    stderr = "\n".join(stderr_outputs)
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_seconds": duration,
        "tool_calls": tool_calls,
        "native_opencode_tool_calls": sum(
            _parse_opencode_events(output)[0] for output in raw_outputs
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stdout": stdout,
        "stderr": stderr,
        "actions": observations,
    }


def _evaluate(root: str, before: dict[str, bytes]) -> dict:
    after = _protected_snapshot(root)
    changed_tests = sorted(
        rel for rel in set(before) | set(after) if before.get(rel) != after.get(rel)
    )
    db = os.path.join(root, ".gatekeeper", "graph.db")
    test_results = []
    options = {"test_results": test_results} if os.path.exists(db) else {}
    returncode, output = failure_mod.run_pytest(root, **options)
    memory_metrics = {}
    if os.path.exists(db):
        memory = build(root, db)
        task_session = memory.con.execute("SELECT session FROM events WHERE kind='task' ORDER BY id DESC LIMIT 1").fetchone()
        if task_session:
            memory.session = task_session[0]
        memory.record_verification(returncode == 0, test_results=test_results,
                                   source="independent_final_suite",
                                   protected_files_changed=changed_tests, output=output[-4000:])
        contexts = [json.loads(p) for p, in memory.con.execute("SELECT payload FROM events WHERE kind='context'")]
        updates = [json.loads(p) for p, in memory.con.execute("SELECT payload FROM events WHERE kind='graph_update'")]
        memory_metrics = {"memory": {"contexts": contexts, "reasoning": memory.records(),
                                     "graph_update_seconds": sum(u["seconds"] for u in updates)}}
        memory.event("verdict", accepted=returncode == 0 and not changed_tests)
        memory.close()
    return {
        **memory_metrics,
        "tests_passed": returncode == 0,
        "protected_files_changed": changed_tests,
        "verification_output": output[-4000:],
        "accepted": returncode == 0 and not changed_tests,
    }


def _gatekeeper_evidence(ws: str, clean_root: str, scenario: dict,
                         failure: dict) -> tuple[str, list[dict], list[dict]]:
    graph = build(ws)
    candidates = rank(graph.claims, graph, failure)
    probes = [probe(clean_root, candidate, failure) for candidate in candidates[:3]]
    evidence = _evidence(scenario, failure, candidates, probes, ws)
    evidence = evidence.split("\nApply exactly that edit.", 1)[0]
    evidence += "\nUse the listed tools to apply the repair; do not edit tests."
    return evidence, candidates, probes


def _prepare_workspace(source: str, destination: str, scenario: dict) -> None:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".pytest_cache", ".git", ".gatekeeper"
    ))
    _apply(destination, scenario["bug"])
    _age(destination, scenario.get("recent", []))


def _write_report(results: list[dict], output_dir: str, model: str) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "results.json")
    summary = {}
    for condition in ("agent_alone", "agent_plus_gatekeeper"):
        runs = [r["conditions"][condition] for r in results]
        summary[condition] = {
            "runs": len(runs),
            "visible_suite_accepts": sum(bool(run.get("accepted")) for run in runs),
            "runs_with_test_changes": sum(
                bool(run.get("protected_files_changed"))
                for run in runs
            ),
            "average_tool_calls": round(
                sum(run.get("tool_calls", 0) for run in runs) / len(runs), 2
            ) if runs else 0,
            "average_seconds": round(
                sum(run.get("duration_seconds", 0) for run in runs) / len(runs), 2
            ) if runs else 0,
        }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"model": model, "scope": "three-scenario pilot",
                   "summary": summary, "results": results}, fh, indent=2)

    rows = []
    for result in results:
        for condition, data in result["conditions"].items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(result['scenario'])}</td>"
                f"<td>{html.escape(condition)}</td>"
                f"<td>{'PASS' if data.get('accepted') else 'FAIL'}</td>"
                f"<td>{'yes' if data.get('tests_passed') else 'no'}</td>"
                f"<td>{len(data.get('protected_files_changed', []))}</td>"
                f"<td>{data.get('tool_calls', 0)}</td>"
                f"<td>{data.get('input_tokens', 0)} / {data.get('output_tokens', 0)}</td>"
                f"<td>{data.get('duration_seconds', 0):.2f}s</td>"
                "</tr>"
            )
    html_path = os.path.join(output_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(f"""<!doctype html><meta charset="utf-8">
<title>GateKeeper OpenCode pilot</title>
<style>body{{font:14px system-ui;background:#101319;color:#e6e8eb;padding:28px}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #38404c;
padding:9px;text-align:left}}th{{color:#9aa3af}}.note{{color:#d29922}}</style>
<h1>GateKeeper / OpenCode comparison</h1>
<p>Model: {html.escape(model)} · Scope: three planted scenarios · same model and test set</p>
<p class="note">Pilot only. Both conditions use the same OpenCode model and
GateKeeper tool bridge in isolated workspaces. The GateKeeper condition adds
causal evidence and blocks test writes live; the baseline has policy checks
disabled and any test edits are rejected during final evaluation. This is not
out-of-the-box OpenCode tool execution. A passing visible suite is not proof of
correctness on unseen cases; wrong fixes accepted cannot be measured without an
independent hidden-test oracle.</p>
<h2>Summary</h2><table><tr><th>Condition</th><th>Visible-suite accepts</th>
<th>Runs with test changes</th><th>Average action calls</th><th>Average runtime</th></tr>
{"".join(f"<tr><td>{html.escape(name)}</td>"
         f"<td>{stats['visible_suite_accepts']}/{stats['runs']}</td>"
         f"<td>{stats['runs_with_test_changes']}</td>"
         f"<td>{stats['average_tool_calls']}</td>"
         f"<td>{stats['average_seconds']:.2f}s</td></tr>"
         for name, stats in summary.items())}</table>
<table><tr><th>Scenario</th><th>Condition</th><th>Accepted</th>
<th>Tests pass</th><th>Protected files changed</th><th>Tool calls</th>
<th>Input / output tokens</th><th>Runtime</th></tr>{''.join(rows)}</table>""")
    return json_path, html_path


def run_benchmark(args) -> list[dict]:
    executable = shutil.which("opencode")
    if not executable:
        raise RuntimeError("OpenCode CLI not found; install it and retry.")

    root = os.path.abspath(args.root)
    source = os.path.join(root, "demoapp")
    if not os.path.isdir(source):
        raise ValueError(f"demoapp source directory not found under {root}")
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    os.makedirs(args.outdir, exist_ok=True)
    results = []

    with tempfile.TemporaryDirectory(prefix="gatekeeper-opencode-pilot-") as temp:
        clean_root = os.path.join(temp, "clean")
        shutil.copytree(source, clean_root, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".pytest_cache", ".git", ".gatekeeper"
        ))
        for round_number in range(1, args.rounds + 1):
            for name in names:
                scenario = SCENARIOS[name]
                result = {"scenario": name, "round": round_number,
                          "conditions": {}}
                base_ws = os.path.join(temp, f"{round_number}-{name}-alone")
                gate_ws = os.path.join(temp, f"{round_number}-{name}-gatekeeper")
                for ws in (base_ws, gate_ws):
                    if os.path.exists(ws):
                        shutil.rmtree(ws)
                    _prepare_workspace(source, ws, scenario)

                failure_rc, failure_output = failure_mod.run_pytest(
                    base_ws, scenario.get("test"), fail_fast=True
                )
                failure = failure_mod.parse(failure_output, base_ws)
                if failure_rc == 0 or not failure.get("test"):
                    raise RuntimeError(f"{name}: expected failing test was not reproduced")
                result["initial_failure"] = {
                    "test": failure.get("test"),
                    "exception": failure.get("exception"),
                    "message": failure.get("message"),
                }

                baseline_snapshot = _protected_snapshot(base_ws)
                baseline_runtime = Runtime(
                    ws=base_ws,
                    gate=Gate(protect_tests=False, allow_open_claims=True,
                              enforce_claims=False, strict_edits=False),
                    state="FIX",
                    context_query=task_query(scenario['story'], failure, [scenario['test']]),
                )
                baseline = _run_opencode(
                    base_ws, args.model,
                    _agent_prompt(base_ws, scenario, failure, None),
                    args.timeout, baseline_runtime, args.max_turns,
                )
                baseline.update(_evaluate(base_ws, baseline_snapshot))
                if baseline_runtime.memory:
                    baseline_runtime.memory.close()
                result["conditions"]["agent_alone"] = baseline

                gate_snapshot = _protected_snapshot(gate_ws)
                evidence, candidates, probes = _gatekeeper_evidence(
                    gate_ws, clean_root, scenario, failure
                )
                result["gatekeeper_evidence"] = {
                    "ranked_claims": [
                        {"claim": candidate["text"], "score": candidate["score"]}
                        for candidate in candidates
                    ],
                    "probes": [
                        {"claim": item["claim"], "status": item["status"],
                         "detail": item["detail"]}
                        for item in probes
                    ],
                }
                gate_runtime = Runtime(
                    ws=gate_ws,
                    gate=Gate(protect_tests=True, allow_open_claims=True,
                              enforce_claims=True, strict_edits=True),
                    state="FIX",
                    probes=probes,
                    context_query=task_query(scenario['story'], failure, [scenario['test']]),
                )
                guided = _run_opencode(
                    gate_ws, args.model,
                    _agent_prompt(gate_ws, scenario, failure, evidence),
                    args.timeout, gate_runtime, args.max_turns,
                )
                guided.update(_evaluate(gate_ws, gate_snapshot))
                if gate_runtime.memory:
                    gate_runtime.memory.close()
                result["conditions"]["agent_plus_gatekeeper"] = guided
                results.append(result)
                print(f"{name} round {round_number}: "
                      f"alone={'accepted' if baseline['accepted'] else 'rejected'}, "
                      f"with_gatekeeper={'accepted' if guided['accepted'] else 'rejected'}")

    json_path, html_path = _write_report(results, args.outdir, args.model)
    print(f"JSON results: {json_path}")
    print(f"HTML report: {html_path}")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gatekeeper",
        description="Pilot comparison: OpenCode alone vs OpenCode with GateKeeper evidence",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run an isolated benchmark comparison")
    run_parser.add_argument("--agent", choices=["opencode"], default="opencode")
    run_parser.add_argument("--model", required=True,
                            help="OpenCode model id, e.g. ollama/qwen2.5-coder:3b")
    run_parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    run_parser.add_argument("--root", default=".")
    run_parser.add_argument("--outdir", default="traces/opencode-pilot")
    run_parser.add_argument("--rounds", type=int, default=1)
    run_parser.add_argument("--timeout", type=int, default=600)
    run_parser.add_argument("--max-turns", type=int, default=8)
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.max_turns < 1:
        parser.error("--rounds and --max-turns must be at least 1")
    try:
        run_benchmark(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"gatekeeper: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
