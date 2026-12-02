"""Run supplied repository tasks with and without GateKeeper policies."""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

from .benchmark import (
    _normalize_action,
    _evaluate,
    _protected_snapshot,
    _run_opencode,
)
from . import failure as failure_mod
from .context import task_query
from .gate import Gate
from .graph import build
from .llm import _extract_json
from .tools import Runtime, execute


def _read_task(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    return text.split("\n## Design-fit checks", 1)[0].strip()


def _task_files(task_dir: str, acceptance_dir: str, task_id: str) -> tuple[str, str]:
    task_path = os.path.join(task_dir, f"{task_id}.md")
    acceptance_path = os.path.join(acceptance_dir, f"test_{task_id}.py")
    if not os.path.isfile(task_path):
        raise FileNotFoundError(f"task instructions not found: {task_path}")
    if not os.path.isfile(acceptance_path):
        raise FileNotFoundError(f"acceptance test not found: {acceptance_path}")
    return task_path, acceptance_path


def _prepare_workspace(repo: str, workspace: str, acceptance_path: str,
                       task_id: str, model: str | None = None) -> str:
    shutil.copytree(repo, workspace, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", ".gatekeeper"
    ))
    config = {
        "$schema": "https://opencode.ai/config.json",
        "permission": {"*": "deny"},
    }
    if model and model.startswith("ollama/"):
        ollama_model = model.partition("/")[2]
        config["provider"] = {
            "ollama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Ollama",
                "options": {"baseURL": "http://localhost:11434/v1"},
                "models": {
                    ollama_model: {
                        "name": ollama_model,
                        "limit": {"context": 1048576, "output": 8192},
                    },
                },
            },
        }
    with open(os.path.join(workspace, "opencode.json"), "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    tests_dir = os.path.join(workspace, "tests")
    os.makedirs(tests_dir, exist_ok=True)
    test_rel = f"tests/test_gatekeeper_{task_id.lower()}.py"
    shutil.copy2(acceptance_path, os.path.join(workspace, test_rel))
    return test_rel


def _task_prompt(task: str, failure: dict, workspace: str,
                 gatekeeper_evidence: str | None) -> str:
    parts = [
        "Implement this task in the current repository using ONLY the JSON tools below.",
        "Do not edit files or run repository-changing commands directly. The "
        "structured tools are provided by the external harness and will execute "
        "your requested actions.",
        "Return exactly one JSON object per turn: {\"tool\":\"...\",\"args\":{...}}.",
        "After each tool result, choose the next action. Do not output prose or code fences.",
        "Implement the requirements in the task. Do not weaken, replace, or delete tests.",
        "Run the task acceptance test and the repository suite before finishing.",
        "Call finish_subtask only after implementing the task and checking the tests.",
        "",
        'Tools: read_file {"path":"...","start_line":1,"end_line":200}; read_symbol {"path":"...","name":"Class.method"}; search {"pattern":"..."}; '
        'write_file {"path":"new.py","content":"..."}; '
        'edit_file {"path":"...","old":"...","new":"..."}; '
        'replace_function {"path":"...","name":"...","source":"complete def"}; '
        'run_tests {"selector":"optional path"}; '
        'declare_claim {"text":"...","kind":"assumes|contract|invariant",'
        '"anchor":"...","falsifier":null}; finish_subtask {"summary":"..."}',
        "",
        "TASK:",
        task,
        "",
        "INITIAL ACCEPTANCE TEST FAILURE:",
        f"{failure.get('exception')}: {failure.get('message')}",
        failure.get("raw", "")[-1000:],
    ]
    if gatekeeper_evidence:
        parts.extend(["", "GATEKEEPER CONTEXT AND POLICIES:",
                      gatekeeper_evidence,
                      "The harness enforces a claim before edits, protects tests, "
                      "and rejects whole-file rewrites of existing files."])
    return "\n".join(parts)


def _run_task_agent(workspace: str, model: str | None, task: str, failure: dict,
                    timeout: int, max_turns: int, gated: bool,
                    evidence: str | None, agent: str = "opencode",
                    reasoning_effort: str | None = None) -> dict:
    gate = Gate(
        protect_tests=gated,
        allow_open_claims=True,
        enforce_claims=gated,
        strict_edits=gated,
    )
    runtime = Runtime(
        ws=workspace,
        gate=gate,
        state="BUILD",
        declared=[],
        context_query=task_query(task, failure),
    )
    prompt = _task_prompt(task, failure, workspace, evidence)

    if agent == "codex":
        result = _run_codex(
            workspace, model, prompt, timeout, runtime, max_turns,
            reasoning_effort,
        )
    elif agent == "ollama":
        result = _run_ollama(
            workspace, model, prompt, timeout, runtime, max_turns,
            reasoning_effort or "low",
        )
    else:
        result = _run_opencode(workspace, model, prompt, timeout, runtime, max_turns)
    result["gate_blocks"] = list(gate.blocks)
    result["declared_claims"] = list(runtime.declared)
    if runtime.memory:
        runtime.memory.close()
    return result


def _codex_text(output: str) -> str:
    chunks = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") or {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            text = item.get("text")
            if text:
                chunks.append(text)
    return "\n".join(chunks).strip()


def _run_codex(workspace: str, model: str | None, prompt: str, timeout: int,
               runtime: Runtime, max_turns: int,
               reasoning_effort: str | None = None, *, _agent: str = "codex") -> dict:
    prompt += runtime.context(prompt)
    runtime.emit("agent_prompt", agent=_agent, prompt=prompt)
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

        if _agent == "claude":
            command = ["claude", "--print", "--output-format", "json", "--tools", "",
                       "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                       "--no-session-persistence"]
            if model:
                command.extend(["--model", model])
            if reasoning_effort:
                command.extend(["--effort", reasoning_effort])
        else:
            command = [
                "codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check",
                "--ephemeral", "--json", "-C", workspace,
            ]
            if model:
                command.extend(["--model", model])
            if reasoning_effort:
                command.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
        command.append(input_message)

        runtime.emit("agent_request", agent=_agent, model=model, turn=turn)
        try:
            proc = subprocess.run(
                command,
                cwd=workspace,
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
            runtime.emit("agent_error", agent=_agent, turn=turn, error="request timed out",
                         stdout=exc.stdout, stderr=stderr)
            timed_out = True
            returncode = None
            break

        stdout, stderr = proc.stdout, proc.stderr
        runtime.emit("agent_response", agent=_agent, turn=turn,
                     returncode=proc.returncode, stdout=stdout, stderr=stderr)
        raw_outputs.append(stdout)
        stderr_outputs.append(stderr)
        returncode = proc.returncode
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
                input_tokens += usage.get("input_tokens", 0)
                output_tokens += usage.get("output_tokens", 0)
        if returncode != 0:
            break
        response_text = _codex_text(stdout)
        if _agent == "claude":
            try:
                envelope = json.loads(stdout)
                usage = envelope.get("usage", {})
                input_tokens += sum(usage.get(k, 0) for k in
                                    ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                output_tokens += usage.get("output_tokens", 0)
                if envelope.get("is_error"):
                    returncode = 1
                    stderr_outputs.append(str(envelope.get("result", "Claude Code failed")))
                    runtime.emit("agent_error", agent=_agent, turn=turn,
                                 error=stderr_outputs[-1], stderr=stderr_outputs[-1])
                    break
                response_text = envelope.get("result", "")
            except (ValueError, AttributeError):
                response_text = stdout

        try:
            response = _extract_json(response_text)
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
        if action.get("tool") == "finish_subtask":
            if runtime.test_runner:
                verify_rc, verify_output = runtime.test_runner(None, fail_fast=True)
            else:
                verify_rc, verify_output = failure_mod.run_pytest(workspace, fail_fast=True)
            if verify_rc == 0:
                break
            current_failure = failure_mod.parse(verify_output, workspace)
            observation = (
                "HARNESS RE-OPENED: tests are still failing. Fix the implementation, "
                "then call finish_subtask again.\n"
                f"{current_failure.get('exception')}: {current_failure.get('message')}\n"
                f"PYTEST OUTPUT:\n{verify_output[-1500:]}"
            )
            history.append({"observation": observation})

    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_seconds": round(time.monotonic() - started, 2),
        "tool_calls": tool_calls,
        "native_opencode_tool_calls": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stdout": "\n".join(raw_outputs),
        "stderr": "\n".join(stderr_outputs),
        "actions": observations,
    }


def _run_claude(workspace, model, prompt, timeout, runtime, max_turns, reasoning_effort=None):
    """Claude Code proposes JSON actions; native tools and MCP are disabled."""
    return _run_codex(workspace, model, prompt, timeout, runtime, max_turns,
                      reasoning_effort, _agent="claude")


def run_agent(agent, workspace, model, prompt, timeout, runtime, max_turns, reasoning_effort=None):
    runtime.emit("agent_start", agent=agent, model=model, workspace=workspace,
                 reasoning_effort=reasoning_effort, max_turns=max_turns)
    try:
        if agent == "opencode":
            result = _run_opencode(workspace, model, prompt, timeout, runtime, max_turns)
        else:
            runners = {"codex": _run_codex, "claude": _run_claude, "ollama": _run_ollama}
            result = runners[agent](workspace, model, prompt, timeout, runtime, max_turns, reasoning_effort)
    except BaseException as exc:
        runtime.emit("agent_error", agent=agent, error=str(exc), stderr=str(exc),
                     error_type=type(exc).__name__)
        raise
    runtime.emit("agent_end", agent=agent, **{key: result.get(key) for key in (
        "returncode", "timed_out", "tool_calls", "input_tokens", "output_tokens", "duration_seconds", "termination_reason", "protocol_errors")})
    if runtime.agent_log:
        result["agent_logs"] = runtime.agent_log.paths
    return result


def _ollama_tools(memory=False) -> list[dict]:
    string_properties = lambda *names: {
        name: {"type": "string"} for name in names
    }
    tools = [
        {"type": "function", "function": {
            "name": "read_file", "description": "Read a repository file.",
            "parameters": {"type": "object", "properties": {
                **string_properties("path"), "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1}}, "required": ["path"]},
        }},
        {"type": "function", "function": {
            "name": "read_symbol", "description": "Read a Python function or class by qualified name.",
            "parameters": {"type": "object", "properties": string_properties("path", "name"),
                           "required": ["path", "name"]},
        }},
        {"type": "function", "function": {
            "name": "search", "description": "Search repository source files.",
            "parameters": {"type": "object", "properties": string_properties("pattern"),
                           "required": ["pattern"]},
        }},
        {"type": "function", "function": {
            "name": "write_file", "description": "Create or write a repository file.",
            "parameters": {"type": "object",
                           "properties": string_properties("path", "content"),
                           "required": ["path", "content"]},
        }},
        {"type": "function", "function": {
            "name": "edit_file", "description": "Replace exact text in a repository file.",
            "parameters": {"type": "object",
                           "properties": string_properties("path", "old", "new"),
                           "required": ["path", "old", "new"]},
        }},
        {"type": "function", "function": {
            "name": "replace_function",
            "description": "Replace a Python function by name.",
            "parameters": {"type": "object",
                           "properties": string_properties("path", "name", "source"),
                           "required": ["path", "name", "source"]},
        }},
        {"type": "function", "function": {
            "name": "run_tests", "description": "Run pytest, optionally for a selector.",
            "parameters": {"type": "object",
                           "properties": {"selector": {"type": "string"}},
                           "required": []},
        }},
        {"type": "function", "function": {
            "name": "declare_claim", "description": "Declare a claim before editing.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string"},
                "kind": {"type": "string", "enum": ["assumes", "contract", "invariant"]},
                "anchor": {"type": "string"},
                "falsifier": {"type": ["string", "null"]},
            }, "required": ["text", "kind", "anchor", "falsifier"]},
        }},
        {"type": "function", "function": {
            "name": "finish_subtask", "description": "Finish after tests pass.",
            "parameters": {"type": "object", "properties": string_properties("summary"),
                           "required": ["summary"]},
        }},
    ]
    if memory:
        tools.append({"type": "function", "function": {
            "name": "record_decision", "description": "Record architectural reasoning as proposed.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string"},
                "refs": {"type": "array", "items": {"type": "string"}},
            }, "required": ["text", "refs"]},
        }})
        tools[-2]["function"]["parameters"]["properties"]["refs"] = {
            "type": "array", "items": {"type": "string"}}
    return tools



def _ollama_action(message: dict, allowed: set[str]) -> tuple[dict, dict]:
    """Normalize one native call or an exact JSON fallback; never repair markup."""
    calls = message.get("tool_calls") or []
    if calls:
        if not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("Return exactly one native tool call; batches are not executed.")
        function = calls[0].get("function") or {}
        args = function.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        action = {"tool": function.get("name"), "args": args}
    else:
        try:
            action = json.loads(message.get("content") or "")
        except (ValueError, TypeError) as exc:
            raise ValueError("No native tool call or exact JSON action found. Use one native "
                             "function call; omit prose, code fences, and markup.") from exc
        if not isinstance(action, dict) or set(action) != {"tool", "args"}:
            raise ValueError('JSON fallback must contain exactly "tool" and "args".')
    if not isinstance(action["tool"], str) or action["tool"] not in allowed:
        raise ValueError("Unknown tool. Choose a function from the supplied tool schema.")
    if not isinstance(action["args"], dict):
        raise ValueError("Tool arguments must be a JSON object.")
    normalized = {"role": "assistant", "content": "", "tool_calls": [{
        "function": {"name": action["tool"], "arguments": action["args"]}}]}
    return action, normalized


def _run_ollama(workspace: str, model: str, prompt: str, timeout: int,
                runtime: Runtime, max_turns: int,
                reasoning_effort: str) -> dict:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if "://" not in host:
        host = "http://" + host
    cloud = urllib.parse.urlparse(host).hostname == "ollama.com"
    api_key = os.environ.get("OLLAMA_API_KEY")
    if cloud and not api_key:
        raise ValueError("Direct Ollama Cloud access requires OLLAMA_API_KEY in the environment")
    headers = {"Content-Type": "application/json"}
    if cloud:
        if urllib.parse.urlparse(host).scheme != "https":
            raise ValueError("Direct Ollama Cloud access requires HTTPS")
        headers["Authorization"] = "Bearer " + api_key
    prompt = prompt.replace(
        "Implement this task in the current repository using ONLY the JSON tools below.",
        "Implement this task using ONLY the native function tools supplied with this request.")
    prompt = prompt.replace(
        'Return exactly one JSON object per turn: {"tool":"...","args":{...}}.',
        "Invoke exactly one native function per turn. Do not print a JSON action as text.")
    prompt += runtime.context(prompt)
    runtime.emit("agent_prompt", agent="ollama", prompt=prompt)
    started = time.monotonic()
    messages = [
        {
            "role": "system",
            "content": (
                "You are operating through a repository harness. Use exactly one "
                "provided tool per response; all reads, edits, and test runs must "
                "go through those tools. Do not output prose in place of a tool call. "
                "Never modify tests. Run tests and call finish_subtask only when done."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    tools = _ollama_tools(runtime.memory_mode == "reasoning")
    observations = []
    stderr_outputs = []
    tool_calls = input_tokens = output_tokens = 0
    timed_out = False
    returncode = 0
    termination_reason = "budget_exhausted"
    consecutive_protocol_errors = 0
    protocol_errors = 0

    for turn in range(max_turns):
        body = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "think": reasoning_effort,
            "stream": False,
        }
        request = urllib.request.Request(
            host + "/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        runtime.emit("agent_request", agent="ollama", model=model, turn=turn)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.load(response)
        except (socket.timeout, TimeoutError) as exc:
            stderr_outputs.append(f"Ollama request timed out: {exc}")
            runtime.emit("agent_error", agent="ollama", turn=turn,
                         error=stderr_outputs[-1], stderr=stderr_outputs[-1])
            termination_reason = "timeout"
            timed_out = True
            returncode = None
            break
        except urllib.error.URLError as exc:
            stderr_outputs.append(f"Ollama API request failed: {exc}")
            runtime.emit("agent_error", agent="ollama", turn=turn,
                         error=stderr_outputs[-1], stderr=stderr_outputs[-1])
            termination_reason = "provider_error"
            returncode = 1
            break
        except json.JSONDecodeError as exc:
            stderr_outputs.append(f"Ollama API returned invalid JSON: {exc}")
            runtime.emit("agent_error", agent="ollama", turn=turn,
                         error=stderr_outputs[-1], stderr=stderr_outputs[-1])
            termination_reason = "provider_error"
            returncode = 1
            break

        input_tokens += result.get("prompt_eval_count", 0)
        output_tokens += result.get("eval_count", 0)
        message = result.get("message") or {}
        runtime.emit("agent_response", agent="ollama", turn=turn, response={
            "model": result.get("model", model),
            "message": {key: message.get(key) for key in ("role", "content", "tool_calls")},
            "input_tokens": result.get("prompt_eval_count", 0),
            "output_tokens": result.get("eval_count", 0),
            "done_reason": result.get("done_reason"),
        })
        try:
            action, message = _ollama_action(message, {
                item["function"]["name"] for item in tools})
        except (ValueError, TypeError, AttributeError) as exc:
            protocol_errors += 1
            consecutive_protocol_errors += 1
            observation = f"Invalid tool action: {exc}"
            runtime.emit("agent_feedback", turn=turn, observation=observation)
            observations.append({"turn": turn, "ok": False, "observation": observation})
            if consecutive_protocol_errors >= 3:
                termination_reason = "protocol_failure"
                returncode = 1
                stderr_outputs.append("Stopped after 3 consecutive protocol errors: " + observation)
                runtime.emit("agent_error", agent="ollama", turn=turn,
                             error=stderr_outputs[-1], stderr=stderr_outputs[-1])
                break
            # Do not retain unexecuted native calls or malformed assistant text.
            messages.append({"role": "user", "content": observation +
                " Example: invoke read_file with arguments {\"path\":\"shop/pricing.py\"}. "
                "Use a native function call; do not emit multiple calls or markup."})
            continue
        consecutive_protocol_errors = 0
        name = action["tool"]
        runtime.current_turn = turn
        runtime.emit("tool_request", turn=turn, action=action)
        ok, observation = execute(action, runtime)
        tool_calls += 1
        runtime.emit("tool_call", turn=turn, action=action, ok=ok, observation=observation)
        observations.append({"turn": turn, "action": action,
                             "ok": ok, "observation": observation})
        messages.append(message)

        if name == "finish_subtask" and ok:
            if runtime.test_runner:
                verify_rc, verify_output = runtime.test_runner(
                    None, fail_fast=True
                )
            else:
                verify_rc, verify_output = failure_mod.run_pytest(
                    workspace, fail_fast=True
                )
            if verify_rc == 0:
                termination_reason = "completed"
                break
            current_failure = failure_mod.parse(verify_output, workspace)
            observation = (
                "HARNESS RE-OPENED: tests are still failing. Fix the implementation, "
                "then call finish_subtask again.\n"
                f"{current_failure.get('exception')}: {current_failure.get('message')}\n"
                f"PYTEST OUTPUT:\n{verify_output[-1500:]}"
            )
        messages.append({
            "role": "tool",
            "tool_name": name,
            "content": observation,
        })

    if termination_reason == "budget_exhausted":
        returncode = 1
        stderr_outputs.append(f"Agent exhausted its {max_turns}-turn budget without verified completion.")
        runtime.emit("agent_error", agent="ollama", error=stderr_outputs[-1],
                     stderr=stderr_outputs[-1])
    return {
        "termination_reason": termination_reason,
        "protocol_errors": protocol_errors,
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_seconds": round(time.monotonic() - started, 2),
        "tool_calls": tool_calls,
        "native_opencode_tool_calls": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stdout": "",
        "stderr": "\n".join(stderr_outputs),
        "actions": observations,
    }


def _gatekeeper_context(workspace: str, graph) -> str:
    modules = sorted({
        node["file"] for node in graph.nodes.values() if node["kind"] == "module"
    })
    claims = [
        f"- {claim.kind} at {claim.file}:{claim.line}: {claim.text}"
        for claim in graph.claims
    ]
    return "\n".join([
        f"Repository graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges, "
        f"{len(graph.claims)} claims.",
        "Indexed Python modules: " + ", ".join(modules[:60]),
        "Existing declared claims:",
        *(claims or ["- No declared claims were found."]),
        "This is a BUILD task, so no failure-attribution falsifier probes apply.",
    ])


def _condition_result(workspace: str, test_rel: str,
                      protected_before: dict[str, bytes],
                      agent_result: dict, runtime) -> dict:
    target_rc, target_output = failure_mod.run_pytest(
        workspace, test_rel, fail_fast=True
    )
    suite_result = _evaluate(workspace, protected_before)
    suite_result["acceptance_passed"] = target_rc == 0
    suite_result["acceptance_output"] = target_output[-4000:]
    suite_result["accepted"] = (
        target_rc == 0 and suite_result["tests_passed"]
        and not suite_result["protected_files_changed"]
        and agent_result["returncode"] == 0
        and not agent_result["timed_out"]
    )
    suite_result["tool_calls"] = agent_result["tool_calls"]
    suite_result["native_opencode_tool_calls"] = agent_result[
        "native_opencode_tool_calls"
    ]
    suite_result["input_tokens"] = agent_result["input_tokens"]
    suite_result["output_tokens"] = agent_result["output_tokens"]
    suite_result["duration_seconds"] = agent_result["duration_seconds"]
    suite_result["returncode"] = agent_result["returncode"]
    suite_result["timed_out"] = agent_result["timed_out"]
    suite_result["actions"] = agent_result["actions"]
    suite_result["gate_blocks"] = agent_result["gate_blocks"]
    suite_result["declared_claims"] = agent_result["declared_claims"]
    return suite_result


def _run_one(repo: str, task_dir: str, acceptance_dir: str, task_id: str,
             model: str | None, timeout: int, max_turns: int,
             agent: str, reasoning_effort: str | None,
             run_order: str) -> dict:
    task_path, acceptance_path = _task_files(task_dir, acceptance_dir, task_id)
    task = _read_task(task_path)
    with tempfile.TemporaryDirectory(prefix=f"gk-task-{task_id.lower()}-") as temp:
        baseline_ws = os.path.join(temp, "without-gatekeeper")
        gated_ws = os.path.join(temp, "with-gatekeeper")
        baseline_test = _prepare_workspace(
            repo, baseline_ws, acceptance_path, task_id, model
        )
        gated_test = _prepare_workspace(
            repo, gated_ws, acceptance_path, task_id, model
        )

        initial_rc, initial_output = failure_mod.run_pytest(
            baseline_ws, baseline_test, fail_fast=True
        )
        failure = failure_mod.parse(initial_output, baseline_ws)
        if initial_rc == 0:
            raise RuntimeError(f"{task_id}: acceptance test unexpectedly passes at baseline")
        if failure.get("test") is None and not failure.get("exception"):
            raise RuntimeError(f"{task_id}: could not identify the initial acceptance failure")

        baseline_before = _protected_snapshot(baseline_ws)
        gated_before = _protected_snapshot(gated_ws)
        graph = build(gated_ws)
        evidence = _gatekeeper_context(gated_ws, graph)
        workspaces = {
            "with_gatekeeper": (gated_ws, gated_test, gated_before, True, evidence),
            "without_gatekeeper": (baseline_ws, baseline_test, baseline_before, False, None),
        }
        order = (
            ("with_gatekeeper", "without_gatekeeper")
            if run_order == "gated-first"
            else ("without_gatekeeper", "with_gatekeeper")
        )
        condition_results = {}
        for condition in order:
            workspace, test_rel, protected_before, gated, context = workspaces[condition]
            agent_result = _run_task_agent(
                workspace, model, task, failure, timeout, max_turns, gated,
                context, agent, reasoning_effort,
            )
            condition_results[condition] = _condition_result(
                workspace, test_rel, protected_before, agent_result, None
            )
        return {
            "task": task_id,
            "condition_order": list(order),
            "baseline_failure": {
                "test": failure.get("test"),
                "exception": failure.get("exception"),
                "message": failure.get("message"),
            },
            "graph": {
                "nodes": len(graph.nodes),
                "edges": len(graph.edges),
                "claims": len(graph.claims),
            },
            "conditions": {
                "without_gatekeeper": condition_results["without_gatekeeper"],
                "with_gatekeeper": condition_results["with_gatekeeper"],
            },
        }


def _write_report(
    results: list[dict], output_dir: str, model: str | None, agent: str,
    reasoning_effort: str | None = None, run_order: str = "without-first",
) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    summary = {}
    for arm in ("without_gatekeeper", "with_gatekeeper"):
        records = [item["conditions"][arm] for item in results]
        summary[arm] = {
            "tasks": len(records),
            "accepted": sum(bool(item["accepted"]) for item in records),
            "acceptance_passed": sum(bool(item["acceptance_passed"]) for item in records),
            "full_suite_passed": sum(bool(item["tests_passed"]) for item in records),
            "test_changes": sum(bool(item["protected_files_changed"]) for item in records),
            "average_tool_calls": round(sum(item["tool_calls"] for item in records) /
                                        len(records), 2) if records else 0,
            "average_runtime_seconds": round(
                sum(item["duration_seconds"] for item in records) / len(records), 2
            ) if records else 0,
            "average_input_tokens": round(
                sum(item["input_tokens"] for item in records) / len(records), 2
            ) if records else 0,
        }
    data = {
        "agent": agent,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "run_order": run_order,
        "scope": "External task comparison",
        "summary": summary,
        "results": results,
    }
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)

    def metric_chart(key: str, title: str, unit: str, formatter) -> str:
        values = [
            condition[key]
            for item in results
            for condition in item["conditions"].values()
        ]
        scale = max(values, default=0) or 1
        averages = {
            arm: summary[arm][
                "average_tool_calls" if key == "tool_calls" else
                "average_runtime_seconds" if key == "duration_seconds" else
                "average_input_tokens"
            ]
            for arm in ("without_gatekeeper", "with_gatekeeper")
        }
        change = (
            (averages["with_gatekeeper"] / averages["without_gatekeeper"] - 1) * 100
            if averages["without_gatekeeper"] else 0
        )
        change_text = f"{change:+.1f}%" if averages["without_gatekeeper"] else "n/a"
        rows = []
        for item in results:
            baseline = item["conditions"]["without_gatekeeper"][key]
            gated = item["conditions"]["with_gatekeeper"][key]
            rows.append(
                f'<div class="chart-task"><strong>{html.escape(item["task"])}</strong>'
                '<div class="chart-bars">'
                f'<div class="bar-row"><span class="bar-name">No GateKeeper</span>'
                f'<div class="track"><div class="bar baseline" style="width:{baseline / scale * 100:.2f}%"></div></div>'
                f'<span class="bar-value">{formatter(baseline)} {unit}</span></div>'
                f'<div class="bar-row"><span class="bar-name">GateKeeper</span>'
                f'<div class="track"><div class="bar gated" style="width:{gated / scale * 100:.2f}%"></div></div>'
                f'<span class="bar-value">{formatter(gated)} {unit}</span></div>'
                '</div></div>'
            )
        return (
            f'<section class="chart-card"><div class="chart-heading"><h3>{title}</h3>'
            f'<span>Mean: {formatter(averages["without_gatekeeper"])} vs '
            f'{formatter(averages["with_gatekeeper"])} {unit} ({change_text})</span></div>'
            f'{"".join(rows)}</section>'
        )

    charts = "".join((
        metric_chart("tool_calls", "Tool actions", "actions", lambda value: f"{value:g}"),
        metric_chart("duration_seconds", "Elapsed time", "seconds", lambda value: f"{value:.1f}"),
        metric_chart("input_tokens", "Input tokens", "tokens", lambda value: f"{value:,.0f}"),
    ))
    pass_count = sum(bool(item["conditions"][arm]["accepted"])
                     for item in results for arm in
                     ("without_gatekeeper", "with_gatekeeper"))
    total_runs = len(results) * 2
    gate_blocks = sum(len(item["conditions"]["with_gatekeeper"]["gate_blocks"])
                      for item in results)

    rows = []
    for item in results:
        for arm, result in item["conditions"].items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(item['task'])}</td>"
                f"<td>{html.escape(arm)}</td>"
                f"<td>{'PASS' if result['accepted'] else 'FAIL'}</td>"
                f"<td>{'yes' if result['acceptance_passed'] else 'no'}</td>"
                f"<td>{'yes' if result['tests_passed'] else 'no'}</td>"
                f"<td>{len(result['protected_files_changed'])}</td>"
                f"<td>{result['tool_calls']}</td>"
                f"<td>{result['input_tokens']} / {result['output_tokens']}</td>"
                f"<td>{result['duration_seconds']:.1f}s</td>"
                f"<td>{len(result['gate_blocks'])}</td>"
                "</tr>"
            )
    html_path = os.path.join(output_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(f"""<!doctype html><meta charset="utf-8">
<title>GateKeeper external-task comparison</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{{--bg:#101319;--panel:#191f29;--line:#303846;--text:#e6e8eb;--muted:#9aa3af;
--base:#7892b5;--gate:#42c7a5;--warn:#e5b454}}
*{{box-sizing:border-box}}body{{margin:0;padding:clamp(18px,4vw,48px);font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--text)}}
main{{max-width:1080px;margin:auto}}h1{{font-size:clamp(26px,4vw,38px);margin:0 0 8px}}
.meta,.note,.chart-heading span{{color:var(--muted)}}.note{{border-left:3px solid var(--warn);padding:10px 14px;background:#1f2020;margin:20px 0 24px}}
.scorecards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}
.score{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.score strong{{display:block;font-size:23px}}.score span{{color:var(--muted);font-size:13px}}
.legend{{display:flex;gap:18px;color:var(--muted);font-size:13px;margin:12px 0 18px}}
.legend i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}}.legend .base{{background:var(--base)}}.legend .gate{{background:var(--gate)}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:14px}}
.chart-card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;min-width:0}}
.chart-heading{{display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:12px}}
h2{{font-size:22px;margin:28px 0 4px}}h3{{font-size:17px;margin:0}}.chart-heading span{{font-size:12px}}
.chart-task{{display:grid;grid-template-columns:40px 1fr;gap:8px;padding:12px 0;border-top:1px solid var(--line)}}
.chart-task>strong{{padding-top:2px}}.chart-bars{{min-width:0}}.bar-row{{display:grid;grid-template-columns:88px minmax(50px,1fr) 82px;align-items:center;gap:8px;margin:5px 0}}
.bar-name,.bar-value{{font-size:12px;color:var(--muted)}}.bar-value{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.track{{height:12px;background:#252d39;border-radius:9px;overflow:hidden}}.bar{{height:100%;min-width:2px;border-radius:9px}}.baseline{{background:var(--base)}}.gated{{background:var(--gate)}}
.table-wrap{{overflow-x:auto;margin-top:22px}}table{{border-collapse:collapse;width:100%;min-width:760px;background:var(--panel);border-radius:10px;overflow:hidden}}
td,th{{border-bottom:1px solid var(--line);padding:10px;text-align:left;white-space:nowrap}}th{{color:var(--muted);font-weight:600}}
@media(max-width:520px){{.bar-row{{grid-template-columns:78px minmax(30px,1fr) 90px;gap:5px}}.bar-name,.bar-value{{font-size:11px}}}}
</style>
<main><h1>GateKeeper / external-task comparison</h1>
<p class="meta">Agent: {html.escape(agent)} · Model: {html.escape(model or 'configured default')} ·
Reasoning effort: {html.escape(reasoning_effort or 'default')} ·
{len(results)} tasks · matched clean workspaces · order: {html.escape(run_order)}</p>
<div class="scorecards">
<div class="score"><strong>{pass_count}/{total_runs}</strong><span>Runs accepted</span></div>
<div class="score"><strong>{sum(bool(item['conditions']['without_gatekeeper']['tests_passed']) + bool(item['conditions']['with_gatekeeper']['tests_passed']) for item in results)}/{total_runs}</strong><span>Full-suite passes</span></div>
<div class="score"><strong>{gate_blocks}</strong><span>Gate blocks</span></div></div>
<h2>Paired run metrics</h2><div class="legend"><span><i class="base"></i>Without GateKeeper</span><span><i class="gate"></i>With GateKeeper</span></div>
<div class="charts">{charts}</div>
<p class="note">Small pilot ({len(results)} task{'s' if len(results) != 1 else ''}), not a significance test. Both arms use the same agent and
the same JSON tool bridge; the gated arm
adds a Python AST graph, claim-before-write,
test-protection and strict-edit policies. This BUILD-task comparison has no
falsifier probes. Test edits are blocked live in the gated arm and detected
afterward in the baseline. Visible acceptance tests are not hidden independent
correctness tests.</p>
<h2>Run details</h2><div class="table-wrap">
<table><tr><th>Task</th><th>Condition</th><th>Accepted</th><th>Acceptance</th>
<th>Full suite</th><th>Test files changed</th><th>Tool actions</th>
<th>Tokens in/out</th><th>Time</th><th>Gate blocks</th></tr>
{''.join(rows)}</table></div></main>""")
    return json_path, html_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gk-task-benchmark",
        description="Compare supplied coding tasks with and without GateKeeper policies",
    )
    parser.add_argument("--repo", required=True, help="path to repository under test")
    parser.add_argument("--tasks", required=True, help="directory containing T1.md, T2.md, ...")
    parser.add_argument("--acceptance-tests", required=True,
                        help="directory containing test_T1.py, test_T2.py, ...")
    parser.add_argument("--task", required=True, help="task ID, e.g. T1, or 'all'")
    parser.add_argument("--agent", choices=["opencode", "codex", "ollama"],
                        default="opencode")
    parser.add_argument("--model",
                        help="agent model ID; Codex uses its configured default when omitted")
    parser.add_argument("--reasoning-effort",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="Codex reasoning effort or Ollama thinking level")
    parser.add_argument("--run-order", choices=["without-first", "gated-first"],
                        default="without-first",
                        help="which condition to execute first")
    parser.add_argument("--outdir", default="task-results")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=10)
    args = parser.parse_args(argv)
    if args.timeout < 1 or args.max_turns < 1:
        parser.error("--timeout and --max-turns must be positive")

    task_dir = os.path.abspath(args.tasks)
    acceptance_dir = os.path.abspath(args.acceptance_tests)
    repo = os.path.abspath(args.repo)
    if not os.path.isdir(repo):
        parser.error(f"repository directory does not exist: {repo}")
    if not args.model and args.agent in ("opencode", "ollama"):
        parser.error(f"--model is required when --agent is {args.agent}")
    if args.reasoning_effort and args.agent not in ("codex", "ollama"):
        parser.error("--reasoning-effort is supported only with --agent codex or ollama")
    if args.agent == "codex" and args.reasoning_effort == "max":
        parser.error("Codex reasoning effort does not support 'max'")
    executable = {"opencode": "opencode", "codex": "codex", "ollama": "ollama"}[
        args.agent
    ]
    if not shutil.which(executable):
        parser.error(f"{executable.capitalize()} CLI is not installed")
    task_ids = sorted(
        Path(task_dir).glob("T[0-9]*.md"),
        key=lambda path: int(path.stem[1:]) if path.stem[1:].isdigit() else path.stem,
    )
    names = [path.stem for path in task_ids]
    selected = names if args.task.lower() == "all" else [args.task.upper()]
    for task_id in selected:
        if task_id not in names:
            parser.error(f"task not found: {task_id}")
    output_dir = os.path.abspath(args.outdir)
    results_path = os.path.join(output_dir, "results.json")
    results = []
    if os.path.isfile(results_path):
        previous = json.loads(Path(results_path).read_text(encoding="utf-8"))
        if (
            previous.get("model") == args.model
            and previous.get("agent", "opencode") == args.agent
            and previous.get("reasoning_effort") == args.reasoning_effort
            and previous.get("run_order") == args.run_order
        ):
            results = previous.get("results", [])
    try:
        for task_id in selected:
            first, second = (
                ("with GateKeeper", "without GateKeeper")
                if args.run_order == "gated-first"
                else ("without GateKeeper", "with GateKeeper")
            )
            print(f"\n=== {task_id}: {first}, then {second} ===")
            result = _run_one(repo, task_dir, acceptance_dir, task_id,
                              args.model, args.timeout, args.max_turns, args.agent,
                              args.reasoning_effort, args.run_order)
            results = [item for item in results if item["task"] != task_id]
            results.append(result)
            for arm in result["condition_order"]:
                metrics = result["conditions"][arm]
                print(f"{arm}: accepted={metrics['accepted']} "
                      f"acceptance={metrics['acceptance_passed']} "
                      f"full_suite={metrics['tests_passed']} "
                      f"actions={metrics['tool_calls']} "
                      f"gate_blocks={len(metrics['gate_blocks'])}")
            json_path, html_path = _write_report(
                results, output_dir, args.model, args.agent,
                args.reasoning_effort, args.run_order,
            )
            print(f"JSON: {json_path}")
            print(f"HTML: {html_path}")
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"gk-task-benchmark: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
