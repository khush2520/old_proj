"""The agent's tool surface. Eight tools. No way to self-certify."""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Callable

from . import failure as failure_mod
from .gate import Blocked, Gate

MAX_READ_LINES = 200
MAX_SEARCH_HITS = 40


@dataclass
class Runtime:
    ws: str
    gate: Gate
    state: str = "FIX"
    probes: list = field(default_factory=list)
    declared: list = field(default_factory=list)
    log: object = None

    memory: object = None
    memory_mode: str | None = None
    context_budget: int = 8000
    test_runner: Callable[[str | None, bool], tuple[int, str]] | None = None
    current_turn: int | None = None
    context_query: str | None = None
    agent_log: object = None

    def __post_init__(self):
        self.memory_mode = self.memory_mode or os.environ.get("GATEKEEPER_MEMORY", "off")
        if self.memory_mode not in ("off", "code", "reasoning"):
            raise ValueError("GATEKEEPER_MEMORY must be off, code, or reasoning")
        if self.memory is None and self.memory_mode != "off":
            from .graph import build
            self.memory = build(self.ws, os.path.join(self.ws, ".gatekeeper", "graph.db"))

        if self.memory:
            for result in self.probes:
                self.memory.event("probe", **result)

    def context(self, task):
        if self.memory is None:
            return ""
        from .context import retrieve
        task = self.context_query if self.context_query is not None else task
        self.memory.sync()
        self.memory.event("task", text=task)
        text, metrics = retrieve(self.memory, task, self.context_budget,
                                 self.memory_mode == "reasoning")
        self.emit("context", **metrics)
        self.memory.event("context", **metrics)
        return "\n\n" + text + ("\n\n" + MEMORY_DOC if self.memory_mode == "reasoning" else "")

    def edited(self, path: str | None = None, tool: str | None = None):
        self.emit("file_update", path=path, tool=tool, turn=self.current_turn)
        if self.memory:
            changed = self.memory.sync()
            self.emit("graph_update", changed=changed, path=path, tool=tool,
                      turn=self.current_turn)

    def verification(self, passed, selector=None, *, test_results=(), **details):
        if self.memory:
            self.memory.record_verification(passed, selector, test_results=test_results, **details)

    def checkpoint(self, args):
        if self.memory and self.memory_mode == "reasoning":
            current = [r for r in self.memory.records() if r["session"] == self.memory.session]
            if not current and args.get("summary"):
                self.memory.record(args["summary"], "summary", args.get("refs", []))

    def emit(self, kind: str, **kw):
        if self.log:
            self.log(kind, **kw)


def _safe(ws: str, rel: str) -> str:
    if not isinstance(rel, str) or not rel:
        raise ValueError("path must be a nonempty filename string")
    if any(char in rel for char in ("\n", "\r", "\x00")):
        raise ValueError(
            "path must contain only a single-line filename, not file contents. "
            'For write_file, use separate fields: {"path":"shop/catalog.py","content":"<code>"}'
        )
    path = os.path.abspath(os.path.join(ws, rel))
    if not path.startswith(os.path.abspath(ws) + os.sep):
        raise Blocked(f"path escapes the workspace: {rel}")
    return path


def _read(path: str, start_line=1, end_line=None) -> str:
    if type(start_line) is not int or start_line < 1:
        raise ValueError("start_line must be a positive integer")
    if end_line is not None and (type(end_line) is not int or end_line < start_line):
        raise ValueError("end_line must be an integer at or after start_line")
    lines = open(path, encoding="utf-8").read().splitlines()
    stop = min(end_line or len(lines), start_line - 1 + MAX_READ_LINES, len(lines))
    out = [f"{i + 1:4d}  {lines[i]}" for i in range(start_line - 1, stop)]
    if stop < min(end_line or len(lines), len(lines)):
        out.append(f"... (continue with start_line={stop + 1})")
    return "\n".join(out) or "no lines in this range"


def _read_symbol(ws, rel, name):
    path = _safe(ws, rel)
    tree = ast.parse(open(path, encoding="utf-8").read())
    definitions = []
    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = prefix + child.name
                definitions.append((qual, child))
                visit(child, qual + ".")
            else:
                visit(child, prefix)
    visit(tree)
    matches = [(q,n) for q,n in definitions if q == name]
    if not matches:
        matches = [(q,n) for q,n in definitions if q.endswith("."+name)]
    if len(matches) != 1:
        raise ValueError("symbol not found or ambiguous; use the full qualified name")
    qual, node = matches[0]
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return f"{rel}::{qual} (lines {start}-{node.end_lineno})\n" + _read(path, start, node.end_lineno)


def _search(ws: str, pattern: str) -> str:
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))
    hits = []
    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))]
        for name in sorted(filenames):
            if not name.endswith((".py", ".md", ".toml")):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, ws)
            for i, line in enumerate(open(path, encoding="utf-8", errors="ignore"), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{i}: {line.rstrip()}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return "\n".join(hits) + "\n... (truncated)"
    return "\n".join(hits) or "no matches"


def _iter_defs(node, prefix=""):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, child
            yield from _iter_defs(child, prefix + child.name + ".")
        elif isinstance(child, ast.ClassDef):
            yield from _iter_defs(child, prefix + child.name + ".")
        else:
            yield from _iter_defs(child, prefix)


def _replace_function(ws: str, rel: str, name: str, source: str) -> str:
    """Replace one function by name, preserving indentation and decorators.

    Small models cannot reproduce exact whitespace, so exact-match editing fails
    for reasons that have nothing to do with whether they understand the fix.
    The harness owns mechanics; the model owns intent.
    """
    path = _safe(ws, rel)
    text = open(path, encoding="utf-8").read()
    tree = ast.parse(text)

    source = re.sub(r"^```(?:python)?\s*|\s*```$", "", source.strip(), flags=re.S)
    if not source.strip():
        raise ValueError("replace_function requires 'source'")

    defs = [(q, n) for q, n in _iter_defs(tree) if q == name]
    if not defs:
        defs = [(q, n) for q, n in _iter_defs(tree)
                if q.split(".")[-1] == name.split(".")[-1]]
    if not defs:
        names = ", ".join(q for q, _ in _iter_defs(tree)) or "(none)"
        raise ValueError(f"no function '{name}' in {rel}. Available: {names}")
    if len(defs) > 1:
        raise ValueError(f"ambiguous '{name}': {', '.join(q for q, _ in defs)}")

    qual, node = defs[0]
    import textwrap
    try:
        probe_tree = ast.parse(textwrap.dedent(source))
    except SyntaxError as exc:
        raise ValueError(f"replacement is not valid Python: {exc.msg} at line {exc.lineno}")
    body_nodes = [n for n in probe_tree.body
                  if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None),
                                                                 ast.Constant))]
    if len(body_nodes) != 1 or not isinstance(body_nodes[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("source must be exactly one function definition "
                         f"(got {type(body_nodes[0]).__name__ if body_nodes else 'nothing'})")
    if body_nodes[0].name != getattr(node, "name", ""):
        raise ValueError(
            f"source defines '{body_nodes[0].name}' but the target is "
            f"'{getattr(node, 'name', qual)}'. Keep the same name.")

    lines = text.splitlines()
    start, end = node.lineno - 1, node.end_lineno
    indent = re.match(r"\s*", lines[start]).group(0)
    body = [indent + ln if ln.strip() else "" for ln in source.splitlines()]
    new_text = "\n".join(lines[:start] + body + lines[end:]) + "\n"

    try:
        ast.parse(new_text)
    except SyntaxError as exc:
        raise ValueError(f"replacement is not valid Python: {exc.msg} at line {exc.lineno}")

    open(path, "w", encoding="utf-8").write(new_text)
    return qual


def execute(action: dict, rt: Runtime) -> tuple[bool, str]:
    """Returns (ok, observation_text). A gate rejection is (False, reason)."""
    if not isinstance(action, dict):
        return False, "invalid tool call: expected a JSON object"
    name = action.get("tool") or action.get("name") or ""
    args = action.get("args") or action.get("arguments") or {}
    if not isinstance(args, dict):
        return False, "invalid tool arguments: expected a JSON object"

    try:
        if name in ("read_file", "read_symbol", "write_file", "edit_file", "replace_function"):
            _safe(rt.ws, args.get("path"))
            for field in ("name", "source", "content", "old", "new"):
                if field in args and not isinstance(args[field], str):
                    return False, f"invalid tool arguments: {field} must be a string"
        if name == "write_file" and "content" not in args:
            return False, 'write_file requires a separate content field: {"path":"<file>","content":"<code>"}'
        if name == "edit_file" and "new" not in args:
            return False, "edit_file requires a new field (use an empty string to delete text)"
        if name in ("read_file", "read_symbol"):
            try:
                if name == "read_symbol":
                    return True, _read_symbol(rt.ws, args["path"], args.get("name", ""))
                return True, _read(_safe(rt.ws, args["path"]), args.get("start_line", 1), args.get("end_line"))
            except (ValueError, SyntaxError) as exc:
                return False, str(exc)

        if name == "search":
            return True, _search(rt.ws, args.get("pattern", ""))

        if name in ("write_file", "edit_file", "replace_function"):
            rel = args.get("path", "")
            rt.gate.check_write(rel, rt.state, len(rt.declared))
            path = _safe(rt.ws, rel)
            if name == "write_file":
                if rt.gate.strict_edits and os.path.exists(path):
                    raise Blocked(
                        f"{rel} already exists and whole-file rewrites are refused",
                        "Use replace_function with the exact function name. "
                        "Do not regenerate the file.",
                    )
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                open(path, "w", encoding="utf-8").write(args.get("content", ""))
                rt.edited(rel, name)
                return True, f"wrote {rel} ({len(args.get('content', ''))} bytes)"
            if name == "replace_function":
                try:
                    qual = _replace_function(rt.ws, rel, args.get("name", ""),
                                             args.get("source", ""))
                except (ValueError, SyntaxError) as exc:
                    return False, str(exc)
                rt.edited(rel, name)
                return True, f"replaced {qual} in {rel}"
            old, new = args.get("old", ""), args.get("new", "")
            if not old:
                return False, "edit_file requires 'old'"
            text = open(path, encoding="utf-8").read()
            count = text.count(old)
            if count == 0:
                return False, f"'old' not found in {rel}"
            if count > 1:
                return False, f"'old' appears {count} times in {rel}; make it unique"
            open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
            rt.edited(rel, name)
            return True, f"edited {rel} (1 replacement)"

        if name == "run_tests":
            test_results = []
            if rt.test_runner:
                rc, out = rt.test_runner(args.get("selector"), fail_fast=False)
            else:
                options = {"test_results": test_results} if rt.memory else {}
                rc, out = failure_mod.run_pytest(rt.ws, args.get("selector"), **options)
            rt.verification(rc == 0, args.get("selector"), test_results=test_results,
                            source="agent_test_tool")
            summary = "PASS" if rc == 0 else "FAIL"
            return True, f"{summary}\n" + out[-1500:]

        if name == "record_decision":
            if rt.memory and rt.memory_mode == "reasoning":
                rid = rt.memory.record(args.get("text", ""), "decision", args.get("refs", []))
                return True, f"decision recorded: {rid} (PROPOSED)"
            return True, "persistent reasoning disabled"

        if name == "declare_claim":
            if rt.memory and rt.memory_mode == "reasoning":
                rt.memory.record(args.get("text", ""), args.get("kind", "assumes"),
                                 [args.get("anchor", "")] + args.get("refs", []),
                                 falsifier=args.get("falsifier"))
            rt.declared.append({
                "text": args.get("text", ""),
                "kind": args.get("kind", "assumes"),
                "anchor": args.get("anchor", ""),
                "falsifier": args.get("falsifier"),
            })
            return True, f"claim recorded: {args.get('text', '')}"

        if name == "finish_subtask":
            rt.checkpoint(args)
            return True, args.get("summary", "subtask finished")

        return False, f"unknown tool '{name}'"

    except Blocked as b:
        rt.gate.record(args.get("path", name), rt.state, b.reason)
        rt.emit("gate_block", tool=name, path=args.get("path", ""), reason=b.reason)
        return False, f"BLOCKED BY HARNESS: {b.reason}. {b.hint}"
    except FileNotFoundError as exc:
        return False, f"file not found: {args.get('path') or exc.filename or ''}"
    except IsADirectoryError as exc:
        return False, (
            "expected a file, got a directory: "
            f"{args.get('path') or exc.filename or ''}"
        )
    except (ValueError, TypeError, KeyError) as exc:
        return False, f"invalid tool arguments: {exc}"
    except OSError as exc:
        return False, f"file operation failed: {exc.strerror or str(exc)}. Check the path and tool arguments."


TOOL_DOC = """Available tools (reply with ONE JSON object per turn):

  {"tool":"read_file","args":{"path":"<relative path>","start_line":1,"end_line":200}}
  {"tool":"read_symbol","args":{"path":"<file>","name":"<function or Class.method>"}}
  {"tool":"search","args":{"pattern":"<regex>"}}
  {"tool":"replace_function","args":{"path":"<file>","name":"<func or Class.method>","source":"<full def ... including the def line>"}}
  {"tool":"edit_file","args":{"path":"<path>","old":"<exact text>","new":"<replacement>"}}
  {"tool":"write_file","args":{"path":"<NEW file only>","content":"<full file>"}}
  {"tool":"run_tests","args":{"selector":"<optional test path>"}}
  {"tool":"declare_claim","args":{"text":"<assumption>","kind":"assumes|contract|invariant","anchor":"<symbol>","falsifier":"<name or null>"}}
  {"tool":"finish_subtask","args":{"summary":"<what changed and why>"}}

PREFER replace_function for any change to an existing file. You write the whole
function body; the harness handles indentation and refuses invalid Python.
write_file is only for files that do not exist yet.

Rules enforced by the harness, not by you:
  - tests/ is read-only; editing a test is rejected.
  - existing files cannot be rewritten wholesale; use replace_function.
Replies must be a single JSON object and nothing else."""


MEMORY_DOC = """Persistent reasoning is enabled. Reasoning remains proposed until evidence supports it.
Optional tool:
  {"tool":"record_decision","args":{"text":"<decision and why>","refs":["<file or file::symbol>"]}}
Use validated file/symbol references in declare_claim's anchor (or optional refs).
At meaningful completion, if important reasoning has not already been recorded,
use finish_subtask's summary for a short reasoning checkpoint: what changed, why,
assumptions, and verification limits. Include optional refs with code entities.
"""
