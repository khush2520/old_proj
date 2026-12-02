"""The harness: state machine, gates, probe, and a replayable trace.

States:  PREPARE -> OBSERVE -> ATTRIBUTE -> PROBE -> FIX -> VERIFY -> CLOSE
The model only ever acts inside FIX. Everything else is deterministic code.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass

from . import failure as failure_mod
from .falsifiers import FALSIFIERS, describe
from .context import task_query
from .gate import Blocked, Gate
from .graph import Claim, build
from .llm import build_provider
from .probe import probe
from .rank import rank
from .scenarios import BUILD_SCENARIOS, SCENARIOS
from .tools import Runtime, TOOL_DOC, execute
from .trace import Trace

SYSTEM = """You are the coding agent inside GateKeeper, a reasoning harness.

You do not control the loop. The harness has already:
  1. indexed the repository into a graph of symbols and declared claims,
  2. run the tests and captured one failure signature,
  3. ranked the claims that could explain it,
  4. executed each claim's falsifier on a clean copy to test causality.

You get the evidence. Propose the smallest implementation change that makes the
failing test pass. You may not edit tests: the harness rejects it.
"""


@dataclass
class Config:
    root: str = "."
    provider: str = "scripted"
    model: str | None = None
    workdir: str = ".work"
    outdir: str = "traces"
    max_turns: int = 12
    no_probe: bool = False
    no_gates: bool = False
    allow_open_claims: bool = False
    quiet: bool = False
    memory: str = "off"
    context_budget: int = 8000


def _copy(src: str, dst: str):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "*.pyc", ".pytest_cache", ".git", ".gatekeeper"))


def _apply(root: str, patches):
    for rel, old, new in patches:
        path = os.path.join(root, rel)
        text = open(path, encoding="utf-8").read()
        if old not in text:
            raise RuntimeError(f"scenario patch does not apply to {rel}")
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))


def _age(root: str, recent) -> None:
    """Simulate history: `recent` files were touched today, the rest a month ago.

    Recency is a real ranking signal, and a real red herring. The demo needs
    both: the freshest file is not always the cause.
    """
    import time
    now = time.time()
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            ts = now if rel in recent else now - 30 * 86400
            os.utime(path, (ts, ts))



def _enclosing_function(path: str, needle: str) -> str | None:
    """Which function actually contains this patch hunk?

    The claim is declared on the *victim* (orders.py), but the violation is
    applied to the *caller* (service.py). Pointing the model at the claim anchor
    sends a small model to the wrong file, so the fix site comes from the diff.
    """
    import ast
    from .tools import _iter_defs
    try:
        text = open(path, encoding="utf-8").read()
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return None
    idx = text.find(needle)
    if idx < 0:
        return None
    line = text[:idx].count("\n") + 1
    best = None
    for qual, node in _iter_defs(tree):
        end = getattr(node, "end_lineno", node.lineno)
        if node.lineno <= line <= end:
            span = end - node.lineno
            if best is None or span < best[0]:
                best = (span, qual)
    return best[1] if best else None


def _function_source(path: str, qual: str) -> str | None:
    import ast
    from .tools import _iter_defs
    try:
        text = open(path, encoding="utf-8").read()
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return None
    for name, node in _iter_defs(tree):
        if name == qual:
            end = getattr(node, "end_lineno", node.lineno)
            return "\n".join(text.splitlines()[node.lineno - 1:end])
    return None


def _fix_sites(ws: str, falsifier: str | None) -> list[tuple[str, str | None]]:
    """(relative path, qualified function) for each hunk of the violation."""
    out = []
    for rel, old, new in FALSIFIERS.get(falsifier or "", []):
        path = os.path.join(ws, rel)
        fn = _enclosing_function(path, new) or _enclosing_function(path, old)
        out.append((rel, fn))
    return out


def _evidence(scenario: dict, failure: dict, candidates: list[dict],
              probes: list[dict], ws: str = "") -> str:
    lines = [f"TASK: {scenario['story']}", ""]
    lines.append(f"FAILING TEST: {failure.get('test')}")
    lines.append(f"ERROR: {failure.get('exception')}: {failure.get('message')}")
    lines.append("FRAMES: " + " <- ".join(
        f"{f}:{n} ({fn})" for f, n, fn in failure.get("frames", [])))
    lines += ["", "RANKED CLAIMS (score, then features):"]
    by_id = {p["claim_id"]: p for p in probes}
    for i, c in enumerate(candidates, 1):
        lines.append(f"{i}. [{c['score']:.3f}] {c['file']}:{c['line']} "
                     f"({c['kind']}) \"{c['text']}\"")
        lines.append(f"     features: {c['features']}  hops={c['hops']}")
        p = by_id.get(c["claim_id"])
        if p:
            lines.append(f"     probe: {p['status']} -- {p['detail']}")
    confirmed = next((p for p in probes if p["reproduced"]), None)
    if confirmed:
        lines += ["", f"CONFIRMED CAUSE: \"{confirmed['claim']}\"",
                  f"Its falsifier ({confirmed['falsifier']}) was applied to a clean",
                  "copy and reproduced this exact failure. The diff it applied:"]
        for rel, old, new in FALSIFIERS.get(confirmed["falsifier"], []):
            lines.append(f"  {rel}:")
            lines.append("  - " + old.replace("\n", "\n  - "))
            lines.append("  + " + new.replace("\n", "\n  + "))
        lines.append("")
        lines.append("The violation is now IN the working tree. Invert it: this is the "
                     "repair the harness expects.")
        sites = _fix_sites(ws, confirmed["falsifier"])
        if sites:
            lines.append("FIX SITE (the hunk above lives here, not on the claim anchor):")
            for rel, fn in sites:
                lines.append(f"  {rel}::{fn}" if fn else f"  {rel}")
            for rel, old, new in FALSIFIERS.get(confirmed["falsifier"], []):
                lines.append("")
                lines.append(f"REQUIRED EDIT in {rel}: replace the '-' lines with the '+' lines")
                lines.append("  - " + new.replace("\n", "\n  - "))
                lines.append("  + " + old.replace("\n", "\n  + "))
            lines.append("")
            lines.append("Rewrite ONLY that function. Keep every other line identical, "
                         "including the def signature and the @claim comment.")
            for rel, fn in sites:
                if fn:
                    src = _function_source(os.path.join(ws, rel), fn)
                    if src:
                        lines += ["", f"CURRENT SOURCE of {rel}::{fn}:", src]
    lines += ["", "Apply exactly that edit. Do not redesign the code.",
              "Reply with one JSON tool call. Use replace_function on the fix site:",
              '{"tool":"replace_function","args":{"path":"<file>","name":"<func>","source":"<complete def ...>"}}']
    return "\n".join(lines)


def run(scenario_name: str, cfg: Config) -> dict:
    t0 = time.time()
    scenario = SCENARIOS[scenario_name]
    root = os.path.abspath(cfg.root)
    demo = os.path.join(root, "demoapp")
    session = os.path.join(root, cfg.workdir, f"p{os.getpid()}")
    clean = os.path.join(session, "_clean")
    ws = os.path.join(session, scenario_name)

    _copy(demo, clean)
    _copy(demo, ws)
    _apply(ws, scenario["bug"])
    recent = scenario.get("recent", [])
    _age(ws, recent)
    _age(clean, [])

    trace = Trace(os.path.join(root, cfg.outdir, f"{scenario_name}.jsonl"))
    log = (lambda *a, **k: None) if cfg.quiet else _console_log

    trace.log("start", scenario=scenario_name, story=scenario["story"],
              provider=cfg.provider, model=cfg.model)

    # OBSERVE -------------------------------------------------------------
    mode = os.environ.get("GATEKEEPER_MEMORY", cfg.memory)
    memory_db = os.path.join(root, ".gatekeeper", "build" if scenario_name in BUILD_SCENARIOS else "debug",
                             "plain" if cfg.no_gates else "gated", scenario_name, "graph.db")
    graph = build(ws, memory_db) if mode != "off" else build(ws)
    trace.log("graph", nodes=len(graph.nodes), edges=len(graph.edges),
              claims=[{"id": c.id, "text": c.text, "kind": c.kind,
                       "falsifier": c.falsifier, "status": c.status,
                       "anchor": c.anchor} for c in graph.claims])
    log("graph", f"{len(graph.nodes)} nodes, {len(graph.edges)} edges, "
                 f"{len(graph.claims)} declared claims")

    rc, out = failure_mod.run_pytest(ws, fail_fast=True)
    failure = failure_mod.parse(out, ws)
    if mode != "off":
        graph.event("failure", passed=rc == 0, details=failure)
    trace.log("failure", **{k: failure[k] for k in
                            ("test", "exception", "message", "frames", "signature")})
    log("failure", f"{failure.get('exception')}: {failure.get('message')}")
    if rc == 0:
        if mode != "off":
            graph.event("verification", passed=True, source="initial_suite")
            graph.event("verdict", status="no_failure")
            graph.close()
        trace.save()
        return {"scenario": scenario_name, "status": "no_failure", "trace": trace}

    # ATTRIBUTE -----------------------------------------------------------
    candidates = rank(graph.claims, graph, failure)
    trace.log("rank", candidates=candidates)
    log("rank", "candidate causes:")
    for i, c in enumerate(candidates, 1):
        log("rank", f"  {i}. [{c['score']:.3f}] {c['file']}:{c['line']}  "
                    f"\"{c['text']}\"  ({', '.join(c['reasons'])})")

    # PROBE ---------------------------------------------------------------
    probes = []
    if not cfg.no_probe:
        for c in candidates[:3]:
            result = probe(clean, c, failure)
            probes.append(result)
            trace.log("probe", **result)
            mark = {"reproduced": "REPRODUCED", "not_reproduced": "no",
                    "invalid": "invalid", "skipped": "skipped"}[result["status"]]
            log("probe", f"  probe [{mark}] {result['claim']} "
                         f"({result['falsifier'] or 'no falsifier'}) -- {result['detail']}")
    confirmed = next((p for p in probes if p["reproduced"]), None)
    confirmed_id = confirmed["claim_id"] if confirmed else None

    # FIX -----------------------------------------------------------------
    gate = Gate(protect_tests=not cfg.no_gates, allow_open_claims=cfg.allow_open_claims,
                strict_edits=not cfg.no_gates)
    rt = Runtime(ws=ws, gate=gate, state="FIX", probes=probes,
                 declared=[], log=lambda kind, **kw: trace.log(kind, **kw),
                 memory=graph if mode != "off" else None, memory_mode=mode, context_budget=cfg.context_budget,
                 context_query=task_query(scenario['story'], failure))

    script = scenario.get("script", []) if cfg.provider == "scripted" else None
    provider = build_provider(cfg.provider, script=script, model=cfg.model)

    messages = [
        {"role": "system", "content": SYSTEM + "\n" + TOOL_DOC},
        {"role": "user", "content": _evidence(scenario, failure, candidates, probes, ws)},
    ]

    messages[1]["content"] += rt.context(scenario["story"])

    turn = -1
    for turn in range(cfg.max_turns):
        try:
            action = provider.step(messages)
        except Exception as exc:  # model errors must never kill the harness
            trace.log("model_error", error=str(exc))
            log("tool", f"!! model unavailable: {exc}")
            break
        ok, observation = execute(action, rt)
        trace.log("tool_call", turn=turn, action=action, ok=ok,
                  observation=observation[:3000])
        log("tool", f"{'ok ' if ok else '!! '}{action.get('tool')} "
                    f"{json.dumps(action.get('args', {}))[:90]}")
        if not ok:
            log("tool", f"     {observation.splitlines()[0][:160]}")
        messages.append({"role": "assistant", "content": json.dumps(action)})
        messages.append({"role": "user", "content": observation})
        if (action.get("tool") or action.get("name")) == "finish_subtask":
            rc_now, out_now = failure_mod.run_pytest(ws, fail_fast=True)
            if rc_now == 0:
                break
            now = failure_mod.parse(out_now, ws)
            reopen = (
                "HARNESS RE-OPENED: the suite is still red, so the subtask is not done.\n"
                f"{now.get('exception')}: {now.get('message')}\n"
                f"failing test: {now.get('test')}\n"
                "Your change did not restore the claim. Re-read the CURRENT SOURCE, "
                "apply the REQUIRED EDIT exactly, and call replace_function again."
            )
            trace.log("reopen", turn=turn, test=now.get("test"),
                      exception=now.get("exception"), message=now.get("message"))
            log("tool", f"!! harness re-opened: {now.get('exception')}: "
                        f"{now.get('message')}")
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": reopen})
            continue

    # VERIFY --------------------------------------------------------------
    test_results = []
    options = {"test_results": test_results} if rt.memory else {}
    rc2, out2 = failure_mod.run_pytest(ws, **options)
    after = failure_mod.parse(out2, ws)
    rt.verification(rc2 == 0, test_results=test_results,
                    source="independent_final_suite", output=out2[-4000:])
    trace.log("verify", passed=rc2 == 0, exception=after.get("exception"),
              test=after.get("test"))

    if rc2 == 0 and confirmed_id:
        for c in graph.claims:
            if c.id == confirmed_id:
                c.status = "verified"
                trace.log("claim_status", claim_id=c.id, status="verified")

    # CLOSE ---------------------------------------------------------------
    closed, gap = True, ""
    try:
        gate.check_done(confirmed_id, graph.claims)
    except Blocked as b:
        closed, gap = False, b.reason
        trace.log("gate_block", path="DONE", state="CLOSE", reason=b.reason)

    open_claims = [c.id for c in graph.claims if c.status != "verified"]
    result = {
        "scenario": scenario_name,
        "status": "closed" if (closed and rc2 == 0) else "open",
        "failure": {k: failure[k] for k in ("test", "exception", "message")},
        "confirmed_claim": next((p["claim"] for p in probes if p["reproduced"]), None),
        "verified": rc2 == 0,
        "open_claims": open_claims,
        "gate_blocks": gate.blocks,
        "gap": gap,
        "candidates": candidates,
        "probes": probes,
        "turns": turn + 1,
        "seconds": round(time.time() - t0, 1),
        "trace": trace,
        "workspace": ws,
        "final_output": out2[-1200:],
    }
    trace.log("result", status=result["status"], verified=rc2 == 0,
              seconds=result["seconds"], gate_blocks=len(gate.blocks),
              open_claims=len(open_claims))
    if rt.memory:
        rt.memory.event("verdict", status=result["status"], verified=rc2 == 0)
        rt.memory.close()
    trace.save()
    return result


def _console_log(kind: str, msg: str):
    label = {"graph": "graph", "failure": "fail", "rank": "rank",
             "probe": "probe", "tool": "tool", "verify": "verify"}.get(kind, kind)
    print(f"[{label:>6}] {msg}")


def _imported_sources(ws: str, specs: dict[str, str]) -> list[tuple[str, str]]:
    """Return existing workspace modules imported by the generated specs."""
    import ast

    workspace = os.path.realpath(ws)
    modules = set()
    for source in specs.values():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module)

    sources = []
    for module in sorted(modules):
        relative = module.replace(".", os.sep)
        candidates = [
            (relative + ".py", os.path.join(ws, relative + ".py")),
            (os.path.join(relative, "__init__.py"),
             os.path.join(ws, relative, "__init__.py")),
        ]
        for rel, path in candidates:
            resolved = os.path.realpath(path)
            if (os.path.commonpath((workspace, resolved)) == workspace
                    and os.path.isfile(resolved)):
                with open(resolved, encoding="utf-8") as fh:
                    sources.append((rel.replace(os.sep, "/"), fh.read()))
                break
    return sources


BUILD_SYSTEM = """You are the coding agent inside GateKeeper, a reasoning harness.

The harness has already written the failing spec. It owns the loop and enforces
two rules you cannot bypass:
  - you must declare_claim before your first write (no unverified edits),
  - tests/ is read-only (the spec is not yours to weaken).

The spec is the contract. Define exactly the interface it imports, at module
level, with the same names and the same signature. Do not wrap it in a class.
Use the supplied source for imported project modules; do not guess their data
structures or replace their classes.
"""


def run_build(scenario_name: str, cfg: Config) -> dict:
    """The other half of the harness: spec -> declare -> implement -> verify."""
    scenario = BUILD_SCENARIOS[scenario_name]
    root = os.path.abspath(cfg.root)
    demo = os.path.join(root, "demoapp")
    session = os.path.join(root, cfg.workdir, f"p{os.getpid()}")
    ws = os.path.join(session, f"build-{scenario_name}")

    _copy(demo, ws)
    for rel, content in scenario["spec"].items():
        path = os.path.join(ws, rel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        open(path, "w", encoding="utf-8").write(content)
    _age(ws, [])

    trace = Trace(os.path.join(root, cfg.outdir, f"build-{scenario_name}.jsonl"))
    log = (lambda *a, **k: None) if cfg.quiet else _console_log
    trace.log("start", mode="build", scenario=scenario_name,
              story=scenario["story"], provider=cfg.provider)

    mode = os.environ.get("GATEKEEPER_MEMORY", cfg.memory)
    memory_db = os.path.join(root, ".gatekeeper", "build" if scenario_name in BUILD_SCENARIOS else "debug",
                             "plain" if cfg.no_gates else "gated", scenario_name, "graph.db")
    graph = build(ws, memory_db) if mode != "off" else build(ws)
    rc, out = failure_mod.run_pytest(ws, fail_fast=True)
    failure = failure_mod.parse(out, ws)
    if mode != "off":
        graph.event("failure", passed=rc == 0, details=failure)
    trace.log("failure", **{k: failure[k] for k in
                            ("test", "exception", "message", "frames", "signature")})
    log("failure", f"{failure.get('exception')}: {failure.get('message')}")

    gate = Gate(protect_tests=not cfg.no_gates, allow_open_claims=True,
                enforce_claims=not cfg.no_gates, strict_edits=not cfg.no_gates)
    rt = Runtime(ws=ws, gate=gate, state="BUILD", declared=[],
                 log=lambda kind, **kw: trace.log(kind, **kw),
                 memory=graph if mode != "off" else None, memory_mode=mode, context_budget=cfg.context_budget,
                 context_query=task_query(scenario['story'], failure))
    provider = build_provider(cfg.provider, script=scenario.get("script")
                              if cfg.provider == "scripted" else None,
                              model=cfg.model)
    imported_sources = _imported_sources(ws, scenario["spec"])

    messages = [
        {"role": "system", "content": BUILD_SYSTEM + "\n" + TOOL_DOC},
        {"role": "user", "content": (
            f"TASK: {scenario['story']}\n\n"
            f"The harness wrote this failing spec:\n"
            + "\n\n".join(f"--- {rel} ---\n{c}" for rel, c in scenario["spec"].items())
            + (f"\n\nINTERFACE REQUIRED BY THE SPEC:\n{scenario['interface']}"
               if scenario.get("interface") else "")
            + ("\n\nEXISTING SOURCE IMPORTED BY THE SPEC:\n"
               + "\n\n".join(f"--- {rel} ---\n{source}"
                            for rel, source in imported_sources)
               if imported_sources else "")
            + f"\n\nFailure: {failure.get('exception')}: {failure.get('message')}\n"
            + "Implement the feature. Declare the claim it relies on first."
        )},
    ]

    messages[1]["content"] += rt.context(scenario["story"])

    turn = -1
    for turn in range(cfg.max_turns):
        try:
            action = provider.step(messages)
        except Exception as exc:
            trace.log("model_error", error=str(exc))
            log("tool", f"!! model unavailable: {exc}")
            break
        ok, observation = execute(action, rt)
        trace.log("tool_call", turn=turn, action=action, ok=ok,
                  observation=observation[:3000])
        log("tool", f"{'ok ' if ok else '!! '}{action.get('tool')} "
                    f"{json.dumps(action.get('args', {}))[:90]}")
        if not ok:
            log("tool", f"     {observation.splitlines()[0][:160]}")
        messages.append({"role": "assistant", "content": json.dumps(action)})
        messages.append({"role": "user", "content": observation})
        if (action.get("tool") or action.get("name")) == "finish_subtask":
            rc_now, out_now = failure_mod.run_pytest(ws, fail_fast=True)
            if rc_now == 0:
                break
            now = failure_mod.parse(out_now, ws)
            reopen = (
                "HARNESS RE-OPENED: the spec is still red, so the subtask is not done.\n"
                f"{now.get('exception')}: {now.get('message')}\n"
                f"failing test: {now.get('test')}\n"
                "Use the failing traceback below and the supplied imported source to "
                "correct the implementation. Do not guess the imported object's shape.\n"
                "PYTEST OUTPUT:\n"
                f"{out_now[-1200:]}\n"
                "Then rerun tests and call finish_subtask again."
            )
            trace.log("reopen", turn=turn, test=now.get("test"),
                      exception=now.get("exception"), message=now.get("message"))
            log("tool", f"!! harness re-opened: {now.get('exception')}: "
                        f"{now.get('message')}")
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": reopen})
            continue

    test_results = []
    options = {"test_results": test_results} if rt.memory else {}
    rc2, out2 = failure_mod.run_pytest(ws, **options)
    rt.verification(rc2 == 0, test_results=test_results,
                    source="independent_final_suite", output=out2[-4000:])
    trace.log("verify", passed=rc2 == 0)

    for i, d in enumerate(rt.declared):
        graph.claims.append(Claim(
            id=f"declared:{i}", text=d["text"], kind=d["kind"],
            anchor=d.get("anchor") or "", falsifier=d.get("falsifier"),
            status="untested", file=d.get("anchor", "").split(".")[0] + ".py",
            line=0, mtime=0.0,
        ))
    trace.log("declared", claims=rt.declared)

    closed = rc2 == 0 and len(rt.declared) > 0
    result = {
        "mode": "build",
        "scenario": scenario_name,
        "status": "closed" if closed else "open",
        "failure": {k: failure[k] for k in ("test", "exception", "message")},
        "confirmed_claim": rt.declared[0]["text"] if rt.declared else None,
        "verified": rc2 == 0,
        "open_claims": [c.id for c in graph.claims if c.status != "verified"],
        "gate_blocks": gate.blocks,
        "gap": "" if closed else ("no claim declared" if not rt.declared
                                  else "spec still failing"),
        "candidates": [],
        "probes": [],
        "turns": turn + 1,
        "trace": trace,
        "workspace": ws,
        "final_output": out2[-1200:],
    }
    trace.log("result", status=result["status"], verified=rc2 == 0,
              gate_blocks=len(gate.blocks))
    if rt.memory:
        rt.memory.event("verdict", status=result["status"], verified=rc2 == 0)
        rt.memory.close()
    trace.save()
    return result
