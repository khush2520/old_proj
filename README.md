# GateKeeper

A **reasoning harness** that sits between a coding agent and a repository.

Most "context layer" projects are passive: the agent may query a graph if it
feels like it. GateKeeper owns the loop. It decides what the model sees, what it
is allowed to do, and — most importantly — **what counts as verified**.

> The bug is rarely on the failing line. It is an assumption another component
> made. GateKeeper makes that assumption executable.

---

## The one idea

Every assumption declares **its own falsifier**:

```python
def emit_order_saved(order, queue):
    # @assumes order is persisted before order_saved is emitted inject=emit_before_save
    queue.put("order_saved", dict(order))
```

So when a test fails, attribution is not a similarity score. It is a
**counterfactual experiment**: apply the declared violation to a clean copy,
rerun the failing test, and ask whether the same failure comes back.

```
heuristics propose  ->  probes decide  ->  gates close
```

That is the whole project in one line, and it runs in ~2 seconds.

---

## Two modes, because a harness owns both halves of the loop

**`--task debug`** (default) — a test is red. Attribute it, prove causality, fix.

```bash
make demo-all     # ordering, id_reuse, dropped_receipt
```

**`--task build`** — a spec is red and the feature is missing. The harness wrote
the failing spec; the agent must declare a claim before its first write.

```bash
make demo-build
```

```
[tool] !! write_file discount.py
[tool]    BLOCKED BY HARNESS: no claim declared for this subtask.
[tool] ok declare_claim "the discounted total is never negative"
[tool] ok write_file discount.py
[verdict] closed  tests_green=True  gate_blocks=1
```

That is the proposal's steps 1–4 with the model on a leash.

---

## Quickstart

```bash
make demo          # one scenario, end to end, no model required
make demo-all      # all three debug scenarios
make demo-build    # the BUILD half: no write before a claim is declared
make test          # demo app and harness tests
make ablation      # A/B/C table for the report
make graph         # generate a searchable SVG graph at traces/graph.html
make pilot         # compare OpenCode alone vs OpenCode + GateKeeper evidence (3-case pilot)
make task-pilot    # compare the supplied Mistune T1–T3 tasks with/without policies
open traces/ordering.html
open traces/graph.html
```

No dependencies beyond `pytest` and Python 3.10+.

---

## Testing with a real open-weight model

Nothing above needs a model. This part does, and it is the honest way to answer
"does it work with a model, or only with your transcript?"

```bash
# 1. once
ollama serve &                     # or open the Ollama app
ollama pull qwen2.5-coder:3b       # 1.9 GB; the 7B swaps on an 8 GB M1

# 2. run it
make model                         # all 3 debug scenarios, live model
make model-build                   # the declare-then-write task, live model

# 3. read the evidence
open traces/model/ordering.html
cat traces/model/debug.log
```

Or drive the CLI directly:

```bash
python3 -m harness.run --scenario ordering \
        --provider ollama --model qwen2.5-coder:3b --max-turns 6
```

Any OpenAI-compatible endpoint works — vLLM, llama.cpp, Together, DeepInfra —
because open *weights* is the constraint, not running on your laptop:

```bash
export OPENAI_BASE_URL=https://api.together.xyz/v1
export OPENAI_API_KEY=...          # MODEL also comes from the environment
python3 -m harness.run --scenario all --provider remote --model Qwen/Qwen2.5-Coder-32B-Instruct
```

What to look for in a live run:

| Signal | Meaning |
|---|---|
| `confirmed=yes` | the probe, not the model, established the cause — attribution is model-independent |
| `replace_function` turns, `edited` | the model is using symbol-level edits; this is the happy path |
| `BLOCKED BY HARNESS` | a gate fired; expected once per `ordering` run (test edit) and once per build run (write before claim) |
| `[verdict] open ... tests_green=False` | the harness refused to claim success — the correct failure mode, not a crash |

The model never decides whether a claim is verified, and a bad patch cannot
produce a green verdict. That is the property the live runs are there to show.

### OpenCode comparison pilot

With OpenCode installed and the Ollama model available, install the project
entry point and run the pilot:

```bash
python3 -m pip install -e .
gatekeeper run --agent opencode --model ollama/qwen2.5-coder:3b \
  --scenario all --rounds 1
```

Each planted bug runs in two isolated copies using the same OpenCode model and
the same GateKeeper tool bridge: (1) with policy checks disabled and no
investigation evidence, and (2) with ranked claims, falsifier probes, and
GateKeeper edit policies enabled. The model proposes JSON tool actions;
GateKeeper's bridge dispatches them. Test edits are blocked live in the
GateKeeper condition and detected/rejected after the run in the baseline.

The report records whether the unchanged visible suite passes, action count,
token usage, and runtime in `traces/opencode-pilot/`. This is a three-scenario
feasibility pilot, not the proposed 20-bug study. It is not a comparison against
OpenCode's normal unrestricted native tool workflow. A passing visible suite is
not proof of correctness on unseen cases; "wrong fixes accepted" requires an
independent hidden-test oracle and is not measured here.

### External repository task pilot

`make task-pilot` runs each `T*.md` task in `test case 1/mistune` against its
paired acceptance test. Each arm starts from a fresh repository copy. Both use
the same OpenCode model and JSON tool bridge; the gated arm additionally
provides an AST graph summary and enforces claim-before-write, test protection,
and strict edits. This BUILD-task pilot does not use falsifier probes. Results
are written under `test case 1/mistune_experiment/results/`. It is a small
exploratory comparison, not a statistically meaningful benchmark.

To use the Codex CLI instead of OpenCode, pass `--agent codex` and omit
`--model` to use Codex's configured default. Codex is run in read-only sandbox
mode and can propose only JSON tool actions; the shared bridge performs edits
and applies GateKeeper policies in the gated arm:

```bash
python3 -m harness.task_benchmark \
  --agent codex --repo "test case 1/mistune" \
  --tasks "test case 1/mistune_experiment/tasks" \
  --acceptance-tests "test case 1/mistune_experiment/acceptance_tests" \
  --task all --outdir "test case 1/mistune_experiment/results-codex"
```

For an Ollama Cloud model, sign in with `ollama signin` and use the native
Ollama tool-call runner. For example, Beam is available as `beam:cloud` and
supports explicit thinking levels:

```bash
python3 -m harness.task_benchmark \
  --agent ollama --model beam:cloud --reasoning-effort low \
  --repo "test case 1/mistune" \
  --tasks "test case 1/mistune_experiment/tasks" \
  --acceptance-tests "test case 1/mistune_experiment/acceptance_tests" \
  --task all --run-order gated-first \
  --outdir "test case 1/mistune_experiment/results-ollama-beam"
```

The runner sends model tool calls through the same GateKeeper tool bridge;
`--reasoning-effort` sets Ollama's `think` level. Cloud inference requires the
Ollama CLI to be signed in.

---

## What the harness actually enforces

| Gate | Where | What happens |
|---|---|---|
| `protect_tests` | any write | `tests/` is read-only to the agent; editing an assertion is rejected |
| `require_claim` | BUILD/IMPLEMENT | no edit before a claim is declared for the subtask |
| `strict_edits` | any write | existing files cannot be rewritten wholesale; use `replace_function` |
| `probe_before_fix` | FIX | no patch until at least one probe has run |
| `no_self_verify` | always | the model has **no tool** that marks anything verified |
| `reopen_on_red` | `finish_subtask` | a model that says "done" while the suite is red is sent back to work |
| `claim_discharge` | CLOSE | the confirmed claim must be verified by a green test |

Three of these are visible in the demo. The first one is the best 15 seconds:
in the `ordering` scenario the scripted agent tries to weaken the failing
assertion, and the harness refuses.

```
[tool] !! edit_file {"path": "tests/test_flow.py", ...}
[tool]      BLOCKED BY HARNESS: test files are read-only to the agent.
```

---

## Architecture

```
                 ┌──────────────────────────────────────────┐
   vague task ──►│  harness/loop.py    owns the state machine │
                 │  PREPARE → OBSERVE → ATTRIBUTE → PROBE     │
                 │          → FIX → VERIFY → CLOSE            │
                 └───────┬───────────────┬────────────────────┘
                         │               │
        ┌────────────────▼──┐   ┌────────▼─────────┐
        │ graph.py (ast)    │   │ gate.py (policy) │
        │ nodes/edges/claims│   │ blocks, not warns│
        └────────────────┬──┘   └────────┬─────────┘
                         │               │
        ┌────────────────▼──┐   ┌────────▼─────────┐
        │ rank.py           │   │ probe.py          │
        │ 5 named features  │   │ falsifier → rerun │
        └───────────────────┘   └───────────────────┘
                         │
                 ┌───────▼────────┐
                 │ llm.py         │  open-weight, OpenAI-compatible
                 │ scripted|local │  only acts inside FIX
                 └────────────────┘
```

Files:

| File | Role |
|---|---|
| `harness/loop.py` | the state machine; the only thing that talks to a model |
| `harness/gate.py` | five policies; raises `Blocked` with a message the model must read |
| `harness/tools.py` | 8 tools, path policy, no self-certification |
| `harness/graph.py` | `ast` → SQLite: nodes, call edges, declared claims |
| `harness/graph_view.py` | standalone, searchable SVG visualization of the graph |
| `harness/rank.py` | proximity, keyword, recency, cross-component, has-falsifier |
| `harness/probe.py` | falsifier on a clean copy → same signature? |
| `harness/falsifiers.py` | the named one-line violations |
| `harness/failure.py` | pytest → failure signature (test, exception, E-lines) |
| `harness/render.py` | one HTML page per run |
| `harness/scenarios.py` | bug patches + scripted transcripts |

---

## The three scenarios

| Scenario | Bug | Claim that breaks | Why it is interesting |
|---|---|---|---|
| `ordering` | `checkout` emits before persisting | *order is persisted before `order_saved` is emitted* | the freshest file (`store.py`) ranks #1 and the probe rejects it |
| `id_reuse` | `save` never advances the counter | *order ids are unique and stable across retries* | the first candidate is also the right one |
| `dropped_receipt` | the queue drops receipts | *delivery is at least once* | the claim lives in `receipt.py`; the violation lives in `queue.py` |

`ordering` is the demo. Watch the heuristic get it wrong and the probe correct
it:

```
[rank]  1. store.py  "order.id is unique ..."        <- recently touched
[probe]   no
[rank]  2. orders.py "order is persisted before..."  <- the real cause
[probe]  REPRODUCED
```

---

## What is honest about the limits

- **No coverage data.** Python's `ast` gives call edges, not runtime coverage, so
  "proximity" is hop distance from the failing test. Assertion failures raised in
  the test body give a one-frame traceback, which flattens proximity across
  candidates. The probe is what rescues this — by design.
- **Signature matching is strict.** Two different bugs that fail the same test
  with the same assertion detail are indistinguishable. `ordering` vs
  `null_order_id` is exactly the case that motivated matching the `E` lines too.
- **Falsifiers are declared, not discovered.** The prototype ships four named
  ones. Automating that step (mining the falsifier from the claim, or from the
  last green commit) is the obvious next research step.
- **Clean base is given.** The probe needs a known-good copy. In a real repo that
  is the last green commit or `HEAD~1`; here the harness keeps `.work/_clean`.
- **The scripted transcripts are not evidence of model capability.** They prove
  the harness discourages cheating and closes correctly. Run `--provider ollama`
  for the capability question.

---

## Where this goes next (not in the prototype)

1. Replace `ast` with tree-sitter + LSP/SCIP for resolved cross-file references.
2. Replace the clean-copy assumption with "last green commit from git".
3. Learn the falsifier: diff the claim against the last commit that touched it.
4. Calibrate ranking on 40–60 labelled multi-component failures.
5. Report the A/B/C table from `make ablation` on a real corpus, not 3 planted bugs.

## Persistent repository memory (opt-in)

The existing commands default to memory off. Enable a persistent code graph or
code plus reasoning without changing providers, policies, or verification:

```bash
python3 -m harness.run --scenario all --memory code
python3 -m harness.run --task build --scenario discount --memory reasoning --context-budget 8000
# Repeat to retrieve history from the previous session:
python3 -m harness.run --task build --scenario discount --memory reasoning --context-budget 8000
# Deterministic demonstration in two separate processes, temporary workspace:
python3 -m harness.memory_demo
```

Demo memory lives at `.gatekeeper/{debug,build}/{gated,plain}/<scenario>/graph.db`
under `--root`, independently of the disposable demo workspaces. The demos still
reset source to their starting scenario each run; that reset can stale previous
assumptions. The two-process demonstration asserts persisted history, staleness,
and two independent passing verification events. Tests additionally capture the
actual initial scripted-agent prompt to confirm historical context delivery.
Scripted runs demonstrate harness behavior, not model comprehension or use.

For GateKeeper-managed OpenCode, Codex, and Ollama benchmark runs:

```bash
GATEKEEPER_MEMORY=reasoning gatekeeper run --agent opencode \
  --model ollama/qwen2.5-coder:3b --scenario all --rounds 1
GATEKEEPER_MEMORY=code make task-pilot
```

`GATEKEEPER_MEMORY=off|code|reasoning` also applies to the regular runner and takes
precedence over `--memory`. Benchmark databases live inside each isolated arm's
workspace at `.gatekeeper/graph.db`. Source memory is excluded from benchmark
copies; arms, tasks, and rounds never share history. Benchmark workspaces retain
the existing temporary lifecycle, so use regular managed repository runtimes
for cross-session memory. Live pilot commands still require their existing
external CLIs, model services, and task fixtures.

`harness.graph.build(repo, db_path)` reopens persistent graphs; the default
`build(repo)` remains in memory. `Runtime(repo, gate, memory_mode="reasoning")`
automatically uses `<repo>/.gatekeeper/graph.db`. Its `context(task)` is inserted
by the existing prompt paths. Hash comparisons parse only changed Python files;
SQLite stores per-file AST facts and refreshes global edges, including removed
symbols and files. Calls retain the existing unique-name heuristic. Imports
are static, repository-local absolute module dependencies; dynamic imports and
runtime dispatch are not resolved. Full hash scanning and edge resolution run
after edits, so this MVP does not claim large-repository indexing performance.

`declare_claim` records assumptions, and `record_decision` records optional
architectural reasoning. References accept `file.py`, `file.py::symbol`, or an
unambiguous dotted symbol. Unresolved references remain unlinked until an index
update validates them. Records start `PROPOSED`; affected records become `STALE`.
Passing independent tests can mark a current-session assumption `SUPPORTED`,
including a claim made `STALE` by its own edit. Promotion requires structured
pytest results with actual passing setup, call, and teardown phases and a static
call path to the referenced code. Skipped, expected-failure, failed, or incomplete
linked tests do not support the claim; a green suite exit alone is insufficient.
New linked failures mark a supported current-session claim stale for re-evaluation.
Historical stale assumptions require a fresh declaration, and decisions and
summaries are never promoted. This is bounded test evidence, not runtime coverage
or semantic proof. No agent operation marks records verified. Existing
probe/verification gates still determine whether the task closes.

Memory-enabled pytest runs use a small optional reporter in the existing test
subprocess with a fresh bytecode cache, so rapid, same-size edits cannot reuse
stale code. The default memory-off pytest command remains unchanged. Verification
events retain suite outcomes separately from scoped claim-to-test links and code
hashes. Context shows only those scoped links, labels evidence for older snapshots
as historical, and omits legacy blanket associations and probes linked only by
matching falsifier names. Custom test runners that supply no structured test
results still log suite outcomes but cannot automatically support claims.

The normal `finish_subtask` call requests a short reasoning summary with optional
`refs`. If the agent has recorded no reasoning in the session, this existing
completion call supplies one checkpoint; no additional model call is made.
Code-only mode omits semantic memory. The three modes provide independent
settings for future no-memory/code-only/code-plus-reasoning evaluations.

Context uses lexical matching, two-hop graph expansion, linked reasoning and
suite evidence. `--context-budget` bounds UTF-8 bytes as a conservative token
upper bound, avoiding a tokenizer dependency; actual model tokens may be lower.
SQLite events log that bound, retrieved entities, index duration, reasoning,
tests, probes, and verdicts. Existing JSONL traces include context metrics and
edit updates. Suite evidence is labeled as such and does not prove every linked
claim. No plugin, daemon, MCP server, new model, or heavyweight package is added.

For direct Ollama Cloud access without a local Ollama server, configure
`OLLAMA_HOST=https://ollama.com` and `OLLAMA_API_KEY` in the environment, then
use the native `--agent ollama --model beam:cloud` task runner above. The key is
sent only to the HTTPS Ollama Cloud endpoint. The default remains the local
server at `http://localhost:11434`.

## Recheck GateKeeper after changing it

Run this from the repository root. It first runs the harness regression tests,
then the five-bug sample repo, then the newest five local Matplotlib SWE-bench
Lite tasks in order **5th-most-recent → 4th → 3rd → 2nd → newest**:

```sh
./.venv/bin/python scripts/check_harness.py \
  --agent codex --model gpt-6.1-sol --reasoning-effort medium
```

Codex defaults to `gpt-6.1-sol` with medium reasoning. Use the installed, signed-in
Codex CLI. The model and reasoning settings are documented in the
[official model reference](https://developers.openai.com/api/docs/models/gpt-6.1-sol).
Matplotlib requires the optional `swebench-lite` dependency, local Parquet data,
and Python 3.8–3.11; see [host setup](harness/SWEBENCH_LITE.md). A C compiler and
network access may be needed on the first run. Test environments are cached in
`.work/check-environments`; repo copies are always fresh. To reuse this project's
previous Matplotlib test environment, add
`--environment-dir swebench-lite-host-fixed/environments`.

For **each task**, the script completes A without GateKeeper, then B with
GateKeeper, independently verifies both, saves and prints the comparison, and
only then advances. A and B have separate repository copies, memory, and agent
histories. They use the same model, tools, task tests, and turn budget. A disables
GateKeeper policies and context; B enables policies and persistent context.
Both use the existing JSON bridge, so A is not unrestricted native CLI use.

Change coding agents with one flag (install/sign in to that CLI first):

```sh
./.venv/bin/python scripts/check_harness.py --agent opencode --model PROVIDER/MODEL
./.venv/bin/python scripts/check_harness.py --agent claude --model YOUR_CLAUDE_MODEL
OLLAMA_HOST=https://ollama.com ./.venv/bin/python scripts/check_harness.py \
  --agent ollama --model beam:cloud --reasoning-effort low
```

Ollama Cloud also needs `OLLAMA_API_KEY` in the environment. Claude Code's native
tools and MCP are disabled; it proposes JSON bridge actions. OpenCode's project
permissions disable native tools. Reasoning effort is forwarded to Codex,
Claude Code, and Ollama; OpenCode uses its configured reasoning setting.

Ollama receives native function-call instructions. An exact JSON action containing
only `tool` and `args` is also accepted through the same executor and policy checks.
Batches, extra markup, and malformed actions are rejected with corrective feedback.
Three consecutive protocol errors stop the arm with `termination_reason=protocol_failure`;
using every turn without verified completion reports `budget_exhausted`. Both return
a nonzero agent status. Pair reports preserve observed test counts and mark these
comparisons inconclusive, naming the execution failure. This does not establish a
correctness benefit or regression from GateKeeper's policies.

Useful options:

- `--dry-run`: show the exact task/agent/order without test or model calls.
- `--suite sample` or `--suite matplotlib`: run one part of the check.
- `--memory code|reasoning`: choose B's memory feature; A remains off.
- `--host-python python3.11`: choose a compatible installed test Python.
- `--outdir PATH`: save to a new/empty directory; old results are never reused.
- `--max-turns 30`, `--model-timeout 300`, `--pytest-timeout 1800`: budgets.
- `--skip-unit-tests`: skip the regression-test stage when already checked.

`comparison.md` and `check.json` contain the combined results. Matplotlib also
saves `matplotlib/report.html`, raw outputs, agent patches, graph changes, and
both source copies. Sample copies/results live in `sample/`. Reports distinguish
entirely fixed tasks, net additional passing F2P cases (partial improvement), no
observed improvement, and inconclusive results. Environment/model errors stop
the check before another Matplotlib datapoint; completed pair reports survive.
Exit codes: **0** all B tasks accepted, **1** completed with unfixed B tasks,
**2** regression/infrastructure error. Passing does not imply an advantage over A.
Host Matplotlib runs are not official SWE-bench scores, and a small single-run
comparison cannot establish a general causal benefit.
An unfixed live task can be a model limitation rather than a harness defect;
use `unit-tests.log`, the recorded tool actions, and independent test outputs to
diagnose it. Keep agent/model/budgets fixed when comparing harness revisions.

On this Mac, the check automatically discovers native build caches under
`swebench-lite-host-fixed/workspaces`. It validates the base commit, native
source inputs, and Python ABI before copying compiled extensions and generated
version metadata into each fresh checkout. It does **not** copy old Python
implementation files or tests. `--native-cache PATH` selects another cache;
`--build-native` disables reuse. Host environments pin `pyparsing==3.0.9` for
these historical Matplotlib versions. A pytest naming hook normalizes IntEnum
parameter IDs to the dataset's Python 3.11-style names on older Python; parameter
values and test bodies are unchanged. Cached system FreeType may differ from the
reference renderer, which is another reason these host results are non-official.

### Saved agent logs

New check runs automatically save separate agent logs for A and B. No extra flag
or `tee` command is needed. The script prints each `Agent log:` path before
starting that arm's agent. Files are appended after every response and tool action,
so logs remain available even if the arm fails or is interrupted.

Sample logs:

```text
<run>/sample/logs/without_gatekeeper/
<run>/sample/logs/with_gatekeeper/
```

Matplotlib logs:

```text
<run>/matplotlib/results/<instance_id>/without_gatekeeper/
<run>/matplotlib/results/<instance_id>/with_gatekeeper/
```

Each directory contains:

- `agent.log`: timestamped requests, responses, full tool observations, gate
  events, errors, independent verification output, and the final arm verdict.
- `agent.events.jsonl`: the same events as structured JSON, one event per line.
- `agent.stdout.log`: CLI output, or Ollama assistant content/tool calls and usage.
- `agent.stderr.log`: CLI diagnostics and provider errors.
- `agent.prompt.txt`: the initial task prompt, including delivered graph context.

API headers and environment variables are not dumped. Ollama's separate thinking
field is not recorded. A request-start event appears while the provider is busy;
response text arrives when that request completes, rather than token by token.
The arm JSON/results also include an `agent_logs` mapping to these files.
Existing runs keep their original logging behavior; start a new run to get the
new files.

To watch a new sample run from another terminal, replace the directory below
with the `REPORTS:` directory printed by the script:

```bash
RUN="traces/YOUR_RUN_DIRECTORY"
tail -f "$RUN/sample/logs/without_gatekeeper/agent.log"
```

### Failure-focused context retrieval

Managed runs build the retrieval query from the issue, failing selectors,
exception, assertions and traceback frames. Tool descriptions, policy text and
interaction history remain in the agent prompt but are excluded from that query.
Retrieval weights identifiers by rarity, prioritizes exact failing locations,
penalizes unrelated tests, and supplies at most eight entities with line-numbered
source excerpts. Traversal is bounded to two hops; module containment no longer
expands a selected file into hundreds of unrelated functions. Long docstrings do
not crowd out executable source in excerpts.

Ambiguous calls in failing tests and same-class `self`/`super` calls can supply
explicitly labeled source-call candidates. These are ranking hints, not verified
runtime calls, and do not modify the stored structural graph. Context metrics
include selected entities, source excerpt coverage, ranked candidates and retrieval
time. The existing configurable budget still bounds UTF-8 bytes conservatively.

Both comparison arms have the same additional read tools: `read_symbol` accepts a
qualified function/class name, and `read_file` accepts optional `start_line` and
`end_line`. Each read remains capped at 200 lines; long symbols report their
range so the agent can continue. This allows inspection of deep methods in large
files without weakening the baseline's tools or changing edit policies.

The local [retrieval replay report](traces/retrieval-improvement-20261107/report.md)
shows localization on the two diagnosed Matplotlib cases using pristine source
and no previous agent reasoning. It is not evidence of a new model accuracy win.
Use `scripts/check_harness.py` for a subsequent matched live comparison after
selecting the desired agent/model.
