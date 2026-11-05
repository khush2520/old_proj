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
