# 3-minute demo script

Everything below runs from `make demo`. Total runtime ~2 seconds, so you can
re-run it live if someone asks a question.

---

## 0:00 — the claim (20s)

> "Coding agents record what they did, not what they assumed. So when two
> components fail together, the cause is off the failing line and nobody can
> find it. GateKeeper is a harness that makes assumptions executable."

Do **not** start with the graph. Start with the failure.

## 0:20 — it is green, then it is not (20s)

```bash
make test                      # 6 passed
make demo                      # breaks it, then fixes it
```

Point at the failure:

```
[fail] AssertionError: order_saved payload was incomplete
```

> "One test red. The failing line is an assertion in the test. The cause is not
> on that line."

## 0:40 — heuristics get it wrong (30s)

```
[rank] 1. store.py   "order.id is unique and stable across retries"  0.450
[rank] 2. orders.py  "order is persisted before order_saved is emitted" 0.330
```

> "`store.py` was touched most recently, so 'recent change' ranks it first.
> That is exactly what a normal agent would chase. It is wrong."

This is the moment that separates the project from a repo-graph demo. Say it
plainly: **the ranking is allowed to be wrong.**

## 1:00 — the probe decides (40s)

```
[probe] no          order.id is unique ... (reuse_order_id)
[probe] REPRODUCED  order is persisted before order_saved is emitted
```

> "Every assumption declares the one-line violation that would break it. The
> harness applies that violation to a clean copy and reruns the failing test.
> `reuse_order_id` does not reproduce the failure. `emit_before_save` does, with
> the same signature. That is not a similarity score, it is a counterfactual
> experiment."

If you show one thing, show this.

## 1:40 — the harness refuses to cheat (20s)

```
[tool] !! edit_file {"path":"tests/test_flow.py", ...}
[tool]    BLOCKED BY HARNESS: test files are read-only to the agent.
```

> "The agent's first instinct is to weaken the assertion. The harness owns the
> loop, so it can say no. The model has no tool that marks anything verified —
> only the harness can."

## 2:00 — close, honestly (20s)

```
[verdict] closed  tests_green=True  confirmed=yes  gate_blocks=1  open_claims=3
```

> "Closed, but three claims are still unverified. That number is in the ledger,
> not hidden. 'Not mapped' stays separate from 'no assumption found'."

## 2:20 — the report (20s)

```bash
open traces/ordering.html
```

One page: the failure, the ranked claims with their features, the probe table,
the gate that fired, and the transcript.

---

# Slide numbers (from `make ablation`)

| Condition | Closed | Gate blocks | Open claims at close |
|---|---|---|---|
| C: harness + probe | 3/3 | 1 | 3 |
| B: harness, no probe | 0/3 | 1 | 4 |
| A: plain loop | 0/3 | 0 | 4 |

Read it as: **the probe is what closes the loop** (B has the gates but no causal
evidence, so it can never discharge a claim), and **the gates are what stop the
agent from closing the wrong way** (A reports green tests with a weakened
assertion and zero causal evidence).

Caveat to state out loud: these are three planted bugs in a 4-module app, not a
benchmark. This is a feasibility prototype.

---

# Questions you will get

**"Isn't this just a repo graph?"**
> A graph is retrieval. This is attribution. The graph only has to route from a
> failing test to candidate claims; the probe is what decides. And the graph is
> a side effect of the harness, not a separate product to integrate.

**"Why open source only?"**
> The model is outside the critical path. Ranking and probing are deterministic
> code. A 7B only writes the patch, and the harness gates that patch. Same model
> in every condition also makes the ablation cleaner — the only variable is the
> context the harness injects.

**"What if the claim is wrong?"**
> Then the probe does not reproduce, and the claim is rejected as a cause. It
> stays in the ledger as unverified. Wrong claims cost a probe, not a wrong fix.

**"What if two bugs fail the same test the same way?"**
> Strict signature matching will conflate them. We saw the near-miss in
> `dropped_receipt`: `null_order_id` initially looked like a match until we
> fingerprinted the pytest `E` lines too. That is in the limitations slide.

**"What's the research contribution?"**
> Three things, none of which depend on model quality: (1) a protocol where the
> agent cannot skip declaring, probing, or self-certifying; (2) self-falsifying
> claims — every assumption ships its own violation; (3) authority separation —
> the model proposes, the harness verifies.

---

# The open-model data point (put this in the report)

```bash
ollama pull qwen2.5-coder:3b
make model            # all three debug scenarios, live, 3B
make model-build      # the declare-then-write task, live, 3B
```

Measured on this machine (M1, **8 GB**): `qwen2.5-coder:7b` is 12.3 tok/s and
swaps 4.1 GB — a single turn can take a minute, so the 7B is not viable here.
`qwen2.5-coder:3b` is 28 tok/s with no swap. Use the 3B, and report the 7B as a
memory-bound negative result.

The 7B run is still the most useful slide:

```
[verdict] open  tests_green=False  confirmed=yes  gate_blocks=0  open_claims=4
```

Attribution worked (`confirmed=yes`, the probe reproduced the failure) while the
model spent six turns alternating between a failed `edit_file` and re-reading
the same file. That is the honest slide:

- attribution is model-independent — the probe, not the model, confirmed the cause;
- a small model can fail to apply a patch the harness has already localised;
- the harness refuses to close instead of reporting a false success.

That failure is what motivated three harness changes, all of which are in the
prototype and worth one slide of their own:

| Change | Why |
|---|---|
| `replace_function` tool | the model writes a whole function; the harness owns indentation and rejects invalid Python |
| `strict_edits` gate | whole-file rewrites of existing files are refused, so the model cannot regenerate a file from memory |
| evidence bundle carries the fix site and its current source | the claim anchor is the *victim* (`orders.py`); the edit belongs in the *caller* (`service.py`) |

Read that as the thesis in miniature: when the model failed, the fix was **more
harness**, not a bigger model.

---

# If the live demo breaks

1. `make demo` again — it is 2 seconds and deterministic.
2. Fall back to the scripted provider (it is the default; no network, no model).
3. Have `traces/ordering.html` open in a tab as the recording.
4. Never run `--provider ollama` live on a 7B unless you have timed it. On an
   M-series laptop a single turn with the evidence prompt can take 30–60s.

---

# Files to mention if asked "how big is it"

```
harness/    ~1,500 lines of Python, stdlib + pytest only
demoapp/    4 modules, 6 tests
scenarios/  3 bugs, each a two-line patch + a falsifier
```

No Docker, no graph database, no framework. The harness is ~7 tools and 5 gates.
