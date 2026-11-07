# Matplotlib SWE-bench Lite paired run

The `gk-swebench-lite` command selects the newest five `matplotlib/matplotlib`
rows from the local SWE-bench Lite Parquet file. Each task is run twice from a
fresh checkout of its base commit with the dataset test patch applied. The
condition order alternates by task. GateKeeper runs record an initial code
graph and a graph delta after every successful source edit.

## Host mode (no Docker)

Host mode is the default. It runs tests directly on the machine and is **not
the official SWE-bench execution environment**. The resulting success rates
may differ from official Docker-based SWE-bench results.

The five newest local tasks use Matplotlib 3.7. Python 3.8–3.11 is supported
for this host setup; the runner defaults to `python3.9`. It creates a shared
virtual environment per Matplotlib task version under the output directory,
installs pytest, NumPy below 2, and the checkout in editable mode. A C compiler
and Python development headers may be needed to build Matplotlib.

Set Ollama Cloud credentials in the same terminal without putting the key in
the command history:

```sh
export OLLAMA_HOST=https://ollama.com
printf 'Paste Ollama Cloud API key: '
read -s OLLAMA_API_KEY
printf '\n'
export OLLAMA_API_KEY
```

Install the runner in the project virtual environment and run host mode:

```sh
cd /path/to/autose_proj
source .venv/bin/activate
python -m pip install -e '.[swebench-lite]'
gk-swebench-lite --environment host --outdir swebench-lite-results
```

To select another installed Python between 3.8 and 3.11:

```sh
gk-swebench-lite --environment host --host-python python3.11
```

Each condition has its own checkout, but both conditions reuse the same
version-specific environment sequentially. Task checkouts and environments
are kept in the output directory for inspection and reuse. Use a fresh
`--outdir` for a new run.

## Docker mode (official-style environment)

Docker mode remains available when the official per-instance images are
already built locally:

```sh
gk-swebench-lite \
  --environment docker \
  --docker-image-template 'sweb.eval.x86_64.{instance_id}:latest' \
  --outdir swebench-lite-results
```

The script checks all image tags before starting tasks and does not download
images. Local SWE-bench v5 image building requires its task repository; consult
the SWE-bench image-building instructions for the installed release.

## Outputs and interpretation

- `results.json`: task metadata, run order, agent actions/tokens/timings,
  F2P/P2P outcomes, protection status, and graph-change summaries.
- `report.html`: paired with/without comparison and per-edit graph timeline.
- `results/<instance>/<condition>/agent.patch`: implementation patch produced
  by that condition.
- `results/<instance>/with_gatekeeper/graph_initial.json`: initial graph.
- `results/<instance>/with_gatekeeper/graph_update_NNN.json`: full structural
  delta after each successful edit.
- `workspaces/` and `environments/`: task source and installed host test envs.

Agent-side pytest calls are restricted to that task's `FAIL_TO_PASS` selectors.
Final acceptance runs both the complete `FAIL_TO_PASS` and `PASS_TO_PASS`
selector lists. Counts in the report are selector counts, not counts of
individual parametrized pytest cases. A task passes only if the agent exits
successfully, both final selector runs pass, and protected tests remain
unchanged. Five paired tasks are not enough for a significance claim.

## Repeatable sequential check with another coding agent

For the sample repo plus Matplotlib, use the combined script:

```sh
./.venv/bin/python scripts/check_harness.py --agent codex \
  --model gpt-6.1-sol --reasoning-effort medium \
  --environment-dir swebench-lite-host-fixed/environments
```

It runs A without GateKeeper, B with GateKeeper, then writes the comparison before
advancing from the fifth-most-recent dataset row to the newest. Change `--agent`
to `opencode`, `claude`, or `ollama` and provide the corresponding `--model`.
Use `--dry-run` to inspect the plan without model calls. Full usage and result
interpretation are in the README's “Recheck GateKeeper after changing it” section.

The standalone Matplotlib runner also accepts additive options `--agent`,
`--oldest-first`, `--run-order without-first`, `--environment-dir`,
`--paired-check`, and `--memory reasoning`. Its original Ollama/newest-first/
alternating defaults remain available. Host mode remains a non-official test
environment. F2P partial improvement uses the actual pytest case summary, while
selector counts remain recorded separately.
