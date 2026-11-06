# Five-bug paired comparison

This dependency-free Python example has five planted contract bugs in the
pricing, order, inventory, shipping, and catalog helpers. Its tests initially
fail on all five behaviors. The task benchmark runs the same repair task in
clean workspaces both without and with GateKeeper.

Run the planted tests:

```sh
cd examples/five-bug-store/repo
../../../.venv/bin/python -m pytest -q
```

Run the paired comparison from the repository root, using an Ollama model
available to the local Ollama server:

```sh
OLLAMA_HOST=http://localhost:11434 \
  ./.venv/bin/gk-task-benchmark \
  --repo examples/five-bug-store/repo \
  --tasks examples/five-bug-store/benchmark/tasks \
  --acceptance-tests examples/five-bug-store/benchmark/acceptance_tests \
  --task T1 \
  --agent ollama \
  --model beam:cloud \
  --timeout 120 \
  --max-turns 14 \
  --outdir examples/five-bug-store/results
```

`beam:cloud` requires the local Ollama client to be signed in. Omit
`--reasoning-effort` for models that do not support thinking mode. The report
and raw results are written to `report.html` and `results.json` in the output
directory. This is one small illustrative task, not a statistically
meaningful benchmark.
