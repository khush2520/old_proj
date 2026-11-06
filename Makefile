.PHONY: demo demo-all demo-build test ablation clean inspect graph model model-build pilot task-pilot

PY ?= python3
MODEL ?= qwen2.5-coder:3b
BASE_URL ?= http://localhost:11434/v1

demo:
	$(PY) -m harness.run --scenario ordering
	@echo
	@echo "report: traces/ordering.html"

demo-all:
	$(PY) -m harness.run --scenario all

demo-build:
	$(PY) -m harness.run --task build
	@echo
	@echo "report: traces/discount.html"

test:
	$(PY) -m pytest -q demoapp/tests harness/tests -p no:cacheprovider

# Real open-weight model, end to end. Needs `ollama serve` + a pulled model.
# Start with the smallest one: on an 8 GB M1 a 7B swaps and takes minutes/turn.
model:
	@mkdir -p traces/model
	$(PY) -m harness.run --scenario all --provider ollama --model $(MODEL) \
		--max-turns 6 --outdir traces/model 2>&1 | tee traces/model/debug.log

model-build:
	@mkdir -p traces/model
	$(PY) -m harness.run --task build --provider ollama --model $(MODEL) \
		--max-turns 6 --outdir traces/model 2>&1 | tee traces/model/build.log

# Ablation: same model, same scenarios, probe disabled.
# The comparison A (no gates, no probe) -> B (gates) -> C (gates + probe)
# is the table for the report.
ablation:
	@echo "--- C: harness + probe (default) ---"
	@$(PY) -m harness.run --scenario all | grep verdict
	@echo "--- B: harness, probe disabled ---"
	@$(PY) -m harness.run --scenario all --no-probe --outdir traces/no-probe | grep verdict
	@echo "--- A: plain loop, no gates, no probe ---"
	@$(PY) -m harness.run --scenario all --no-probe --no-gates --outdir traces/plain | grep verdict

clean:
	rm -rf .work traces/*.jsonl traces/*.html traces/no-probe traces/plain

inspect:
	@echo "graph / claims for the current demoapp:"
	$(PY) -c "from harness.graph import build; g=build('demoapp'); \
print(f'{len(g.nodes)} nodes, {len(g.edges)} edges, {len(g.claims)} claims'); \
[print(f'  {c.kind:9} {c.falsifier:18} {c.anchor}\\n    \"{c.text}\"') for c in g.claims]"

graph:
	$(PY) -m harness.graph_view --root demoapp --output traces/graph.html

pilot:
	$(PY) -m harness.benchmark run --agent opencode \
		--model ollama/$(MODEL) --scenario all

task-pilot:
	$(PY) -m harness.task_benchmark \
		--repo "test case 1/mistune" \
		--tasks "test case 1/mistune_experiment/tasks" \
		--acceptance-tests "test case 1/mistune_experiment/acceptance_tests" \
		--task all --model ollama/$(MODEL) \
		--outdir "test case 1/mistune_experiment/results"
