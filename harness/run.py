"""CLI: python -m harness.run --scenario ordering"""
from __future__ import annotations

import argparse
import os
import sys

from . import render
from .loop import Config, run, run_build
from .scenarios import BUILD_SCENARIOS, SCENARIOS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gk", description="GateKeeper reasoning harness")
    ap.add_argument("--task", default="debug", choices=["debug", "build"])
    ap.add_argument("--scenario", default=None,
                    help="scenario name, or 'all' (debug: " + ", ".join(SCENARIOS)
                         + " | build: " + ", ".join(BUILD_SCENARIOS) + ")")
    ap.add_argument("--provider", default="scripted",
                    choices=["scripted", "ollama", "remote", "openai"])
    ap.add_argument("--model", default=None, help="e.g. qwen2.5-coder:7b")
    ap.add_argument("--root", default=".")
    ap.add_argument("--outdir", default="traces")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--no-probe", action="store_true",
                    help="ablation: harness without the probe")
    ap.add_argument("--no-gates", action="store_true",
                    help="ablation: plain agent loop")
    ap.add_argument("--allow-open-claims", action="store_true")
    ap.add_argument("--json", action="store_true", help="print machine-readable summary")
    ap.add_argument("--memory", choices=["off", "code", "reasoning"], default="off")
    ap.add_argument("--context-budget", type=int, default=8000)
    args = ap.parse_args(argv)

    debug_names = list(SCENARIOS)
    build_names = list(BUILD_SCENARIOS)
    pool = debug_names if args.task == "debug" else build_names
    if args.scenario in (None, "all"):
        names = pool
    elif args.scenario in pool:
        names = [args.scenario]
    elif args.task == "build":
        names = pool  # default build scenario
    else:
        ap.error(f"unknown scenario '{args.scenario}' for task {args.task}")
    runner = run if args.task == "debug" else run_build
    cfg = Config(root=args.root, provider=args.provider, model=args.model,
                 outdir=args.outdir, max_turns=args.max_turns,
                 no_probe=args.no_probe, no_gates=args.no_gates,
                 allow_open_claims=args.allow_open_claims, memory=args.memory, context_budget=args.context_budget)

    results = []
    for name in names:
        print(f"\n=== {name} " + "=" * (58 - len(name)))
        result = runner(name, cfg)
        page = os.path.join(args.root, args.outdir, f"{name}.html")
        render.write(result, page)
        results.append(result)
        print(f"[verdict] {result['status']}  tests_green={result.get('verified')}  "
              f"confirmed={'yes' if result.get('confirmed_claim') else 'no'}  "
              f"gate_blocks={len(result.get('gate_blocks', []))}  "
              f"open_claims={len(result.get('open_claims', []))}")
        print(f"[report ] {page}")

    if args.json:
        import json
        slim = [{k: v for k, v in r.items() if k not in ("trace", "candidates", "probes")}
                for r in results]
        print(json.dumps(slim, indent=2, default=str))

    failed = [r for r in results if r.get("status") != "closed"]
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
