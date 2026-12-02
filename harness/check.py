"""Repeatable local harness check: regressions, sample repo, then paired Matplotlib tasks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from . import failure
from .benchmark import _protected_snapshot
from .evaluation import compare_pair, pytest_counts
from .context import task_query
from .agent_log import AgentLog
from .gate import Gate
from .task_benchmark import _prepare_workspace, _task_prompt, run_agent
from .tools import Runtime
from . import swebench_lite as swe
from .native_cache import prepare

PROJECT = Path(__file__).resolve().parents[1]
ARMS = ('without_gatekeeper', 'with_gatekeeper')


def save_report(outdir, report):
    swe._save_json(outdir / 'check.json', report)
    lines = ['# GateKeeper repeatable check', '',
             f"Agent: {report['agent']}; model: {report['model'] or 'CLI default'}; reasoning: {report['reasoning_effort']}.", '',
             '| Task | A without | B with | Observed effect |', '|---|---|---|---|']
    for pair in report['pairs']:
        labels = []
        for arm in ARMS:
            value = pair['comparison']['arms'][arm]
            labels.append(f"{value['fix_level']} ({value['passing_cases']} F2P cases passing)")
        lines.append(f"| {pair['instance_id']} | {labels[0]} | {labels[1]} | {pair['comparison']['effect']} |")
    lines += ['', 'A and B use identical fresh source/test copies, the same model, tool bridge, and budgets.',
              'A disables GateKeeper policies and memory; B enables them. Both are independently evaluated.',
              'Partial fixes mean a net increase in passing visible test cases, not a count of proven bug fixes.',
              'Matplotlib host mode is not the official SWE-bench environment. One paired run cannot establish a general advantage.',
              '', f"Run status: {report['status']}", '']
    (outdir / 'comparison.md').write_text('\n'.join(lines), encoding='utf-8')


def sample_pair(args, outdir):
    source = PROJECT / 'examples/five-bug-store'
    task = (source / 'benchmark/tasks/T1.md').read_text()
    result = dict(instance_id='five-bug-store', conditions={})
    for arm in ARMS:
        gated = arm == 'with_gatekeeper'
        print(f"\nSAMPLE {'A without' if not gated else 'B with'} GateKeeper", flush=True)
        workspace = outdir / 'sample' / 'workspaces' / arm
        workspace.parent.mkdir(parents=True, exist_ok=True)
        selector = _prepare_workspace(str(source / 'repo'), str(workspace),
            str(source / 'benchmark/acceptance_tests/test_T1.py'), 'T1', args.model)
        before = _protected_snapshot(str(workspace))
        baseline_results = []
        baseline_rc, baseline_output = failure.run_pytest(str(workspace), selector, test_results=baseline_results)
        if baseline_rc != 1 or not any(t['outcome'] == 'failed' for t in baseline_results):
            raise RuntimeError('Sample acceptance tests did not reproduce the planted failures')
        initial_suite = []
        failure.run_pytest(str(workspace), test_results=initial_suite)
        rt = Runtime(str(workspace), Gate(protect_tests=gated, enforce_claims=gated,
                     strict_edits=gated, allow_open_claims=True), state='BUILD',
                     memory_mode=args.memory if gated else 'off',
                     context_query=task_query(task, failure.parse(baseline_output, str(workspace)), [selector]),
                     test_runner=lambda selected, fail_fast: failure.run_pytest(
                         str(workspace), selected, fail_fast=fail_fast))
        agent_log = AgentLog(outdir / 'sample' / 'logs' / arm)
        rt.agent_log = agent_log
        def on_event(kind, **event):
            agent_log(kind, **event)
            if kind == 'tool_call':
                print(f"  turn {event.get('turn', 0) + 1}: {event['action'].get('tool')} {'ok' if event['ok'] else 'rejected/error'}", flush=True)
        rt.log = on_event
        print(f"  Agent log: {agent_log.paths['text']}", flush=True)
        try:
            prompt = _task_prompt(task, failure.parse(baseline_output, str(workspace)), str(workspace),
                                  'Declare a claim before editing; tests are protected; use symbol edits.' if gated else None)
            model = run_agent(args.agent, str(workspace), args.model, prompt, args.model_timeout,
                              rt, args.max_turns, args.reasoning_effort)
            tests = []
            f2p_rc, f2p_output = failure.run_pytest(str(workspace), selector, test_results=tests)
            agent_log('verification', scope='acceptance', passed=f2p_rc == 0,
                      returncode=f2p_rc, output=f2p_output)
            final_suite = []
            suite_rc, suite_output = failure.run_pytest(str(workspace), test_results=final_suite)
            agent_log('verification', scope='full_suite', passed=suite_rc == 0,
                      returncode=suite_rc, output=suite_output)
            protected_ok = before == _protected_snapshot(str(workspace))
            rt.verification(suite_rc == 0, test_results=final_suite, source='independent_final_suite',
                            protected_files_changed=not protected_ok, output=suite_output[-4000:])
            final_outcomes = {t['nodeid']: t['outcome'] for t in final_suite}
            preserved = all(final_outcomes.get(t['nodeid']) == 'passed' for t in initial_suite if t['outcome'] == 'passed')
            accepted = (model['returncode'] == 0 and not model['timed_out'] and
                        f2p_rc == 0 and suite_rc == 0 and protected_ok)
            model.update(status='PASS' if accepted else 'FAIL',
                baseline=dict(returncode=baseline_rc, counts=pytest_counts(baseline_output)),
                protected_tests_unchanged=protected_ok,
                infrastructure_error=model['returncode'] != 0 or model['timed_out'] or f2p_rc not in (0, 1),
                tests=dict(fail_to_pass=dict(passed=f2p_rc == 0, counts=pytest_counts(f2p_output),
                                            outcomes=tests, output=f2p_output),
                           pass_to_pass=dict(passed=preserved, note='Preservation of initially passing sample cases'),
                           full_suite=dict(passed=suite_rc == 0, output=suite_output, outcomes=final_suite)),
                reasoning=rt.memory.records() if rt.memory else [], workspace=str(workspace))
            result['conditions'][arm] = model
            swe._save_json(outdir / 'sample' / f'{arm}.json', model)
            agent_log('arm_end', status=model['status'], protected_tests_unchanged=protected_ok)
            print(f"  {model['status']}: {model['tests']['fail_to_pass']['counts']}", flush=True)
        except BaseException as exc:
            agent_log('arm_error', error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            if rt.memory:
                rt.memory.close()
    result['comparison'] = compare_pair(result['conditions'])
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--agent', choices=['codex', 'opencode', 'claude', 'ollama'], default='codex')
    ap.add_argument('--model', default=None, help='Codex defaults to gpt-6.1-sol; specify provider model for other agents')
    ap.add_argument('--reasoning-effort', default='medium')
    ap.add_argument('--suite', choices=['all', 'sample', 'matplotlib'], default='all')
    ap.add_argument('--outdir', default=None, help='Must be new/empty; automatic unique directory by default')
    ap.add_argument('--dataset', default=str(PROJECT / 'data/swe-bench-lite/data/test-00000-of-00001.parquet'))
    ap.add_argument('--count', type=int, default=5, help='Newest N Matplotlib tasks, executed Nth-most-recent first')
    ap.add_argument('--host-python', default='python3.9')
    ap.add_argument('--environment-dir', default=str(PROJECT / '.work/check-environments'))
    ap.add_argument('--native-cache', default=str(PROJECT / '.work/matplotlib-native-cache'),
                    help='Cache of native fixtures; missing local fixtures are built once automatically')
    ap.add_argument('--build-native', action='store_true', help='Build native extensions from source instead of using cached binaries')
    ap.add_argument('--cache-dir', default='~/.cache/gatekeeper-swebench/matplotlib.git')
    ap.add_argument('--max-turns', type=int, default=30)
    ap.add_argument('--model-timeout', type=int, default=300)
    ap.add_argument('--pytest-timeout', type=int, default=1800)
    ap.add_argument('--setup-timeout', type=int, default=1800)
    ap.add_argument('--memory', choices=['code', 'reasoning'], default='reasoning')
    ap.add_argument('--skip-unit-tests', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='Print ordered plan without invoking agents or tests')
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    if any(getattr(args, k) < 1 for k in ('count','max_turns','model_timeout','pytest_timeout','setup_timeout')):
        ap.error('counts, turns and timeouts must be positive')
    if args.build_native:
        args.native_cache = None
    if args.model is None and args.agent == 'codex':
        args.model = 'gpt-6.1-sol'
    if args.agent in ('opencode', 'ollama') and not args.model:
        ap.error('--model is required for OpenCode and Ollama')
    plan = dict(agent=args.agent, model=args.model, reasoning_effort=args.reasoning_effort,
                sample=args.suite in ('sample','all'), matplotlib=[])
    if args.suite != 'sample':
        tasks = list(reversed(swe.load_latest(args.dataset, args.count)))
        plan['matplotlib'] = [dict(rank=args.count-i, instance_id=t['instance_id'],
                                  order=['A without GateKeeper', 'B with GateKeeper']) for i,t in enumerate(tasks)]
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return 0
    if not shutil.which(args.agent):
        ap.error(f'{args.agent} CLI is not installed')
    outdir = Path(args.outdir or PROJECT / 'traces' / ('harness-check-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6])).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        ap.error('--outdir must be new or empty to prevent mixing harness revisions')
    outdir.mkdir(parents=True, exist_ok=True)
    report = dict(**plan, status='running', pairs=[], harness_root=str(PROJECT),
                  harness_commit=swe._run(['git','rev-parse','HEAD'], cwd=str(PROJECT)).stdout.strip())
    save_report(outdir, report)
    print(f'REPORTS: {outdir}', flush=True)
    def pair_done(pair):
        report['pairs'].append(pair)
        save_report(outdir, report)
        print('PAIR RESULT: ' + pair['comparison']['effect'], flush=True)
    try:
        if not args.skip_unit_tests:
            print('Running harness regression tests before live comparisons...', flush=True)
            test_env = os.environ.copy()
            test_env.pop('GATEKEEPER_MEMORY', None)
            proc = subprocess.run([sys.executable,'-m','pytest','-q','demoapp/tests','harness/tests'],
                                  cwd=PROJECT, env=test_env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (outdir/'unit-tests.log').write_text(proc.stdout)
            print(proc.stdout, flush=True)
            if proc.returncode:
                raise RuntimeError('Regression tests failed; no live comparisons started')
        if args.suite in ('sample','all'):
            pair = sample_pair(args, outdir)
            pair_done(pair)
            if any(r.get('infrastructure_error') for r in pair['conditions'].values()):
                raise RuntimeError('Sample agent/environment error; stopping before Matplotlib')
        if args.suite in ('matplotlib','all'):
            options = argparse.Namespace(**vars(args))
            options.outdir = str(outdir/'matplotlib')
            options.environment = 'host'
            options.platform = 'linux/amd64'
            options.docker_image_template = None
            options.oldest_first = True
            options.run_order = 'without-first'
            options.paired_check = True
            options.on_pair = pair_done
            if args.native_cache and Path(args.native_cache).expanduser().resolve() == PROJECT / '.work/matplotlib-native-cache':
                prepare(tasks, args.native_cache, Path(args.environment_dir).expanduser().resolve() / 'matplotlib-3.7',
                        swe._validate_host_python(args.host_python), PROJECT)
            result = swe.run_benchmark(options)
            if result.get('stopped_on_error'):
                raise RuntimeError('Matplotlib agent/environment error; stopped before the next datapoint')
        report['status'] = 'passed' if all(p['conditions']['with_gatekeeper']['status'] == 'PASS' for p in report['pairs']) else 'completed_with_unfixed_tasks'
        return 0 if report['status'] == 'passed' else 1
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        report['status'], report['error'] = 'error', str(exc)
        print('CHECK ERROR: ' + str(exc), file=sys.stderr, flush=True)
        return 2
    finally:
        save_report(outdir, report)
        print(f"Summary: {outdir/'comparison.md'}", flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
