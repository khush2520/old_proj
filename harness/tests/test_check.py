import json
from types import SimpleNamespace

from harness.evaluation import pytest_counts, compare_pair
from harness.check import main
from harness import swebench_lite as swe
from harness.task_benchmark import _run_codex, _run_claude
from harness.tools import Runtime
from harness.gate import Gate


def condition(before='3 failed', after='1 failed, 2 passed', status='FAIL', **extra):
    return dict(status=status, baseline=dict(counts=pytest_counts(before)),
                tests=dict(fail_to_pass=dict(counts=pytest_counts(after)),
                           pass_to_pass=dict(passed=True)),
                protected_tests_unchanged=True, **extra)


def test_partial_full_and_infrastructure_comparisons():
    a = condition(after='2 failed, 1 passed')
    b = condition(after='1 failed, 2 passed')
    result = compare_pair(dict(without_gatekeeper=a, with_gatekeeper=b))
    assert result['positive_effect'] and result['arms']['with_gatekeeper']['fix_level'] == 'some_fixes'
    b = condition(after='3 passed', status='PASS')
    assert compare_pair(dict(without_gatekeeper=a, with_gatekeeper=b))['effect'] == 'positive: entirely fixed'
    assert compare_pair(dict(without_gatekeeper=b, with_gatekeeper=b))['positive_effect'] is False
    error = condition(after='1 error', infrastructure_error=True)
    assert compare_pair(dict(without_gatekeeper=error, with_gatekeeper=b))['positive_effect'] is None
    assert pytest_counts('logs\n1 failed, 2 passed, 3 skipped in 1s')['passed'] == 2
    assert pytest_counts('process timed out') is None


def test_dry_run_uses_requested_agent_and_oldest_of_newest_first(monkeypatch, capsys):
    monkeypatch.setattr(swe, 'load_latest', lambda *args: [dict(instance_id=str(i)) for i in range(1,6)])
    assert main(['--dry-run', '--agent','codex']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['model'] == 'gpt-6.1-sol' and plan['reasoning_effort'] == 'medium'
    assert [t['rank'] for t in plan['matplotlib']] == [5,4,3,2,1]
    assert [t['instance_id'] for t in plan['matplotlib']] == ['5','4','3','2','1']


def test_codex_finish_uses_managed_test_environment(tmp_path, monkeypatch):
    events = json.dumps(dict(type='item.completed', item=dict(type='agent_message',
                        text=json.dumps(dict(tool='finish_subtask', args={})))))
    commands = []
    monkeypatch.setattr('harness.task_benchmark.subprocess.run',
                        lambda command, **kw: commands.append(command) or SimpleNamespace(returncode=0,stdout=events,stderr=''))
    calls = []
    rt = Runtime(str(tmp_path), Gate(), test_runner=lambda selector, fail_fast:
                 calls.append((selector,fail_fast)) or (0,'passed'))
    result = _run_codex(str(tmp_path),'gpt-6.1-sol','prompt',10,rt,1,'medium')
    assert result['returncode'] == 0 and calls == [(None,True)]
    assert 'model_reasoning_effort="medium"' in commands[0]


def test_claude_adapter_disables_native_tools_and_parses_usage(tmp_path, monkeypatch):
    envelope = json.dumps(dict(result=json.dumps(dict(tool='read_file',args=dict(path='x.py'))),
                              usage=dict(input_tokens=5,cache_read_input_tokens=3,output_tokens=2)))
    (tmp_path/'x.py').write_text('x=1')
    commands=[]
    monkeypatch.setattr('harness.task_benchmark.subprocess.run', lambda command, **kw:
                        commands.append(command) or SimpleNamespace(returncode=0,stdout=envelope,stderr=''))
    result=_run_claude(str(tmp_path),None,'prompt',10,Runtime(str(tmp_path),Gate()),1,'medium')
    assert commands[0][commands[0].index('--tools')+1] == ''
    assert '--strict-mcp-config' in commands[0]
    assert result['input_tokens'] == 8 and result['output_tokens'] == 2
    assert result['actions'][0]['ok']


def test_matplotlib_pairs_complete_before_next_task(tmp_path, monkeypatch):
    dataset=tmp_path/'tasks.parquet';dataset.touch()
    rows=[dict(instance_id='new',created_at='2',version='3.7',base_commit='x',
               FAIL_TO_PASS=['test_x.py::test_new'],PASS_TO_PASS=['test_x.py::test_old'],problem_statement='fix'),
          dict(instance_id='old',created_at='1',version='3.7',base_commit='y',
               FAIL_TO_PASS=['test_x.py::test_new'],PASS_TO_PASS=['test_x.py::test_old'],problem_statement='fix')]
    monkeypatch.setattr(swe,'load_latest',lambda *args: rows.copy())
    monkeypatch.setattr(swe,'_validate_host_python',lambda p:p)
    monkeypatch.setattr(swe,'_ensure_mirror',lambda p:p)
    monkeypatch.setattr(swe.shutil,'which',lambda p:p)
    def install(mirror,workspace,task):
        workspace.mkdir();(workspace/'x.py').write_text('def f(): return 1\n')
    monkeypatch.setattr(swe,'_install_test_patch',install)
    monkeypatch.setattr(swe,'_git',lambda *a:'')
    monkeypatch.setattr(swe,'_run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout=''))
    class Runner:
        def __init__(self,*a):
            assert a[1].is_absolute()
            self.calls=0
        def start(self): pass
        def close(self): pass
        def sync_file(self,rel): pass
        def run(self,*a,**kw):
            self.calls+=1
            return (1,'1 failed') if self.calls==1 else (0,'1 passed')
    monkeypatch.setattr(swe,'HostPytestRunner',Runner)
    order=[]
    def agent(name,ws,model,prompt,timeout,rt,turns,effort):
        order.append((ws.split('/')[-2],ws.split('/')[-1]))
        assert (rt.memory is not None) == ws.endswith('with_gatekeeper')
        return dict(tool_calls=0,input_tokens=0,output_tokens=0,returncode=0,timed_out=False,
                    duration_seconds=0,stderr='',actions=[])
    monkeypatch.setattr(swe,'run_agent',agent)
    pairs=[]
    def on_pair(task):
        assert len(order)==2*(len(pairs)+1)
        pairs.append(task['instance_id'])
    args=SimpleNamespace(dataset=str(dataset),outdir=str(tmp_path/'out'),cache_dir=str(tmp_path/'cache'),
         count=2,agent='codex',model='gpt-6.1-sol',reasoning_effort='medium',environment='host',
         host_python='python3.9',environment_dir='relative-env',docker_image_template=None,platform=None,
         pytest_timeout=10,setup_timeout=10,model_timeout=10,max_turns=1,oldest_first=True,
         run_order='without-first',paired_check=True,on_pair=on_pair,memory='reasoning')
    result=swe.run_benchmark(args)
    assert pairs==['old','new']
    assert order==[(t,arm) for t in ['old','new'] for arm in ['without_gatekeeper','with_gatekeeper']]
    assert len(result['tasks'])==2


def test_native_cache_reuses_only_binaries_and_rejects_mismatched_sources(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    workspace, reference, environment = [tmp_path / n for n in ('fresh', 'built', 'env')]
    for root in (workspace, reference):
        (root/'lib/matplotlib').mkdir(parents=True)
        (root/'src').mkdir()
        (root/'src/native.cpp').write_text('same native source')
    (workspace/'lib/matplotlib/service.py').write_text('fresh task source')
    (reference/'lib/matplotlib/service.py').write_text('different old Python source')
    (reference/'lib/matplotlib/ft2font.test.so').write_bytes(b'cached native binary')
    environment.mkdir();marker=environment/'.gk-swebench-base-installed';marker.touch()
    monkeypatch.setattr(swe,'_git',lambda command,*a:'base' if command[0]=='rev-parse' else 'src/native.cpp')
    monkeypatch.setattr(swe,'_run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout='.test.so\n'))
    monkeypatch.setattr(swe.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout=str(workspace/'lib/matplotlib/__init__.py')))
    runner=swe.HostPytestRunner(workspace,environment,'python3.9',10,'task','arm',10,native_cache=reference)
    runner._start_from_native_cache(marker)
    assert (workspace/'lib/matplotlib/ft2font.test.so').read_bytes()==b'cached native binary'
    assert (workspace/'lib/matplotlib/service.py').read_text()=='fresh task source'
    assert runner.env['PYTHONPATH']==str(workspace/'lib')
    (reference/'src/native.cpp').write_text('changed native source')
    with pytest.raises(RuntimeError,match='source mismatch'):
        runner._start_from_native_cache(marker)


def test_intenum_compatibility_keeps_values_and_dataset_selector_names(tmp_path):
    import subprocess,sys
    from pathlib import Path
    (tmp_path/'test_ids.py').write_text(
        'from enum import IntEnum\n'
        'import pytest\n'
        'class MouseButton(IntEnum):\n'
        '    LEFT=1\n'
        '    def __str__(self): return "MouseButton.LEFT"\n'
        '@pytest.mark.parametrize("button", [MouseButton.LEFT])\n'
        'def test_button(button): assert button is MouseButton.LEFT\n')
    bootstrap="import runpy,sys,pytest; p=runpy.run_path(sys.argv[1])['CompatIDs'](); sys.exit(pytest.main(sys.argv[2:],plugins=[p]))"
    result=subprocess.run([sys.executable,'-c',bootstrap,
                          str(Path(swe.__file__).with_name('pytest_compat.py')),
                          '-q','test_ids.py::test_button[1]'],cwd=tmp_path,text=True,capture_output=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert '1 passed' in result.stdout


def test_truncated_selector_expands_all_matching_cases_without_weakening_tests(tmp_path, monkeypatch):
    runner = swe.HostPytestRunner(tmp_path,tmp_path/'env','python',10,'task','arm',10)
    captured=[]
    def execute(command,**kw):
        captured.append(command)
        if '--collect-only' in command:
            return SimpleNamespace(returncode=0,stdout='test_x.py::test_pick[axes fraction-draw]\ntest_x.py::test_pick[axes pixels-draw]\ntest_x.py::test_pick[data-draw]\n')
        return SimpleNamespace(returncode=0,stdout='3 passed')
    monkeypatch.setattr(swe.subprocess,'run',execute)
    code,out=runner.run(['test_x.py::test_pick[axes','test_x.py::test_pick[data-draw]'])
    assert code==0
    assert captured[-1][-3:]==['test_x.py::test_pick[axes fraction-draw]',
                              'test_x.py::test_pick[axes pixels-draw]', 'test_x.py::test_pick[data-draw]']
    assert len(runner.selector_aliases['test_x.py::test_pick[axes'])==2
