"""Failure-focused retrieval and shared source-reading regressions."""
import json
import urllib.error

import pytest

from harness.context import retrieve, task_query
from harness.graph import build
from harness.gate import Gate
from harness.tools import Runtime, execute, TOOL_DOC, MAX_READ_LINES


def repo(tmp_path):
    (tmp_path/'service.py').write_text('''class Container:
    def __init__(self):
        self.current = 'item'

    def reset(self):
        self.discard()

    def discard(self):
        pass  # Bug: the current item survives reset.
''')
    (tmp_path/'scratch.py').write_text('class Scratch:\n    def reset(self): pass\n')
    (tmp_path/'tests').mkdir()
    (tmp_path/'tests/test_lifecycle.py').write_text('from service import Container\ndef test_reset():\n    box = Container()\n    box.reset()\n    assert box.current is None\n')
    (tmp_path/'tests/test_noise.py').write_text('\n'.join(
        f'def test_function_default_kwargs_{i}(): return None' for i in range(200)))
    return build(str(tmp_path),str(tmp_path/'.gatekeeper/graph.db'))


def test_retrieval_returns_source_and_call_path_instead_of_test_noise(tmp_path):
    graph=repo(tmp_path)
    query=task_query('Resetting a Container must discard the current item',
                     {'test':'tests/test_lifecycle.py::test_reset','exception':'AssertionError'})
    edges=list(graph.edges)
    text,metrics=retrieve(graph,query,8000,reasoning=False)
    assert 'service.py::Container.discard' in metrics['retrieved_entities']
    assert 'def discard(self)' in text
    assert 'Related calls:' in text
    assert not any('test_noise.py' in n for n in metrics['retrieved_entities'])
    assert len(metrics['retrieved_entities'])<=8
    assert len(metrics['source_excerpt_entities'])>0
    assert graph.edges==edges  # Ambiguous call candidates never become structural facts.
    graph.close()


def test_query_uses_failure_evidence_without_environment_noise_or_reprs(tmp_path):
    graph=repo(tmp_path)
    query=task_query('Container reset leaves an item',dict(
        test='tests/test_lifecycle.py::test_reset', frames=[('../../service.py',8,'discard')],
        detail='assert item is None', raw='OldRenderer warning: rebuild FreeType\n'
             'service.py:8: in discard\nE   assert item is None\n'),['tests/test_lifecycle.py::test_reset'])
    assert 'OldRenderer' not in query and 'FreeType' not in query
    assert 'service.py::discard' in query
    _,metrics=retrieve(graph,query,8000)
    assert 'service.py::Container.discard' in metrics['retrieved_entities']
    assert 'service.py::Container.__init__' in metrics['retrieved_entities']
    graph.close()


@pytest.mark.parametrize('budget',[0,1,25,150,500,2000,8000])
def test_context_budget_and_excerpts_are_bounded_and_labeled(tmp_path,budget):
    graph=repo(tmp_path)
    query=task_query('Container reset current item',selectors=['tests/test_lifecycle.py::test_reset'])
    text,metrics=retrieve(graph,query,budget,max_entities=4)
    assert len(text.encode('utf-8'))<=budget
    assert len(metrics['retrieved_entities'])<=4
    assert set(metrics['source_excerpt_entities'])<=set(metrics['retrieved_entities'])
    active=False
    for line in text.splitlines():
        if line.startswith('Code: '): active=True
        if line.startswith('  '): assert active
    graph.close()


def test_shared_reads_reach_late_symbols_and_validate_ranges(tmp_path):
    source='\n'*300+'class Owner:\n    @staticmethod\n    def release():\n        return "freed"\n'
    (tmp_path/'service.py').write_text(source)
    for mode in ('off','reasoning'):
        rt=Runtime(str(tmp_path),Gate(),memory_mode=mode)
        ok,text=execute(dict(tool='read_symbol',args=dict(path='service.py',name='Owner.release')),rt)
        assert ok and '@staticmethod' in text and 'return "freed"' in text
        assert 'lines 302-304' in text
        ok,text=execute(dict(tool='read_file',args=dict(path='service.py',start_line=303,end_line=304)),rt)
        assert ok and 'def release' in text and 'freed' in text
        assert not execute(dict(tool='read_file',args=dict(path='service.py',start_line=0)),rt)[0]
        if rt.memory: rt.memory.close()
    (tmp_path/'large.py').write_text('\n'.join('value = 1' for _ in range(500)))
    ok,text=execute(dict(tool='read_file',args=dict(path='large.py',start_line=200)),Runtime(str(tmp_path),Gate()))
    assert ok and len([l for l in text.splitlines() if not l.startswith('...')])==MAX_READ_LINES


def test_symbol_reads_reject_ambiguous_names(tmp_path):
    (tmp_path/'service.py').write_text('class A:\n    def reset(self): pass\nclass B:\n    def reset(self): pass\n')
    rt=Runtime(str(tmp_path),Gate())
    assert not execute(dict(tool='read_symbol',args=dict(path='service.py',name='reset')),rt)[0]
    assert execute(dict(tool='read_symbol',args=dict(path='service.py',name='B.reset')),rt)[0]


@pytest.mark.parametrize('agent',['codex','opencode','ollama'])
def test_managed_runner_uses_clean_query_but_keeps_tool_docs_in_prompt(tmp_path,monkeypatch,agent):
    from harness.task_benchmark import run_agent
    from types import SimpleNamespace
    graph=repo(tmp_path)
    query=task_query('Container reset',selectors=['tests/test_lifecycle.py::test_reset'])
    rt=Runtime(str(tmp_path),Gate(),memory=graph,memory_mode='reasoning',context_query=query)
    captured=[]
    def command(args,**kw):
        captured.append(args[-1]);return SimpleNamespace(returncode=1,stdout='',stderr='offline')
    def request(req,**kw):
        captured.append(req.data.decode());raise urllib.error.URLError('offline')
    monkeypatch.setattr('subprocess.run',command)
    monkeypatch.setattr('urllib.request.urlopen',request)
    monkeypatch.delenv('OLLAMA_HOST',raising=False)
    run_agent(agent,str(tmp_path),'mock',TOOL_DOC+'\nGeneric policy text',1,rt,1,'medium')
    stored=json.loads(graph.con.execute("SELECT payload FROM events WHERE kind='task' ORDER BY id DESC LIMIT 1").fetchone()[0])
    assert stored['text']==query and 'Available tools' not in stored['text']
    assert 'Available tools' in captured[0] and '[GateKeeper Context]' in captured[0]
    assert 'read_symbol' in captured[0]
    graph.close()


def test_same_class_candidates_bridge_globally_ambiguous_method_names(tmp_path):
    (tmp_path/'owner.py').write_text('''class Holder:
    def reset(self):
        self.drop()
    def drop(self):
        self.item = None
''')
    (tmp_path/'api.py').write_text('def drop(): pass\ndef reset(): pass\n')
    (tmp_path/'test_owner.py').write_text('from owner import Holder\ndef test_reset():\n    holder = Holder()\n    holder.reset()\n    assert holder.item is None\n')
    graph=build(str(tmp_path),str(tmp_path/'.gatekeeper/graph.db'))
    before=list(graph.edges)
    assert ('owner.py::Holder.reset','owner.py::Holder.drop','calls') not in before
    text,metrics=retrieve(graph,task_query('Reset holder item',selectors=['test_owner.py::test_reset']))
    assert 'owner.py::Holder.drop' in metrics['retrieved_entities']
    assert 'Source call candidate: owner.py::Holder.reset -> owner.py::Holder.drop' in text
    assert graph.edges==before
    graph.close()


def test_object_repr_does_not_change_ranked_entities(tmp_path):
    graph=repo(tmp_path)
    selectors=['tests/test_lifecycle.py::test_reset']
    plain=task_query('Container reset item',{'detail':'assert current is None'},selectors)
    noisy=task_query('Container reset item',{'detail':'assert current is None; <unrelated.Renderer object at 0x1234>'},selectors)
    assert retrieve(graph,plain)[1]['retrieved_entities']==retrieve(graph,noisy)[1]['retrieved_entities']
    graph.close()
