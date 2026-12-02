"""Failure-focused lexical retrieval, bounded call traversal and source excerpts."""
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time

STOP = set("the and for with from this that then when where which into none true false self test tests function functions file files source code path name args tool tools agent model task fix implement using available return returns import class python repository repo run read write def assert".split())


def task_query(task, failure=None, selectors=()):
    """Keep task evidence separate from tool docs, policies and interaction history."""
    failure = failure or {}
    parts = [*selectors, failure.get("test"), failure.get("exception"), failure.get("message"), failure.get("detail")]
    parts.extend(f"{file}::{func}" for file, _line, func in failure.get("frames", []))
    # Include traceback/assertion lines, not runner warnings or installation logs.
    if failure.get("raw"):
        parts.extend(line for line in failure["raw"].splitlines()
                     if re.match(r"\s*(?:E\s|FAILED\s|[\w./-]+\.py:\d+:)", line))
    focus = "\n".join(str(p) for p in parts if p)
    return str(task) + ("\n[Failure context]\n" + focus if focus else "")



def _terms(text):
    # Runtime object reprs identify the renderer used by the test, not the
    # ownership/lifecycle code responsible for the failure.
    text = re.sub(r"<[^>\n]*object at 0x[0-9a-fA-F]+>", " ", text)
    words = set()
    for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text):
        words.add(token.lower())
        split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", token)
        words.update(w.lower() for w in split.split("_"))
    return {w for w in words if len(w) > 2 and w not in STOP}


class _Sources:
    def __init__(self, graph):
        self.root = Path(graph.root).resolve() if getattr(graph, "root", None) else None
        self.cache = {}

    def get(self, file):
        if file not in self.cache:
            lines, scopes = [], {}
            if self.root:
                path = (self.root / file).resolve()
                try:
                    path.relative_to(self.root)
                    text = path.read_text(encoding="utf-8")
                    lines = text.splitlines()
                    for node in ast.walk(ast.parse(text)):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            scopes[node.lineno] = node
                except (OSError, ValueError, SyntaxError):
                    pass
            self.cache[file] = lines, scopes
        return self.cache[file]

    def span(self, meta):
        lines, scopes = self.get(meta["file"])
        line = meta.get("line", 1)
        node = scopes.get(line)
        if not node:
            return []
        return list(enumerate(lines[line - 1:node.end_lineno], line))

    def excerpt(self, meta, words, max_lines=12):
        span = self.span(meta)
        if not span:
            return []
        # Always show the declaration; concentrate the remaining window around
        # matching lines rather than the first 200 lines of a large module.
        node = self.get(meta['file'])[1].get(meta.get('line'))
        doc_end = 0
        if node and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            doc_end = node.body[0].end_lineno
        header = set(range(min(4, max(1,node.body[0].lineno-span[0][0])))) if node and node.body else {0}
        width = max(1, max_lines-len(header))
        weights = [(len(_terms(text) & words)*(.1 if number<=doc_end else 1)
                    + (.3 if number>doc_end and text.strip() and not text.lstrip().startswith('#') else 0))
                   for number,text in span]
        start = max(range(max(1, len(span)-width+1)),
                    key=lambda i: (sum(weights[i:i+width]), -i))
        chosen = sorted(header & set(range(len(span))) | set(range(start, min(start+width, len(span)))))
        output, prev = [], -1
        for i in chosen:
            if i > prev+1:
                output.append("  ...")
            number, text = span[i]
            output.append(f"  {number}: {text[:180]}" + (" ..." if len(text)>180 else ""))
            prev = i
        if chosen[-1] < len(span)-1:
            output.append("  ...")
        return output


def _rank(graph, query, records, max_entities, sources):
    words = _terms(query)
    documents = {n: _terms(m["name"] + " " + m["file"]) for n,m in graph.nodes.items()}
    frequency = Counter(w for terms in documents.values() for w in terms)
    def idf(word):
        return 1 + math.log((len(documents)+1)/(frequency[word]+1))
    focus = _terms(query.partition('[Failure context]')[2])
    weights = {w: idf(w)*(3 if w in focus else 1) for w in words}
    # Explicit failing selectors are seeds even when generic test vocabulary is
    # excluded from lexical scoring. Match exact IDs, never a whole test module.
    exact = set()
    for selector in re.findall(r"[\w./-]+\.py::[\w.\[\]:-]+", query):
        file, *names = selector.split("::")
        file = file.lstrip('./')
        symbol = ".".join(names).split("[",1)[0]
        nid = file + "::" + symbol
        if nid in graph.nodes:
            exact.add(nid)
        else:
            matches = [n for n,m in graph.nodes.items() if m['file'] == file and
                       (m['name'] == symbol or m['name'].endswith('.'+symbol))]
            if len(matches) == 1:
                exact.add(matches[0])
    # Use identifiers appearing in the actual failing test as additional hints.
    # These are lexical candidates, not newly asserted structural call edges.
    for nid in exact:
        for _, line in sources.span(graph.nodes[nid]):
            for word in _terms(line):
                if word not in weights:
                    weights[word] = idf(word) * .35
    def score(terms):
        return sum(weights.get(w,0) for w in terms)
    scores = {}
    for nid, meta in graph.nodes.items():
        value = 3*score(_terms(meta["name"])) + .5*score(_terms(meta["file"]))
        if meta["kind"] == "module":
            value *= .2
        is_test = any(part == "tests" or part.startswith("test_") for part in meta["file"].split("/"))
        if is_test and nid not in exact:
            value *= .08
        if nid in exact:
            value += 100
        scores[nid] = value
    # Inspect source only in the strongest candidate files, not the whole repo.
    files = []
    for nid in sorted(scores, key=lambda n:(-scores[n],n)):
        file = graph.nodes[nid]["file"]
        if scores[nid]>0 and file not in files:
            files.append(file)
        if len(files)>=8:
            break
    for nid, meta in graph.nodes.items():
        if meta["file"] in files and meta["kind"] == "function":
            span = sources.span(meta)
            body = _terms("\n".join(t for _,t in span))
            is_test = any(p == 'tests' or p.startswith('test_') for p in meta['file'].split('/'))
            factor = .025 if is_test and nid not in exact else .3
            scores[nid] += factor*score(body)/max(1,math.sqrt(len(body)/50))
    for record in records:
        boost = score(_terms(record["text"]))
        for ref in record["refs"]:
            if ref in scores:
                scores[ref] += boost
    # A failing test may call a common method name (clear, remove, save) for
    # which the conservative graph has no resolved call edge. Rank at most two
    # lexical targets per ambiguous call as hypotheses; do not store new edges.
    functions = defaultdict(list)
    for nid,meta in graph.nodes.items():
        if meta['kind'] == 'function':
            functions[meta['name'].rsplit('.',1)[-1]].append(nid)
    call_hints = set()
    for nid in exact:
        meta = graph.nodes[nid]
        if not meta['name'].rsplit('.',1)[-1].startswith('test_'):
            continue
        node = sources.get(meta['file'])[1].get(meta.get('line'))
        if node is None:
            continue
        calls = sorted((n for n in ast.walk(node) if isinstance(n,ast.Call)),
                       key=lambda n:(n.lineno,n.col_offset))
        for index,call in enumerate(calls):
            name = call.func.attr if isinstance(call.func,ast.Attribute) else call.func.id if isinstance(call.func,ast.Name) else ''
            targets = functions[name]
            if len(targets)>1:
                targets = sorted(targets,key=lambda n:(-scores[n],n))[:2]
                for target in targets:
                    scores[target] = max(scores[target],scores[nid]*(.3+.3*index/max(1,len(calls)-1))+scores[target]*.25)
                    call_hints.add(target)
    # Initializers explain state used by a failing method, without pretending
    # that a constructor-to-method call edge was observed.
    initializers = set()
    for nid in exact:
        meta = graph.nodes[nid]
        if '.' in meta['name']:
            owner = meta['name'].rsplit('.',1)[0]
            initializer = meta['file']+'::'+owner+'.__init__'
            if initializer in scores:
                scores[initializer] = max(scores[initializer],scores[nid]*.8)
                initializers.add(initializer)
    ranked = sorted((n for n in scores if scores[n]>0),key=lambda n:(-scores[n],n))
    seeds = list(sorted(exact))
    for nid in ranked:
        if nid not in seeds:
            seeds.append(nid)
        if len(seeds)>=4:
            break
    # Module containment fans out to hundreds of unrelated tests. Expand only
    # calls/imports, with decaying weight and a bounded frontier at each hop.
    outgoing, incoming = defaultdict(set), defaultdict(set)
    for src,dst,kind in graph.edges:
        if kind in ("calls", "imports"):
            outgoing[src].add(dst);incoming[dst].add(src)
    source_hints = set()
    def add_source_hints(src):
        meta = graph.nodes[src]
        if meta['kind'] != 'function' or '.' not in meta['name']:
            return
        owner = meta['name'].rsplit('.',1)[0]
        node = sources.get(meta['file'])[1].get(meta.get('line'))
        if not node:
            return
        for call in ast.walk(node):
            if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Attribute):
                continue
            receiver = call.func.value
            target_owners = []
            if isinstance(receiver,ast.Name) and receiver.id in ('self','cls'):
                target_owners = [owner]
            elif isinstance(receiver,ast.Call) and isinstance(receiver.func,ast.Name) and receiver.func.id == 'super':
                class_meta = graph.nodes.get(meta['file']+'::'+owner)
                cls = sources.get(meta['file'])[1].get(class_meta['line']) if class_meta else None
                if isinstance(cls,ast.ClassDef):
                    target_owners = [base.id for base in cls.bases if isinstance(base,ast.Name)]
            for candidate_owner in target_owners:
                dst = meta['file']+'::'+candidate_owner+'.'+call.func.attr
                if dst in graph.nodes and dst != src:
                    outgoing[src].add(dst)
                    source_hints.add((src,dst))
    candidates = {n:scores[n] for n in set(seeds) | initializers | call_hints}
    frontier = list(candidates)
    for depth in (1,2):
        nxt = set()
        previous = dict(candidates)
        for src in frontier:
            add_source_hints(src)
            for neighbors,decay in ((outgoing[src],.65),(incoming[src],.2)):
                for dst in neighbors:
                    if dst in graph.nodes:
                        value = previous[src]*decay + scores.get(dst,0)*.15
                        candidates[dst] = max(candidates.get(dst,0),value)
                        nxt.add(dst)
        frontier = sorted(nxt,key=lambda n:(-candidates[n],n))[:24]
    # Retain lexical candidates too, but don't allow high lexical scores to
    # crowd out direct callees of a relevant lifecycle method.
    for nid in ranked[:24]:
        candidates[nid] = max(candidates.get(nid,0),scores[nid]*.65)
    ordered = sorted(candidates,key=lambda n:(-candidates[n],n))
    selected, per_file = [], Counter()
    for nid in ordered:
        meta=graph.nodes[nid]
        if per_file[meta["file"]]>=4 and nid not in exact:
            continue
        selected.append(nid);per_file[meta["file"]]+=1
        if len(selected)>=max_entities:
            break
    return selected, set(weights), dict(candidate_count=len(candidates), seed_entities=seeds, ambiguous_call_candidates=sorted(call_hints),
        source_call_candidates=[list(edge) for edge in sorted(source_hints) if edge[0] in selected and edge[1] in selected],
        ranked_candidates=[dict(entity=n,score=round(candidates[n],3)) for n in ordered[:24]])


def retrieve(graph, task, token_budget=8000, reasoning=True, max_entities=8):
    started = time.monotonic()
    limit = max(0, token_budget)
    records = graph.records() if reasoning else []
    if reasoning:
        records += [dict(id=c.id, text=c.text, kind=c.kind, refs=[c.anchor],
                         status=c.status, session="source annotation", falsifier=c.falsifier) for c in graph.claims]
    sources = _Sources(graph)
    selected, words, metrics = _rank(graph,task,records,max(1,max_entities),sources)
    blocks = [(nid, sources.excerpt(graph.nodes[nid], words)) for nid in selected]
    reasoning_lines = []
    hashes = dict(graph.con.execute("SELECT path,hash FROM files"))
    for r in records:
        if set(r["refs"]) & set(selected) or any(w in r["text"].lower() for w in words):
            reasoning_lines.append(f"{r['kind']} {r['id']} [{r['status']}] session={r['session']}: {r['text']}")
            for session, payload in graph.con.execute(
                    "SELECT session,payload FROM events WHERE kind='verification' ORDER BY id DESC LIMIT 20"):
                data = json.loads(payload)
                tests = data.get("record_tests", {}).get(r["id"], [])
                if data.get("evidence_version") == 2 and tests:
                    outcomes = [t for t in data.get("tests", []) if t["nodeid"] in tests]
                    files = {t.split("::")[0] for t in tests}
                    files.update(graph.nodes[ref]["file"] for ref in r["refs"] if ref in graph.nodes)
                    versions = {p: h for p, h in data.get("file_hashes", {}).items() if p in files}
                    historical = r["status"] == "STALE" or any(hashes.get(p) != h for p, h in versions.items())
                    evidence = dict(session=session, source=data.get("source"), tests=outcomes,
                                    suite_passed=data.get("passed"),
                                    protected_files_changed=data.get("protected_files_changed", []),
                                    historical=historical, file_hashes=versions)
                    reasoning_lines.append("Test evidence (static link; not proof of claim): " + json.dumps(evidence))
            for payload, in graph.con.execute("SELECT payload FROM events WHERE kind='probe' ORDER BY id DESC LIMIT 20"):
                data = json.loads(payload)
                if data.get("claim_id") == r["id"]:
                    reasoning_lines.append("Probe evidence: " + payload)
    # Reserve a bounded part for reasoning, then share the remaining source
    # budget across entities. Never print a source fragment without its label.
    output, used = [], 0
    def append(line):
        nonlocal used
        cost = len((line+"\n").encode("utf-8"))
        if used + cost > limit:
            return False
        output.append(line);used += cost
        return True
    append("[GateKeeper Context]")
    note_bytes = 0
    for line in reasoning_lines:
        size = len((line+"\n").encode("utf-8"))
        if note_bytes+size <= limit//3 and append(line):
            note_bytes += size
    included, excerpts = [], []
    for index,(nid,snippet) in enumerate(blocks):
        label = "Code: "+nid
        if not append(label):
            continue
        included.append(nid)
        reserved = sum(len(("Code: "+n+"\n").encode("utf-8")) for n,_ in blocks[index+1:])
        quota = max(0,(limit-used-reserved)//max(1,len(blocks)-index))
        end = used+quota
        for line in snippet:
            if used+len((line+"\n").encode("utf-8")) > end:
                append("  ...")
                break
            if append(line) and line != "  ..." and nid not in excerpts:
                excerpts.append(nid)
    relations = 0
    for src,dst,kind in graph.edges:
        if kind in ("calls","imports") and src in included and dst in included and relations < 10:
            if append(f"Related {kind}: {src} -> {dst}"):
                relations += 1
    for src,dst in metrics.get('source_call_candidates', []):
        if src in included and dst in included and relations < 10:
            if append(f"Source call candidate: {src} -> {dst}"):
                relations += 1
    text = "\n".join(output)
    metrics.update(context_tokens_upper_bound=len(text.encode("utf-8")),
                   retrieved_entities=included, source_excerpt_entities=excerpts,
                   token_budget=limit, max_entities=max_entities, retrieval_seconds=time.monotonic()-started)
    return text, metrics
