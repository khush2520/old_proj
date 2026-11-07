"""Repository graph: files, symbols, calls, tests, and declared claims.

Deliberately boring. Python's `ast` + SQLite. No tree-sitter, no LSP, no graph
database. The graph only has to route from a failing test to candidate claims;
the probe does the believing.
"""
from __future__ import annotations

import ast
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field

CLAIM_RE = re.compile(
    r"#\s*@(assumes|contract|invariant)\s+(.+?)(?:\s+inject=([A-Za-z_][A-Za-z0-9_]*))?\s*$"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
  id TEXT PRIMARY KEY, kind TEXT, name TEXT, file TEXT, line INT, mtime REAL
);
CREATE TABLE IF NOT EXISTS edges (
  src TEXT, dst TEXT, kind TEXT
);
CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY, text TEXT, kind TEXT, anchor TEXT, falsifier TEXT,
  status TEXT, file TEXT, line INT, mtime REAL
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
"""


@dataclass
class Claim:
    id: str
    text: str
    kind: str
    anchor: str
    falsifier: str | None
    status: str
    file: str
    line: int
    mtime: float


@dataclass
class Graph:
    nodes: dict[str, dict] = field(default_factory=dict)
    edges: list[tuple[str, str, str]] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    con: sqlite3.Connection | None = None
    _adj: dict[str, set[str]] = field(default_factory=dict)

    # ---------------------------------------------------------------- queries
    def adjacency(self):
        if not self._adj:
            for src, dst, kind in self.edges:
                if kind != "calls":
                    continue
                self._adj.setdefault(src, set()).add(dst)
                self._adj.setdefault(dst, set()).add(src)
        return self._adj

    def distance(self, start: str, targets: set[str], max_depth: int = 4) -> int:
        """Undirected hop distance over call edges. 99 if unreachable."""
        if start in targets:
            return 0
        adj = self.adjacency()
        seen = {start}
        frontier = [start]
        for depth in range(1, max_depth + 1):
            nxt = []
            for node in frontier:
                for nb in adj.get(node, ()):
                    if nb in seen:
                        continue
                    if nb in targets:
                        return depth
                    seen.add(nb)
                    nxt.append(nb)
            frontier = nxt
        return 99

    def frames_to_nodes(self, frames) -> set[str]:
        out = set()
        for file, _line, func in frames:
            for nid, meta in self.nodes.items():
                if meta["kind"] != "function":
                    continue
                if meta["file"] != file:
                    continue
                if meta["name"] == func or meta["name"].endswith("." + func):
                    out.add(nid)
        return out

    def call_path(self, start: str, goal: str, max_depth: int = 6) -> list[str]:
        """Shortest path over call edges, for the evidence bundle."""
        prev = {start: None}
        frontier = [start]
        for _ in range(max_depth):
            nxt = []
            for node in frontier:
                for nb in self.adjacency().get(node, ()):
                    if nb in prev:
                        continue
                    prev[nb] = node
                    if nb == goal:
                        path, cur = [], nb
                        while cur is not None:
                            path.append(cur)
                            cur = prev[cur]
                        return list(reversed(path))
                    nxt.append(nb)
            frontier = nxt
        return []


def _walk_py(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))]
        for name in sorted(filenames):
            if name.endswith(".py"):
                path = os.path.join(dirpath, name)
                yield os.path.relpath(path, root).replace(os.sep, "/"), path


def _structure(root: str, db_path: str = ":memory:", files=None) -> Graph:
    root = os.path.abspath(root)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    graph = Graph(con=con)

    parsed = []
    for rel, path in _walk_py(root):
        if files is not None and rel not in files:
            continue
        try:
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
        except (SyntaxError, UnicodeDecodeError):
            continue
        parsed.append((rel, path, tree, src.splitlines(), os.path.getmtime(path)))

    funcs: dict[str, list[str]] = {}
    scopes: list[tuple[str, ast.AST, list[str]]] = []

    # pass 1: nodes
    for rel, path, tree, lines, mtime in parsed:
        mid = f"mod::{rel}"
        graph.nodes[mid] = {"id": mid, "kind": "module", "name": rel, "file": rel,
                            "line": 1, "mtime": mtime}

        def visit(node, prefix, rel=rel, mtime=mtime):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = prefix + child.name
                    nid = f"{rel}::{qual}"
                    graph.nodes[nid] = {"id": nid, "kind": "function", "name": qual,
                                        "file": rel, "line": child.lineno, "mtime": mtime}
                    funcs.setdefault(child.name, []).append(nid)
                    scopes.append((rel, child, lines))
                    visit(child, qual + ".")
                elif isinstance(child, ast.ClassDef):
                    qual = prefix + child.name
                    nid = f"{rel}::{qual}"
                    graph.nodes[nid] = {"id": nid, "kind": "class", "name": qual,
                                        "file": rel, "line": child.lineno, "mtime": mtime}
                    graph.edges.append((mid, nid, "contains"))
                    visit(child, qual + ".")
                else:
                    visit(child, prefix)

        visit(tree, "")

    # pass 2: call edges resolved by unique bare name
    seen_edges = set()
    for rel, fn, _lines in scopes:
        src_id = None
        for nid, meta in graph.nodes.items():
            if meta["file"] == rel and meta["line"] == fn.lineno and meta["kind"] == "function":
                src_id = nid
                break
        if src_id is None:
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                continue
            targets = funcs.get(name, [])
            if len(targets) == 1 and targets[0] != src_id:
                edge = (src_id, targets[0], "calls")
                if edge not in seen_edges:
                    seen_edges.add(edge)
                    graph.edges.append(edge)

    # pass 3: which symbols do the tests reach (depth 2)?
    covered: set[str] = set()
    adj = {}
    for s, d, k in graph.edges:
        if k == "calls":
            adj.setdefault(s, set()).add(d)
    for nid, meta in graph.nodes.items():
        if meta["kind"] != "function" or not meta["name"].split(".")[-1].startswith("test_"):
            continue
        frontier, depth = [nid], 0
        while frontier and depth < 3:
            nxt = []
            for node in frontier:
                for nb in adj.get(node, ()):
                    if nb not in covered:
                        covered.add(nb)
                        nxt.append(nb)
            frontier, depth = nxt, depth + 1

    # pass 4: claims, anchored to the enclosing function
    for rel, path, tree, lines, mtime in parsed:
        for fn, lines_ in [(f, l) for (r, f, l) in scopes if r == rel]:
            start = fn.lineno - 1
            end = getattr(fn, "end_lineno", fn.lineno + 40) or len(lines_)
            anchor = None
            for nid, meta in graph.nodes.items():
                if (meta["file"] == rel and meta["kind"] == "function"
                        and meta["line"] == fn.lineno):
                    anchor = nid
                    break
            if anchor is None:
                continue
            for i in range(start, min(end, len(lines_))):
                m = CLAIM_RE.search(lines_[i])
                if not m:
                    continue
                kind, text, falsifier = m.group(1), m.group(2).strip(), m.group(3)
                cid = f"{anchor}#{i + 1}"
                status = "covered" if anchor in covered else "untested"
                graph.claims.append(Claim(
                    id=cid, text=text, kind=kind, anchor=anchor,
                    falsifier=falsifier, status=status,
                    file=rel, line=i + 1, mtime=mtime,
                ))

    # persist
    for meta in graph.nodes.values():
        con.execute("INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?,?)",
                    (meta["id"], meta["kind"], meta["name"], meta["file"],
                     meta["line"], meta["mtime"]))
    for src, dst, kind in graph.edges:
        con.execute("INSERT INTO edges VALUES (?,?,?)", (src, dst, kind))
    for c in graph.claims:
        con.execute("INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?,?,?,?)",
                    (c.id, c.text, c.kind, c.anchor, c.falsifier, c.status,
                     c.file, c.line, c.mtime))
    con.commit()
    return graph


# Persistent storage is opt-in; legacy in-memory graphs retain their semantics.
import hashlib
import json
import time
import uuid

MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, hash TEXT, facts TEXT);
CREATE TABLE IF NOT EXISTS reasoning (
 id TEXT PRIMARY KEY, text TEXT, kind TEXT, refs TEXT, status TEXT, session TEXT
);
CREATE TABLE IF NOT EXISTS reasoning_metadata (id TEXT PRIMARY KEY, falsifier TEXT);
CREATE TABLE IF NOT EXISTS requested_refs (id TEXT PRIMARY KEY, refs TEXT);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY, session TEXT, kind TEXT, payload TEXT
);
"""


class PersistentGraph(Graph):
    def __init__(self, root, db_path):
        super().__init__()
        self.root = os.path.abspath(root)
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.con = sqlite3.connect(db_path)
        self.con.executescript(SCHEMA + MEMORY_SCHEMA)
        self.nodes = {row[0]: dict(zip(("id", "kind", "name", "file", "line", "mtime"), row))
                      for row in self.con.execute("SELECT * FROM nodes")}
        self.edges = list(self.con.execute("SELECT * FROM edges"))
        self.session = uuid.uuid4().hex
        self.sync()

    def event(self, kind, **payload):
        self.con.execute("INSERT INTO events(session,kind,payload) VALUES (?,?,?)",
                         (self.session, kind, json.dumps(payload, default=str)))
        self.con.commit()

    def sync(self):
        started = time.monotonic()
        old = {p: (h, json.loads(f)) for p, h, f in
               self.con.execute("SELECT path,hash,facts FROM files")}
        current = {}
        changed = set()
        for rel, path in _walk_py(self.root):
            digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if rel in old and old[rel][0] == digest:
                current[rel] = old[rel][1]
                continue
            changed.add(rel)
            partial = _structure(self.root, files={rel})
            # Store unresolved call names so global resolution can be refreshed
            # without reparsing unchanged files.
            calls, imports = [], []
            try:
                tree = ast.parse(open(path, encoding="utf-8").read())
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                                 else [node.module or ""])
                        imports.extend(names)
                for nid, meta in partial.nodes.items():
                    if meta["kind"] != "function":
                        continue
                    fn = next(n for n in ast.walk(tree) if isinstance(
                        n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno == meta["line"])
                    for n in ast.walk(fn):
                        if isinstance(n, ast.Call):
                            name = (n.func.id if isinstance(n.func, ast.Name) else
                                    n.func.attr if isinstance(n.func, ast.Attribute) else None)
                            if name:
                                calls.append((nid, name))
            except (SyntaxError, UnicodeDecodeError):
                pass
            facts = dict(nodes=partial.nodes, calls=calls, imports=imports,
                         claims=[vars(c) for c in partial.claims])
            partial.con.close()
            current[rel] = facts
            self.con.execute("INSERT OR REPLACE INTO files VALUES (?,?,?)",
                             (rel, digest, json.dumps(facts)))
        changed.update(set(old) - set(current))
        for rel in set(old) - set(current):
            self.con.execute("DELETE FROM files WHERE path=?", (rel,))
        # Impact follows the previous graph, including callers and importers.
        affected = {nid for nid, m in self.nodes.items() if m["file"] in changed}
        for _ in range(2):
            previous = set(affected)
            affected.update(s for s, d, k in self.edges if d in previous)
        self.nodes, self.edges, self.claims, self._adj = {}, [], [], {}
        for facts in current.values():
            self.nodes.update(facts["nodes"])
            self.claims.extend(Claim(**c) for c in facts["claims"])
        functions = {}
        modules = {}
        for nid, m in self.nodes.items():
            if m["kind"] == "function":
                functions.setdefault(m["name"].split(".")[-1], []).append(nid)
            if m["kind"] == "module":
                modules[m["file"].removesuffix(".py").replace("/", ".")] = nid
            else:
                self.edges.append(("mod::" + m["file"], nid, "contains"))
        for rel, facts in current.items():
            for src, name in facts["calls"]:
                targets = functions.get(name, [])
                if len(targets) == 1 and targets[0] != src:
                    self.edges.append((src, targets[0], "calls"))
            for name in facts["imports"]:
                if name in modules:
                    self.edges.append(("mod::" + rel, modules[name], "imports"))
        self.edges = sorted(set(self.edges))
        for rid, refs in self.con.execute("SELECT id,refs FROM reasoning"):
            refs = json.loads(refs)
            if any(r in affected or self.nodes.get(r, {}).get("file") in changed
                   or r.removeprefix("mod::") in changed for r in refs):
                self.con.execute("UPDATE reasoning SET status='STALE' WHERE id=?", (rid,))
        self.con.execute("DELETE FROM nodes")
        self.con.execute("DELETE FROM edges")
        self.con.execute("DELETE FROM claims")
        self.con.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?)", [
            tuple(m[k] for k in ("id", "kind", "name", "file", "line", "mtime"))
            for m in self.nodes.values()])
        self.con.executemany("INSERT INTO edges VALUES (?,?,?)", self.edges)
        self.con.executemany("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?)", [
            tuple(vars(c).values()) for c in self.claims])
        for rid, refs in self.con.execute("SELECT id,refs FROM requested_refs"):
            validated = self.resolve(json.loads(refs))
            self.con.execute("UPDATE reasoning SET refs=? WHERE id=?", (json.dumps(validated), rid))
        git_diff = []
        if os.path.exists(os.path.join(self.root, ".git")):
            try:
                result = subprocess.run(["git", "-C", self.root, "diff", "--name-status", "HEAD", "--"],
                                        capture_output=True, text=True, timeout=5, check=False)
                if result.returncode == 0:
                    git_diff = result.stdout.splitlines()
            except (OSError, subprocess.TimeoutExpired):
                pass  # Hashes remain authoritative, including untracked files.
        self.event("graph_update", changed=sorted(changed), git_diff=git_diff,
                   seconds=time.monotonic() - started, entities=len(self.nodes))
        return sorted(changed)

    def resolve(self, refs):
        validated = []
        for ref in refs:
            if ref in self.nodes:
                validated.append(ref)
            elif "mod::" + ref in self.nodes:
                validated.append("mod::" + ref)
            else:
                matches = [n for n, m in self.nodes.items() if m["name"] == ref or
                           m["file"].removesuffix(".py").replace("/", ".") + "." + m["name"] == ref]
                if len(matches) == 1:
                    validated.extend(matches)
        return sorted(set(validated))

    def record(self, text, kind="assumes", refs=(), falsifier=None):
        validated = self.resolve(refs)
        rid = "R" + uuid.uuid4().hex[:12]
        self.con.execute("INSERT INTO reasoning VALUES (?,?,?,?,?,?)",
                         (rid, text, kind, json.dumps(validated), "PROPOSED", self.session))
        self.con.execute("INSERT INTO requested_refs VALUES (?,?)", (rid, json.dumps(list(refs))))
        self.con.execute("INSERT INTO reasoning_metadata VALUES (?,?)", (rid, falsifier))
        self.event("reasoning", id=rid, kind_name=kind, refs=validated)
        return rid

    def records(self):
        return [dict(id=i, text=t, kind=k, refs=json.loads(r), status=s, session=ss, falsifier=f)
                for i, t, k, r, s, ss, f in self.con.execute(
                    "SELECT r.*,m.falsifier FROM reasoning r LEFT JOIN reasoning_metadata m ON r.id=m.id ORDER BY r.rowid")]

    def test_links(self, test_results):
        """Scope current-task reasoning to actual reported tests, using static calls.

        This is a relevance link, not runtime coverage or a semantic falsifier.
        Historical records require a fresh declaration before re-evaluation.
        """
        reachable = {}
        for result in test_results:
            nodeid = result["nodeid"]
            parts = nodeid.split("::")
            if len(parts) < 2:
                continue
            name = ".".join(parts[1:-1] + [re.sub(r"\[.*\]$", "", parts[-1])])
            nid = parts[0] + "::" + name
            if self.nodes.get(nid, {}).get("kind") != "function":
                continue
            seen = {nid}
            for _ in range(4):
                previous = set(seen)
                seen.update(d for s, d, k in self.edges if k == "calls" and s in previous)
            reachable[nodeid] = seen
        links = {}
        for r in self.records():
            if r["session"] != self.session:
                continue
            refs = set(r["refs"])
            refs.update(d for s, d, k in self.edges if s in refs and k == "contains")
            tests = sorted(t for t, seen in reachable.items() if seen & refs)
            if tests:
                links[r["id"]] = tests
        return links

    def support_tests(self, test_results=(), selector=None):
        """Only executed passes can support a current-session assumption.

        Parameterized cases and failures in setup/teardown retain their exact
        identities. One skipped/failed case on the linked path prevents promotion.
        """
        results = {r["nodeid"]: r["outcome"] for r in test_results}
        links = self.test_links(test_results)
        for r in self.records():
            if (r["session"] != self.session or r["status"] not in ("PROPOSED", "STALE")
                    or r["kind"] not in ("assumes", "contract", "invariant")):
                continue
            tests = links.get(r["id"], [])
            if tests and all(results[t] == "passed" for t in tests):
                self.con.execute("UPDATE reasoning SET status='SUPPORTED' WHERE id=?", (r["id"],))
                self.event("claim_status", id=r["id"], previous_status=r["status"],
                           status="SUPPORTED", tests=tests,
                           limitation="executed passing tests with static links, not semantic proof")

    def record_verification(self, passed, selector=None, *, test_results=(), source=None, **details):
        self.sync()
        links = self.test_links(test_results)
        outcomes = {r["nodeid"]: r["outcome"] for r in test_results}
        for r in self.records():
            failed = [t for t in links.get(r["id"], []) if outcomes[t] in ("failed", "error")]
            if r["status"] == "SUPPORTED" and failed:
                self.con.execute("UPDATE reasoning SET status='STALE' WHERE id=?", (r["id"],))
                self.event("claim_status", id=r["id"], previous_status="SUPPORTED",
                           status="STALE", tests=failed, reason="linked test failure; requires re-evaluation")
        if (passed and source == "independent_final_suite"
                and not details.get("protected_files_changed")
                and not any(r["outcome"] in ("failed", "error", "incomplete") for r in test_results)):
            self.support_tests(test_results, selector)
        files = {r["nodeid"].split("::")[0] for r in test_results}
        for r in self.records():
            if r["id"] in links:
                files.update(self.nodes[ref]["file"] for ref in r["refs"] if ref in self.nodes)
        hashes = {p: h for p, h in self.con.execute("SELECT path,hash FROM files") if p in files}
        self.event("verification", evidence_version=2, passed=passed, selector=selector,
                   source=source, records=list(links), record_tests=links,
                   tests=list(test_results), file_hashes=hashes, **details)

    def close(self):
        self.con.close()


def build(root: str, db_path: str = ":memory:") -> Graph:
    if db_path != ":memory:":
        return PersistentGraph(root, db_path)
    return _structure(root)
