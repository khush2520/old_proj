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


def build(root: str, db_path: str = ":memory:") -> Graph:
    root = os.path.abspath(root)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    graph = Graph(con=con)

    parsed = []
    for rel, path in _walk_py(root):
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
