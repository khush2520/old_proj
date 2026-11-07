"""Bounded lexical retrieval and two-hop expansion; no model or tokenizer needed."""
import json
import re


def retrieve(graph, task, token_budget=8000, reasoning=True):
    # UTF-8 bytes are a conservative token upper bound, including non-ASCII.
    limit = max(0, token_budget)
    words = {w for w in re.findall(r"[a-z_][a-z_0-9]*", task.lower())
             if len(w) > 2 and w not in {"the", "and", "for", "with", "from", "this", "that"}}
    records = graph.records() if reasoning else []
    if reasoning:
        records += [dict(id=c.id, text=c.text, kind=c.kind, refs=[c.anchor],
                         status=c.status, session="source annotation", falsifier=c.falsifier) for c in graph.claims]
    scores = {}
    for nid, meta in graph.nodes.items():
        text = nid + " " + meta["name"]
        scores[nid] = sum(w in text.lower() for w in words)
    for r in records:
        score = sum(w in r["text"].lower() for w in words)
        for ref in r["refs"]:
            scores[ref] = scores.get(ref, 0) + score
    seeds = sorted((n for n in scores if scores[n]), key=lambda n: (-scores[n], n))[:8]
    selected = set(seeds)
    for _ in range(2):
        previous = set(selected)
        selected.update(d for s, d, _ in graph.edges if s in previous)
        selected.update(s for s, d, _ in graph.edges if d in previous)
    lines = ["[GateKeeper Context]"]
    entities = []
    for nid in sorted(selected, key=lambda n: (-scores.get(n, 0), n)):
        lines.append("Code: " + nid)
        entities.append(nid)
    for s, d, k in graph.edges:
        if s in selected and d in selected:
            lines.append(f"Potential impact: {s} --{k}--> {d}")
    reasoning_lines = []
    hashes = dict(graph.con.execute("SELECT path,hash FROM files"))
    for r in records:
        if set(r["refs"]) & selected or any(w in r["text"].lower() for w in words):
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
    lines = lines[:1] + reasoning_lines + lines[1:]
    output = []
    used = 0
    for line in lines:
        cost = len((line + "\n").encode("utf-8"))
        if used + cost <= limit:
            output.append(line)
            used += cost
    text = "\n".join(output)
    included = [n for n in entities if "Code: " + n in output]
    return text, {"context_tokens_upper_bound": len(text.encode("utf-8")),
                  "retrieved_entities": included, "token_budget": limit}
