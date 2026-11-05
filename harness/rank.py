"""Candidate ranking: transparent features, no learned weights.

The harness shows its work. Every score is decomposable, because a demo where
the audience can see *why* a claim ranked where it did is more convincing than
one number claiming "top-3 accuracy".
"""
from __future__ import annotations

import re
import time

WEIGHTS = {
    "proximity": 0.40,
    "keyword": 0.25,
    "recency": 0.15,
    "cross_component": 0.10,
    "has_falsifier": 0.10,
}

STOP = set("""a an the is are was were be been being of to in on for with and or
not no it its this that these those as at by from into than then so if""".split())

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text or "")} - STOP


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _days_since(mtime: float) -> float:
    return max(0.0, (time.time() - mtime) / 86400.0)


def rank(claims, graph, failure) -> list[dict]:
    frame_ids = graph.frames_to_nodes(failure.get("frames", []))
    if not frame_ids and failure.get("test"):
        # fall back to the test function itself
        test_func = failure["test"].split("::")[-1]
        for nid, meta in graph.nodes.items():
            if meta["kind"] == "function" and meta["name"].split(".")[-1] == test_func:
                frame_ids.add(nid)

    failure_text = " ".join([
        failure.get("test") or "",
        failure.get("message") or "",
        " ".join(f for _, _, f in failure.get("frames", [])),
    ])
    failure_tokens = _tokens(failure_text)
    failure_files = {f for f, _, _ in failure.get("frames", [])}

    out = []
    for c in claims:
        dist = graph.distance(c.anchor, frame_ids)
        proximity = 1.0 / (1.0 + min(dist, 9))
        keyword = _jaccard(_tokens(c.text), failure_tokens)
        recency = 1.0 / (1.0 + _days_since(c.mtime))
        cross = 1.0 if failure_files and c.file not in failure_files else 0.0
        has_falsifier = 1.0 if c.falsifier else 0.0

        features = {
            "proximity": round(proximity, 3),
            "keyword": round(keyword, 3),
            "recency": round(recency, 3),
            "cross_component": round(cross, 3),
            "has_falsifier": round(has_falsifier, 3),
        }
        score = sum(WEIGHTS[k] * v for k, v in features.items())
        reasons = []
        if dist == 0:
            reasons.append("claim sits on a failing frame")
        elif dist < 99:
            reasons.append(f"{dist} call hop(s) from a failing frame")
        if keyword > 0:
            reasons.append(f"shares terms with the error ({keyword:.2f})")
        if cross:
            reasons.append("crosses a component boundary")
        if has_falsifier:
            reasons.append("has a declared falsifier")
        else:
            reasons.append("NO falsifier: cannot be probed")

        out.append({
            "claim_id": c.id,
            "text": c.text,
            "kind": c.kind,
            "file": c.file,
            "line": c.line,
            "anchor": c.anchor,
            "falsifier": c.falsifier,
            "status": c.status,
            "score": round(score, 4),
            "features": features,
            "hops": dist,
            "reasons": reasons,
        })

    out.sort(key=lambda r: r["score"], reverse=True)
    return out
