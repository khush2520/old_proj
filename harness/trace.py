"""Trace: every harness decision is an event, and every run is replayable."""
from __future__ import annotations

import json
import os
import time


class Trace:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.events: list[dict] = []

    def log(self, kind: str, **kw):
        event = {"t": round(time.time(), 3), "kind": kind, **kw}
        self.events.append(event)
        return event

    def save(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            for event in self.events:
                fh.write(json.dumps(event, default=str) + "\n")

    def of(self, kind: str):
        return [e for e in self.events if e["kind"] == kind]
