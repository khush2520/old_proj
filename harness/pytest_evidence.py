"""Optional pytest reporter, loaded by absolute path in the test subprocess.

Keep this independent of harness imports so it works in external repositories
without modifying their Python import path or installing a plugin there.
"""
import json
from pathlib import Path


class EvidencePlugin:
    def __init__(self, path):
        self.path = path
        self.phases = {}
        self.expected_failures = set()

    def pytest_sessionstart(self, session):
        self.root = session.config.rootpath

    def pytest_runtest_logreport(self, report):
        # Pytest may discover a config above the workspace (e.g. .work/ demos).
        # Graph IDs are always relative to the managed workspace, not rootdir.
        file, *symbols = report.nodeid.split("::")
        try:
            file = (self.root / file).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return  # Tests outside this workspace cannot support its claims.
        nodeid = "::".join([file, *symbols])
        self.phases.setdefault(nodeid, {})[report.when] = report.outcome
        if hasattr(report, "wasxfail"):
            self.expected_failures.add(nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        results = []
        for nodeid, phases in sorted(self.phases.items()):
            if "failed" in phases.values():
                outcome = "failed" if phases.get("call") == "failed" else "error"
            elif "skipped" in phases.values():
                outcome = "skipped"
            elif nodeid in self.expected_failures:
                outcome = "xpassed"
            elif all(phases.get(phase) == "passed" for phase in ("setup", "call", "teardown")):
                outcome = "passed"
            else:
                outcome = "incomplete"
            results.append(dict(nodeid=nodeid, outcome=outcome, phases=phases))
        Path(self.path).write_text(json.dumps(results), encoding="utf-8")
