"""Paired GateKeeper evaluation for the newest Matplotlib SWE-bench Lite tasks."""
from __future__ import annotations

import argparse
import atexit
import html
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path

from .benchmark import _protected_snapshot
from .context import task_query
from .agent_log import AgentLog
from . import failure as failure_mod
from .gate import Gate
from .task_benchmark import _run_ollama, run_agent
from .tools import Runtime, TOOL_DOC
from .evaluation import pytest_counts, compare_pair


REPOSITORY = "matplotlib/matplotlib"
DATASET = "princeton-nlp/SWE-bench_Lite"


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return [value] if value else []
        return _as_list(decoded)
    if isinstance(value, (tuple, list)):
        return [str(item) for item in value]
    return [str(value)]


def select_latest(rows: list[dict], count: int = 5) -> list[dict]:
    """Return a deterministic newest-first subset for the requested repository."""
    selected = [row for row in rows if row.get("repo") == REPOSITORY]
    selected.sort(
        key=lambda row: (str(row.get("created_at") or ""),
                         str(row.get("instance_id") or "")),
        reverse=True,
    )
    return selected[:count]


def load_latest(dataset_path: str | Path, count: int = 5) -> list[dict]:
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "DuckDB is required to read the SWE-bench Parquet data. "
            "Install the optional dependency with "
            "`pip install -e '.[swebench-lite]'`."
        ) from exc

    connection = duckdb.connect()
    try:
        cursor = connection.execute(
            "SELECT * FROM read_parquet(?) WHERE repo = ? "
            "ORDER BY created_at DESC, instance_id DESC LIMIT ?",
            [str(dataset_path), REPOSITORY, count],
        )
        columns = [item[0] for item in cursor.description]
        rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
    finally:
        connection.close()

    if len(rows) < count:
        raise ValueError(
            f"Found only {len(rows)} {REPOSITORY} tasks in {dataset_path}; "
            f"expected {count}."
        )
    return rows


def graph_snapshot(graph) -> dict:
    nodes = [
        {
            "id": node_id,
            "kind": node.get("kind"),
            "name": node.get("name"),
            "file": node.get("file"),
            "line": node.get("line"),
        }
        for node_id, node in graph.nodes.items()
    ]
    nodes.sort(key=lambda node: node["id"])
    edges = sorted([list(edge) for edge in graph.edges])
    claims = sorted(
        [{"id": claim.id, "text": claim.text, "kind": claim.kind,
          "anchor": claim.anchor, "file": claim.file, "line": claim.line}
         for claim in graph.claims],
        key=lambda claim: claim["id"],
    )
    return {"nodes": nodes, "edges": edges, "claims": claims}


def graph_delta(before: dict, after: dict) -> dict:
    before_nodes = {node["id"]: node for node in before["nodes"]}
    after_nodes = {node["id"]: node for node in after["nodes"]}
    before_edges = {tuple(edge) for edge in before["edges"]}
    after_edges = {tuple(edge) for edge in after["edges"]}
    before_claims = {claim["id"]: claim for claim in before["claims"]}
    after_claims = {claim["id"]: claim for claim in after["claims"]}
    return {
        "added_nodes": [after_nodes[key] for key in sorted(after_nodes.keys() - before_nodes.keys())],
        "removed_nodes": [before_nodes[key] for key in sorted(before_nodes.keys() - after_nodes.keys())],
        "changed_nodes": [
            {"before": before_nodes[key], "after": after_nodes[key]}
            for key in sorted(before_nodes.keys() & after_nodes.keys())
            if before_nodes[key] != after_nodes[key]
        ],
        "added_edges": [list(edge) for edge in sorted(after_edges - before_edges)],
        "removed_edges": [list(edge) for edge in sorted(before_edges - after_edges)],
        "added_claims": [after_claims[key] for key in sorted(after_claims.keys() - before_claims.keys())],
        "removed_claims": [before_claims[key] for key in sorted(before_claims.keys() - after_claims.keys())],
    }


def _graph_counts(snapshot: dict) -> dict:
    return {
        "nodes": len(snapshot["nodes"]),
        "edges": len(snapshot["edges"]),
        "claims": len(snapshot["claims"]),
    }


def _run(command: list[str], *, cwd: str | None = None,
         timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=cwd, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=timeout, check=False,
    )


def _git(command: list[str], cwd: str | None = None) -> str:
    result = _run(["git", *command], cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(command)} failed:\n{result.stdout[-3000:]}")
    return result.stdout.strip()


def _is_incomplete_checkout(workspace: Path, base_commit: str) -> bool:
    if not (workspace / ".git").exists():
        return False
    head = _run(["git", "rev-parse", "HEAD"], cwd=str(workspace))
    if head.returncode or head.stdout.strip() != base_commit:
        return False
    deleted = _run(["git", "ls-files", "--deleted"], cwd=str(workspace))
    if deleted.returncode:
        raise RuntimeError(f"Could not inspect incomplete checkout {workspace}:\n{deleted.stdout}")
    return bool(deleted.stdout.strip())


def _ensure_mirror(cache_dir: Path) -> Path:
    if cache_dir.exists():
        if not (cache_dir / "HEAD").exists():
            raise RuntimeError(f"Git cache path exists but is not a repository: {cache_dir}")
        return cache_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    result = _run([
        "git", "clone", "--bare", "--filter=blob:none",
        f"https://github.com/{REPOSITORY}.git", str(cache_dir),
    ], timeout=1800)
    if result.returncode:
        raise RuntimeError(f"Could not clone {REPOSITORY}:\n{result.stdout[-3000:]}")
    return cache_dir


def _install_test_patch(mirror: Path, workspace: Path, task: dict) -> None:
    result = _run([
        "git", "clone", "--shared", "--quiet", "--no-checkout",
        str(mirror), str(workspace),
    ], timeout=300)
    if result.returncode:
        raise RuntimeError(f"Could not prepare {workspace}:\n{result.stdout[-3000:]}")
    _git(
        ["remote", "set-url", "origin", f"https://github.com/{REPOSITORY}.git"],
        str(workspace),
    )
    _git(["config", "remote.origin.promisor", "true"], str(workspace))
    _git(["config", "remote.origin.partialclonefilter", "blob:none"], str(workspace))
    _git(["checkout", "--quiet", "--detach", str(task["base_commit"])], str(workspace))
    patch = task.get("test_patch")
    if not patch:
        raise ValueError(f"{task['instance_id']} has no test_patch")
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"], cwd=workspace,
        input=patch, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Could not apply test_patch for {task['instance_id']}:\n{result.stdout}")
    _git(["config", "user.name", "SWE-bench GateKeeper"], str(workspace))
    _git(["config", "user.email", "swebench-gatekeeper@example.invalid"], str(workspace))
    _git(["add", "-A"], str(workspace))
    _git(["commit", "--quiet", "-m", "Install SWE-bench evaluation tests"], str(workspace))


class DockerPytestRunner:
    def __init__(self, workspace: Path, image: str, platform: str,
                 timeout: int, instance_id: str, condition: str):
        self.workspace = workspace
        self.image = image
        self.platform = platform
        self.timeout = timeout
        self.container = f"gk-swe-{re.sub('[^a-zA-Z0-9_.-]', '-', instance_id)}-{condition}-{uuid.uuid4().hex[:8]}"
        self.started = False

    def start(self) -> None:
        create = [
            "docker", "create", "--platform", self.platform,
            "--name", self.container,
            "--user", "root",
            "--env", "MPLBACKEND=Agg",
            "--env", "MPLCONFIGDIR=/tmp/mpl-config",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            self.image, "tail", "-f", "/dev/null",
        ]
        result = _run(create, timeout=120)
        if result.returncode:
            raise RuntimeError(f"Could not create Docker test container:\n{result.stdout}")
        result = _run(["docker", "start", self.container], timeout=120)
        if result.returncode:
            _run(["docker", "rm", "--force", self.container], timeout=120)
            raise RuntimeError(f"Could not start Docker test container:\n{result.stdout}")
        self.started = True
        atexit.register(self.close)
        try:
            self._copy_workspace()
        except Exception:
            self.close()
            raise

    def _copy_workspace(self) -> None:
        ignored = {".git", ".gatekeeper", ".pytest_cache", "__pycache__"}
        with tempfile.TemporaryFile() as archive:
            with tarfile.open(fileobj=archive, mode="w") as tar:
                for path in self.workspace.rglob("*"):
                    relative = path.relative_to(self.workspace)
                    if any(part in ignored or part.endswith(".egg-info")
                           or part.endswith(".pyc") for part in relative.parts):
                        continue
                    tar.add(path, arcname=relative.as_posix(), recursive=False)
            archive.seek(0)
            result = subprocess.run(
                ["docker", "cp", "-", f"{self.container}:/testbed"],
                stdin=archive, text=False, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=False,
            )
        if result.returncode:
            output = result.stdout.decode(errors="replace")
            raise RuntimeError(f"Could not copy task checkout into Docker:\n{output}")

    def sync_file(self, relative_path: str) -> None:
        source = (self.workspace / relative_path).resolve()
        if not source.is_relative_to(self.workspace.resolve()) or not source.is_file():
            raise ValueError(f"Edited file is not a workspace file: {relative_path}")
        parent = Path("/testbed") / Path(relative_path).parent
        result = _run(
            ["docker", "exec", self.container, "mkdir", "-p", str(parent)],
            timeout=30,
        )
        if result.returncode:
            raise RuntimeError(f"Could not prepare Docker path for {relative_path}:\n{result.stdout}")
        result = _run(
            ["docker", "cp", str(source), f"{self.container}:/testbed/{relative_path}"],
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(f"Could not sync edited file {relative_path} to Docker:\n{result.stdout}")

    def close(self) -> None:
        if self.started:
            result = _run(["docker", "rm", "--force", self.container], timeout=120)
            self.started = False
            atexit.unregister(self.close)
            if result.returncode:
                raise RuntimeError(f"Could not remove Docker container:\n{result.stdout}")

    def run(self, selectors: list[str], fail_fast: bool = False) -> tuple[int, str]:
        command = [
            "docker", "exec", "--workdir", "/testbed",
            self.container, "python", "-m", "pytest",
            "-q", "-p", "no:cacheprovider", "--tb=short",
        ]
        if fail_fast:
            command.append("-x")
        command.extend(selectors)
        try:
            result = _run(command, timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            return 124, f"pytest timed out after {self.timeout}s\n{output}"
        return result.returncode, result.stdout


class HostPytestRunner:
    def __init__(self, workspace: Path, environment: Path, base_python: str,
                 timeout: int, instance_id: str, condition: str,
                 setup_timeout: int, native_cache: Path | None = None):
        self.native_cache = native_cache
        self.selector_aliases = {}
        self.workspace = workspace
        self.environment = environment
        self.base_python = base_python
        self.timeout = timeout
        self.setup_timeout = setup_timeout
        self.instance_id = instance_id
        self.condition = condition
        self.python = environment / "bin" / "python"
        self.env = os.environ.copy()
        self.env.update({
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(environment / "mpl-config"),
            "PYTHONDONTWRITEBYTECODE": "1",
        })

    def start(self) -> None:
        if not self.python.is_file():
            self.environment.parent.mkdir(parents=True, exist_ok=True)
            result = _run(
                [self.base_python, "-m", "venv", str(self.environment)],
                timeout=self.setup_timeout,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Could not create host environment for {self.instance_id}:\n"
                    f"{result.stdout[-3000:]}"
                )
        else:
            expected = _run([
                self.base_python, "-c",
                "import sys; print('.'.join(map(str, sys.version_info[:2])))",
            ], timeout=15)
            actual = _run([
                str(self.python), "-c",
                "import sys; print('.'.join(map(str, sys.version_info[:2])))",
            ], timeout=15)
            if expected.returncode or actual.returncode:
                raise RuntimeError(
                    f"Could not verify the reused host environment for {self.instance_id}."
                )
            if expected.stdout.strip() != actual.stdout.strip():
                raise RuntimeError(
                    f"Host environment {self.environment} uses Python "
                    f"{actual.stdout.strip()}, but --host-python selects "
                    f"{expected.stdout.strip()}. Use a fresh --outdir."
                )

        # New pyparsing releases emit deprecations that this historical
        # Matplotlib checkout treats as collection errors.
        dep = _run([str(self.python), "-c", "import importlib.metadata as m, importlib.util; print(m.version('pyparsing') + ',' + m.version('setuptools-scm') + ',' + str(importlib.util.find_spec('vcs_versioning') is not None))"], timeout=30)
        if dep.returncode or dep.stdout.strip() != "3.0.9,7.1.0,False":
            installed = _run([str(self.python), "-m", "pip", "install", "pyparsing==3.0.9", "setuptools-scm==7.1.0"], timeout=self.setup_timeout)
            if installed.returncode:
                raise RuntimeError(f"Could not install historical Matplotlib dependencies:\n{installed.stdout[-3000:]}")
            # A leftover newer plugin registers the same version-scheme entry
            # points even after setuptools-scm itself is downgraded.
            removed = _run([str(self.python), "-m", "pip", "uninstall", "-y", "vcs-versioning"], timeout=self.setup_timeout)
            if removed.returncode:
                raise RuntimeError(f"Could not remove conflicting benchmark version plugin:\n{removed.stdout[-3000:]}")
        marker = self.environment / ".gk-swebench-base-installed"
        if self.native_cache:
            self._start_from_native_cache(marker)
            return
        command = [
            str(self.python), "-m", "pip", "install",
        ]
        if marker.exists():
            command.extend(["-e", str(self.workspace), "--no-deps"])
        else:
            command.extend(["numpy<2", "pytest>=7", "pyparsing==3.0.9"])
            result = _run(command, timeout=self.setup_timeout)
            if result.returncode:
                raise RuntimeError(
                    f"Could not install host test dependencies for "
                    f"{self.instance_id}:\n{result.stdout[-5000:]}"
                )
            command = [
                str(self.python), "-m", "pip", "install",
                "-e", str(self.workspace),
            ]
        result = _run(command, cwd=str(self.workspace), timeout=self.setup_timeout)
        if result.returncode:
            raise RuntimeError(
                f"Could not install Matplotlib for {self.instance_id}. "
                f"See command {command!r}:\n{result.stdout[-5000:]}"
            )
        if not marker.exists():
            marker.write_text("Matplotlib base and pytest dependencies installed\n")

    def _start_from_native_cache(self, marker):
        """Reuse only native binaries from a matching, already-built base checkout."""
        reference = self.native_cache.resolve()
        if not reference.is_dir():
            raise RuntimeError(f"Native build cache not found: {reference}")
        # Both copies must represent exactly the same benchmark base revision.
        expected = _git(["rev-parse", "HEAD^"], str(self.workspace))
        manifest = reference / "native-manifest.json"
        actual = json.loads(manifest.read_text())["base_commit"] if manifest.is_file() else _git(["rev-parse", "HEAD^"], str(reference))
        if actual != expected:
            raise RuntimeError("Native cache base commit does not match the task")
        native_suffixes = {".c", ".cc", ".cpp", ".h", ".hpp", ".pyx", ".pxd"}
        for rel in _git(["ls-files"], str(self.workspace)).splitlines():
            if Path(rel).suffix in native_suffixes or rel in ("setup.py", "setupext.py", "pyproject.toml"):
                source, target = reference / rel, self.workspace / rel
                if not source.is_file() or source.read_bytes() != target.read_bytes():
                    raise RuntimeError(f"Native cache source mismatch: {rel}")
        if not marker.exists():
            result = _run([str(self.python), "-m", "pip", "install", "numpy<2", "pytest>=7", "pyparsing==3.0.9", "setuptools-scm==7.1.0", "matplotlib==3.7.0"], timeout=self.setup_timeout)
            if result.returncode:
                raise RuntimeError(f"Could not install cached-build dependencies:\n{result.stdout[-5000:]}")
            marker.write_text("Host dependencies installed for native-cache runs\n")
        suffix_result = _run([str(self.python), "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"], timeout=30)
        if suffix_result.returncode:
            raise RuntimeError("Could not determine host native-extension ABI")
        suffix = suffix_result.stdout.strip()
        binaries = sorted((reference / "lib").rglob("*" + suffix))
        if not binaries or not any(p.name.startswith("ft2font.") for p in binaries):
            raise RuntimeError(f"Native cache has no compatible Matplotlib binaries for {suffix}")
        for source in binaries:
            target = self.workspace / source.relative_to(reference)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        # setuptools-scm generates this metadata during a normal editable build.
        # It is not task implementation code and is required by package import.
        version_file = reference / "lib/matplotlib/_version.py"
        if version_file.is_file():
            shutil.copy2(version_file, self.workspace / "lib/matplotlib/_version.py")
        self.env["PYTHONPATH"] = str(self.workspace / "lib")
        result = subprocess.run([str(self.python), "-c", "import matplotlib; print(matplotlib.__file__)"],
                                cwd=self.workspace, env=self.env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=60, check=False)
        if result.returncode or str(self.workspace / "lib") not in result.stdout:
            raise RuntimeError(f"Cached native build did not import the fresh source copy:\n{result.stdout}")
        _save_json(self.workspace / ".gatekeeper-native-cache.json", {
            "reference": str(reference), "base_commit": expected, "abi": suffix,
            "binary_count": len(binaries), "import_check": result.stdout.strip(),
            "note": "Only native extension binaries copied; Python source and tests stay at this task base."})
        print(f"    Native cache: {len(binaries)} binaries; verified fresh source import", flush=True)

    def sync_file(self, relative_path: str) -> None:
        source = (self.workspace / relative_path).resolve()
        if not source.is_relative_to(self.workspace.resolve()) or not source.is_file():
            raise ValueError(f"Edited file is not a workspace file: {relative_path}")

    def close(self) -> None:
        return

    def run(self, selectors: list[str], fail_fast: bool = False, *, collect_only=False) -> tuple[int, str]:
        if not collect_only:
            expanded = []
            for selector in selectors:
                if selector.count("[") > selector.count("]"):
                    if selector not in self.selector_aliases:
                        code, output = self.run([selector.split("[", 1)[0]], collect_only=True)
                        matches = [line.strip() for line in output.splitlines()
                                   if line.strip().startswith(selector) and line.strip().endswith("]")]
                        if code or not matches:
                            return 4, f"Could not resolve truncated dataset selector {selector}:\n{output}"
                        self.selector_aliases[selector] = sorted(set(matches))
                        _save_json(self.workspace / ".gatekeeper-selector-aliases.json", self.selector_aliases)
                    expanded.extend(self.selector_aliases[selector])
                else:
                    expanded.append(selector)
            selectors = list(dict.fromkeys(expanded))
        command = [
            str(self.python), "-m", "pytest", "-q",
            "-p", "no:cacheprovider", "--tb=short",
        ]
        if fail_fast:
            command.append("-x")
        if collect_only:
            command.extend(["--collect-only", "--color=no"])
        command.extend(selectors)
        bootstrap = ("import runpy,sys,pytest; "
                     "plugin=runpy.run_path(sys.argv[1])['CompatIDs'](); "
                     "sys.exit(pytest.main(sys.argv[2:],plugins=[plugin]))")
        command = [str(self.python), "-c", bootstrap,
                   str(Path(__file__).with_name("pytest_compat.py").resolve()), *command[3:]]
        try:
            result = subprocess.run(
                command, cwd=self.workspace, env=self.env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=self.timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            return 124, f"pytest timed out after {self.timeout}s\n{output}"
        return result.returncode, result.stdout


def _selectors_for_agent(task: dict, runner: DockerPytestRunner | HostPytestRunner,
                         selector: str | None, fail_fast: bool) -> tuple[int, str]:
    fail_to_pass = _as_list(task.get("FAIL_TO_PASS"))
    if selector:
        if selector not in fail_to_pass:
            return 2, "Only this task's FAIL_TO_PASS selectors may be run by the agent."
        return runner.run([selector], fail_fast=fail_fast)
    return runner.run(fail_to_pass, fail_fast=fail_fast)


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _summary_html(report: dict) -> str:
    def test_summary(value: dict) -> str:
        passed = value.get("passed")
        status = "PASS" if passed is True else "FAIL" if passed is False else ""
        count = value.get("selector_count")
        return f"{status} ({count} selectors)" if count is not None else status

    rows = []
    for task in report["tasks"]:
        for condition in ("without_gatekeeper", "with_gatekeeper"):
            result = task["conditions"].get(condition, {})
            tests = result.get("tests", {})
            rows.append(
                "<tr>"
                f"<td>{html.escape(task['instance_id'])}</td>"
                f"<td>{html.escape(condition.replace('_', ' '))}</td>"
                f"<td>{html.escape(str(result.get('status', 'not run')))}</td>"
                f"<td>{html.escape(str(result.get('tool_calls', '')))}</td>"
                f"<td>{html.escape(str(result.get('duration_seconds', '')))}</td>"
                f"<td>{html.escape(str(result.get('input_tokens', '')))} / "
                f"{html.escape(str(result.get('output_tokens', '')))}</td>"
                f"<td>{html.escape(test_summary(tests.get('fail_to_pass', {})))}</td>"
                f"<td>{html.escape(test_summary(tests.get('pass_to_pass', {})))}</td>"
                f"<td>{html.escape(str(result.get('gate_blocks', '')))}</td>"
                "</tr>"
            )

    timelines = []
    for task in report["tasks"]:
        result = task["conditions"].get("with_gatekeeper", {})
        updates = result.get("graph_updates", [])
        timeline_rows = []
        if result.get("graph_initial"):
            counts = result["graph_initial"]["counts"]
            timeline_rows.append(
                f"<li>Initial graph: {counts['nodes']} nodes, "
                f"{counts['edges']} edges, {counts['claims']} claims.</li>"
            )
        for update in updates:
            delta = update["delta_counts"]
            timeline_rows.append(
                f"<li>Turn {html.escape(str(update.get('turn')))} — "
                f"{html.escape(str(update.get('tool')))} "
                f"{html.escape(str(update.get('path')))}: "
                f"{delta['added_nodes']} nodes added, "
                f"{delta['removed_nodes']} removed, "
                f"{delta['changed_nodes']} changed; "
                f"{delta['added_edges']} edges added, "
                f"{delta['removed_edges']} removed. "
                f"Graph: {update['after']['nodes']} nodes / "
                f"{update['after']['edges']} edges.</li>"
            )
        timelines.append(
            f"<details><summary>{html.escape(task['instance_id'])}: "
            f"{len(updates)} graph updates</summary><ul>"
            + "".join(timeline_rows)
            + "</ul></details>"
        )

    if report.get("environment") == "host":
        caveat = (
            f" ({html.escape(str(report.get('host_python')))}; "
            "non-official, host-dependent environment)"
        )
    else:
        caveat = " (Docker)"
    return """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SWE-bench Lite Matplotlib comparison</title>
<style>
body{font:15px system-ui,sans-serif;max-width:1400px;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #ccc;padding:.4rem;text-align:left}
th{background:#eee}td:first-child{white-space:nowrap}details{margin:.7rem 0}
</style>
<h1>SWE-bench Lite: Matplotlib paired comparison</h1>
<p>Newest five dataset tasks; success means all FAIL_TO_PASS and PASS_TO_PASS selectors pass.</p>
<p>Execution environment: """ + html.escape(str(report.get("environment"))) \
        + caveat + """</p>
<table><thead><tr><th>Task</th><th>Condition</th><th>Status</th><th>Agent actions</th>
<th>Agent seconds</th><th>Tokens in / out</th><th>F2P status</th>
<th>P2P status</th><th>Gate blocks</th></tr></thead><tbody>""" \
        + "".join(rows) + """</tbody></table>
<h2>GateKeeper graph changes after each accepted source edit</h2>""" \
        + "".join(timelines) + "</html>\n"


def _validate_docker(images: list[str], platform: str) -> None:
    if not shutil.which("docker"):
        raise RuntimeError("Docker CLI is not installed or is not on PATH.")
    result = _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=30)
    if result.returncode:
        raise RuntimeError(f"Docker daemon is not available:\n{result.stdout}")
    if not platform:
        raise ValueError("Docker platform must be non-empty.")
    for image in images:
        result = _run(["docker", "image", "inspect", image], timeout=30)
        if result.returncode:
            raise RuntimeError(
                f"Docker image {image!r} is not available locally. Build or pull the "
                "matching official SWE-bench image first."
            )


def _validate_host_python(executable: str) -> str:
    resolved = shutil.which(executable)
    if not resolved:
        raise RuntimeError(
            f"Host Python {executable!r} was not found. Matplotlib 3.7 tasks need "
            "Python 3.8 or newer; use --host-python to select an installed version."
        )
    result = _run([
        resolved, "-c",
        "import sys; print('.'.join(map(str, sys.version_info[:3])))",
    ], timeout=15)
    if result.returncode:
        raise RuntimeError(f"Could not start host Python {resolved}:\n{result.stdout}")
    version = tuple(int(part) for part in result.stdout.strip().split("."))
    if version < (3, 8):
        raise RuntimeError(
            f"Host Python {result.stdout.strip()} is too old for Matplotlib 3.7; "
            "Python 3.8 or newer is required."
        )
    if version >= (3, 12):
        raise RuntimeError(
            f"Host Python {result.stdout.strip()} is newer than the supported "
            "Matplotlib 3.7 range. Use Python 3.8–3.11 with --host-python."
        )
    return resolved


def run_benchmark(args) -> dict:
    dataset_path = Path(args.dataset).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"SWE-bench Parquet file not found: {dataset_path}")
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    tasks = load_latest(dataset_path, args.count)
    if getattr(args, "oldest_first", False):
        tasks.reverse()
    agent = getattr(args, "agent", "ollama")
    if not shutil.which(agent):
        raise RuntimeError(f"{agent} CLI is not installed")
    images = {}
    host_python = None
    if args.environment == "docker":
        if not args.docker_image_template:
            raise ValueError("--docker-image-template is required for Docker runs.")
        try:
            images = {
                task["instance_id"]: args.docker_image_template.format(
                    instance_id=task["instance_id"], version=task["version"]
                )
                for task in tasks
            }
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid --docker-image-template: {exc}") from exc
        _validate_docker(sorted(set(images.values())), args.platform)
    else:
        host_python = _validate_host_python(args.host_python)
    if agent == "ollama":
        ollama_host = os.environ.get("OLLAMA_HOST", "")
        if "://" not in ollama_host:
            ollama_host = "http://" + ollama_host
        parsed_host = urllib.parse.urlparse(ollama_host)
        if parsed_host.hostname != "ollama.com" or parsed_host.scheme != "https":
            raise RuntimeError(
                "Set OLLAMA_HOST=https://ollama.com to run the configured Ollama Cloud model."
            )
        if not os.environ.get("OLLAMA_API_KEY"):
            raise RuntimeError("Set OLLAMA_API_KEY in the environment before running.")

    mirror = _ensure_mirror(cache_dir)
    report = {
        "dataset": DATASET,
        "dataset_path": str(dataset_path),
        "repository": REPOSITORY,
        "agent": agent,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "environment": args.environment,
        "host_python": host_python,
        "docker_image_template": args.docker_image_template,
        "platform": args.platform if args.environment == "docker" else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": [],
    }
    json_path = outdir / "results.json"
    html_path = outdir / "report.html"
    report["artifacts"] = {"json": str(json_path), "html": str(html_path)}

    def persist_report() -> None:
        _save_json(json_path, report)
        html_path.write_text(_summary_html(report), encoding="utf-8")

    for index, task in enumerate(tasks):
        fail_to_pass = _as_list(task.get("FAIL_TO_PASS"))
        pass_to_pass = _as_list(task.get("PASS_TO_PASS"))
        if not fail_to_pass or not pass_to_pass:
            raise ValueError(f"{task['instance_id']} is missing benchmark test selectors.")
        order = ("with_gatekeeper", "without_gatekeeper") if index % 2 else ("without_gatekeeper", "with_gatekeeper")
        if getattr(args, "run_order", "alternating") == "without-first":
            order = ("without_gatekeeper", "with_gatekeeper")
        task_result = {
            "instance_id": task["instance_id"],
            "created_at": str(task["created_at"]),
            "version": str(task["version"]),
            "base_commit": task["base_commit"],
            "docker_image": images.get(task["instance_id"]),
            "fail_to_pass": fail_to_pass,
            "pass_to_pass_count": len(pass_to_pass),
            "recency_rank": args.count - index if getattr(args, "oldest_first", False) else index + 1,
            "condition_order": list(order),
            "conditions": {},
        }
        report["tasks"].append(task_result)
        persist_report()

        print(f"\nTASK rank {task_result['recency_rank']}: {task['instance_id']}", flush=True)
        for condition in order:
            print(f"  {'A without' if condition == 'without_gatekeeper' else 'B with'} GateKeeper", flush=True)
            gated = condition == "with_gatekeeper"
            workspace = outdir / "workspaces" / task["instance_id"] / condition
            workspace.parent.mkdir(parents=True, exist_ok=True)
            recovered_workspace = None
            if workspace.exists():
                if _is_incomplete_checkout(workspace, task["base_commit"]):
                    recovered_workspace = workspace.with_name(
                        f"{workspace.name}.incomplete-{uuid.uuid4().hex[:8]}"
                    )
                    workspace.rename(recovered_workspace)
                else:
                    raise FileExistsError(
                        f"Workspace already exists: {workspace}. Use a fresh --outdir."
                    )
            _install_test_patch(mirror, workspace, task)
            if agent == "opencode":
                _save_json(workspace / "opencode.json", {"permission": {"*": "deny"}})
            if args.environment == "docker":
                runner = DockerPytestRunner(
                    workspace, images[task["instance_id"]], args.platform,
                    args.pytest_timeout, task["instance_id"], condition,
                )
            else:
                environment = Path(getattr(args, "environment_dir", None) or outdir / "environments").expanduser().resolve() / f"matplotlib-{task['version']}"
                runner = HostPytestRunner(
                    workspace, environment, host_python, args.pytest_timeout,
                    task["instance_id"], condition, args.setup_timeout,
                    **({"native_cache": Path(args.native_cache).expanduser().resolve() / task["instance_id"] / "without_gatekeeper"}
                       if getattr(args, "native_cache", None) else {}),
                )
            runner.start()
            protected_before = _protected_snapshot(str(workspace))
            condition_result = {
                "status": "running",
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "gate_blocks": 0,
                "graph_updates": [],
            }
            if recovered_workspace:
                condition_result["preserved_incomplete_workspace"] = str(
                    recovered_workspace
                )
            task_result["conditions"][condition] = condition_result
            initial_rc, initial_output = runner.run(fail_to_pass, fail_fast=not getattr(args, "paired_check", False))
            condition_result["baseline"] = {
                "returncode": initial_rc,
                "output": initial_output[-5000:],
                "reproduces_failure": initial_rc != 0,
                "counts": pytest_counts(initial_output),
            }
            baseline_counts = condition_result["baseline"]["counts"]
            invalid_baseline = (initial_rc == 0 or (getattr(args, "paired_check", False) and
                                (initial_rc != 1 or not baseline_counts or baseline_counts["error"] or not baseline_counts["failed"])))
            if invalid_baseline:
                condition_result["status"] = "invalid: F2P does not reproduce a test failure"
                condition_result["infrastructure_error"] = True
                runner.close()
                persist_report()
                continue
            persist_report()

            result_dir = outdir / "results" / task["instance_id"] / condition
            result_dir.mkdir(parents=True, exist_ok=True)
            agent_log = AgentLog(result_dir)
            condition_result["agent_logs"] = agent_log.paths
            print(f"    Agent log: {agent_log.paths['text']}", flush=True)
            persist_report()
            strict_pair = getattr(args, "paired_check", False)
            gate = Gate(strict_edits=gated, protect_tests=gated if strict_pair else True,
                        enforce_claims=gated, allow_open_claims=True)
            runtime = Runtime(
                str(workspace), gate, state="IMPLEMENT" if strict_pair else "FIX",
                memory_mode=getattr(args, "memory", "code") if gated else "off",
                agent_log=agent_log,
                context_query=task_query(str(task['problem_statement']),
                    failure_mod.parse(initial_output, str(workspace)), fail_to_pass),
                test_runner=lambda selector, fail_fast, task=task, active=runner:
                _selectors_for_agent(task, active, selector, fail_fast),
            )
            graph_before = graph_snapshot(runtime.memory) if gated else None
            edited_paths = set()

            def on_event(kind, **payload):
                agent_log(kind, **payload)
                if kind == "tool_call":
                    print(f"    turn {payload.get('turn', 0) + 1}: {payload['action'].get('tool', payload['action'].get('name'))} {'ok' if payload['ok'] else 'rejected/error'}", flush=True)
                    condition_result.setdefault("actions", []).append(payload)
                    persist_report()
                    return
                if kind == "file_update":
                    edited_paths.add(payload["path"])
                    runner.sync_file(payload["path"])
                    return
                if kind != "graph_update" or not gated:
                    return
                nonlocal graph_before
                graph_after = graph_snapshot(runtime.memory)
                delta = graph_delta(graph_before, graph_after)
                update_no = len(condition_result["graph_updates"]) + 1
                file_name = f"graph_update_{update_no:03d}.json"
                _save_json(result_dir / file_name, {
                    "turn": payload.get("turn"),
                    "tool": payload.get("tool"),
                    "path": payload.get("path"),
                    "changed_files": payload.get("changed", []),
                    "before": _graph_counts(graph_before),
                    "after": _graph_counts(graph_after),
                    "delta": delta,
                })
                condition_result["graph_updates"].append({
                    "turn": payload.get("turn"),
                    "tool": payload.get("tool"),
                    "path": payload.get("path"),
                    "changed_files": payload.get("changed", []),
                    "before": _graph_counts(graph_before),
                    "after": _graph_counts(graph_after),
                    "delta_counts": {
                        "added_nodes": len(delta["added_nodes"]),
                        "removed_nodes": len(delta["removed_nodes"]),
                        "changed_nodes": len(delta["changed_nodes"]),
                        "added_edges": len(delta["added_edges"]),
                        "removed_edges": len(delta["removed_edges"]),
                    },
                    "file": f"results/{task['instance_id']}/{condition}/{file_name}",
                })
                graph_before = graph_after

            runtime.log = on_event
            if gated:
                condition_result["graph_initial"] = {
                    "counts": _graph_counts(graph_before),
                    "snapshot": f"results/{task['instance_id']}/{condition}/graph_initial.json",
                }
                _save_json(result_dir / "graph_initial.json", graph_before)

            prompt = "\n".join([
                "Use only the external JSON tool bridge; return ONE JSON tool action per turn.",
                TOOL_DOC.split("\nRules enforced", 1)[0],
                "Declare a claim before editing." if gated and strict_pair else "",
                f"Fix SWE-bench issue {task['instance_id']} in this Matplotlib checkout.",
                str(task["problem_statement"]),
                "Only change implementation files; do not modify tests.",
                "Run the provided FAIL_TO_PASS test selector using run_tests.",
                "Finish only when the issue is fixed and its FAIL_TO_PASS test passes.",
                "FAIL_TO_PASS selectors:",
                *fail_to_pass,
                "Do not run the entire repository test suite.",
            ])
            started = time.monotonic()
            try:
                model_result = run_agent(
                    agent, str(workspace), args.model, prompt, args.model_timeout,
                    runtime, args.max_turns, args.reasoning_effort,
                )
                condition_result.update({
                    "tool_calls": model_result["tool_calls"],
                    "input_tokens": model_result["input_tokens"],
                    "output_tokens": model_result["output_tokens"],
                    "termination_reason": model_result.get("termination_reason"),
                    "protocol_errors": model_result.get("protocol_errors", 0),
                    "agent_returncode": model_result["returncode"],
                    "agent_timed_out": model_result["timed_out"],
                    "agent_seconds": model_result["duration_seconds"],
                    "stderr": model_result["stderr"],
                    "actions": model_result["actions"],
                })
                condition_result["duration_seconds"] = round(time.monotonic() - started, 2)
                condition_result["gate_blocks"] = sum(
                    not item.get("ok", True)
                    and "BLOCKED BY HARNESS" in item.get("observation", "")
                    for item in model_result["actions"]
                )
                f2p_rc, f2p_output = runner.run(fail_to_pass)
                agent_log("verification", scope="fail_to_pass", returncode=f2p_rc,
                          passed=f2p_rc == 0, output=f2p_output)
                p2p_rc, p2p_output = runner.run(pass_to_pass)
                agent_log("verification", scope="pass_to_pass", returncode=p2p_rc,
                          passed=p2p_rc == 0, output=p2p_output)
                condition_result["tests"] = {
                    "fail_to_pass": {
                        "returncode": f2p_rc,
                        "selector_count": len(fail_to_pass),
                        "passed": f2p_rc == 0,
                        "output": f2p_output[-10000:],
                        "counts": pytest_counts(f2p_output),
                    },
                    "pass_to_pass": {
                        "returncode": p2p_rc,
                        "selector_count": len(pass_to_pass),
                        "passed": p2p_rc == 0,
                        "output": p2p_output[-10000:],
                        "counts": pytest_counts(p2p_output),
                    },
                }
                condition_result["selector_aliases"] = getattr(runner, "selector_aliases", {})
                protected_after = _protected_snapshot(str(workspace))
                protected_ok = protected_after == protected_before
                condition_result["protected_tests_unchanged"] = protected_ok
                untracked = set(_git(
                    ["ls-files", "--others", "--exclude-standard"], str(workspace)
                ).splitlines())
                new_files = sorted(edited_paths & untracked)
                if new_files:
                    _git(["add", "-N", "--", *new_files], str(workspace))
                patch = _run(["git", "diff", "--binary", "HEAD"], cwd=str(workspace))
                if patch.returncode:
                    raise RuntimeError(f"Could not collect model patch:\n{patch.stdout}")
                (result_dir / "agent.patch").write_text(patch.stdout, encoding="utf-8")
                accepted = (
                    model_result["returncode"] == 0
                    and not model_result["timed_out"]
                    and f2p_rc == 0
                    and p2p_rc == 0
                    and protected_ok
                )
                condition_result["status"] = "PASS" if accepted else "FAIL"
                agent_log("arm_end", status=condition_result["status"],
                          protected_tests_unchanged=protected_ok)
                condition_result["infrastructure_error"] = (model_result["returncode"] != 0 or
                    model_result["timed_out"] or f2p_rc not in (0, 1) or p2p_rc not in (0, 1))
            except BaseException as exc:
                agent_log("arm_error", error=str(exc), error_type=type(exc).__name__)
                raise
            finally:
                try:
                    runner.close()
                finally:
                    if runtime.memory and runtime.memory.con:
                        runtime.memory.con.close()
                    persist_report()
            print(f"    {condition_result['status']}: {condition_result.get('tests', {}).get('fail_to_pass', {}).get('counts')}", flush=True)
        task_result["comparison"] = compare_pair(task_result["conditions"])
        persist_report()
        print("  PAIR RESULT: " + json.dumps(task_result["comparison"]), flush=True)
        callback = getattr(args, "on_pair", None)
        if callback:
            callback(task_result)
        if getattr(args, "paired_check", False) and any(
                r.get("infrastructure_error") for r in task_result["conditions"].values()):
            report["stopped_on_error"] = task["instance_id"]
            persist_report()
            break

    persist_report()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run paired GateKeeper/no-GateKeeper tasks from Matplotlib SWE-bench Lite."
    )
    parser.add_argument("--dataset", default="data/swe-bench-lite/data/test-00000-of-00001.parquet")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--agent", choices=["codex", "opencode", "claude", "ollama"], default="ollama")
    parser.add_argument("--oldest-first", action="store_true")
    parser.add_argument("--run-order", choices=["alternating", "without-first"], default="alternating")
    parser.add_argument("--environment-dir", default=None)
    parser.add_argument("--native-cache", default=None, help="Root of matching prebuilt benchmark workspaces")
    parser.add_argument("--paired-check", action="store_true")
    parser.add_argument("--memory", choices=["code", "reasoning"], default="code")
    parser.add_argument("--environment", choices=["host", "docker"], default="host",
                        help="host mode uses local Python and is not the official environment")
    parser.add_argument("--host-python", default="python3.9",
                        help="Python executable for host mode (Matplotlib 3.7: Python 3.8–3.11)")
    parser.add_argument("--docker-image-template", default=None,
                        help="Docker image tag template; supports {instance_id} and {version}")
    parser.add_argument("--platform", default="linux/amd64")
    parser.add_argument("--cache-dir", default="~/.cache/gatekeeper-swebench/matplotlib.git")
    parser.add_argument("--outdir", default="swebench-lite-results")
    parser.add_argument("--model", default="beam:cloud")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--model-timeout", type=int, default=900)
    parser.add_argument("--pytest-timeout", type=int, default=1800)
    parser.add_argument("--setup-timeout", type=int, default=1800)
    parser.add_argument("--max-turns", type=int, default=30)
    args = parser.parse_args(argv)
    if (args.count < 1 or args.model_timeout < 1 or args.pytest_timeout < 1
            or args.setup_timeout < 1 or args.max_turns < 1):
        parser.error("--count, timeouts, and --max-turns must be positive")
    try:
        report = run_benchmark(args)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "tasks": [
            {
                "instance_id": task["instance_id"],
                "conditions": {
                    condition: result.get("status")
                    for condition, result in task["conditions"].items()
                },
            }
            for task in report["tasks"]
        ],
        "artifacts": report["artifacts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
