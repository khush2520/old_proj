from types import SimpleNamespace

import pytest

from harness.gate import Blocked, Gate
from harness.swebench_lite import (
    _as_list,
    _is_incomplete_checkout,
    _validate_host_python,
    graph_delta,
    graph_snapshot,
    select_latest,
)


def test_as_list_decodes_dataset_json_values():
    assert _as_list('["path::test_one", "path::test_two"]') == [
        "path::test_one",
        "path::test_two",
    ]


def test_incomplete_checkout_detects_missing_files_and_preserves_base_revision(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    from harness.swebench_lite import _run

    commands = [
        ["git", "init", "-q"],
        ["git", "config", "user.name", "Test"],
        ["git", "config", "user.email", "test@example.invalid"],
    ]
    for command in commands:
        result = _run(command, cwd=str(repo))
        assert result.returncode == 0, result.stdout
    tracked = repo / "tracked.py"
    tracked.write_text("value = 1\n")
    for command in (["git", "add", "tracked.py"], ["git", "commit", "-qm", "base"]):
        result = _run(command, cwd=str(repo))
        assert result.returncode == 0, result.stdout

    base_commit = _run(["git", "rev-parse", "HEAD"], cwd=str(repo)).stdout.strip()
    assert not _is_incomplete_checkout(repo, base_commit)

    tracked.unlink()

    assert _is_incomplete_checkout(repo, base_commit)
    assert not _is_incomplete_checkout(repo, "0" * 40)


@pytest.mark.parametrize(
    ("version", "accepted"),
    [("3.8.20", True), ("3.11.14", True), ("3.7.18", False), ("3.14.0", False)],
)
def test_validate_host_python_checks_matplotlib_37_compatibility(
    monkeypatch, version, accepted
):
    monkeypatch.setattr("harness.swebench_lite.shutil.which", lambda _: "/usr/bin/python")
    monkeypatch.setattr(
        "harness.swebench_lite._run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=version),
    )

    if accepted:
        assert _validate_host_python("python") == "/usr/bin/python"
    else:
        with pytest.raises(RuntimeError, match="Python"):
            _validate_host_python("python")


def test_select_latest_filters_repository_and_sorts_deterministically():
    rows = [
        {"repo": "matplotlib/matplotlib", "instance_id": "older", "created_at": "2023-01-01"},
        {"repo": "other/repo", "instance_id": "other", "created_at": "2024-01-01"},
        {"repo": "matplotlib/matplotlib", "instance_id": "newer", "created_at": "2023-02-01"},
        {"repo": "matplotlib/matplotlib", "instance_id": "tie-b", "created_at": "2023-02-01"},
    ]

    assert [row["instance_id"] for row in select_latest(rows, 2)] == ["tie-b", "newer"]


def test_graph_delta_reports_node_and_edge_changes():
    before = {
        "nodes": [{"id": "a", "kind": "function"}, {"id": "b", "kind": "module"}],
        "edges": [["a", "b", "calls"]],
        "claims": [],
    }
    after = {
        "nodes": [{"id": "a", "kind": "function"}, {"id": "c", "kind": "module"}],
        "edges": [["a", "c", "calls"]],
        "claims": [],
    }

    delta = graph_delta(before, after)

    assert [node["id"] for node in delta["added_nodes"]] == ["c"]
    assert [node["id"] for node in delta["removed_nodes"]] == ["b"]
    assert delta["added_edges"] == [["a", "c", "calls"]]
    assert delta["removed_edges"] == [["a", "b", "calls"]]


def test_graph_snapshot_keeps_stable_node_edge_and_claim_data():
    graph = SimpleNamespace(
        nodes={"n": {"id": "n", "kind": "function", "name": "f",
                     "file": "src.py", "line": 2, "mtime": 1.0}},
        edges=[("n", "m", "calls")],
        claims=[
            SimpleNamespace(id="c", text="contract", kind="contract",
                            anchor="f", file="src.py", line=3),
        ],
    )

    snapshot = graph_snapshot(graph)

    assert snapshot["nodes"] == [{
        "id": "n", "kind": "function", "name": "f", "file": "src.py", "line": 2,
    }]
    assert snapshot["edges"] == [["n", "m", "calls"]]
    assert snapshot["claims"][0]["id"] == "c"


@pytest.mark.parametrize(
    "path",
    [
        "lib/matplotlib/tests/baseline_images/axes.png",
        "lib/matplotlib/tests/test_axes.py",
        "lib/matplotlib/conftest.py",
        "probes/injected.py",
    ],
)
def test_gate_protects_nested_tests_and_probe_files(path):
    with pytest.raises(Blocked, match="test files are read-only"):
        Gate(protect_tests=True).check_write(path, "FIX", 0)
