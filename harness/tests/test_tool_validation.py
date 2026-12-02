import errno

import pytest

from harness.gate import Gate
from harness.tools import Runtime, execute


def baseline(tmp_path):
    return Runtime(str(tmp_path), Gate(protect_tests=False, enforce_claims=False,
                                      strict_edits=False), memory_mode="off")


@pytest.mark.parametrize("tool", ["read_file", "read_symbol", "write_file", "edit_file", "replace_function"])
def test_code_in_path_is_rejected_without_touching_files(tmp_path, tool):
    source = tmp_path / "catalog.py"
    source.write_text("original contents")
    ok, observation = execute({"tool": tool, "args": {
        "path": 'catalog.py\ncontent">\ndef page_items(): return []',
    }}, baseline(tmp_path))
    assert not ok and "single-line filename" in observation
    assert '"content"' in observation
    assert source.read_text() == "original contents"
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("args", [
    {"path": "catalog.py"},
    {"path": "catalog.py", "content": None},
    {"path": 42, "content": "replacement"},
])
def test_malformed_writes_cannot_truncate_existing_files(tmp_path, args):
    source = tmp_path / "catalog.py"
    source.write_text("original contents")
    ok, _ = execute({"tool": "write_file", "args": args}, baseline(tmp_path))
    assert not ok and source.read_text() == "original contents"


def test_filesystem_errors_become_retryable_observations(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(errno.ENAMETOOLONG, "File name too long")
    monkeypatch.setattr("harness.tools.os.makedirs", fail)
    ok, observation = execute({"tool": "write_file", "args": {
        "path": "catalog.py", "content": "replacement",
    }}, baseline(tmp_path))
    assert not ok and "File name too long" in observation


def test_valid_write_still_works_after_rejected_action(tmp_path):
    rt = baseline(tmp_path)
    assert not execute({"tool": "write_file", "args": {"path": "catalog.py\ncode"}}, rt)[0]
    assert execute({"tool": "write_file", "args": {"path": "catalog.py", "content": "fixed"}}, rt)[0]
    assert (tmp_path / "catalog.py").read_text() == "fixed"
