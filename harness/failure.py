"""Run tests and turn a traceback into a signature the harness can compare."""
from __future__ import annotations

import os
import json
import re
import subprocess
import sys
import tempfile

FRAME_NATIVE = re.compile(r'File "([^"]+)", line (\d+), in (\w+)')
FRAME_LONG = re.compile(r"^([\w./\\-]+\.py):(\d+): in (\w+)$")
FAILED_RE = re.compile(r"^FAILED\s+(\S+?::\S+)", re.M)
EXC_LONG = re.compile(r"^E\s+([A-Za-z_][\w.]*(?:Error|Exception|Warning))(?::\s*(.*))?$")
EXC_NATIVE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning))(?::\s*(.*))?$")


def run_pytest(ws: str, test: str | None = None, timeout: int = 180,
               fail_fast: bool = False, *, test_results: list | None = None):
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short"]
    if fail_fast:
        cmd.append("-x")
    if test:
        cmd.append(test)
    if test_results is None:
        proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=timeout)
    else:
        # An opt-in reporter captures exact node IDs and every test phase. A
        # missing/interrupted report supplies no evidence; never infer passes
        # from a green process exit or human-readable output.
        test_results.clear()
        with tempfile.TemporaryDirectory(prefix="gk-pytest-evidence-") as directory:
            report = os.path.join(directory, "tests.json")
            plugin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pytest_evidence.py")
            bootstrap = (
                "import runpy,sys,pytest; "
                "plugin=runpy.run_path(sys.argv[1])['EvidencePlugin'](sys.argv[2]); "
                "sys.exit(pytest.main(sys.argv[3:],plugins=[plugin]))"
            )
            # A same-size edit within one filesystem timestamp tick can otherwise
            # reuse old Python/pytest bytecode and "verify" the previous source.
            command = [sys.executable, "-X", "pycache_prefix=" + os.path.join(directory, "pycache"),
                       "-c", bootstrap, plugin, report, *cmd[3:]]
            proc = subprocess.run(command, cwd=ws, capture_output=True, text=True, timeout=timeout)
            try:
                with open(report, encoding="utf-8") as fh:
                    test_results.extend(json.load(fh))
            except (OSError, ValueError):
                pass
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _normalize(text: str) -> str:
    text = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", text or "")
    text = re.sub(r"\d+", "N", text)
    return " ".join(text.split())[:240]


def parse(output: str, ws: str = "") -> dict:
    ws = os.path.realpath(os.path.abspath(ws)) if ws else ""

    test = None
    m = FAILED_RE.search(output)
    if m:
        test = m.group(1)

    frames = []
    for path, line, func in FRAME_NATIVE.findall(output):
        rel = os.path.relpath(os.path.realpath(path), ws).replace(os.sep, "/") if ws else path
        frames.append((rel, int(line), func))
    if not frames:
        for line in output.splitlines():
            m2 = FRAME_LONG.match(line.strip())
            if m2:
                rel = os.path.relpath(os.path.realpath(m2.group(1)), ws).replace(os.sep, "/") if ws else m2.group(1)
                frames.append((rel, int(m2.group(2)), m2.group(3)))

    exc, msg = None, ""
    tail_exc = None
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if stripped.startswith("FAILED "):
            continue
        m_tail = re.match(r"^([\w./\\-]+\.py):(\d+): ([A-Za-z_][\w.]*)$", stripped)
        if m_tail and tail_exc is None:
            tail_exc = m_tail.group(3)
        m3 = EXC_LONG.match(stripped)
        if not m3:
            m3 = EXC_NATIVE.match(stripped)
        if m3:
            exc, msg = m3.group(1), m3.group(2) or ""
            break
    if exc is None:
        exc = tail_exc or ("AssertionError" if "assert " in output else None)

    tail = frames[-3:] if frames else []

    e_lines = [line.strip()[1:].strip() for line in output.splitlines()
               if line.strip().startswith("E ")]
    detail = " | ".join(e_lines[:4])

    return {
        "test": test,
        "exception": exc,
        "message": msg,
        "detail": detail,
        "frames": tail,
        "signature": f"{exc}:{_normalize(detail or msg)}",
        "passed": test is None,
        "raw": output,
    }
