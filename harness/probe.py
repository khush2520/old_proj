"""The probe: attribution by counterfactual execution.

Given a claim and the observed failure, apply the claim's declared violation to
a CLEAN copy of the repo and rerun the failing test.

  reproduced      -> violating this assumption alone produces this failure
  not_reproduced  -> the failure needs something else
  invalid         -> the falsifier no longer applies (claim/code drift)

This is the step that turns "I ranked some strings" into evidence.
"""
from __future__ import annotations

import os
import shutil
import tempfile

from . import falsifiers
from .failure import parse, run_pytest


def _apply(root: str, patches) -> bool:
    for rel, old, new in patches:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            return False
        text = open(path, encoding="utf-8").read()
        if old not in text:
            return False
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
    return True


def probe(clean_root: str, candidate: dict, observed: dict) -> dict:
    name = candidate.get("falsifier")
    result = {
        "claim_id": candidate["claim_id"],
        "claim": candidate["text"],
        "falsifier": name,
        "status": "skipped",
        "reproduced": None,
        "detail": "",
    }
    if not name:
        result["detail"] = "claim declares no falsifier"
        return result
    if not falsifiers.known(name):
        result["status"] = "invalid"
        result["detail"] = f"unknown falsifier '{name}'"
        return result

    tmp = tempfile.mkdtemp(prefix="gk-probe-")
    try:
        shutil.copytree(clean_root, tmp, dirs_exist_ok=True)
        if not _apply(tmp, falsifiers.FALSIFIERS[name]):
            result["status"] = "invalid"
            result["detail"] = "falsifier no longer applies (claim or code drifted)"
            return result

        rc, out = run_pytest(tmp, observed.get("test"), fail_fast=True)
        got = parse(out, tmp)

        if rc == 0:
            result["status"] = "not_reproduced"
            result["detail"] = "failing test still passes under this violation"
            return result

        same_test = got.get("test") == observed.get("test")
        same_sig = got.get("signature") == observed.get("signature")
        if same_test and same_sig:
            result["status"] = "reproduced"
            result["detail"] = f"{got['exception']} in {got['test']} (same signature)"
            result["reproduced"] = True
        else:
            result["status"] = "not_reproduced"
            result["detail"] = (
                f"different failure: {got.get('exception')} in {got.get('test')}"
            )
            result["got_signature"] = got.get("signature")
            result["reproduced"] = False
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
