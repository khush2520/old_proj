"""Gates: the part that makes this a harness and not a wrapper.

The model may propose. The harness decides what is allowed and what is true.
Every gate is a small `if`; every block is a message the model is made to read.
"""
from __future__ import annotations


class Blocked(Exception):
    """Raised when the model attempts a transition the harness forbids."""

    def __init__(self, reason: str, hint: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.hint = hint


PROTECTED_PREFIXES = ("tests/", "test_", "conftest.py", "probes/")


class Gate:
    def __init__(self, protect_tests: bool = True, allow_open_claims: bool = False,
                 enforce_claims: bool = True, strict_edits: bool = True):
        self.protect_tests = protect_tests
        self.allow_open_claims = allow_open_claims
        self.enforce_claims = enforce_claims
        self.strict_edits = strict_edits
        self.blocks: list[dict] = []

    # ------------------------------------------------------------- policies
    def check_write(self, path: str, state: str, declared_this_subtask: int) -> None:
        rel = path.replace("\\", "/").lstrip("./")
        if self.protect_tests:
            if any(rel.startswith(p) or rel.split("/")[-1].startswith(p)
                   for p in PROTECTED_PREFIXES):
                raise Blocked(
                    "test files are read-only to the agent",
                    "Fix the implementation, or declare the assumption that makes "
                    "the test itself wrong. Do not edit the assertion.",
                )
        if (self.enforce_claims and state in ("BUILD", "IMPLEMENT")
                and declared_this_subtask == 0):
            raise Blocked(
                "no claim declared for this subtask",
                "Call declare_claim first. The harness does not accept unverified "
                "edits: state the assumption or contract this change relies on.",
            )

    def check_fix(self, state: str, probes: list[dict]) -> None:
        if state == "FIX" and not probes:
            raise Blocked(
                "no probe result available",
                "The harness probes before it patches. Ranking alone is not evidence.",
            )

    def check_done(self, confirmed_claim_id: str | None, claims) -> None:
        if self.allow_open_claims:
            return
        if confirmed_claim_id is None:
            raise Blocked(
                "no causal claim confirmed",
                "Nothing reproduced the failure, so there is nothing to close on. "
                "Escalate: widen the graph or declare a new claim.",
            )
        for c in claims:
            if c.id == confirmed_claim_id and c.status != "verified":
                raise Blocked(
                    "confirmed claim is still unverified",
                    "The harness marks a claim verified only when the failing test "
                    "passes after the fix.",
                )

    # -------------------------------------------------------------- logging
    def record(self, path: str, state: str, reason: str) -> None:
        self.blocks.append({"path": path, "state": state, "reason": reason})
