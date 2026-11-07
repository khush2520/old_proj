"""Keep SWE-bench's Python 3.11 IntEnum parameter IDs on older host Python.

Only generated test names change; parameter values and test bodies are untouched.
"""
from enum import IntEnum


class CompatIDs:
    def pytest_make_parametrize_id(self, config, val, argname):
        if isinstance(val, IntEnum):
            return str(int(val))
        return None
