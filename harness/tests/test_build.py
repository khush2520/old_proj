import shutil
from pathlib import Path

from harness.loop import Config, run_build


class RecoveringBuildProvider:
    def __init__(self):
        self.turn = 0
        self.initial_prompt = ""
        self.reopen_prompt = ""

    def step(self, messages):
        self.turn += 1
        if self.turn == 1:
            self.initial_prompt = messages[-1]["content"]
            return {
                "tool": "declare_claim",
                "args": {
                    "text": "the discounted total is never negative",
                    "kind": "invariant",
                    "anchor": "discount.apply_discount",
                },
            }
        if self.turn == 2:
            return {
                "tool": "write_file",
                "args": {
                    "path": "discount.py",
                    "content": (
                        "def apply_discount(cart, percent):\n"
                        "    total = sum(item['price'] * item['qty'] "
                        "for item in cart.items.items())\n"
                        "    return max(0.0, round(total * "
                        "(1 - percent / 100.0), 2))\n"
                    ),
                },
            }
        if self.turn == 3:
            return {"tool": "finish_subtask", "args": {"summary": "apply discount"}}
        if self.turn == 4:
            self.reopen_prompt = messages[-1]["content"]
            return {
                "tool": "replace_function",
                "args": {
                    "path": "discount.py",
                    "name": "apply_discount",
                    "source": (
                        "def apply_discount(cart, percent):\n"
                        "    total = cart.total()\n"
                        "    return max(0.0, round(total * "
                        "(1 - percent / 100.0), 2))\n"
                    ),
                },
            }
        if self.turn == 5:
            return {"tool": "finish_subtask", "args": {"summary": "apply discount"}}
        raise AssertionError("build loop requested more model turns than expected")


def test_build_reopens_with_imported_source_and_recovers_from_bad_model_edit(
    tmp_path, monkeypatch
):
    repo = Path(__file__).resolve().parents[2]
    shutil.copytree(repo / "demoapp", tmp_path / "demoapp")
    provider = RecoveringBuildProvider()
    monkeypatch.setattr("harness.loop.build_provider", lambda *args, **kwargs: provider)

    result = run_build(
        "discount",
        Config(root=str(tmp_path), workdir=".work", outdir="traces", provider="ollama"),
    )

    assert "class Cart" in provider.initial_prompt
    assert "items: list" in provider.initial_prompt
    assert "def total(self):" in provider.initial_prompt
    assert "AttributeError: 'list' object has no attribute 'items'" in provider.reopen_prompt
    assert result["status"] == "closed"
    assert result["verified"] is True
