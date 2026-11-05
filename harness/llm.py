"""Model providers. Open-weight only, and swappable via one env var.

The harness never depends on a model being good: ranking and probing are
deterministic. The model only proposes a patch. That is why a 7B is enough.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON in reply")


class ScriptedProvider:
    """Replays a canned transcript. Also the demo's failure insurance."""

    name = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.used = []

    def step(self, messages) -> dict:
        if self.script:
            action = self.script.pop(0)
        else:
            action = {"tool": "finish_subtask", "args": {"summary": "script exhausted"}}
        self.used.append(action)
        return action

    def say(self, messages) -> str:
        return "Scripted explanation."


class RemoteProvider:
    """Any OpenAI-compatible endpoint: Ollama, vLLM, llama.cpp, Together, ..."""

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, temperature: float = 0.1,
                 timeout: int = 120, max_tokens: int = 700):
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL")
                         or "http://localhost:11434/v1").rstrip("/")
        self.model = model or os.getenv("MODEL") or "qwen2.5-coder:3b"
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or "ollama"
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._checked = False
        self.name = self.model

    def _preflight(self):
        """Fail fast when the model is not actually available.

        Without this, Ollama silently starts a multi-GB pull and the harness
        looks like it hung.
        """
        if "11434" not in self.base_url and "ollama" not in self.base_url:
            return
        base = self.base_url.removesuffix("/v1")
        try:
            with urllib.request.urlopen(f"{base}/api/tags", timeout=4) as resp:
                tags = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"cannot reach Ollama at {base}: {exc}") from exc
        names = {m.get("name") for m in tags.get("models", [])}
        if names and self.model not in names:
            raise RuntimeError(
                f"model '{self.model}' is not pulled. Available: {', '.join(sorted(names))}. "
                f"Run: ollama pull {self.model}"
            )

    def _chat(self, messages, json_mode: bool) -> str:
        if not self._checked:
            self._preflight()
            self._checked = True
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if "11434" in self.base_url or "ollama" in self.base_url:
            payload["keep_alive"] = "30m"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"model call failed at {self.base_url}: {exc}. "
                "Start Ollama (`ollama serve`), pull the model, or pass --provider scripted."
            ) from exc
        return body["choices"][0]["message"]["content"]

    def step(self, messages) -> dict:
        last_error = None
        for _ in range(3):
            content = self._chat(messages, json_mode=True)
            try:
                return _extract_json(content)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That was not valid: {exc}. "
                                               "Reply with exactly one JSON object."},
                ]
        raise RuntimeError(f"model could not produce a valid action: {last_error}")

    def say(self, messages) -> str:
        return self._chat(messages, json_mode=False)


def build_provider(kind: str, script=None, model: str | None = None):
    if kind == "scripted":
        return ScriptedProvider(script or [])
    if kind in ("ollama", "remote", "openai"):
        return RemoteProvider(model=model)
    raise ValueError(f"unknown provider '{kind}'")
