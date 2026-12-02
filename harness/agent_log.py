"""Immediately persisted agent transcripts for paired benchmark runs."""
from datetime import datetime, timezone
import json
from pathlib import Path


def _serializable(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


class AgentLog:
    """Append and close on every event, so interrupted runs retain their logs.

    Callers provide prompts/responses, never HTTP headers or environment dumps.
    Responses are recorded when each request completes, not token by token.
    """

    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.paths = {name: str(directory / filename) for name, filename in {
            "text": "agent.log", "events": "agent.events.jsonl",
            "stdout": "agent.stdout.log", "stderr": "agent.stderr.log",
            "prompt": "agent.prompt.txt",
        }.items()}
        for path in self.paths.values():
            Path(path).touch(exist_ok=True)

    def __call__(self, kind, **payload):
        payload = _serializable(payload)
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        event = dict(time=timestamp, kind=kind, **payload)
        with open(self.paths["events"], "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        turn = payload.get("turn")
        label = f" turn={turn + 1}" if turn is not None else ""
        with open(self.paths["text"], "a", encoding="utf-8") as stream:
            stream.write(f"\n[{timestamp}] {kind}{label}\n")
            text_fields = {key: value for key, value in payload.items()
                           if key in ("prompt", "stdout", "stderr", "observation", "output")
                           and isinstance(value, str)}
            metadata = {key: value for key, value in payload.items() if key not in text_fields}
            if metadata:
                stream.write(json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n")
            for key, value in text_fields.items():
                if value:
                    stream.write(f"{key}:\n{value}\n")
        if kind == "agent_prompt":
            with open(self.paths["prompt"], "a", encoding="utf-8") as stream:
                stream.write(payload.get("prompt", "") + "\n")
        for name in ("stdout", "stderr"):
            text = payload.get(name)
            if text:
                with open(self.paths[name], "a", encoding="utf-8") as stream:
                    stream.write(str(text))
                    if not str(text).endswith("\n"):
                        stream.write("\n")
        if "response" in payload:
            with open(self.paths["stdout"], "a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload["response"], ensure_ascii=False, default=str) + "\n")
