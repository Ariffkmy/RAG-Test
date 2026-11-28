"""Minimal streaming client for a local Ollama chat model."""

from __future__ import annotations

import json
from collections.abc import Iterator

import requests


class OllamaLLM:
    def __init__(self, settings):
        self.settings = settings
        self.base = settings.ollama_url
        self._session = requests.Session()

    def _payload(self, messages: list[dict], stream: bool, **options) -> dict:
        opts = {"temperature": self.settings.temperature, "num_ctx": self.settings.num_ctx}
        opts.update(options)
        return {"model": self.settings.llm_model, "messages": messages, "stream": stream,
                "keep_alive": self.settings.keep_alive, "options": opts}

    def stream(self, messages: list[dict], **options) -> Iterator[str]:
        with self._session.post(f"{self.base}/api/chat", json=self._payload(messages, True, **options),
                                stream=True, timeout=600) as r:
            if r.status_code == 404:
                raise RuntimeError(f"Model '{self.settings.llm_model}' not found. "
                                   f"Run: ollama pull {self.settings.llm_model}")
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise RuntimeError(data["error"])
                piece = (data.get("message") or {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    break

    def complete(self, messages: list[dict], **options) -> str:
        return "".join(self.stream(messages, **options))

    def warmup(self) -> None:
        """Load the model into memory so the first real answer starts immediately."""
        try:
            self._session.post(f"{self.base}/api/chat", json={
                "model": self.settings.llm_model, "messages": [], "keep_alive": self.settings.keep_alive,
            }, timeout=120)
        except requests.RequestException:
            pass


def check_ollama(settings) -> tuple[bool, str, list[str]]:
    """Return (reachable, message, installed_models)."""
    try:
        r = requests.get(f"{settings.ollama_url}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException as e:
        return False, f"Ollama not reachable at {settings.ollama_url} ({e}). Is it running? (`ollama serve`)", []
    models = [m["name"] for m in r.json().get("models", [])]
    missing = [m for m in (settings.llm_model, settings.embed_model)
               if m != "hash" and not any(x == m or x == f"{m}:latest" or x.split(":")[0] == m for x in models)]
    if missing:
        return True, "Missing models: " + ", ".join(missing) + " → run: " + \
            " && ".join(f"ollama pull {m}" for m in missing), models
    return True, "OK", models
