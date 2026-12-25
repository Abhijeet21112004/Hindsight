"""Minimal Ollama client with an on-disk cache.

Everything runs at temperature 0 with a fixed seed. Replies are cached by a hash of the full
request, so repeating an evaluation is free and changing one word of a prompt re-runs only that
prompt.
"""
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .corpus import ROOT

HOST = os.environ.get("HINDSIGHT_OLLAMA", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("HINDSIGHT_CHAT_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.environ.get("HINDSIGHT_EMBED_MODEL", "nomic-embed-text")

# The model is forced to reply with this JSON shape, whatever the prompt says. It writes the fields in
# this order, so `abstain` comes last, after it has tried to answer. The list is capped because
# without a cap the model sometimes repeated ids until it ran out of tokens.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},  # one or two sentences for the reader
        "value": {"type": "string"},  # just the figure, date or yes/no; this is what gets scored
        "citations": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "abstain": {"type": "boolean"},  # true when the sources do not answer the question
    },
    "required": ["answer", "value", "citations", "abstain"],
}


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, host: str = HOST, cache_dir: Path | None = ROOT / ".cache"):
        self.host, self.cache_dir = host, cache_dir

    def _post(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()  # do not sort keys: field order matters
        cached = None
        if self.cache_dir:
            digest = hashlib.sha256(path.encode() + body).hexdigest()
            cached = self.cache_dir / digest[:2] / f"{digest}.json"
            if cached.exists():
                return json.loads(cached.read_text(encoding="utf-8"))
        request = urllib.request.Request(
            self.host + path, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                reply = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise OllamaError(f"Ollama said: {error.read().decode(errors='replace')}") from error
        except urllib.error.URLError as error:
            raise OllamaError(f"Cannot reach Ollama at {self.host}. Is it running?") from error
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            partial = cached.with_suffix(".tmp")
            partial.write_text(json.dumps(reply), encoding="utf-8")
            partial.replace(cached)
        return reply

    def chat_json(self, messages: list[dict]) -> dict:
        reply = self._post(
            "/api/chat",
            {
                "model": CHAT_MODEL,
                "messages": messages,
                "stream": False,
                "format": ANSWER_SCHEMA,
                "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": 300},
            },
        )
        try:
            answer = json.loads(reply["message"]["content"])
            # The prompts define value "none" as "not answered". The small model often writes it and
            # forgets the flag, so the two are made consistent here, for every system alike.
            answer["abstain"] = answer["abstain"] or answer["value"].strip(" .").lower() == "none"
            return answer
        except json.JSONDecodeError:  # ran out of tokens in the middle of the JSON
            return {"answer": "", "value": "", "citations": [], "abstain": False, "broken": True}

    def embed(self, texts: list[str]) -> np.ndarray:
        """One row per text, NOT normalised. That matters when you write cosine similarity."""
        rows: list[list[float]] = []
        for i in range(0, len(texts), 16):
            payload = {"model": EMBED_MODEL, "input": texts[i : i + 16]}
            rows.extend(self._post("/api/embed", payload)["embeddings"])
        return np.asarray(rows, dtype=np.float32)
