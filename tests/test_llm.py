"""The client against a local stub server, so this runs without Ollama installed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hindsight.llm import Ollama, OllamaError


@pytest.fixture
def stub():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        content = json.dumps({"answer": "a", "value": "1", "citations": [], "abstain": False})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/api/embed":
                reply = {"embeddings": [[float(len(t)), 1.0] for t in body["input"]]}
            else:
                reply = {"message": {"content": Handler.content}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls, Handler
    server.shutdown()


def test_replies_are_cached_per_prompt(stub, tmp_path):
    host, calls, _ = stub
    llm = Ollama(host, tmp_path)
    for content in ("x", "x", "y"):
        assert llm.chat_json([{"role": "user", "content": content}])["value"] == "1"
    assert len(calls) == 2


def test_embed_batches_and_keeps_order(stub, tmp_path):
    host, calls, _ = stub
    matrix = Ollama(host, tmp_path).embed(["a" * n for n in range(1, 21)])
    assert matrix.shape == (20, 2) and matrix[:, 0].tolist() == list(range(1, 21))
    assert len(calls) == 2


def test_cut_off_json_is_flagged(stub, tmp_path):
    host, _, handler = stub
    handler.content = '{"answer": "unfinis'
    assert Ollama(host, tmp_path).chat_json([])["broken"] is True


def test_clear_error_when_ollama_is_off(tmp_path):
    with pytest.raises(OllamaError, match="Is it running"):
        Ollama("http://127.0.0.1:9", tmp_path).chat_json([])


def test_schema_reaches_the_model_in_the_declared_order(stub, tmp_path):
    host, calls, _ = stub
    Ollama(host, tmp_path).chat_json([])
    assert list(calls[0][1]["format"]["properties"]) == ["answer", "value", "citations", "abstain"]


def test_value_none_counts_as_abstaining(stub, tmp_path):
    host, _, handler = stub
    handler.content = json.dumps({"answer": "a", "value": "None.", "citations": [], "abstain": False})
    assert Ollama(host, tmp_path).chat_json([])["abstain"] is True
