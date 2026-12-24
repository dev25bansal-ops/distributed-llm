"""Mocked-HTTP tests for the ADD-04..10 / ADV-01/02/04/05/09/12 CLI surface.

Every command here targets a mounted route or a local-only operation; the
server is replaced by a fake ``client_for`` so these assert request shape,
output, and — importantly — exit codes (failure must never read as success).
"""

from __future__ import annotations

import json

import httpx
import pytest
import typer
from typer.testing import CliRunner

from distllm.cli import api_extras, model_ops
from distllm.cli.main import app

runner = CliRunner()


class FakeResp:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload or {}
        self.content = content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://x/test")
            response = httpx.Response(self.status_code, json=self._payload, request=request)
            raise httpx.HTTPStatusError("err", request=request, response=response)


class FakeClient:
    """Records calls; answers from a script keyed by (method, path-prefix)."""

    def __init__(self, script):
        self.script = script  # list of (method, prefix, FakeResp|Exception)
        self.calls = []

    def _handle(self, method, url, **kw):
        self.calls.append((method, url, kw))
        # Longest prefix wins so /v1/files/f1/content beats /v1/files.
        matches = [
            (len(prefix), resp)
            for m, prefix, resp in self.script
            if m == method and url.startswith(prefix)
        ]
        if not matches:
            raise AssertionError(f"unexpected call {method} {url}")
        resp = max(matches, key=lambda t: t[0])[1]
        if isinstance(resp, Exception):
            raise resp
        return resp

    def get(self, url, **kw):
        return self._handle("GET", url, **kw)

    def post(self, url, **kw):
        return self._handle("POST", url, **kw)

    def patch(self, url, **kw):
        return self._handle("PATCH", url, **kw)

    def delete(self, url, **kw):
        return self._handle("DELETE", url, **kw)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def use_fake(monkeypatch, module, fake):
    monkeypatch.setattr(module, "client_for", lambda *a, **k: fake)


CONNECT = httpx.ConnectError("refused", request=httpx.Request("GET", "http://x/"))


# ── model pull / warmup / tokenize ─────────────────────────────────────────


def test_model_pull_success_reports_path(monkeypatch, tmp_path):
    import huggingface_hub

    seen = {}

    def fake_download(**kw):
        seen.update(kw)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    result = runner.invoke(app, ["model", "pull", "org/name", "-d", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert seen["local_dir"] == str(tmp_path)
    assert "Downloaded" in result.output


def test_model_pull_failure_exits_nonzero(monkeypatch):
    import huggingface_hub

    def boom(**kw):
        raise RuntimeError("offline")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    result = runner.invoke(app, ["model", "pull", "org/name"])
    assert result.exit_code == 1
    assert "Download failed" in result.output


def test_model_warmup_ok(monkeypatch):
    fake = FakeClient([("POST", "/v1/models/org/name/warmup",
                        FakeResp(200, {"status": "ok", "model": "org/name", "warmup_tokens": 16, "length": 42}))])
    use_fake(monkeypatch, model_ops, fake)
    result = runner.invoke(app, ["model", "warmup", "org/name"])
    assert result.exit_code == 0, result.output
    assert "Warmup OK" in result.output


def test_model_warmup_dead_server_exits_nonzero(monkeypatch):
    use_fake(monkeypatch, model_ops, FakeClient([("POST", "/v1/models/", CONNECT)]))
    result = runner.invoke(app, ["model", "warmup", "org/name"])
    assert result.exit_code == 1


def test_tokenize_via_server(monkeypatch):
    fake = FakeClient([("POST", "/v1/tokenize", FakeResp(200, {"input_tokens": 7}))])
    use_fake(monkeypatch, model_ops, fake)
    result = runner.invoke(app, ["tokenize", "hello there friend"])
    assert result.exit_code == 0, result.output
    # The server path must print the count, like the local fallback path does
    # (it used to return the count silently — exit 0, empty output).
    assert "7 tokens" in result.output


def test_tokenize_via_server_model_with_rich_markup_does_not_crash(monkeypatch):
    # --model is interpolated into a Rich markup string; an unescaped "[/dim]"
    # used to raise rich.errors.MarkupError and print a raw traceback.
    fake = FakeClient([("POST", "/v1/tokenize", FakeResp(200, {"input_tokens": 3}))])
    use_fake(monkeypatch, model_ops, fake)
    result = runner.invoke(
        app, ["tokenize", "hi there", "--model", "x[/dim]"]
    )
    assert result.exit_code == 0, result.output
    assert "3 tokens" in result.output
    assert "x[/dim]" in result.output


def test_tokenize_stdin_local(monkeypatch):
    pytest.importorskip("tiktoken")
    result = runner.invoke(app, ["tokenize", "--local"], input="hello world")
    assert result.exit_code == 0, result.output
    assert "2 tokens" in result.output


def test_tokenize_no_text_no_pipe_exits_nonzero():
    result = runner.invoke(app, ["tokenize"])
    assert result.exit_code == 1


# ── router / batch / files / embeddings / rerank ───────────────────────────


def test_router_show_and_test(monkeypatch):
    fake = FakeClient([
        ("GET", "/v1/router/capabilities", FakeResp(200, {
            "default_model": "m0", "rules": [], "hybrid_models": [], "stats": {},
        })),
        ("POST", "/v1/router/test", FakeResp(200, {
            "model": "coder", "rule_name": "code", "confidence": 0.9, "latency_ms": 1.0,
        })),
    ])
    use_fake(monkeypatch, api_extras, fake)
    r = runner.invoke(app, ["router", "show"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["router", "test", "write python"])
    assert r.exit_code == 0, r.output
    assert "coder" in r.output


def test_router_dead_server_exits_nonzero(monkeypatch):
    use_fake(monkeypatch, api_extras, FakeClient([("GET", "/v1/router/", CONNECT)]))
    assert runner.invoke(app, ["router", "show"]).exit_code == 1
    assert runner.invoke(app, ["router", "rules"]).exit_code == 1


def test_batch_submit_jsonl(monkeypatch, tmp_path):
    fake = FakeClient([("POST", "/v1/batch/submit", FakeResp(200, {"batch_id": "b1"}))])
    use_fake(monkeypatch, api_extras, fake)
    f = tmp_path / "in.jsonl"
    f.write_text('{"prompt": "hi"}\n{"prompt": "yo", "max_tokens": 5}\n')
    r = runner.invoke(app, ["batch", "submit", str(f)])
    assert r.exit_code == 0, r.output
    body = fake.calls[0][2]["json"]
    assert len(body["items"]) == 2 and body["items"][1]["max_tokens"] == 5


def test_batch_submit_missing_file_exits_nonzero(tmp_path):
    r = runner.invoke(app, ["batch", "submit", str(tmp_path / "nope.jsonl")])
    assert r.exit_code == 1


def test_batch_status_and_cancel(monkeypatch):
    fake = FakeClient([
        ("GET", "/v1/batch/b1/status", FakeResp(200, {"status": "completed", "total": 3})),
        ("POST", "/v1/batch/b1/cancel", FakeResp(200, {})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    assert runner.invoke(app, ["batch", "status", "b1"]).exit_code == 0
    assert runner.invoke(app, ["batch", "cancel", "b1"]).exit_code == 0


def test_files_upload_list_download_delete(monkeypatch, tmp_path):
    upload = tmp_path / "doc.txt"
    upload.write_text("payload")
    fake = FakeClient([
        ("POST", "/v1/files", FakeResp(200, {"id": "f1", "filename": "doc.txt"})),
        ("GET", "/v1/files", FakeResp(200, {"data": [{"id": "f1", "filename": "doc.txt", "purpose": "batch", "bytes": 7}]})),
        ("GET", "/v1/files/f1/content", FakeResp(200, {}, content=b"payload")),
        ("DELETE", "/v1/files/f1", FakeResp(200, {})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    assert runner.invoke(app, ["files", "upload", str(upload)]).exit_code == 0
    assert runner.invoke(app, ["files", "list"]).exit_code == 0
    out = tmp_path / "dl.txt"
    r = runner.invoke(app, ["files", "download", "f1", "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert out.read_bytes() == b"payload"
    assert runner.invoke(app, ["files", "delete", "f1"]).exit_code == 0


def test_files_upload_missing_local_file_exits_nonzero():
    r = runner.invoke(app, ["files", "upload", "definitely-not-here.txt"])
    assert r.exit_code == 1


def test_embeddings_and_rerank(monkeypatch):
    fake = FakeClient([
        ("POST", "/v1/embeddings", FakeResp(200, {"data": [{"index": 0, "embedding": [0.1, 0.2]}]})),
        ("POST", "/v1/rerank", FakeResp(200, {"results": [{"index": 1, "relevance_score": 0.8}]})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    assert runner.invoke(app, ["embeddings", "hello"]).exit_code == 0
    r = runner.invoke(app, ["rerank", "q?", "doc a", "doc b"])
    assert r.exit_code == 0, r.output
    assert "doc b" in r.output


# ── api-key / scheduler / node lifecycle ───────────────────────────────────


def test_api_key_create_list_revoke(monkeypatch):
    fake = FakeClient([
        ("POST", "/v1/api-keys", FakeResp(200, {"key_id": "k1", "key": "sk-secret"})),
        ("GET", "/v1/api-keys", FakeResp(200, {"keys": [{"key_id": "k1", "label": "ci", "role": "admin"}]})),
        ("DELETE", "/v1/api-keys/k1", FakeResp(200, {})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    r = runner.invoke(app, ["security", "api-key", "create", "ci", "--role", "admin"])
    assert r.exit_code == 0, r.output
    assert "sk-secret" in r.output
    assert runner.invoke(app, ["security", "api-key", "list"]).exit_code == 0
    assert runner.invoke(app, ["security", "api-key", "revoke", "k1"]).exit_code == 0


def test_scheduler_show_set(monkeypatch):
    fake = FakeClient([
        ("GET", "/v1/scheduler/config", FakeResp(200, {"max_batch_size": 8})),
        ("GET", "/v1/scheduler/stats", FakeResp(200, {"active_requests": 0})),
        ("PATCH", "/v1/scheduler/config", FakeResp(200, {"max_batch_size": 16})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    assert runner.invoke(app, ["system", "scheduler", "show"]).exit_code == 0
    r = runner.invoke(app, ["system", "scheduler", "set", "--max-batch-size", "16"])
    assert r.exit_code == 0, r.output
    assert fake.calls[-1][2]["json"] == {"max_batch_size": 16}
    # set with no options must refuse, not silently succeed
    assert runner.invoke(app, ["system", "scheduler", "set"]).exit_code == 1


def test_cluster_lifecycle_actions(monkeypatch):
    fake = FakeClient([
        ("POST", "/admin/v1/nodes/n1/undrain", FakeResp(200, {})),
        ("POST", "/admin/v1/nodes/n1/offline", FakeResp(200, {})),
        ("POST", "/admin/v1/nodes/n1/recover", FakeResp(200, {})),
    ])
    use_fake(monkeypatch, api_extras, fake)
    for action in ("undrain", "offline", "recover"):
        assert runner.invoke(app, ["cluster", action, "n1"]).exit_code == 0


def test_cluster_lifecycle_dead_server_exits_nonzero(monkeypatch):
    use_fake(monkeypatch, api_extras, FakeClient([("POST", "/admin/v1/nodes/", CONNECT)]))
    assert runner.invoke(app, ["cluster", "undrain", "n1"]).exit_code == 1


# ── trust / plan / credits / rehearse / mcp ────────────────────────────────


@pytest.fixture()
def trust_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTLLM_TRUST_DIR", str(tmp_path))
    return tmp_path


def test_trust_full_flow(trust_dir):
    pytest.importorskip("cryptography")
    from distllm.cli import trust as trust_mod

    assert runner.invoke(app, ["trust", "init"]).exit_code == 0
    # second init must refuse, not overwrite the key
    assert runner.invoke(app, ["trust", "init"]).exit_code == 1
    inv = trust_dir / "invite.json"
    r = runner.invoke(app, ["trust", "invite", "lend-plugged-in", "-o", str(inv)])
    assert r.exit_code == 0, r.output
    assert runner.invoke(app, ["trust", "verify-invite", str(inv)]).exit_code == 0
    tampered = json.loads(inv.read_text())
    tampered["policy"] = "dedicated"
    bad = trust_dir / "bad.json"
    bad.write_text(json.dumps(tampered))
    assert runner.invoke(app, ["trust", "verify-invite", str(bad)]).exit_code == 1

    c = runner.invoke(app, ["trust", "challenge"])
    nonce = [ln for ln in c.output.splitlines() if len(ln.strip()) == 64][0].strip()
    s = runner.invoke(app, ["trust", "respond", nonce])
    sig = [ln for ln in s.output.splitlines() if ln.strip()][-1].strip()
    pub = (trust_dir / "node.pub").read_text().strip()
    assert runner.invoke(app, ["trust", "verify", nonce, sig, pub]).exit_code == 0
    assert runner.invoke(app, ["trust", "verify", nonce, sig, pub[:-4] + "AAAA"]).exit_code == 1
    assert trust_mod is not None


def test_plan_fits_and_refuses(monkeypatch):
    monkeypatch.setattr("distllm.cli.trust._node_vram_gb", lambda: 0.0)
    nodes = '[{"name":"bob","vram_gb":24}]'
    r = runner.invoke(app, ["plan", "m", "--params", "7", "--no-local", "--nodes", nodes])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["plan", "m", "--params", "70", "--no-local", "--nodes", nodes])
    assert r.exit_code == 1
    assert "Does not fit" in r.output


def test_credits_ledger(trust_dir):
    assert runner.invoke(app, ["credits", "add", "bob", "3.5", "lent"]).exit_code == 0
    assert runner.invoke(app, ["credits", "add", "bob", "--", "-1.5", "used"]).exit_code == 0
    r = runner.invoke(app, ["credits", "show"])
    assert r.exit_code == 0, r.output
    assert "+2" in r.output or "2.00" in r.output


def test_mcp_serve_absent_exits_two(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith("mcp"):
            raise ImportError("blocked for test")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    r = runner.invoke(app, ["mcp", "serve"])
    assert r.exit_code == 2
    assert "not installed" in r.output
