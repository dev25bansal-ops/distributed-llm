"""Regression: ``distllm config webhook`` must persist across processes.

Verified defect: ``config webhook register <url>`` printed "Webhook
registered" and exited 0, but a fresh process's ``config webhook list``
printed "No webhook targets registered".  Root cause: every command built a
throwaway in-memory ``WebhookManager()`` — targets lived only in
``self._targets`` and died with the process.  The server's ``/v1/webhooks``
route had its own PersistentStore-backed rows that the CLI never touched, so
``list`` was also a false negative against the live server's webhooks.

The fix points the CLI at the SAME store the route reads: the PersistentStore
SQLite database (``$DISTLLM_DATA_DIR/distllm.db``) with one ``batches`` row
per webhook keyed ``webhook:<id>``, in the route's JSON shape.

These tests pin, with a real on-disk temp database:
1. Fresh-instance round trip: register through the Typer command, list with
   a brand-new manager and a brand-new store connection — the webhook is there.
2. Server-side visibility: a row written the way ``/v1/webhooks`` writes it is
   listed by the CLI, and the CLI's row is readable through the same query
   the route's ``_load_webhooks`` uses.
3. Unregister deletes the row.
4. The SSRF guard still rejects a loopback URL (exit 1, nothing persisted).
5. Plain in-memory managers (the default) never touch the disk.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from typer.testing import CliRunner

from distllm.core import webhook_manager as wm
from distllm.core.webhook_manager import WebhookManager, webhook_store_path

runner = CliRunner()

PUBLIC_URL = "https://hooks.example.com/regression"
SERVER_URL = "https://hooks.example.com/server-side"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Every test gets its own data dir (never the repo's .distllm/)."""
    monkeypatch.setenv("DISTLLM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DISTLLM_WEBHOOK_KEK_FILE", str(tmp_path / "webhook_kek"))
    monkeypatch.delenv("DISTLLM_WEBHOOK_ALLOWLIST", raising=False)
    yield


def _cli():
    from distllm.cli.webhook import webhook_app

    return webhook_app


def _persisted_rows() -> list[dict]:
    """Read webhook rows the way api/routes/webhooks._load_webhooks does."""
    path = webhook_store_path()
    if not path.exists():
        return []
    conn = sqlite3.connect(str(path))
    try:
        rows = conn.execute(
            "SELECT data FROM batches WHERE id LIKE 'webhook:%'"
        ).fetchall()
    finally:
        conn.close()
    return [json.loads(r[0]) for r in rows]


class TestFreshProcessRoundTrip:
    def test_register_then_list_in_fresh_instances(self):
        """The verified repro: register in one invocation, list in a fresh one."""
        result = runner.invoke(_cli(), ["register", PUBLIC_URL], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert "Webhook registered" in result.output

        # Fresh manager instance + fresh SQLite connection (new store object,
        # as a separate process would have).
        fresh = WebhookManager(persist=True)
        assert [t.url for t in fresh.list_targets()] == [PUBLIC_URL]

        # And through the actual CLI list command.  The rich table truncates
        # long URLs at the narrow test console width, so assert on the table
        # title/absence of the empty-state message here; row content is
        # covered by the manager assertions above.
        result = runner.invoke(_cli(), ["list"], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert "Webhook Targets" in result.output
        assert "No webhook targets registered" not in result.output

    def test_events_and_label_survive(self):
        result = runner.invoke(_cli(), [
            "register", PUBLIC_URL,
            "--event", "node.joined", "--event", "model.loaded",
            "--label", "regression-hook",
        ], catch_exceptions=False)
        assert result.exit_code == 0, result.output

        target = WebhookManager(persist=True).list_targets()[0]
        assert sorted(target.events) == ["model.loaded", "node.joined"]
        assert target.label == "regression-hook"

    def test_duplicate_register_is_idempotent(self):
        for _ in range(2):
            result = runner.invoke(_cli(), ["register", PUBLIC_URL], catch_exceptions=False)
            assert result.exit_code == 0, result.output
        assert len(_persisted_rows()) == 1
        assert len(WebhookManager(persist=True).list_targets()) == 1

    def test_unregister_removes_the_persisted_row(self):
        runner.invoke(_cli(), ["register", PUBLIC_URL], catch_exceptions=False)

        result = runner.invoke(_cli(), ["unregister", PUBLIC_URL], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert "Unregistered" in result.output

        assert _persisted_rows() == []
        assert WebhookManager(persist=True).list_targets() == []

    def test_unregister_unknown_is_reported(self):
        result = runner.invoke(_cli(), ["unregister", PUBLIC_URL], catch_exceptions=False)
        assert result.exit_code == 0
        assert "Not found" in result.output


class TestSharedStoreWithServerRoute:
    def test_cli_row_is_visible_to_the_route_query(self):
        """A CLI registration is a webhook:<id> batches row the route reads."""
        runner.invoke(_cli(), ["register", PUBLIC_URL], catch_exceptions=False)

        rows = _persisted_rows()
        assert len(rows) == 1
        row = rows[0]
        # The route's row contract (WebhookObject fields + secret).
        assert row["id"].startswith("webhook:")
        assert row["url"] == PUBLIC_URL
        assert row["active"] is True
        assert isinstance(row["created_at"], float)
        assert "events" in row and "secret" in row

    def test_server_side_row_is_listed_by_the_cli(self):
        """A row written the way POST /v1/webhooks writes it shows in `list`."""
        store = wm._WebhookRowStore(webhook_store_path())
        store.save_row({
            "id": "webhook:server0000000000001",
            "url": SERVER_URL,
            "secret": "",
            "events": ["batch.completed"],
            "description": "registered via API",
            "active": True,
            "created_at": 1234.0,
            "last_success_at": None,
            "last_failure_at": None,
            "consecutive_failures": 0,
        })

        result = runner.invoke(_cli(), ["list"], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert "Webhook Targets" in result.output
        assert "No webhook targets registered" not in result.output
        # The row reached the CLI's manager (the table itself truncates URLs
        # at narrow console widths).
        assert SERVER_URL in {t.url for t in WebhookManager(persist=True).list_targets()}

    def test_cli_and_server_registrations_coexist(self):
        runner.invoke(_cli(), ["register", PUBLIC_URL], catch_exceptions=False)
        store = wm._WebhookRowStore(webhook_store_path())
        store.save_row({
            "id": "webhook:server0000000000002",
            "url": SERVER_URL,
            "secret": "",
            "events": ["batch.completed"],
            "description": None,
            "active": True,
            "created_at": 1234.0,
        })

        urls = {t.url for t in WebhookManager(persist=True).list_targets()}
        assert urls == {PUBLIC_URL, SERVER_URL}


class TestSecretWrappingInterop:
    """The CLI and the route must decode each other's stored secrets.

    When ``cryptography`` is installed the CLI wraps HMAC secrets with the
    same Fernet/KEK scheme as ``api/routes/webhooks.py`` (``enc:`` prefix);
    the server route must be able to unwrap what the CLI wrote.
    """

    def test_cli_wrapped_secret_matches_route_scheme(self, monkeypatch):
        pytest.importorskip("cryptography")
        monkeypatch.setenv("DISTLLM_WEBHOOK_KEK", "test-kek-passphrase")
        from distllm.api.routes import webhooks as webhooks_routes

        monkeypatch.setattr(webhooks_routes, "_kek_cache", None)
        monkeypatch.setattr(webhooks_routes, "_fernet_cache", None)

        runner.invoke(_cli(), [
            "register", PUBLIC_URL, "--secret", "s3cret-signing-key-16ch",
        ], catch_exceptions=False)
        stored = _persisted_rows()[0]["secret"]
        assert stored.startswith("enc:")
        # The route's decoder (same KEK) recovers the original plaintext.
        assert webhooks_routes._unwrap_secret(stored) == "s3cret-signing-key-16ch"


class TestSsrfGuardPreserved:
    def test_localhost_url_refused_and_not_persisted(self):
        """Requirement 3: http://localhost:9999/webhook is still rejected."""
        result = runner.invoke(
            _cli(), ["register", "http://localhost:9999/webhook"],
            catch_exceptions=False,
        )
        assert result.exit_code == 1
        assert "Failed to register" in result.output
        assert _persisted_rows() == []

    def test_localhost_list_stays_empty(self):
        runner.invoke(_cli(), ["register", "http://localhost:9999/webhook"],
                      catch_exceptions=False)
        result = runner.invoke(_cli(), ["list"], catch_exceptions=False)
        assert "No webhook targets registered" in result.output


class TestPersistenceOptIn:
    def test_default_manager_does_not_touch_disk(self):
        """Plain WebhookManager() stays purely in-memory (no side effects)."""
        mgr = WebhookManager()
        assert mgr.register(url=PUBLIC_URL, events=["node.joined"]) is True
        assert mgr.list_targets()[0].url == PUBLIC_URL
        assert not webhook_store_path().exists()

    def test_persistent_manager_writes_and_reloads(self):
        mgr = WebhookManager(persist=True)
        assert mgr.register(url=PUBLIC_URL, events=["node.joined"], label="lbl") is True
        assert webhook_store_path().exists()

        # A second instance sees it via reload() and via construction.
        other = WebhookManager(persist=True)
        assert other.reload()[0].url == PUBLIC_URL
        assert other.unregister(PUBLIC_URL) is True
        assert WebhookManager(persist=True).list_targets() == []
