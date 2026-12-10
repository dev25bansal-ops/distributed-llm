"""Regression tests: notification history must survive across instances.

Defect: ``NotificationManager`` kept sent notifications only in an in-memory
list, so ``distllm system notify send`` followed by a fresh-process
``distllm system notify history`` always reported "No notifications found".

The fix persists sent notifications to
``$DISTLLM_DATA_DIR/notifications.jsonl`` (``~/.distllm`` default). These
tests pin that a *fresh* manager instance sees notifications sent by an
earlier one, that ``--limit``/``--severity`` filters still apply, and that
a persistence failure never breaks sending.
"""

import json

import pytest
from typer.testing import CliRunner

from distllm.core.notification_manager import (
    NOTIFICATIONS_HISTORY_FILENAME,
    Notification,
    NotificationChannel,
    NotificationManager,
    NotificationSeverity,
)

runner = CliRunner()


def _send(nm: NotificationManager, title: str, severity=NotificationSeverity.INFO,
          channel=NotificationChannel.CONSOLE) -> bool:
    return nm.send(Notification(
        title=title, message=f"body of {title}", severity=severity, channel=channel,
    ))


class TestNotificationHistoryPersistence:
    def test_fresh_instance_sees_previous_send(self, tmp_path):
        """The regression: send on instance A, history from fresh instance B."""
        history = tmp_path / "notifications.jsonl"

        sender = NotificationManager(history_path=history)
        assert _send(sender, "Probe A") is True

        # Fresh instance, as a separate CLI invocation would build.
        reader = NotificationManager(history_path=history)
        recent = reader.recent()
        assert len(recent) == 1
        assert recent[0].title == "Probe A"
        assert recent[0].message == "body of Probe A"
        assert recent[0].severity == NotificationSeverity.INFO
        assert recent[0].channel == NotificationChannel.CONSOLE
        assert recent[0].timestamp > 0

    def test_history_across_processes_uses_env_data_dir(self, tmp_path, monkeypatch):
        """Default path honors DISTLLM_DATA_DIR, like the rest of the stack."""
        monkeypatch.setenv("DISTLLM_DATA_DIR", str(tmp_path))

        assert _send(NotificationManager(), "Env-dir probe") is True

        expected_file = tmp_path / NOTIFICATIONS_HISTORY_FILENAME
        assert expected_file.exists()

        fresh = NotificationManager()
        titles = [n.title for n in fresh.recent()]
        assert titles == ["Env-dir probe"]

    def test_limit_and_severity_filters(self, tmp_path):
        history = tmp_path / "notifications.jsonl"
        sender = NotificationManager(history_path=history)
        for i in range(5):
            assert _send(sender, f"info-{i}")
        assert _send(sender, "err-1", severity=NotificationSeverity.ERROR)

        reader = NotificationManager(history_path=history)
        # Newest-last ordering preserved; limit trims to the tail.
        assert [n.title for n in reader.recent(limit=2)] == ["info-4", "err-1"]
        errors = reader.recent(severity=NotificationSeverity.ERROR)
        assert [n.title for n in errors] == ["err-1"]

    def test_history_file_is_jsonl(self, tmp_path):
        history = tmp_path / "notifications.jsonl"
        _send(NotificationManager(history_path=history), "one")
        _send(NotificationManager(history_path=history), "two")

        lines = history.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        records = [json.loads(line) for line in lines]
        assert records[0]["title"] == "one"
        assert records[1]["title"] == "two"
        assert records[0]["severity"] == "info"
        assert records[0]["channel"] == "console"

    def test_persist_failure_does_not_break_send(self, tmp_path):
        """Best-effort: an unwritable history path must not fail delivery."""
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")
        nm = NotificationManager(history_path=blocker / "sub" / "notifications.jsonl")

        assert _send(nm, "still-sent") is True

    def test_corrupt_lines_are_skipped(self, tmp_path):
        history = tmp_path / "notifications.jsonl"
        _send(NotificationManager(history_path=history), "good")
        with history.open("a", encoding="utf-8") as fh:
            fh.write("{not valid json\n")

        reader = NotificationManager(history_path=history)
        assert [n.title for n in reader.recent()] == ["good"]

    def test_missing_file_is_empty_history(self, tmp_path):
        reader = NotificationManager(history_path=tmp_path / "absent" / "notifications.jsonl")
        assert reader.recent() == []


class TestNotifyCliHistoryAcrossInvocations:
    def test_send_then_history_from_separate_invocations(self, tmp_path, monkeypatch):
        """Each CLI invocation builds a fresh manager; history must persist."""
        monkeypatch.setenv("DISTLLM_DATA_DIR", str(tmp_path))
        from distllm.cli.notify import notify_app

        sent = runner.invoke(notify_app, [
            "send", "--title", "CLI Persist Probe", "--message", "hello disk",
            "--severity", "warning",
        ], catch_exceptions=False)
        assert sent.exit_code == 0, sent.output
        assert "Notification sent" in sent.output

        hist = runner.invoke(notify_app, ["history"], catch_exceptions=False)
        assert hist.exit_code == 0, hist.output
        assert "CLI Persist Probe" in hist.output
        assert "No notifications found" not in hist.output

        # Severity filter also traverses processes.
        filtered = runner.invoke(
            notify_app, ["history", "--severity", "error"], catch_exceptions=False,
        )
        assert filtered.exit_code == 0
        assert "No notifications found" in filtered.output
