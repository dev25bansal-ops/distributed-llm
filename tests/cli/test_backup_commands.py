"""Regression tests: ``distllm config backup`` must not lie about what it did.

Provenance (verified critical defects):

* ``backup delete <id>`` printed "Deleted: <id>" and exited 0 even when
  nothing was deleted — ``BackupManager.delete_backup`` ignored unlink
  results and returned ``True`` unconditionally.
* ``backup list`` truncated the ID to 20 characters, so the ID an operator
  copied out of the table (e.g. ``full-20261114-195048``) was not the real
  stem (``full-20261114-195048-2e412687``); deleting the displayed ID was a
  silent no-op.
* ``backup restore`` printed "Restored to:" as if cluster state changed, but
  it only dumped JSON. A corrupt archive was reported as "not found".

These tests run the real ``BackupManager`` against ``tmp_path`` (no mocks),
so they fail if any of the above regresses.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from distllm.cli.backup import backup_app
from distllm.core.backup_manager import (
    BackupAmbiguousError,
    BackupCorruptError,
    BackupManager,
    BackupNotFoundError,
)

runner = CliRunner()


@pytest.fixture()
def mgr(tmp_path) -> BackupManager:
    return BackupManager(backup_dir=str(tmp_path / "backups"))


def _make_backup(mgr: BackupManager, cluster: str = "default"):
    return mgr.create_full(
        cluster_name=cluster,
        coordinator_config={"model_name": "test-model"},
        node_registrations=[{"node": "n1"}],
        model_assignments=[],
    )


# ── delete ────────────────────────────────────────────────────────────────


def test_delete_nonexistent_id_exits_nonzero(tmp_path):
    result = runner.invoke(
        backup_app,
        ["delete", "does-not-exist", "--dir", str(tmp_path / "backups")],
    )
    assert result.exit_code == 1, result.output
    assert "not found" in result.output.lower()
    assert "Deleted" not in result.output


def test_delete_real_full_id_removes_files(mgr):
    manifest = _make_backup(mgr)
    archive = mgr._backup_dir / f"{manifest.backup_id}.backup"
    meta = mgr._backup_dir / f"{manifest.backup_id}.manifest.json"
    assert archive.exists() and meta.exists()

    result = runner.invoke(
        backup_app,
        ["delete", manifest.backup_id, "--dir", str(mgr._backup_dir)],
    )
    assert result.exit_code == 0, result.output
    assert "Deleted" in result.output
    assert not archive.exists()
    assert not meta.exists()


def test_delete_manager_returns_false_when_nothing_removed(mgr):
    with pytest.raises(BackupNotFoundError):
        mgr.delete_backup("never-existed")


def test_delete_accepts_unique_prefix(mgr):
    """The ID displayed by ``list`` must be usable with delete."""
    manifest = _make_backup(mgr)
    prefix = manifest.backup_id[:20]
    assert prefix != manifest.backup_id  # the original bug's shape

    assert mgr.delete_backup(prefix) is True
    assert not (mgr._backup_dir / f"{manifest.backup_id}.backup").exists()


def test_delete_ambiguous_prefix_errors(mgr):
    """A prefix matching two backups must refuse, not guess."""
    # Manifest IDs carry a random 8-hex suffix; force a shared prefix.
    for suffix in ("aaaaaaaa", "bbbbbbbb"):
        bid = f"full-20260101-000000-{suffix}"
        (mgr._backup_dir / f"{bid}.backup").write_bytes(b"x")
        (mgr._backup_dir / f"{bid}.manifest.json").write_text("{}")

    result = runner.invoke(
        backup_app,
        ["delete", "full-20260101-000000", "--dir", str(mgr._backup_dir)],
    )
    assert result.exit_code == 2, result.output
    assert "ambiguous" in result.output.lower()
    # Neither file was removed.
    assert len(list(mgr._backup_dir.glob("*.backup"))) == 2


# ── list ──────────────────────────────────────────────────────────────────


def test_list_displays_full_usable_id(mgr):
    """The ID shown by ``list`` must resolve back to a real backup."""
    manifest = _make_backup(mgr)
    result = runner.invoke(backup_app, ["list", "--dir", str(mgr._backup_dir)])
    assert result.exit_code == 0, result.output
    # Rich may wrap long cells; compare against the rendered text with
    # whitespace stripped so table padding does not matter.
    rendered = "".join(result.output.split())
    assert manifest.backup_id in rendered, (
        f"full ID {manifest.backup_id!r} not shown; output was:\n{result.output}"
    )


# ── restore ───────────────────────────────────────────────────────────────


def test_restore_output_is_truthful_about_not_applying(mgr, tmp_path):
    manifest = _make_backup(mgr)
    out_file = tmp_path / "extracted.json"
    result = runner.invoke(
        backup_app,
        [
            "restore", manifest.backup_id,
            "--dir", str(mgr._backup_dir),
            "--output", str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_file.exists()
    assert "test-model" in out_file.read_text()
    # Must not claim the cluster was restored.
    assert "Restored to" not in result.output
    assert "no coordinator" in result.output.lower() or "extracted" in result.output.lower()


def test_restore_missing_backup_exits_nonzero(mgr):
    result = runner.invoke(
        backup_app, ["restore", "no-such-backup", "--dir", str(mgr._backup_dir)]
    )
    assert result.exit_code == 1, result.output
    assert "not found" in result.output.lower()


def test_restore_corrupt_archive_exits_nonzero_with_distinct_message(mgr):
    manifest = _make_backup(mgr)
    # Overwrite the archive with bytes that are neither valid gzip nor JSON.
    archive = mgr._backup_dir / f"{manifest.backup_id}.backup"
    archive.write_bytes(b"\x1f\x8bnot-actually-gzip")

    result = runner.invoke(
        backup_app, ["restore", manifest.backup_id, "--dir", str(mgr._backup_dir)]
    )
    assert result.exit_code == 1, result.output
    assert "corrupt" in result.output.lower()
    # Must NOT be conflated with "not found".
    assert "not found" not in result.output.lower()


def test_restore_accepts_unique_prefix(mgr):
    manifest = _make_backup(mgr)
    prefix = manifest.backup_id[:20]
    data = mgr.load_backup(prefix)
    assert data["coordinator_config"]["model_name"] == "test-model"


# ── manager-level error typing ────────────────────────────────────────────


def test_load_backup_distinguishes_not_found_from_corrupt(mgr):
    with pytest.raises(BackupNotFoundError):
        mgr.load_backup("missing")

    bid = "full-20260101-000000-deadbeef"
    (mgr._backup_dir / f"{bid}.backup").write_bytes(b"garbage")
    with pytest.raises(BackupCorruptError):
        mgr.load_backup(bid)


def test_get_backup_still_returns_none_for_both_failure_modes(mgr):
    """Backwards compatibility: get_backup keeps its None-on-any-failure API."""
    assert mgr.get_backup("missing") is None
    bid = "full-20260101-000000-deadbeef"
    (mgr._backup_dir / f"{bid}.backup").write_bytes(b"garbage")
    assert mgr.get_backup(bid) is None


def test_traversal_id_rejected_by_delete_and_resolve(mgr):
    for bad in ("../etc/passwd", "..\\win", "foo/bar"):
        with pytest.raises(BackupNotFoundError):
            mgr.resolve_backup_id(bad)
        with pytest.raises(BackupNotFoundError):
            mgr.delete_backup(bad)


def test_resolve_ambiguous_raises(mgr):
    for suffix in ("aaaaaaaa", "bbbbbbbb"):
        (mgr._backup_dir / f"inc-20260101-000000-{suffix}.backup").write_bytes(b"x")
    with pytest.raises(BackupAmbiguousError):
        mgr.resolve_backup_id("inc-20260101-000000")
