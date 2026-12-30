"""Real SQLite and process-boundary checks for durable API credentials."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from distllm.core.api_key_database import ApiKeyDatabase, ApiKeyStorageError
from distllm.core.api_key_store import ApiKeyStore, get_api_key_store, reset_api_key_store


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "API_KEYS",
        json.dumps(
            {
                "keys": [
                    {
                        "key": "bootstrap-admin-for-persistence",
                        "role": "admin",
                        "key_id": "bootstrap",
                    }
                ]
            }
        ),
    )
    path = tmp_path / "private" / "api-keys.sqlite3"
    return path


def test_new_singleton_defaults_to_persistent_data_directory(database, monkeypatch):
    monkeypatch.delenv("DISTLLM_API_KEYS_DB")
    monkeypatch.setenv("DISTLLM_DATA_DIR", str(database.parent))
    reset_api_key_store()
    try:
        store = get_api_key_store()
        assert store.persistent
        assert database.exists()
    finally:
        reset_api_key_store()


def test_created_keys_and_metadata_survive_a_fresh_store(database, monkeypatch):
    store = ApiKeyStore(database)
    deadline = time.time() + 3600
    identity = store.add_key(
        "delegated-inference-token", "inference-only", "editor", expires_at=deadline
    )
    metadata = store.list_keys()
    monkeypatch.setenv("API_KEYS", "this changed bootstrap configuration must not be read")
    restarted = ApiKeyStore(database)
    assert restarted.authenticate("delegated-inference-token") == (identity, "inference-only")
    assert restarted.list_keys() == metadata
    assert next(k for k in metadata if k["key_id"] == identity)["expires_at"] == deadline


def test_simultaneous_first_initialization_uses_one_bootstrap(database):
    with ThreadPoolExecutor(max_workers=4) as executor:
        stores = list(executor.map(lambda _: ApiKeyStore(database), range(4)))
    snapshots = [store.list_keys() for store in stores]
    assert all(snapshot == snapshots[0] for snapshot in snapshots)
    assert len(snapshots[0]) == 1
    assert all(store.authenticate("bootstrap-admin-for-persistence") for store in stores)


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length drive paths")
def test_extended_length_drive_path_initializes_and_reopens(database):
    extended = Path("\\\\?\\" + str(database))
    with patch.object(type(database), "resolve", return_value=extended):
        store = ApiKeyStore(database)
    assert store._database.path == extended
    assert store.authenticate("bootstrap-admin-for-persistence")
    store.add_key("extended-path-created-token")
    assert ApiKeyStore(database).authenticate("extended-path-created-token")


def test_uri_special_characters_do_not_change_database_destination(database):
    special = database.with_name("keys %23 # caf\u00e9.sqlite3")
    store = ApiKeyStore(special)
    assert store.authenticate("bootstrap-admin-for-persistence")
    assert ApiKeyStore(special).list_keys() == store.list_keys()
    assert list(special.parent.iterdir()) == [special]


def test_failed_connection_configuration_closes_the_handle(database):
    db = ApiKeyDatabase(database, lambda: [])
    conn = Mock()
    conn.execute.side_effect = sqlite3.OperationalError("configuration failed")
    with (
        patch("distllm.core.api_key_database.sqlite3.connect", return_value=conn),
        pytest.raises(ApiKeyStorageError),
    ):
        db.snapshot()
    conn.close.assert_called_once_with()


def test_path_resolution_failure_is_a_storage_error(database):
    with (
        patch.object(type(database), "resolve", side_effect=PermissionError("private directory")),
        pytest.raises(ApiKeyStorageError) as error,
    ):
        ApiKeyStore(database)
    assert isinstance(error.value.__cause__, PermissionError)
    assert not database.exists()


def test_revocation_invalidates_other_stores_cached_auth_and_survives_restart(database):
    first, second = ApiKeyStore(database), ApiKeyStore(database)
    identity = first.add_key("cached-shared-token", "read-only")
    assert second.authenticate("cached-shared-token") == (identity, "read-only")
    assert second.authenticate("cached-shared-token") is not None
    assert first.remove_key(identity)
    assert second.authenticate("cached-shared-token") is None
    assert ApiKeyStore(database).authenticate("cached-shared-token") is None


def test_empty_database_never_reimports_revoked_bootstrap_key(database):
    store = ApiKeyStore(database)
    assert store.remove_key("bootstrap")
    restarted = ApiKeyStore(database)
    assert restarted.get_key_count() == 0
    assert restarted.authenticate("bootstrap-admin-for-persistence") is None


def test_concurrent_administrators_cannot_revoke_each_other_into_lockout(database):
    store = ApiKeyStore(database)
    store.add_key("second-administrator-token", key_id="second")
    stores = [ApiKeyStore(database), ApiKeyStore(database)]

    def revoke(index):
        try:
            return stores[index].remove_key(["bootstrap", "second"][index], preserve_admin=True)
        except ValueError as exc:
            assert "last active admin" in str(exc)
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(revoke, range(2))) == [False, True]
    restarted = ApiKeyStore(database)
    assert (
        sum(
            restarted.authenticate(token) is not None
            for token in ["bootstrap-admin-for-persistence", "second-administrator-token"]
        )
        == 1
    )


def test_only_verification_records_are_written(database):
    store = ApiKeyStore(database)
    token = "never-persist-this-raw-api-credential"
    identity = store.add_key(token, "inference-only", "safe label")
    with sqlite3.connect(database) as conn:
        rows = conn.execute("SELECT key, salt, role, key_id FROM api_keys").fetchall()
    assert all(len(row[0]) == 64 and len(row[1]) == 32 for row in rows)
    assert any(row[3] == identity for row in rows)
    for file in database.parent.iterdir():
        if file.is_file():
            assert token.encode() not in file.read_bytes()
            assert b"bootstrap-admin-for-persistence" not in file.read_bytes()
    if os.name != "nt":
        assert database.stat().st_mode & 0o777 == 0o600


def test_concurrent_writers_do_not_lose_keys_or_restore_revoked_rows(database):
    store = ApiKeyStore(database)
    identity = store.add_key("revoked-during-concurrency", "read-only")
    stores = [ApiKeyStore(database) for _ in range(8)]

    def create(index):
        return stores[index].add_key(f"concurrent-credential-{index}", "inference-only")

    with ThreadPoolExecutor(max_workers=9) as executor:
        tasks = [executor.submit(create, i) for i in range(8)]
        revoked = executor.submit(store.remove_key, identity)
        identities = [task.result() for task in tasks]
        assert revoked.result()
    restarted = ApiKeyStore(database)
    assert {k["key_id"] for k in restarted.list_keys()} == {"bootstrap", *identities}
    assert restarted.authenticate("revoked-during-concurrency") is None
    for index, identity in enumerate(identities):
        assert restarted.authenticate(f"concurrent-credential-{index}") == (
            identity,
            "inference-only",
        )


def test_expiry_rejects_a_warm_cache_at_the_exact_deadline(database):
    store = ApiKeyStore(database)
    deadline = time.time() + 3600
    store.add_key("time-limited-credential", expires_at=deadline)
    assert store.authenticate("time-limited-credential")
    with patch("distllm.core.api_key_store.time.time", return_value=deadline):
        assert store.authenticate("time-limited-credential") is None
        assert ApiKeyStore(database).authenticate("time-limited-credential") is None


@pytest.mark.parametrize("expiry", [float("inf"), float("nan"), float("-inf"), 0])
def test_invalid_creation_expiry_is_not_persisted(database, expiry):
    store = ApiKeyStore(database)
    with pytest.raises(ValueError, match="expires_at"):
        store.add_key("invalid-expiry-token", expires_at=expiry)
    assert store.get_key_count() == 1


def test_retirement_and_removal_by_hash_survive_restart(database):
    store = ApiKeyStore(database)
    store.add_key("old-rotation-token", key_id="rotated")
    old_hash = store.get_latest_key_hash("rotated")
    assert store.retire_key_hash(old_hash, time.time() - 1)
    store.add_key("replacement-rotation-token", key_id="rotated")
    restarted = ApiKeyStore(database)
    assert restarted.authenticate("old-rotation-token") is None
    assert restarted.authenticate("replacement-rotation-token") is not None
    assert restarted.remove_key_hash(old_hash)
    assert ApiKeyStore(database).get_key_count() == 2


def test_rotation_preserves_user_expiry_and_commits_both_changes(database):
    from distllm.core.cert_rotation import ApiKeyRotator

    store = ApiKeyStore(database)
    deadline = time.time() + 3600
    identity = store.add_key("expiring-rotation-token", expires_at=deadline)
    rotator = ApiKeyRotator(store)
    try:
        replacement = rotator.rotate(identity)
        assert replacement
        restarted = ApiKeyStore(database)
        entries = [key for key in restarted.list_keys() if key["key_id"] == identity]
        assert len(entries) == 2
        assert all(key["expires_at"] == deadline for key in entries)
        with patch("distllm.core.api_key_store.time.time", return_value=deadline):
            assert restarted.authenticate(replacement) is None
            assert restarted.rotate_key(identity, "resurrection-attempt", deadline + 60) is None
    finally:
        rotator.stop()


def test_concurrent_rotations_across_stores_leave_one_active_replacement(database):
    store = ApiKeyStore(database)
    identity = store.add_key("concurrent-rotation-original")
    stores = [ApiKeyStore(database) for _ in range(4)]
    retire_at = time.time() + 3600
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda i: stores[i].rotate_key(identity, f"rotated-credential-{i}", retire_at),
                range(4),
            )
        )
    assert all(results)
    with patch("distllm.core.api_key_store.time.time", return_value=retire_at):
        restarted = ApiKeyStore(database)
        assert restarted.authenticate("concurrent-rotation-original") is None
        assert (
            sum(restarted.authenticate(f"rotated-credential-{i}") is not None for i in range(4))
            == 1
        )


def test_rotation_write_failure_rolls_back_retirement_and_replacement(database):
    store = ApiKeyStore(database)
    identity = store.add_key("rotation-before-disk-failure")
    with (
        patch.object(store._database, "_write", side_effect=sqlite3.OperationalError("disk full")),
        pytest.raises(ApiKeyStorageError),
    ):
        store.rotate_key(identity, "uncommitted-replacement", time.time() + 3600)
    restarted = ApiKeyStore(database)
    assert restarted.authenticate("rotation-before-disk-failure")
    assert restarted.authenticate("uncommitted-replacement") is None


def test_write_failure_cannot_create_an_ephemeral_credential(database):
    store = ApiKeyStore(database)
    with (
        patch.object(store._database, "_write", side_effect=sqlite3.OperationalError("disk full")),
        pytest.raises(ApiKeyStorageError),
    ):
        store.add_key("must-not-exist")
    assert store.authenticate("must-not-exist") is None
    assert ApiKeyStore(database).get_key_count() == 1


def test_write_failure_cannot_report_successful_revocation(database):
    store = ApiKeyStore(database)
    identity = store.add_key("write-failure-token")
    with (
        patch.object(store._database, "_write", side_effect=sqlite3.OperationalError("disk full")),
        pytest.raises(ApiKeyStorageError),
    ):
        store.remove_key(identity)
    assert ApiKeyStore(database).authenticate("write-failure-token") is not None


def test_missing_database_never_serves_cached_credentials(database):
    store = ApiKeyStore(database)
    assert store.authenticate("bootstrap-admin-for-persistence")
    database.rename(database.with_suffix(".moved"))
    with pytest.raises(ApiKeyStorageError):
        store.authenticate("bootstrap-admin-for-persistence")
    assert not database.exists()


def test_corrupt_database_does_not_bootstrap_new_credentials(database):
    database.parent.mkdir()
    database.write_bytes(b"not a SQLite database")
    before = database.read_bytes()
    with pytest.raises(ApiKeyStorageError):
        ApiKeyStore(database)
    assert database.read_bytes() == before


def test_unknown_schema_refuses_to_reinitialize_database(database):
    ApiKeyStore(database)
    with sqlite3.connect(database) as conn:
        conn.execute("UPDATE key_store_metadata SET version = 99")
    with pytest.raises(ApiKeyStorageError, match="schema"):
        ApiKeyStore(database)
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT version FROM key_store_metadata").fetchone()[0] == 99


def test_fresh_python_process_observes_creation_and_revocation(database):
    store = ApiKeyStore(database)
    token = "cross-process-credential"
    identity = store.add_key(token, "read-only")
    code = (
        "import json,os; from distllm.core.api_key_store import ApiKeyStore; "
        "s=ApiKeyStore(os.environ['DISTLLM_TEST_DB']); "
        "print(json.dumps(s.authenticate(os.environ['DISTLLM_TEST_TOKEN'])))"
    )
    env = {**os.environ, "DISTLLM_TEST_DB": str(database), "DISTLLM_TEST_TOKEN": token}

    def authenticate_in_new_process():
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return json.loads(result.stdout)

    assert authenticate_in_new_process() == [identity, "read-only"]
    assert store.remove_key(identity)
    assert authenticate_in_new_process() is None
