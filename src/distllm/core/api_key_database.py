"""Transactional persistence for API-key verification records, never raw keys.

The database is authoritative after its first bootstrap, including when empty.
Each operation uses a new connection so sibling API processes observe committed
revocations before consulting their authentication caches.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any


class ApiKeyStorageError(RuntimeError):
    """The authoritative key database is unavailable; never use stale keys."""


class ApiKeyDatabase:
    """Small local SQLite store with serialized, rollback-safe mutations."""

    def __init__(self, path: str | Path, bootstrap: Callable[[], list[dict[str, Any]]]):
        try:
            self.path = Path(path).expanduser().resolve()
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Set private mode at creation, before SQLite writes verification
            # records. Windows deployments must also protect the directory ACL.
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
            with closing(self._connect()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS key_store_metadata (version INTEGER NOT NULL)"
                )
                version = conn.execute("SELECT version FROM key_store_metadata").fetchall()
                if version:
                    if len(version) != 1 or version[0][0] != 1:
                        raise ApiKeyStorageError("Unsupported API-key database schema")
                    # Validate even an existing empty database; no bootstrap
                    # fallback is allowed when its records cannot be read.
                    self._read(conn)
                else:
                    # A separate initialization marker prevents an empty key
                    # table from resurrecting the bootstrap credentials.
                    conn.execute("""CREATE TABLE api_keys (
                        ordinal INTEGER PRIMARY KEY,
                        key TEXT NOT NULL, role TEXT NOT NULL, label TEXT NOT NULL,
                        key_id TEXT NOT NULL, salt TEXT NOT NULL,
                        created_at REAL NOT NULL, expires_at REAL
                    )""")
                    self._write(conn, bootstrap())
                    conn.execute("INSERT INTO key_store_metadata VALUES (1)")
        except (sqlite3.Error, OSError) as exc:
            raise ApiKeyStorageError("API-key database initialization failed") from exc

    def _connect(self) -> sqlite3.Connection:
        # rw deliberately refuses a removed/renamed DB instead of silently
        # creating an empty one and falling back to bootstrap credentials.
        uri_path = self.path
        # Windows resolve() can retain its extended-length drive prefix when
        # another process creates the file concurrently. Path.as_uri() treats
        # that prefix as a host (file://%3F/...), which SQLite rejects. Keep
        # the filesystem path intact and use the ordinary drive in the URI.
        if (
            os.name == "nt"
            and uri_path.drive.startswith("\\\\?\\")
            and uri_path.drive.endswith(":")
        ):
            uri_path = Path(str(uri_path)[4:])
        conn = sqlite3.connect(uri_path.as_uri() + "?mode=rw", uri=True, timeout=5)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA synchronous=FULL")
        except BaseException:
            conn.close()
            raise
        return conn

    def _read(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT key, role, label, key_id, salt, created_at, expires_at "
                "FROM api_keys ORDER BY ordinal"
            )
        ]

    def _write(self, conn: sqlite3.Connection, records: list[dict[str, Any]]) -> None:
        conn.execute("DELETE FROM api_keys")
        conn.executemany(
            "INSERT INTO api_keys (key, role, label, key_id, salt, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["key"],
                    r["role"],
                    r["label"],
                    r["key_id"],
                    r["salt"],
                    r["created_at"],
                    r["expires_at"],
                )
                for r in records
            ],
        )

    @contextmanager
    def transaction(self) -> Iterator[list[dict[str, Any]]]:
        """Read/mutate/write one snapshot under a cross-process writer lock."""
        try:
            # A sqlite connection context commits/rolls back, but does not
            # close the handle; close explicitly on every path.
            conn = self._connect()
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    records = self._read(conn)
                    yield records
                    self._write(conn, records)
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            raise ApiKeyStorageError("API-key database write failed") from exc

    def snapshot(self) -> list[dict[str, Any]]:
        try:
            conn = self._connect()
            try:
                return self._read(conn)
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            raise ApiKeyStorageError("API-key database read failed") from exc
