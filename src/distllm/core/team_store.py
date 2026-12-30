"""Local team accounts, single-use invitations and revocable app sessions.

Service API credentials are deliberately not personal account identities.
Random invitation/session secrets are returned once; only digests are stored.
The database also owns conversation ACLs so account changes and access checks
can participate in the same transaction. Machine administrators remain trusted.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

INVITE_TTL = 3600
SESSION_TTL = 7 * 86400


class TeamStorageError(RuntimeError):
    """Authoritative account/conversation storage is unavailable."""


class TeamNotFoundError(LookupError):
    """The resource is absent or outside the caller's permitted scope."""


class TeamForbiddenError(RuntimeError):
    """A visible resource requires a different permission."""


class TeamConflictError(ValueError):
    """A concurrent operation or account invariant prevents this change."""


def _digest(secret: str) -> str:
    # These are server-generated, 256-bit random bearer secrets, not passwords.
    return hashlib.sha256(secret.encode()).hexdigest()


class TeamStore:
    """A protected, local SQLite database; no cross-host HA claim."""

    def __init__(self, path: str | Path):
        try:
            self.path = Path(path).expanduser().resolve()
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
            os.chmod(self.path, 0o600)
            with closing(self._connect()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("CREATE TABLE IF NOT EXISTS team_schema (version INTEGER NOT NULL)")
                version = conn.execute("SELECT version FROM team_schema").fetchall()
                if version:
                    if len(version) != 1 or version[0][0] != 1:
                        raise TeamStorageError("Unsupported team database schema")
                    conn.execute("SELECT id, name, role, active FROM team_users LIMIT 1")
                else:
                    # Individual execute calls keep schema creation in this
                    # transaction (executescript would implicitly commit).
                    statements = (
                        "CREATE TABLE team_users (id TEXT PRIMARY KEY, name TEXT NOT NULL, "
                        "role TEXT NOT NULL CHECK(role IN ('admin','member')), active INTEGER NOT NULL, "
                        "created_at REAL NOT NULL)",
                        "CREATE TABLE team_invites (digest TEXT PRIMARY KEY, user_id TEXT NOT NULL "
                        "REFERENCES team_users(id), expires_at REAL NOT NULL)",
                        "CREATE TABLE team_sessions (id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, "
                        "user_id TEXT NOT NULL REFERENCES team_users(id), expires_at REAL NOT NULL)",
                        "CREATE TABLE conversations (id TEXT PRIMARY KEY, owner_id TEXT NOT NULL "
                        "REFERENCES team_users(id), title TEXT NOT NULL, system_prompt TEXT NOT NULL, "
                        "created_at REAL NOT NULL, updated_at REAL NOT NULL, version INTEGER NOT NULL, "
                        "active_turn TEXT, turn_actor TEXT, lease_until REAL)",
                        "CREATE TABLE conversation_members (conversation_id TEXT NOT NULL "
                        "REFERENCES conversations(id) ON DELETE CASCADE, user_id TEXT NOT NULL "
                        "REFERENCES team_users(id), role TEXT NOT NULL CHECK(role IN ('viewer','editor')), "
                        "PRIMARY KEY(conversation_id,user_id))",
                        "CREATE TABLE conversation_messages (id TEXT PRIMARY KEY, conversation_id TEXT "
                        "NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, position INTEGER NOT NULL, "
                        "role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, "
                        "author_id TEXT REFERENCES team_users(id), created_at REAL NOT NULL, "
                        "UNIQUE(conversation_id,position))",
                        "CREATE INDEX conversations_owner ON conversations(owner_id,updated_at)",
                        "CREATE INDEX conversation_members_user ON conversation_members(user_id)",
                        "CREATE INDEX team_sessions_user ON team_sessions(user_id)",
                        "CREATE INDEX team_invites_user ON team_invites(user_id)",
                    )
                    for statement in statements:
                        conn.execute(statement)
                    conn.execute("INSERT INTO team_schema VALUES (1)")
        except (sqlite3.Error, OSError) as exc:
            raise TeamStorageError("Team database initialization failed") from exc

    def _connect(self) -> sqlite3.Connection:
        uri_path = self.path
        if (
            os.name == "nt"
            and uri_path.drive.startswith("\\\\?\\")
            and uri_path.drive.endswith(":")
        ):
            uri_path = Path(str(uri_path)[4:])
        conn = sqlite3.connect(uri_path.as_uri() + "?mode=rw", uri=True, timeout=5)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=FULL")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(self._connect()) as conn, conn:
                # Even read operations use one snapshot for actor + ACL + data.
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield conn
        except (sqlite3.Error, OSError) as exc:
            raise TeamStorageError("Team database unavailable") from exc

    @staticmethod
    def user(conn: sqlite3.Connection, user_id: str) -> dict:
        row = conn.execute(
            "SELECT id,name,role,active,created_at FROM team_users WHERE id=? AND active=1",
            (user_id,),
        ).fetchone()
        if row is None:
            raise TeamNotFoundError("User not found")
        return {**dict(row), "active": bool(row["active"])}

    @staticmethod
    def _invite(conn: sqlite3.Connection, user_id: str) -> dict:
        token = "dli_" + secrets.token_urlsafe(32)
        expires = time.time() + INVITE_TTL
        conn.execute("DELETE FROM team_invites WHERE user_id=?", (user_id,))
        conn.execute("INSERT INTO team_invites VALUES (?,?,?)", (_digest(token), user_id, expires))
        return {"invitation": token, "expires_at": expires}

    def create_user(self, name: str, role: str = "member") -> dict:
        name = name.strip()
        if not name or len(name) > 80 or role not in ("admin", "member"):
            raise ValueError("A name of 1–80 characters and valid team role are required")
        user_id = uuid.uuid4().hex
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO team_users VALUES (?,?,?,?,?)",
                (user_id, name, role, 1, time.time()),
            )
            result = {"user": self.user(conn, user_id), **self._invite(conn, user_id)}
        return result

    def invite_user(self, user_id: str) -> dict:
        with self.connection(write=True) as conn:
            result = {"user": self.user(conn, user_id), **self._invite(conn, user_id)}
        return result

    def list_users(self) -> list[dict]:
        with self.connection() as conn:
            return [
                {**dict(row), "active": bool(row["active"])}
                for row in conn.execute(
                    "SELECT id,name,role,active,created_at FROM team_users ORDER BY created_at,id"
                )
            ]

    def set_user_active(self, user_id: str, active: bool) -> None:
        with self.connection(write=True) as conn:
            user = conn.execute(
                "SELECT role,active FROM team_users WHERE id=?", (user_id,)
            ).fetchone()
            if user is None:
                raise TeamNotFoundError("User not found")
            if not active and user["active"] and user["role"] == "admin":
                count = conn.execute(
                    "SELECT COUNT(*) FROM team_users WHERE role='admin' AND active=1"
                ).fetchone()[0]
                if count <= 1:
                    raise TeamConflictError("Cannot disable the last active team admin")
            conn.execute("UPDATE team_users SET active=? WHERE id=?", (int(active), user_id))
            if not active:
                conn.execute("DELETE FROM team_sessions WHERE user_id=?", (user_id,))
                conn.execute("DELETE FROM team_invites WHERE user_id=?", (user_id,))
                conn.execute(
                    "UPDATE conversations SET active_turn=NULL,turn_actor=NULL,lease_until=NULL "
                    "WHERE turn_actor=?",
                    (user_id,),
                )

    @staticmethod
    def _session(conn: sqlite3.Connection, user: dict) -> dict:
        token = "dls_" + secrets.token_urlsafe(32)
        session_id = uuid.uuid4().hex
        expires = time.time() + SESSION_TTL
        conn.execute(
            "INSERT INTO team_sessions VALUES (?,?,?,?)",
            (session_id, _digest(token), user["id"], expires),
        )
        conn.execute("DELETE FROM team_sessions WHERE expires_at<=?", (time.time(),))
        return {"access_token": token, "token_type": "Bearer", "expires_at": expires, "user": user}

    def accept_invitation(self, invitation: str) -> dict | None:
        with self.connection(write=True) as conn:
            row = conn.execute(
                "SELECT user_id,expires_at FROM team_invites WHERE digest=?", (_digest(invitation),)
            ).fetchone()
            if row is None or time.time() >= row["expires_at"]:
                return None
            try:
                user = self.user(conn, row["user_id"])
            except TeamNotFoundError:
                return None
            conn.execute("DELETE FROM team_invites WHERE digest=?", (_digest(invitation),))
            result = self._session(conn, user)
        return result

    def authenticate(self, token: str) -> dict | None:
        if not token.startswith("dls_"):
            return None
        with self.connection() as conn:
            row = conn.execute(
                "SELECT s.id AS session_id,s.expires_at,u.id,u.name,u.role,u.active,u.created_at "
                "FROM team_sessions s JOIN team_users u ON u.id=s.user_id "
                "WHERE s.digest=? AND u.active=1 AND s.expires_at>?",
                (_digest(token), time.time()),
            ).fetchone()
            return dict(row) if row is not None else None

    def logout(self, session_id: str, user_id: str) -> None:
        with self.connection(write=True) as conn:
            conn.execute(
                "DELETE FROM team_sessions WHERE id=? AND user_id=?", (session_id, user_id)
            )

    @staticmethod
    def require_session(conn: sqlite3.Connection, session_id: str, user_id: str) -> None:
        row = conn.execute(
            "SELECT 1 FROM team_sessions s JOIN team_users u ON u.id=s.user_id "
            "WHERE s.id=? AND s.user_id=? AND s.expires_at>? AND u.active=1",
            (session_id, user_id, time.time()),
        ).fetchone()
        if row is None:
            raise TeamForbiddenError("Account session is no longer active")


_store: TeamStore | None = None
_lock = threading.Lock()


def get_team_store() -> TeamStore:
    global _store
    if _store is None:
        with _lock:
            if _store is None:
                path = os.environ.get("DISTLLM_TEAM_DB") or str(
                    Path(os.environ.get("DISTLLM_DATA_DIR", ".distllm")) / "team.sqlite3"
                )
                _store = TeamStore(path)
    return _store


def reset_team_store() -> None:
    global _store
    _store = None
