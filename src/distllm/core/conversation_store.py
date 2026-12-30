"""Personal-by-default conversations with explicit viewer/editor memberships."""

from __future__ import annotations

import time
import uuid

from distllm.core.team_store import (
    TeamConflictError,
    TeamForbiddenError,
    TeamNotFoundError,
    TeamStore,
)

TURN_LEASE_SECONDS = 60
MAX_MESSAGES = 200
MAX_CONTENT_CHARS = 1_000_000


class ConversationStore:
    def __init__(self, team: TeamStore):
        self.team = team

    def _visible(self, conn, actor: str, identity: str) -> dict:
        self.team.user(conn, actor)
        row = conn.execute(
            "SELECT c.*,CASE WHEN c.owner_id=? THEN 'owner' ELSE m.role END AS permission "
            "FROM conversations c LEFT JOIN conversation_members m "
            "ON m.conversation_id=c.id AND m.user_id=? "
            "WHERE c.id=? AND (c.owner_id=? OR m.user_id IS NOT NULL)",
            (actor, actor, identity, actor),
        ).fetchone()
        if row is None:
            raise TeamNotFoundError("Conversation not found")
        return dict(row)

    @staticmethod
    def _can_edit(conversation: dict) -> None:
        if conversation["permission"] not in ("owner", "editor"):
            raise TeamForbiddenError("This conversation is read-only")

    @staticmethod
    def _owner(conversation: dict) -> None:
        if conversation["permission"] != "owner":
            raise TeamForbiddenError("Only the conversation owner can change sharing or delete it")

    @staticmethod
    def _metadata(conversation: dict) -> dict:
        fields = (
            "id",
            "owner_id",
            "title",
            "system_prompt",
            "created_at",
            "updated_at",
            "version",
            "permission",
        )
        return {
            **{key: conversation[key] for key in fields},
            "generating": bool(
                conversation["active_turn"] and conversation["lease_until"] > time.time()
            ),
        }

    @staticmethod
    def _validate(title: str, system_prompt: str) -> None:
        if not title.strip() or len(title) > 120 or len(system_prompt) > 8192:
            raise ValueError("Title must have 1–120 characters; system prompt limit is 8192")

    def create(self, actor: str, title: str = "New conversation", system_prompt: str = "") -> dict:
        self._validate(title, system_prompt)
        identity, now = uuid.uuid4().hex, time.time()
        with self.team.connection(write=True) as conn:
            self.team.user(conn, actor)
            conn.execute(
                "INSERT INTO conversations VALUES (?,?,?,?,?,?,0,NULL,NULL,NULL)",
                (identity, actor, title.strip(), system_prompt, now, now),
            )
            result = self._metadata(self._visible(conn, actor, identity))
        return result

    def list(self, actor: str, *, limit: int = 100, offset: int = 0) -> list[dict]:
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid pagination")
        with self.team.connection() as conn:
            self.team.user(conn, actor)
            rows = conn.execute(
                "SELECT c.*,CASE WHEN c.owner_id=? THEN 'owner' ELSE m.role END AS permission "
                "FROM conversations c LEFT JOIN conversation_members m "
                "ON m.conversation_id=c.id AND m.user_id=? "
                "WHERE c.owner_id=? OR m.user_id IS NOT NULL "
                "ORDER BY c.updated_at DESC,c.id LIMIT ? OFFSET ?",
                (actor, actor, actor, limit, offset),
            ).fetchall()
            # Lists omit prompt content; fetch it only through the detail ACL.
            return [
                {k: v for k, v in self._metadata(dict(row)).items() if k != "system_prompt"}
                for row in rows
            ]

    def get(self, actor: str, identity: str) -> dict:
        with self.team.connection() as conn:
            conversation = self._visible(conn, actor, identity)
            messages = [
                dict(row)
                for row in conn.execute(
                    "SELECT id,role,content,author_id,created_at FROM conversation_messages "
                    "WHERE conversation_id=? ORDER BY position",
                    (identity,),
                )
            ]
            owner = conn.execute(
                "SELECT id,name,active FROM team_users WHERE id=?", (conversation["owner_id"],)
            ).fetchone()
            members = [
                {
                    "user_id": owner["id"],
                    "name": owner["name"],
                    "role": "owner",
                    "active": bool(owner["active"]),
                }
            ]
            members.extend(
                {**dict(row), "active": bool(row["active"])}
                for row in conn.execute(
                    "SELECT u.id AS user_id,u.name,u.active,m.role FROM conversation_members m "
                    "JOIN team_users u ON u.id=m.user_id WHERE m.conversation_id=? ORDER BY u.name,u.id",
                    (identity,),
                )
            )
            return {**self._metadata(conversation), "messages": messages, "members": members}

    def rename(self, actor: str, identity: str, title: str) -> dict:
        self._validate(title, "")
        with self.team.connection(write=True) as conn:
            conversation = self._visible(conn, actor, identity)
            self._can_edit(conversation)
            conn.execute(
                "UPDATE conversations SET title=?,updated_at=? WHERE id=?",
                (title.strip(), time.time(), identity),
            )
            result = self._metadata(self._visible(conn, actor, identity))
        return result

    def delete(self, actor: str, identity: str) -> None:
        with self.team.connection(write=True) as conn:
            self._owner(self._visible(conn, actor, identity))
            conn.execute("DELETE FROM conversations WHERE id=?", (identity,))

    def share(self, actor: str, identity: str, user_id: str, role: str) -> None:
        if role not in ("viewer", "editor"):
            raise ValueError("Sharing role must be viewer or editor")
        with self.team.connection(write=True) as conn:
            conversation = self._visible(conn, actor, identity)
            self._owner(conversation)
            self.team.user(conn, user_id)
            if user_id == conversation["owner_id"]:
                raise TeamConflictError("The owner cannot be changed through sharing")
            conn.execute(
                "INSERT INTO conversation_members VALUES (?,?,?) "
                "ON CONFLICT(conversation_id,user_id) DO UPDATE SET role=excluded.role",
                (identity, user_id, role),
            )
            if role == "viewer":
                self._cancel_actor_turn(conn, identity, user_id)

    @staticmethod
    def _cancel_actor_turn(conn, identity: str, actor: str) -> None:
        conn.execute(
            "UPDATE conversations SET active_turn=NULL,turn_actor=NULL,lease_until=NULL "
            "WHERE id=? AND turn_actor=?",
            (identity, actor),
        )

    def unshare(self, actor: str, identity: str, user_id: str) -> None:
        with self.team.connection(write=True) as conn:
            conversation = self._visible(conn, actor, identity)
            self._owner(conversation)
            if user_id == conversation["owner_id"]:
                raise TeamConflictError("The owner cannot be removed")
            deleted = conn.execute(
                "DELETE FROM conversation_members WHERE conversation_id=? AND user_id=?",
                (identity, user_id),
            ).rowcount
            if not deleted:
                raise TeamNotFoundError("Member not found")
            self._cancel_actor_turn(conn, identity, user_id)

    def begin_turn(self, actor: str, identity: str, version: int, content: str) -> dict:
        if not content.strip() or len(content) > 32768:
            raise ValueError("Message must have 1–32768 characters")
        now, turn = time.time(), uuid.uuid4().hex
        with self.team.connection(write=True) as conn:
            conversation = self._visible(conn, actor, identity)
            self._can_edit(conversation)
            if conversation["version"] != version:
                raise TeamConflictError("Conversation changed; refresh before sending")
            if conversation["active_turn"] and conversation["lease_until"] > now:
                raise TeamConflictError("A response is already being generated")
            history = [
                dict(row)
                for row in conn.execute(
                    "SELECT role,content FROM conversation_messages WHERE conversation_id=? ORDER BY position",
                    (identity,),
                )
            ]
            if len(history) >= MAX_MESSAGES:
                raise TeamConflictError("Conversation limit reached; start a new conversation")
            if len(content) + sum(len(m["content"]) for m in history) > MAX_CONTENT_CHARS:
                raise TeamConflictError("Conversation content limit reached")
            conn.execute(
                "UPDATE conversations SET active_turn=?,turn_actor=?,lease_until=? WHERE id=?",
                (turn, actor, now + TURN_LEASE_SECONDS, identity),
            )
            messages = (
                (
                    [{"role": "system", "content": conversation["system_prompt"]}]
                    if conversation["system_prompt"]
                    else []
                )
                + history
                + [{"role": "user", "content": content}]
            )
        return {"id": turn, "messages": messages}

    def check_turn(
        self, actor: str, identity: str, turn: str, session_id: str | None = None
    ) -> None:
        with self.team.connection(write=True) as conn:
            if session_id is not None:
                self.team.require_session(conn, session_id, actor)
            self._live_turn(conn, actor, identity, turn)
            conn.execute(
                "UPDATE conversations SET lease_until=? WHERE id=?",
                (time.time() + TURN_LEASE_SECONDS, identity),
            )

    def _live_turn(self, conn, actor: str, identity: str, turn: str) -> dict:
        conversation = self._visible(conn, actor, identity)
        self._can_edit(conversation)
        if (
            conversation["active_turn"] != turn
            or conversation["turn_actor"] != actor
            or conversation["lease_until"] <= time.time()
        ):
            raise TeamConflictError("Generation is no longer active; refresh the conversation")
        return conversation

    def finish_turn(
        self,
        actor: str,
        identity: str,
        turn: str,
        content: str,
        answer: str,
        session_id: str | None = None,
    ) -> None:
        if len(answer) > 262144:
            raise TeamConflictError("Response content limit reached")
        with self.team.connection(write=True) as conn:
            if session_id is not None:
                self.team.require_session(conn, session_id, actor)
            self._live_turn(conn, actor, identity, turn)
            position, characters = conn.execute(
                "SELECT COUNT(*),COALESCE(SUM(LENGTH(content)),0) FROM conversation_messages WHERE conversation_id=?",
                (identity,),
            ).fetchone()
            if characters + len(content) + len(answer) > MAX_CONTENT_CHARS:
                raise TeamConflictError("Conversation content limit reached")
            now = time.time()
            conn.executemany(
                "INSERT INTO conversation_messages VALUES (?,?,?,?,?,?,?)",
                [
                    (uuid.uuid4().hex, identity, position, "user", content, actor, now),
                    (uuid.uuid4().hex, identity, position + 1, "assistant", answer, None, now),
                ],
            )
            conn.execute(
                "UPDATE conversations SET version=version+1,updated_at=?,active_turn=NULL,turn_actor=NULL,lease_until=NULL WHERE id=?",
                (now, identity),
            )

    def release_turn(self, actor: str, identity: str, turn: str) -> None:
        with self.team.connection(write=True) as conn:
            conn.execute(
                "UPDATE conversations SET active_turn=NULL,turn_actor=NULL,lease_until=NULL "
                "WHERE id=? AND active_turn=? AND turn_actor=?",
                (identity, turn, actor),
            )
