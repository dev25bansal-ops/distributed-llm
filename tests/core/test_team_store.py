"""Account persistence, token lifecycle and transactional conversation ACLs."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from distllm.core.conversation_store import ConversationStore
from distllm.core.team_store import (
    INVITE_TTL,
    SESSION_TTL,
    TeamConflictError,
    TeamForbiddenError,
    TeamNotFoundError,
    TeamStorageError,
    TeamStore,
)


@pytest.fixture
def team(tmp_path):
    return TeamStore(tmp_path / "team.sqlite3")


def user(team, name="Alice", role="member"):
    issued = team.create_user(name, role)
    session = team.accept_invitation(issued["invitation"])
    return issued, session


def test_invitation_and_session_persist_as_digests_only(team):
    issued, session = user(team)
    reopened = TeamStore(team.path)
    principal = reopened.authenticate(session["access_token"])
    assert principal["id"] == issued["user"]["id"]
    assert reopened.accept_invitation(issued["invitation"]) is None
    raw = team.path.read_bytes()
    assert issued["invitation"].encode() not in raw
    assert session["access_token"].encode() not in raw
    assert "digest" not in str(reopened.list_users())


def test_invitation_single_use_across_connections(team):
    issued = team.create_user("Alice")
    stores = [TeamStore(team.path) for _ in range(12)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(
            pool.map(lambda store: store.accept_invitation(issued["invitation"]), stores)
        )
    assert sum(item is not None for item in results) == 1


def test_concurrent_initialization_uses_one_schema(tmp_path):
    path = tmp_path / "team.sqlite3"
    with ThreadPoolExecutor(max_workers=8) as pool:
        stores = list(pool.map(lambda _: TeamStore(path), range(16)))
    assert all(store.list_users() == [] for store in stores)
    with stores[0].connection() as conn:
        assert len(conn.execute("SELECT * FROM team_schema").fetchall()) == 1


def test_expiry_at_exact_deadline(team, monkeypatch):
    now = 1800000000.0
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr("distllm.core.team_store.time", clock)
    issued = team.create_user("Alice")
    now += INVITE_TTL
    assert team.accept_invitation(issued["invitation"]) is None
    replacement = team.invite_user(issued["user"]["id"])
    session = team.accept_invitation(replacement["invitation"])
    now += SESSION_TTL - 1
    assert team.authenticate(session["access_token"])
    now += 1
    assert team.authenticate(session["access_token"]) is None


def test_reissue_logout_and_disable_invalidate_tokens(team):
    issued = team.create_user("Alice")
    again = team.invite_user(issued["user"]["id"])
    assert team.accept_invitation(issued["invitation"]) is None
    session = team.accept_invitation(again["invitation"])
    principal = team.authenticate(session["access_token"])
    team.logout(principal["session_id"], principal["id"])
    assert team.authenticate(session["access_token"]) is None
    third = team.invite_user(principal["id"])
    session2 = team.accept_invitation(third["invitation"])
    fourth = team.invite_user(principal["id"])
    team.set_user_active(principal["id"], False)
    assert team.authenticate(session2["access_token"]) is None
    assert team.accept_invitation(fourth["invitation"]) is None
    team.set_user_active(principal["id"], True)
    assert team.authenticate(session2["access_token"]) is None


def test_last_admin_is_protected_under_race(team):
    ids = [team.create_user(name, "admin")["user"]["id"] for name in ("Alice", "Bob")]

    def disable(identity):
        try:
            TeamStore(team.path).set_user_active(identity, False)
            return True
        except TeamConflictError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(disable, ids)) == [False, True]
    assert sum(u["active"] for u in team.list_users()) == 1


@pytest.mark.parametrize("kind", ["removed", "corrupt", "schema"])
def test_authoritative_storage_failure_never_recreates_serving_database(team, kind):
    if kind == "removed":
        team.path.unlink()
    elif kind == "corrupt":
        team.path.write_bytes(b"not a sqlite database")
    else:
        with team.connection(write=True) as conn:
            conn.execute("UPDATE team_schema SET version=900")
        with pytest.raises(TeamStorageError):
            TeamStore(team.path)
        return
    with pytest.raises(TeamStorageError):
        team.list_users()
    if kind == "removed":
        assert not team.path.exists()


@pytest.fixture
def chats(team):
    alice = user(team, "Alice")[0]["user"]["id"]
    bob = user(team, "Bob")[0]["user"]["id"]
    admin = user(team, "Admin", "admin")[0]["user"]["id"]
    return ConversationStore(team), alice, bob, admin


@pytest.mark.parametrize("operation", ["get", "rename", "delete", "share", "unshare", "begin"])
@pytest.mark.parametrize("outsider", ["member", "admin"])
def test_no_implicit_member_or_admin_access(chats, operation, outsider):
    store, alice, bob, admin = chats
    identity = store.create(alice, "Alice private", "Private system instruction")["id"]
    actor = admin if outsider == "admin" else bob
    assert store.list(actor) == []
    actions = {
        "get": lambda: store.get(actor, identity),
        "rename": lambda: store.rename(actor, identity, "Stolen"),
        "delete": lambda: store.delete(actor, identity),
        "share": lambda: store.share(actor, identity, actor, "editor"),
        "unshare": lambda: store.unshare(actor, identity, alice),
        "begin": lambda: store.begin_turn(actor, identity, 0, "Steal history"),
    }
    with pytest.raises(TeamNotFoundError):
        actions[operation]()


def test_explicit_viewer_editor_and_owner_permissions(chats):
    store, alice, bob, admin = chats
    identity = store.create(alice)["id"]
    store.share(alice, identity, bob, "viewer")
    assert store.get(bob, identity)["permission"] == "viewer"
    with pytest.raises(TeamForbiddenError):
        store.rename(bob, identity, "No")
    with pytest.raises(TeamForbiddenError):
        store.begin_turn(bob, identity, 0, "No")
    store.share(alice, identity, bob, "editor")
    assert store.rename(bob, identity, "Our chat")["title"] == "Our chat"
    with pytest.raises(TeamForbiddenError):
        store.share(bob, identity, admin, "viewer")
    with pytest.raises(TeamForbiddenError):
        store.delete(bob, identity)
    store.unshare(alice, identity, bob)
    with pytest.raises(TeamNotFoundError):
        store.get(bob, identity)


def test_server_history_atomic_pair_version_and_restart(chats):
    store, alice, _, _ = chats
    identity = store.create(alice, system_prompt="Be concise")["id"]
    turn = store.begin_turn(alice, identity, 0, "Question")
    assert turn["messages"] == [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Question"},
    ]
    assert store.get(alice, identity)["messages"] == []
    store.finish_turn(alice, identity, turn["id"], "Question", "Answer")
    restarted = ConversationStore(TeamStore(store.team.path))
    chat = restarted.get(alice, identity)
    assert chat["version"] == 1 and not chat["generating"]
    assert [m["content"] for m in chat["messages"]] == ["Question", "Answer"]
    with pytest.raises(TeamConflictError):
        restarted.begin_turn(alice, identity, 0, "Stale")
    next_turn = restarted.begin_turn(alice, identity, 1, "Follow-up")
    assert [m["content"] for m in next_turn["messages"]] == [
        "Be concise",
        "Question",
        "Answer",
        "Follow-up",
    ]


@pytest.mark.parametrize("change", ["remove", "downgrade", "disable", "logout"])
def test_permission_changes_abort_editor_turn_without_partial_messages(chats, change):
    store, alice, bob, _ = chats
    issued = store.team.invite_user(bob)
    principal = store.team.authenticate(
        store.team.accept_invitation(issued["invitation"])["access_token"]
    )
    identity = store.create(alice)["id"]
    store.share(alice, identity, bob, "editor")
    turn = store.begin_turn(bob, identity, 0, "Question")["id"]
    if change == "remove":
        store.unshare(alice, identity, bob)
    elif change == "downgrade":
        store.share(alice, identity, bob, "viewer")
    elif change == "disable":
        store.team.set_user_active(bob, False)
    else:
        store.team.logout(principal["session_id"], bob)
    for action in (
        lambda: store.check_turn(bob, identity, turn, principal["session_id"]),
        lambda: store.finish_turn(
            bob, identity, turn, "Question", "Answer", principal["session_id"]
        ),
    ):
        with pytest.raises((TeamNotFoundError, TeamForbiddenError, TeamConflictError)):
            action()
    store.release_turn(bob, identity, turn)
    assert store.get(alice, identity)["messages"] == []


def test_one_live_turn_and_crash_lease_recovery(chats, monkeypatch):
    store, alice, _, _ = chats
    now = 1800000000.0
    monkeypatch.setattr("distllm.core.conversation_store.time", SimpleNamespace(time=lambda: now))
    identity = store.create(alice)["id"]
    old = store.begin_turn(alice, identity, 0, "First")["id"]
    with pytest.raises(TeamConflictError):
        store.begin_turn(alice, identity, 0, "Second")
    now += 60
    newer = store.begin_turn(alice, identity, 0, "Second")["id"]
    store.release_turn(alice, identity, old)
    with pytest.raises(TeamConflictError):
        store.finish_turn(alice, identity, old, "First", "Stale")
    store.finish_turn(alice, identity, newer, "Second", "Current")
    assert [m["content"] for m in store.get(alice, identity)["messages"]] == ["Second", "Current"]


def test_conversation_limits_and_cascade_delete(chats):
    store, alice, bob, _ = chats
    identity = store.create(alice)["id"]
    store.share(alice, identity, bob, "viewer")
    turn = store.begin_turn(alice, identity, 0, "Hello")["id"]
    with pytest.raises(TeamConflictError):
        store.finish_turn(alice, identity, turn, "Hello", "a" * 262145)
    store.finish_turn(alice, identity, turn, "Hello", "Hi")
    store.delete(alice, identity)
    with store.team.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_members").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conversation_messages").fetchone()[0] == 0


def test_failed_assistant_insert_rolls_back_user_message(chats):
    store, alice, _, _ = chats
    identity = store.create(alice)["id"]
    turn = store.begin_turn(alice, identity, 0, "Question")["id"]
    with store.team.connection(write=True) as conn:
        conn.execute("CREATE TRIGGER reject_assistant BEFORE INSERT ON conversation_messages "
                     "WHEN NEW.role='assistant' BEGIN SELECT RAISE(ABORT,'disk failure'); END")
    with pytest.raises(TeamStorageError):
        store.finish_turn(alice, identity, turn, "Question", "Answer")
    chat = store.get(alice, identity)
    assert chat["version"] == 0 and chat["messages"] == []
    store.release_turn(alice, identity, turn)
    assert not store.get(alice, identity)["generating"]
