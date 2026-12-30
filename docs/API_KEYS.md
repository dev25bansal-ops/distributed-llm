# Durable API access

The launch branch supports admin-managed API keys that survive API-server
restarts. This is a foundation for delegated access. User-owned credentials,
workspace/model scopes and budgets remain separate product work.

## Storage and first setup

The API singleton stores salted verification hashes and metadata in
`DISTLLM_API_KEYS_DB`, defaulting to `api-keys.sqlite3` under
`DISTLLM_DATA_DIR` (or `.distllm` in the working directory). Use an absolute
path to a private, writable local directory for a lasting deployment. Keep
the database outside served files, model exports and source control. Linux
creation uses mode 0600; on Windows protect the directory with an appropriate
user ACL. This storage is not encryption of chat history.

On the first initialization only, the existing API_KEYS, API_KEYS_FILE,
API_KEY, DISTLLM_API_KEY and auto-generated credential loading rules supply
the initial credentials. **After initialization, the database is authoritative.**
Changing an environment variable or leaving an old bootstrap key file in
place does not replace database keys or restore a revoked credential. An
initialized empty database stays empty. Database read/write failures reject
authenticated access instead of falling back to stale or bootstrap keys.

`DISTLLM_API_KEYS_DB=:memory:` explicitly selects ephemeral behavior for
tests or temporary services. Create/list responses include `persistent` so
clients can tell which mode they are using. Direct library construction with
`ApiKeyStore()` remains in-memory unless configured; the server singleton
chooses the default durable path.

The demo launcher and launch verifiers assign a database inside their owned
temporary workspace and remove it at shutdown. That demo is intentionally
temporary; it is not the place to issue lasting access credentials.

## Create, use and revoke

In the browser app, save the coordinator endpoint and admin credential in
Settings, then open **API access** below the connection controls. Create a
labelled key, choose its role and expiry (one hour to 30 days), and copy
the generated secret before leaving Settings. The default is inference-only
with a seven-day expiry. Load or refresh the issued-key list to inspect
metadata; revocation requires a separate confirmation that can be cancelled.
The server still enforces permissions and last-admin protection.

Newly generated secrets are masked and held only in the current Settings
view until dismissed, the saved connection changes or the view closes.
They are not added to settings or history automatically. This does not
change the existing storage of the active connection credential: a key
that a user explicitly saves as the connection key is still in browser
localStorage. The demo clearly identifies its temporary key lifetime.

An authenticated admin can call `POST /v1/api-keys` with:

```json
{
  "label": "team-editor",
  "role": "inference-only",
  "expires_at": "2030-01-01T00:00:00Z"
}
```

Choose a future expiry appropriate to the actual use; `expires_at` is
optional and must include a timezone. The example date is illustrative.
The response contains an ID, metadata, `persistent` and a raw `key` shown
once. Store that secret in the client's supported credential store and send
it as an Authorization Bearer header over HTTPS. Do not place it in a URL,
recording, support ticket or shared application settings export.

Use `GET /v1/api-keys` as admin to list IDs, roles, labels, creation times
and expiries. Raw credentials and verification records are excluded.
`DELETE /v1/api-keys/{key_id}` revokes every entry with that identity,
including rotation-grace entries. Revocation persists across restart.
The API refuses self-revocation; an atomic last-active-admin check also
prevents two admins from revoking each other into a permanent lockout.
An operator may still allow all admin credentials to expire, so keep a
documented recovery procedure.

Use inference-only for clients that need generation, rather than sharing
an admin credential. Role permissions still apply; this release does not
add model, workspace or conversation scopes. It also does not turn API-key
identity into a complete user account or shared-chat permission system.

Expiry is enforced at authentication, including a warm cache at the exact
deadline. Rotation through `ApiKeyRotator` commits replacement and retirement
in one transaction and preserves any existing expiry. A rotation does not
extend the credential's lifetime. Already admitted requests may finish after
revocation; new requests observe the committed state.

## Operations and recovery

API processes sharing the same local database read committed verification
records before consulting authentication caches. Transactions serialize
key changes without overwriting another process's updates. This does not
establish cross-host database replication, network-filesystem support or
high-availability consensus. Use one protected local database for the
initial deployment. Authentication and key-management I/O run off the API
event loop.

A missing/unreadable database during serving returns HTTP 503 for key
authentication; liveness remains available. A failed create/revoke write
cannot report a successful in-memory-only change. Fix storage access before
retrying. Do not delete the database as a routine authentication fix.

Back up the database using SQLite's supported backup mechanism or with the
service stopped. A restored old backup may contain credentials revoked after
that backup, so reconcile and revoke them before allowing traffic. Protect
backups like the live database.

For an offline recovery, a trusted machine administrator can use the library
against the **existing absolute database path**, with hidden input for a new
admin secret. For example, in a Python session in the installed environment:

```python
from getpass import getpass
from distllm.core.api_key_store import ApiKeyStore

store = ApiKeyStore(db_path="/absolute/private/path/api-keys.sqlite3")
key_id = store.add_key(getpass("New admin credential: "), role="admin", label="operator-recovery")
print(key_id)
```

On Windows use the deployment's actual absolute Windows path. Confirm that
the database exists before recovery so a typo does not initialize a second
store. Use a newly generated high-entropy credential from an approved secret
manager. This requires host filesystem access and does not provide privacy
from that administrator. Revoke obsolete credentials after restoring access.

## Reproduce the checks

Run `python scripts/verify_key_persistence.py` in the installed environment.
The runner starts three real API processes sequentially with an owned local
database. It checks role restrictions, cached expiry, bootstrap revocation,
creation and revocation across restarts, metadata, absence of generated raw
credentials in logs/database, and shutdown. It removes the temporary database
and saves a sanitized report under `.distllm/validation/api-keys/`.

This verifier does not load a model. Run `scripts/verify_launch.py` separately
for real checkpoint inference, including issuing, using and revoking a new
inference-only key. `scripts/verify_launch_ui.py --built-ui` checks the
Settings workflow and real streamed model output. Its recorded mode keeps
generated secrets masked. See [retained evidence](validation/launch-api-keys.json).
The focused tests additionally cover sibling
stores, concurrent writes/rotations, write rollback, exact expiry boundaries,
corrupt/missing storage, Windows extended paths/concurrent initialization,
and the initialization marker for empty databases.

Evidence: `tests/core/test_api_key_persistence.py`,
`tests/api/test_api_key_persistence.py`,
`src/distllm/core/api_key_database.py`, `src/distllm/core/api_key_store.py`,
`src/distllm/api/routes/api_keys.py`, `src/distllm/api/middleware.py`.
