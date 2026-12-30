# Team accounts and personal conversations

Implemented on the launch/readiness preview branch. This is a trusted-team
feature, not protection from coordinator or GPU machine administrators.
Independent-machine operation and public release remain separate gates.

## Use the app

1. Start the [demo](LAUNCH_DEMO.md), save its admin key in Settings, and
   verify the connection. In Team administration, create your first person
   with role Admin. Use Member for people who need only chat/inference.
2. Copy the masked invitation and deliver it privately. Invitations expire
   after one hour and work once. Reissuing invalidates the previous unused
   invitation for that person. Names are display labels, not verified emails;
   the app does not deliver invitations automatically.
3. Enter the invitation in Settings → Team account. Sign-in removes the saved
   service key, avoiding an admin fallback after logout. The personal bearer
   session is kept in tab sessionStorage and expires after seven days. It
   survives reload; browser session restore can preserve it after closing a
   tab. Sign out to revoke it. A new invitation is needed after logout/expiry.
4. In Chat, choose New personal conversation. The coordinator stores its
   history and system instruction. Service keys cannot open personal chats.
   A team admin's own session has no automatic access to other people's chats.
   Team admins control replacement sign-in invitations and must be trusted as
   identity administrators: they can issue a new invitation for another person.
   This preview does not hide content from a malicious identity administrator.
5. To collaborate, the owner opens Manage sharing and enters the recipient's
   user ID from Account settings. Choose Viewer or Editor and acknowledge
   sharing the full history and future messages. This includes the system
   instruction and member roster. Editors can send and rename; only the owner
   can share, remove members or delete. Shared history refreshes on demand.
6. Removing access blocks future server reads and generation. Previously
   received/copied text cannot be recalled. Disabling a person revokes their
   sessions and unused invitations. Re-enabling requires a new invitation.

API keys remain [admin-managed service credentials](API_KEYS.md); members
cannot create them. User-owned keys with model/workspace scope remain planned.
SSO identities are not yet mapped to team accounts. Demo accounts and chats
are temporary: the launcher deletes its isolated databases when it stops.

## Storage and limits

The local SQLite file defaults to team.sqlite3 under DISTLLM_DATA_DIR, or
.distllm/team.sqlite3 relative to the working directory. DISTLLM_TEAM_DB
overrides it. Use one coordinator process and local disk. Multi-host database
availability, network filesystems and multiple server processes are unverified.

User metadata, conversation text and ACLs are plaintext on disk. Only digests
of server-generated 256-bit invitation/session secrets are stored. Protect
the machine, directory and backups. Unix file permissions are tightened to
0600; Windows chmod does not establish a private DACL. Use a protected Windows
user/data directory. This feature does not provide at-rest encryption.

The server checks active identity and ownership/membership for each operation.
Inaccessible IDs return 404. Generation accepts one message plus an expected
version, obtains history/author from server records, and rejects supplied
owner/history fields. One persisted lease prevents overlapping turns and
expires after 60 seconds if abandoned. Active generation renews it. Complete
user/assistant pairs commit atomically before the SSE success marker. Failure,
timeout, permission changes and disconnects leave no partial saved turn.
Permissions and session validity are rechecked before new chunks and commit;
already delivered text cannot be retracted.

The saved-chat route uses the existing token path without the stateless JSON
replay buffer. It is text-only; use the separate stateless API for tools.
Default quotas include saved-chat generation and use a stable team-user ID.
Token counts are estimates; billing-grade measurement and quota concurrency
need further review. Last-active-admin disabling is prevented transactionally.

Limits: 200 messages and 1,000,000 content characters per chat; user messages
32,768 characters; assistant replies 262,144; system instruction 8,192;
title 120. The UI shows the newest 100 chats; the API supports limit/offset.
Turns must fit the model context window; no automatic summarization is added.

Service-key chat stays in tab memory and clears on account/connection changes.
Legacy distllm-chat-history localStorage is neither imported nor deleted;
remove old data through browser site-data controls as appropriate. Explicitly
saved service keys still use localStorage. Treat browser profiles and personal
session storage as credential storage. Deletion removes rows, not backups or
physical disk remnants. Attachments, search, export and retention are planned.

## API and verification

Admin routes under /v1/team/users create/list people, issue invitations and
set active status. POST /v1/auth/invitation exchanges its own single-use secret
without a service key. GET /v1/account returns the session user; POST
/v1/account/logout revokes that session. Other personal routes require a team
bearer session. Admin routes accept an admin service key or team admin session.

GET/POST /v1/conversations list/create; GET/PATCH/DELETE
/v1/conversations/{id} read/rename/delete. PUT/DELETE
/v1/conversations/{id}/members/{user_id} manage explicit membership; PUT needs
role viewer/editor and include_history: true. POST
/v1/conversations/{id}/messages accepts content, version, and optional model,
sampling and stream settings. Server responses, including full-server errors,
carry Cache-Control: no-store. Successful SSE emits conversation.committed
before [DONE]; failures have a sanitized error and no success marker. Refresh
history before retrying a dropped connection: commit may precede network loss.

~~~sh
python -m pytest -q tests/core/test_team_store.py tests/api/test_team_conversations.py
python scripts/verify_launch_ui.py --built-ui --team-accounts --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --layers 30 --max-tokens 32 --prompt "What is the capital of France? Answer in one sentence." --expected-text "The capital of France is Paris."
~~~

The browser verifier uses two isolated contexts, real inference through two
CPU workers, explicit sharing, a real SSE disconnect and an API restart.
It stops only its own processes and deletes temporary data. The retained
[team record](validation/launch-team-accounts.json) separates source,
installed-package and hosted evidence.
