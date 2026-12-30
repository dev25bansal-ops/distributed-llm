# Privacy boundaries for a team GPU pool

Targeted implementation audit and remaining design, December 30, 2026.
The launch/readiness branch implements the account/conversation subset below.
It has not been publicly released. Proposed worker, workspace and confidential
execution controls remain separate from this implementation.

## The privacy promise to build

A user's conversations are personal by default. Contributing a GPU does not
grant access to chats in the application. Sharing a conversation requires an
explicit invitation or membership change. API credentials grant only their
defined operations, models and workspaces.

For ordinary laptop workers, the organization must trust the administrators
of machines processing a request. TLS protects data while it travels; it
does not hide ordinary execution from the administrator of the receiving
machine. Layer splitting and hidden-state transfers are not an established
confidentiality boundary. Petals similarly recommends private trusted swarms
for sensitive data; see the primary sources in [the roadmap](PRODUCT_ROADMAP.md).

If the founder's requirement is that **even the lender's machine administrator
must not be able to inspect the computation**, the normal laptop pool cannot
currently satisfy it. That is a separate execution-security requirement, not
an API permission setting. No confidential-execution capability has been
validated on the available RTX 5060 Laptop GPU.

## Who can see what

| Actor | Intended control | Boundary and remaining risk |
| --- | --- | --- |
| Another application user | Owner/workspace checks on every conversation, file, job and export | Requires server enforcement; hiding navigation is insufficient |
| Invited collaborator | Explicit conversation role and visible membership | May retain copies already received; removal cannot erase those copies |
| GPU lender using the normal UI | Compute role has resource/health controls and content-free usage | Sharing compute grants no chat-history access |
| GPU-host administrator | Trusted under the initial pool policy | Ordinary processes, containers and transport encryption do not establish protection against this actor |
| Coordinator administrator | Trusted under the initial pool policy | The coordinator tokenizes prompts and samples responses; encrypted storage alone does not hide active processing |
| Network observer or unregistered device | Authenticated encrypted transport, enrollment and network restrictions | Certificate identity, lifecycle and external-machine deployment still need validation |
| Log/backup operator | Content-minimizing logs; controlled encrypted backups and retention | Metadata remains sensitive; define access and deletion scope |
| Browser/OS profile administrator | Supported local storage controls and protected credentials | The current browser localStorage is plaintext and is not an account boundary |

## Current implementation findings

- Invite-only team accounts have single-use expiring invitations, revocable
  sessions and current active-account checks. Service keys do not substitute
  for personal identity. A team admin's own session has no implicit chat access,
  but admins can issue replacement invitations for any account. They are trusted
  identity administrators; these ACLs do not establish confidentiality from them.
- Server conversations are owner-only by default, with explicit viewer/editor
  memberships and full-history sharing acknowledgement. Generation uses owned
  server context, checks session/ACL changes during streaming and saves complete
  turns atomically. See [team operations](TEAM_ACCOUNTS.md) and
  [retained verification](validation/launch-team-accounts.json).
- Service-key chat now stays in tab memory and clears on account/connection
  changes. The old unowned distllm-chat-history entry is not imported or
  automatically deleted. Personal sessions use tab sessionStorage; chat content
  is not saved there. Browser/profile administrators remain trusted.
- `tauri/src/lib/stores/settings-store.ts` includes `apiKey` in the settings
  object written to localStorage. This requires a credential-storage design
  before advertising protected saved secrets.
  Personal sign-in removes the saved service key to avoid an admin fallback
  after logout. Session storage is not protection from the profile owner.
- `src/distllm/api/routes/chat.py` accepts message arrays under inference
  permission. That permission is not a conversation ownership or sharing ACL.
- `src/distllm/api/routes/api_keys.py` restricts management to admin, returns
  a generated raw key once and delegates salted verification storage to
  `src/distllm/core/api_key_store.py`. Its request has label and role, not
  account, workspace/model scope or budget. Creation now accepts an optional
  future timezone-aware expiry.
- The initial audit found memory-only mutations. The new server default uses
  an authoritative local SQLite key database with transactional changes,
  expiry and restart-safe revocation checks. Raw keys are returned once;
  verification records are persisted. The bootstrap credential file serves a
  different purpose. See [key operations](API_KEYS.md); user-owned key
  management still requires account/workspace identity and scope enforcement.
- Settings now manages admin-issued keys. Newly generated secrets are masked,
  cleared on dismissal/navigation/connection changes, and are not automatically
  saved in browser storage. Explicitly saving a key as the active connection
  credential still uses the existing localStorage setting described above.
- HTTPS/worker-TLS and negative credential checks pass in the retained
  single-computer verifier. This is transport evidence, not host-admin
  confidentiality or production certificate-operation evidence.
- `src/distllm/dist/federated_merge.py` explicitly documents that the
  coordinator sees individual adapters and local training occurs outside
  that class. Federated operation is not by itself a data-privacy guarantee.

These observations cover the reviewed launch path. Other stores, routes,
caches, diagnostics and exports still need an end-to-end data-flow audit.

## Proposed application and control plane

Use explicit users, workspaces, memberships and owned resources. A possible
minimal data model is: User, Workspace, Membership, Conversation,
ConversationMember, Message, ApiCredential, ComputePool, WorkerIdentity and
Job. Every resource lookup must combine its ID with the caller's permitted
scope. Default conversations to owner-only; workspace membership alone must
not make all personal chats readable.

Compute enrollment and application login must be separate. A worker identity
authorizes only its assigned execution/control operations. Do not reuse an
admin API key as the lasting credential on every contributed machine. Give
owners enrollment expiry, device approval, revocation and graceful drain.

User API keys should be created only within the caller's authority. Store
verification hashes, return the secret once, and persist metadata with owner,
allowed models, operations, workspace, expiry, revocation and quota policy.
An inference-only key must not list conversations or change model/worker
configuration. Make key creation/revocation and restart behavior auditable
without recording the raw key. Existing role checks are a starting point,
not proof of this complete design.

Store chat history in a server service with enforced ownership or in an
explicit local-only mode with a clearly described device boundary. Provide
a no-history option. Review native platform credential storage and browser
session handling separately; putting a decryption key next to ciphertext
in localStorage would not establish the desired boundary.

Sharing must show whether existing history and attached files will be
disclosed. Enforce viewer/editor roles on read, write, stream, search and
export. Removing a participant blocks future server access, but cannot
retract text that they copied. Retrieved document permissions must also
remain enforced; membership in one chat is not permission for every source.

## Proposed execution policy

Before dispatch, resolve the request's pool policy and admissible workers.
For the initial product, allow explicitly approved organization workers.
Fail with a clear error when no compliant placement exists; do not silently
route private work to public workers or a hosted fallback. Record pool,
model revision and execution configuration without logging prompt text.

Namespace KV state and cancellation handles by request and tenant. Release
state on finish, disconnect, timeout, cancellation and worker replacement.
Test cache reuse rules across users before enabling cross-request prefix
caching. Avoid unsupported memory-erasure promises: freeing a tensor is not
a validated physical-memory destruction guarantee.

Restrict worker listeners and administrative routes, validate peer identity
and constrain message/tensor size and concurrency. Use established TLS and
identity libraries. Protect data leaving any trusted execution boundary and
keep application data out of operational dashboards by default.

## Stronger host-administrator protection

NVIDIA's documented confidential VM design combines a supported CPU TEE,
confidential GPU execution, protected communication and attestation under a
defined threat model. Supported configurations and exclusions matter; an
architecture name alone is not proof that a consumer laptop qualifies.
See the [NVIDIA trust and threat model](https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model)
and [supported platforms](https://docs.nvidia.com/confidential-computing/virtual-machines/v1.0.0/supported-platforms).

Treat this as a separate deployment track: establish a supported complete
platform, appraise CPU/GPU and workload evidence against policy, release
secrets only after approval, and ensure the coordinator and every processing
stage fall inside the intended boundary. A protected worker alone would not
hide prompts from an ordinary coordinator. Do not display a confidential
execution badge until the whole chain and its failure behavior are verified.

For the current laptop-only scope, offer an honestly labeled trusted pool
or keep sensitive inference on hardware the user controls. Do not promise
untrusted-lender privacy by using containers, splitting layers, omitting
logs or encrypting only the network.

## Acceptance checks before a privacy claim

1. User A cannot list/read/change/export User B's chats, files or jobs, even
   with guessed IDs; the same checks apply to streaming and search.
2. A compute contributor cannot read conversations through app/API access.
3. Sharing, role changes and removal enforce the documented history/file
   scope; cached UI state does not bypass the server.
4. Keys cannot exceed the creator's scope. Expiry, revocation, quotas and
   persistence hold across restart; revoked keys do not return after reload.
5. Worker enrollment, rotation, revocation and certificate failures reject
   access on independent machines.
6. Prompt/output content and raw credentials stay out of default logs,
   crash reports, recordings and telemetry. Inspect retained artifacts.
7. Request state cannot cross users and is released on every termination
   path; a missing trusted worker never causes silent public fallback.
8. Retention and deletion include specified local/server copies and backups;
   explain exclusions and already-shared copies.
9. Any stronger execution claim has supported-platform evidence and an
   independently reviewed end-to-end trust boundary.

The current launch verification passes some transport, role and lifecycle
checks. It does not establish this complete acceptance list.
