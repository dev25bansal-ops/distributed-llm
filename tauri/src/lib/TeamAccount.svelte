<script lang="ts">
  import { onDestroy } from "svelte";
  import { teamRequest } from "./team-api";
  import { teamSession, type TeamSession, type TeamUser } from "./team-session";
  import { settingsStore } from "./stores/settings-store";
  import { Card } from "./ui";

  let session = $state<TeamSession | null>(teamSession.get());
  let invitation = $state("");
  let users = $state<TeamUser[]>([]);
  let name = $state("");
  let role = $state<"admin" | "member">("member");
  let issued = $state<{ invitation: string; expires_at: number; user: TeamUser } | null>(null);
  let reveal = $state(false);
  let busy = $state(false);
  let error = $state("");
  let notice = $state("");
  let pendingDisable = $state<string | null>(null);
  let controller = new AbortController();
  let version = 0;
  let savedConnection = "";
  function reset() {
    version++; controller.abort(); controller = new AbortController();
    invitation = ""; issued = null; users = []; reveal = false;
    busy = false; error = ""; notice = ""; pendingDisable = null;
  }
  const unsubscribe = teamSession.subscribe((value) => { reset(); session = value; });
  const unsubscribeSettings = settingsStore.subscribe((settings) => {
    const next = JSON.stringify([settings.apiEndpoint, settings.apiKey]);
    if (next !== savedConnection) { savedConnection = next; reset(); }
  });
  onDestroy(() => { reset(); unsubscribe(); unsubscribeSettings(); });

  async function run(action: () => Promise<void>) {
    if (busy) return;
    const current = version;
    busy = true; error = ""; notice = "";
    try { await action(); }
    catch (e) { if (current === version) error = String(e); }
    finally { if (current === version) busy = false; }
  }
  async function load() {
    const current = version;
    const data = await teamRequest("/team/users", "GET", undefined, controller.signal);
    if (current === version) users = data.data;
  }
  async function signIn(event: SubmitEvent) {
    event.preventDefault();
    await run(async () => {
      const current = version;
      const result = await teamRequest("/auth/invitation", "POST", { invitation: invitation.trim() }, controller.signal);
      if (current !== version) return;
      // A personal sign-in must not leave an admin service key as a fallback
      // when the account later signs out on this browser.
      settingsStore.update({ apiKey: "" });
      teamSession.set(result);
      notice = "Signed in. Open Chat to use your personal and shared conversations.";
    });
  }
  async function logout() {
    await run(async () => {
      await teamRequest("/account/logout", "POST", undefined, controller.signal);
      teamSession.clear();
      notice = "Signed out. Ask an administrator for a new invitation to sign in again.";
    });
  }
  async function create(event: SubmitEvent) {
    event.preventDefault();
    await run(async () => {
      const current = version;
      const result = await teamRequest("/team/users", "POST", { name: name.trim(), role }, controller.signal);
      if (current !== version) return;
      issued = result; reveal = false; name = "";
      await load();
    });
  }
  async function reissue(id: string) {
    await run(async () => {
      const current = version;
      const result = await teamRequest("/team/users/" + id + "/invitation", "POST", undefined, controller.signal);
      if (current === version) { issued = result; reveal = false; }
    });
  }
  async function setActive(user: TeamUser) {
    await run(async () => {
      const current = version;
      await teamRequest("/team/users/" + user.id, "PATCH", { active: !user.active }, controller.signal);
      if (current !== version) return;
      if (issued?.user.id === user.id) issued = null;
      pendingDisable = null;
      notice = user.active ? "Account disabled. Its sessions and invitations are revoked." : "Account enabled. Issue a new invitation to allow sign-in.";
      await load();
    });
  }
  async function copyInvite() {
    if (!issued) return;
    try { await navigator.clipboard.writeText(issued.invitation); }
    catch { error = "Clipboard unavailable. Reveal the invitation and copy it manually."; }
  }
</script>

<Card title="Team account" description="Personal accounts keep conversation access separate from service API keys.">
  {#if error}<p role="alert" class="error">{error}</p>{/if}
  {#if notice}<p role="status">{notice}</p>{/if}
  {#if session}
    <p>Signed in as <strong>{session.user.name}</strong> · {session.user.role}</p>
    <p class="hint">Your user ID: <code>{session.user.id}</code></p>
    <p class="hint">Session expires {new Date(session.expires_at * 1000).toLocaleString()}. Stored for this tab; use Sign out to revoke it.</p>
    <button disabled={busy} onclick={logout}>Sign out</button>
  {:else}
    <form onsubmit={signIn}>
      <label for="team-invitation">Team invitation</label>
      <input id="team-invitation" type="password" bind:value={invitation} autocomplete="off" spellcheck="false" required />
      <p class="hint">Ask your team administrator for a single-use invitation. Signing in replaces the saved service key in this browser. Sessions are stored for this tab only.</p>
      <button disabled={busy || !invitation.trim()}>Sign in with invitation</button>
    </form>
  {/if}
</Card>

{#if !session || session.user.role === "admin"}
<Card title="Team administration" description="Requires an admin service key or team admin account. Invitations expire after one hour.">
  <p class="hint">Create an admin account first if you need to manage the team after personal sign-in. Team admins control sign-in recovery and must be trusted. Their own sessions have no automatic chat access. Coordinator and worker machine administrators remain trusted.</p>
  <form onsubmit={create}>
    <label for="team-name">Person's name</label>
    <input id="team-name" bind:value={name} maxlength="80" required />
    <label for="team-role">Team role</label>
    <select id="team-role" bind:value={role}><option value="member">Member</option><option value="admin">Admin</option></select>
    <button disabled={busy || !!issued || !name.trim()}>Create person and invitation</button>
  </form>
  <button disabled={busy} onclick={() => run(load)}>Refresh people</button>
  {#if issued}
    <section aria-label="New team invitation" class="issued">
      <p>Invitation for <strong>{issued.user.name}</strong>. Send it privately to this person; anyone holding it can sign in as them.</p>
      <label for="issued-invitation">Single-use invitation</label>
      <input id="issued-invitation" type={reveal ? "text" : "password"} value={issued.invitation} readonly autocomplete="off" />
      <p class="hint">Expires {new Date(issued.expires_at * 1000).toLocaleString()}. Reissuing invalidates the previous unused invitation.</p>
      <button onclick={() => reveal = !reveal}>{reveal ? "Hide invitation" : "Reveal invitation"}</button>
      <button onclick={copyInvite}>Copy invitation</button>
      <button onclick={() => { issued = null; reveal = false; }}>Dismiss invitation</button>
    </section>
  {/if}
  {#each users as person (person.id)}
    <div class="person">
      <strong>{person.name}</strong> · {person.role} · {person.active ? "Active" : "Disabled"}
      <code>{person.id}</code>
      {#if person.active}<button disabled={busy || !!issued} onclick={() => reissue(person.id)}>Issue invitation for {person.name}</button>{/if}
      {#if person.id !== session?.user.id}
        {#if pendingDisable === person.id}
          <p>Disable {person.name} and revoke their active sessions and unused invitations?</p>
          <button disabled={busy} onclick={() => setActive(person)}>Confirm disable {person.name}</button>
          <button onclick={() => pendingDisable = null}>Cancel disable</button>
        {:else}
          <button disabled={busy} onclick={() => person.active ? pendingDisable = person.id : setActive(person)}>{person.active ? "Disable" : "Enable"} {person.name}</button>
        {/if}
      {/if}
    </div>
  {/each}
</Card>
{/if}

<style>
  form { display: grid; gap: 10px; margin-bottom: 16px; }
  label { font-size: 13px; color: var(--text-secondary); }
  input, select { padding: 10px; background: var(--bg-input); color: var(--text-primary); border: 1px solid var(--border); border-radius: 6px; min-width: 0; }
  button { padding: 8px 12px; margin: 4px 4px 4px 0; background: var(--bg-secondary); color: var(--text-primary); border: 1px solid var(--border); border-radius: 5px; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  p { line-height: 1.5; margin: 8px 0; }
  .hint { color: var(--text-secondary); font-size: 12px; }
  .error { color: var(--danger); }
  .issued, .person { border-top: 1px solid var(--border); padding: 16px 0; }
  .issued input { width: 100%; }
  code { display: block; overflow-wrap: anywhere; font-size: 12px; margin: 7px 0; }
</style>
