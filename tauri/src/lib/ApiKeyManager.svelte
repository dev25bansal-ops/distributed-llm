<script lang="ts">
  import { onDestroy } from "svelte";
  import { createApiKey, listApiKeys, revokeApiKey } from "./api";
  import type { ApiKeyMetadata, ApiKeyRole, CreatedApiKey } from "./api";
  import { settingsStore } from "./stores/settings-store";
  import { Card } from "./ui";

  const demoMode = import.meta.env.VITE_DISTLLM_DEMO === "1";
  let records = $state<ApiKeyMetadata[]>([]);
  let loaded = $state(false);
  let persistent = $state<boolean | null>(null);
  let label = $state("");
  let role = $state<ApiKeyRole>("inference-only");
  let duration = $state("7");
  let created = $state<CreatedApiKey | null>(null);
  let reveal = $state(false);
  let copied = $state(false);
  let error = $state("");
  let notice = $state("");
  let busy = $state(false);
  let pendingRevoke = $state<string | null>(null);
  let controller = new AbortController();
  let version = 0;
  let savedEndpoint: string | undefined;
  let savedKey: string | undefined;

  // Clear sensitive state when the saved connection changes. A response from
  // the previous connection must never populate the new connection's view.
  const unsubscribe = settingsStore.subscribe((settings) => {
    if (settings.apiEndpoint === savedEndpoint && settings.apiKey === savedKey) return;
    savedEndpoint = settings.apiEndpoint;
    savedKey = settings.apiKey;
    version += 1;
    controller.abort();
    controller = new AbortController();
    records = [];
    loaded = false;
    persistent = null;
    created = null;
    reveal = false;
    copied = false;
    pendingRevoke = null;
    error = "";
    notice = "";
    busy = false;
  });
  onDestroy(() => {
    version += 1;
    controller.abort();
    created = null;
    unsubscribe();
  });

  async function loadRecords(current: number) {
    const result = await listApiKeys(controller.signal);
    if (version !== current) return;
    // Rotation entries share an identity. Revocation removes all of them,
    // so show one row with the newest metadata for each identity.
    const identities = new Map<string, ApiKeyMetadata>();
    for (const record of result.data) {
      const previous = identities.get(record.id);
      if (!previous || Date.parse(record.created_at) >= Date.parse(previous.created_at)) identities.set(record.id, record);
    }
    records = [...identities.values()];
    persistent = result.persistent;
    loaded = true;
  }

  async function refresh() {
    const current = version;
    busy = true;
    error = "";
    notice = "";
    try {
      await loadRecords(current);
    } catch (e) {
      if (version === current) error = String(e);
    } finally {
      if (version === current) busy = false;
    }
  }

  async function create(event: SubmitEvent) {
    event.preventDefault();
    if (busy || created || !label.trim()) return;
    const current = version;
    busy = true;
    error = "";
    notice = "";
    try {
      const expires = new Date(Date.now() + Number(duration) * 86400000).toISOString();
      const result = await createApiKey(label.trim(), role, expires, controller.signal);
      if (version !== current) return;
      created = result;
      reveal = false;
      copied = false;
      label = "";
      await loadRecords(current);
    } catch (e) {
      if (version === current) {
        error = created ? `Key created. Could not refresh the list: ${e}`
          : `Could not confirm creation. Refresh the key list before retrying. ${e}`;
      }
    } finally {
      if (version === current) busy = false;
    }
  }

  async function revoke(id: string) {
    const current = version;
    busy = true;
    error = "";
    notice = "";
    try {
      await revokeApiKey(id, controller.signal);
      if (version !== current) return;
      pendingRevoke = null;
      if (created?.id === id) created = null;
      records = records.filter((record) => record.id !== id);
      notice = "API key revoked. New requests using it will be rejected.";
      await loadRecords(current);
    } catch (e) {
      if (version === current) error = String(e);
    } finally {
      if (version === current) busy = false;
    }
  }

  async function copyKey() {
    if (!created) return;
    const current = version;
    const identity = created.id;
    try {
      await navigator.clipboard.writeText(created.key);
      if (current === version && created?.id === identity) copied = true;
    } catch {
      if (current === version) error = "Clipboard unavailable. Reveal the key and copy it manually.";
    }
  }

  function formatDate(value: string) {
    return new Date(value).toLocaleString();
  }
</script>

<Card title="API access" description="Create separate credentials for people and tools using this service. Uses your saved connection and requires an admin key.">
  {#if demoMode}
    <p class="hint">Keys created in this demo are deleted when the demo stops.</p>
  {:else if persistent === false}
    <p class="hint">This server uses temporary key storage. Keys will be lost on restart.</p>
  {/if}
  {#if error}<p class="error" role="alert">{error}</p>{/if}
  {#if notice}<p class="hint" role="status">{notice}</p>{/if}

  <form onsubmit={create}>
    <label for="key-label">Key label</label>
    <input id="key-label" class="input" bind:value={label} required maxlength="64" placeholder="Team editor" disabled={busy} />
    <div class="options">
      <div>
        <label for="key-role">Permission</label>
        <select id="key-role" class="input" bind:value={role} disabled={busy}>
          <option value="inference-only">Inference only</option>
          <option value="read-only">Read only</option>
          <option value="model-admin">Model admin</option>
          <option value="user-admin">User admin</option>
          <option value="auditor">Auditor</option>
          <option value="admin">Full admin</option>
        </select>
      </div>
      <div>
        <label for="key-duration">Expires after</label>
        <select id="key-duration" class="input" bind:value={duration} disabled={busy}>
          <option value="0.0416666666666667">1 hour</option>
          <option value="1">1 day</option>
          <option value="7">7 days</option>
          <option value="30">30 days</option>
        </select>
      </div>
    </div>
    {#if role === "admin"}<p class="hint">Full admin grants control of models, cluster operations and API access.</p>{/if}
    <button class="btn btn-primary" type="submit" disabled={busy || !!created || !label.trim()}>Create API key</button>
  </form>

  {#if created}
    <div class="new-key" role="region" aria-label="New API key">
      <p>Save this key now. It is shown only here and is cleared when you leave Settings.</p>
      <label for="created-key">Generated key</label>
      <input id="created-key" class="input" type={reveal ? "text" : "password"} value={created.key} readonly autocomplete="off" spellcheck="false" />
      <div class="buttons">
        <button class="btn" onclick={() => reveal = !reveal}>{reveal ? "Hide key" : "Reveal key"}</button>
        <button class="btn" onclick={copyKey}>{copied ? "Copied" : "Copy key"}</button>
        <button class="btn" onclick={() => { created = null; reveal = false; copied = false; }}>Dismiss key</button>
      </div>
    </div>
  {/if}

  <div class="list-header">
    <h3>Issued keys</h3>
    <button class="btn" disabled={busy} onclick={refresh}>{loaded ? "Refresh key list" : "Load key list"}</button>
  </div>
  {#if loaded && records.length === 0}<p class="hint">No keys found.</p>{/if}
  <ul class="key-list">
    {#each records as record (`${record.id}:${record.created_at}`)}
      <li>
        <div class="key-meta">
          <strong>{record.label || record.id}</strong>
          <span>{record.role}</span>
          <span>{record.expires_at ? `Expires ${formatDate(record.expires_at)}` : "No expiry"}</span>
          <span class="key-id">{record.id}</span>
        </div>
        {#if pendingRevoke === record.id}
          <div class="confirmation">
            <p>Revoke this key and any rotated versions?</p>
            <div class="buttons">
              <button class="btn danger" disabled={busy} onclick={() => revoke(record.id)}>Confirm revocation</button>
              <button class="btn" disabled={busy} onclick={() => pendingRevoke = null}>Cancel</button>
            </div>
          </div>
        {:else}
          <button class="btn" disabled={busy} aria-label={`Revoke ${record.label || record.id}`} onclick={() => pendingRevoke = record.id}>Revoke</button>
        {/if}
      </li>
    {/each}
  </ul>
</Card>

<style>
  form { margin-top: 16px; }
  label { display: block; font-size: 12px; color: var(--text-secondary); margin: 12px 0 4px; }
  .options { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px; }
  .options > div { min-width: 0; }
  .hint, .new-key p { color: var(--text-secondary); font-size: 12px; line-height: 1.6; margin: 8px 0; }
  .error { color: var(--danger); font-size: 13px; overflow-wrap: anywhere; }
  .btn { padding: 8px 12px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg-input); color: var(--text-primary); cursor: pointer; font-size: 12px; }
  .btn-primary { background: var(--accent); color: var(--bg-primary); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .danger { color: var(--danger); }
  .new-key { margin: 16px 0; border: 1px solid var(--border); padding: 12px; }
  .buttons { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .list-header { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 24px; }
  h3 { font-size: 14px; font-weight: 500; }
  .key-list { padding: 0; list-style: none; }
  li { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; padding: 14px 0; border-bottom: 1px solid var(--border); }
  .key-meta { display: flex; flex-direction: column; gap: 4px; font-size: 12px; min-width: 0; overflow-wrap: anywhere; }
  .key-meta span { color: var(--text-secondary); }
  .key-id { font-family: monospace; font-size: 11px; }
  .confirmation { max-width: 240px; font-size: 12px; }
  .confirmation p { margin: 0; }
  @media (max-width: 600px) { li { flex-wrap: wrap; } }
</style>
