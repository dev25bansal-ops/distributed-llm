<script lang="ts">
  import { onMount, onDestroy } from "svelte";
  import { teamRequest, streamConversation, type Conversation } from "./team-api";
  import { teamSession } from "./team-session";

  let { onOpenSettings }: { onOpenSettings?: () => void } = $props();
  let records = $state<Conversation[]>([]);
  let selected = $state<Conversation | null>(null);
  let text = $state("");
  let answer = $state("");
  let pendingText = $state("");
  let title = $state("");
  let systemPrompt = $state("You are a helpful assistant.");
  let creating = $state(false);
  let sharing = $state(false);
  let memberId = $state("");
  let memberRole = $state<"viewer" | "editor">("viewer");
  let historyConsent = $state(false);
  let deletePending = $state(false);
  let error = $state("");
  let notice = $state("");
  let busy = $state(false);
  let streaming = $state(false);
  let maxTokens = $state(256);
  let temperature = $state(0.7);
  let version = 0;
  let controller = new AbortController();
  const name = teamSession.get()?.user.name ?? "Account";

  onMount(() => { void refresh(); });
  onDestroy(() => { version++; controller.abort(); selected = null; records = []; answer = ""; pendingText = ""; });

  async function run(action: (current: number) => Promise<void>) {
    if (busy || streaming) return;
    const current = version;
    busy = true; error = ""; notice = "";
    try { await action(current); }
    catch (e) { if (current === version && !controller.signal.aborted) error = String(e); }
    finally { if (current === version) busy = false; }
  }
  async function loadList(current: number) {
    const result = await teamRequest("/conversations", "GET", undefined, controller.signal);
    if (current === version) records = result.data;
  }
  async function loadDetail(id: string, current: number) {
    try {
      const result = await teamRequest("/conversations/" + id, "GET", undefined, controller.signal);
      if (current === version) { selected = result; title = result.title; }
    } catch (e) { if (current === version) selected = null; throw e; }
  }
  async function refresh() {
    await run(async (current) => {
      await loadList(current);
      if (selected) await loadDetail(selected.id, current);
    });
  }
  async function select(id: string) {
    await run(async (current) => {
      selected = null; text = ""; answer = ""; pendingText = "";
      sharing = false; deletePending = false; creating = false;
      await loadDetail(id, current);
    });
  }
  async function create(event: SubmitEvent) {
    event.preventDefault();
    await run(async (current) => {
      const result = await teamRequest("/conversations", "POST", { title: title.trim() || "New conversation", system_prompt: systemPrompt }, controller.signal);
      if (current !== version) return;
      creating = false; text = "";
      await loadList(current);
      await loadDetail(result.id, current);
    });
  }
  async function rename() {
    if (!selected) return;
    const id = selected.id;
    await run(async (current) => {
      await teamRequest("/conversations/" + id, "PATCH", { title }, controller.signal);
      await loadList(current); await loadDetail(id, current);
    });
  }
  async function remove() {
    if (!selected) return;
    const id = selected.id;
    await run(async (current) => {
      await teamRequest("/conversations/" + id, "DELETE", undefined, controller.signal);
      if (current !== version) return;
      selected = null; deletePending = false; text = "";
      await loadList(current);
    });
  }
  async function share(event: SubmitEvent) {
    event.preventDefault();
    if (!selected || !historyConsent) return;
    const id = selected.id;
    await run(async (current) => {
      await teamRequest("/conversations/" + id + "/members/" + encodeURIComponent(memberId.trim()), "PUT", { role: memberRole, include_history: true }, controller.signal);
      if (current !== version) return;
      memberId = ""; historyConsent = false;
      notice = "Conversation shared. This person can read the entire history and future messages.";
      await loadDetail(id, current);
    });
  }
  async function unshare(userId: string) {
    if (!selected) return;
    const id = selected.id;
    await run(async (current) => {
      await teamRequest("/conversations/" + id + "/members/" + userId, "DELETE", undefined, controller.signal);
      if (current === version) notice = "Access removed. Previously viewed or copied messages cannot be recalled.";
      await loadDetail(id, current);
    });
  }
  async function send(event?: SubmitEvent) {
    event?.preventDefault();
    if (!selected || !text.trim() || busy || streaming || selected.permission === "viewer") return;
    const current = version, chat = selected;
    streaming = true; error = ""; notice = ""; pendingText = text; text = ""; answer = "";
    try {
      await streamConversation(chat, pendingText, maxTokens, temperature, (token) => {
        if (current === version) answer += token;
      }, controller.signal);
      if (current === version) notice = "Conversation saved.";
    } catch (e) {
      if (current === version && !controller.signal.aborted) error = String(e);
    } finally {
      if (current === version) {
        streaming = false; answer = ""; pendingText = "";
        try { await loadDetail(chat.id, current); await loadList(current); }
        catch (e) { if (current === version) error = String(e); }
      }
    }
  }
  function stop() {
    controller.abort(); controller = new AbortController();
    notice = "Response stopped. Refreshing the saved history; an interrupted turn is not saved.";
  }
</script>

<div class="team-chat">
  <div class="heading"><div><h1>Chat</h1><p>{name} · Personal and shared conversations</p></div><button onclick={onOpenSettings}>Account settings</button></div>
  <p class="privacy">Chats are personal until you share them. Coordinator and GPU worker machine administrators remain trusted.</p>
  {#if error}<p class="error" role="alert">{error}</p>{/if}
  {#if notice}<p role="status">{notice}</p>{/if}
  <div class="workspace">
    <aside aria-label="Conversations">
      <button disabled={busy || streaming} onclick={() => { creating = true; title = ""; sharing = false; }}>New personal conversation</button>
      <button disabled={busy || streaming} onclick={refresh}>Refresh conversations</button>
      {#each records as record (record.id)}
        <button class:active={record.id === selected?.id} disabled={busy || streaming} onclick={() => select(record.id)}>{record.title}<small>{record.permission === "owner" ? "Owned by you" : "Shared · " + record.permission}</small></button>
      {/each}
      {#if records.length === 0}<p class="hint">Your saved conversations appear here. Older unowned browser history is not imported.</p>{/if}
      {#if records.length === 100}<p class="hint">Showing the 100 most recently updated conversations.</p>{/if}
    </aside>
    <main>
      {#if creating}
        <form onsubmit={create} class="panel">
          <h2>New personal conversation</h2>
          <label for="conversation-title">Conversation title</label><input id="conversation-title" bind:value={title} maxlength="120" required />
          <label for="conversation-system">System instruction</label><textarea id="conversation-system" bind:value={systemPrompt} maxlength="8192" rows="3"></textarea>
          <button disabled={busy}>Create conversation</button><button type="button" onclick={() => creating = false}>Cancel new conversation</button>
        </form>
      {:else if selected}
        <div class="panel">
          <h2>{selected.title}</h2>
          <p class="hint">{selected.permission === "owner" ? (selected.members?.length === 1 ? "Personal · Only you have app access" : "Shared · You own this conversation") : "Shared · You are an " + selected.permission}</p>
          {#if selected.permission !== "viewer"}
            <label for="rename-title">Rename conversation</label><div class="row"><input id="rename-title" bind:value={title} maxlength="120" /><button disabled={busy || streaming || !title.trim()} onclick={rename}>Save title</button></div>
          {/if}
          {#if selected.permission === "owner"}
            <button disabled={busy || streaming} onclick={() => { sharing = !sharing; historyConsent = false; }}>Manage sharing</button>
            <button disabled={busy || streaming} onclick={() => deletePending = !deletePending}>Delete conversation</button>
            {#if deletePending}<p>Delete this conversation and all of its saved messages for every member?</p><button disabled={busy} onclick={remove}>Confirm delete conversation</button><button onclick={() => deletePending = false}>Cancel delete</button>{/if}
          {/if}
        </div>
        {#if sharing && selected.permission === "owner"}
          <section class="panel" aria-label="Conversation sharing">
            <h2>Share this conversation</h2>
            <p>Sharing includes the system instruction, entire chat history, and future messages. Viewers can read; editors can also send messages and rename. Only you can manage sharing or delete the conversation.</p>
            {#each selected.members ?? [] as member (member.user_id)}
              <div class="member"><strong>{member.name}</strong> · {member.role} · {member.active ? "Active" : "Disabled"}<code>{member.user_id}</code>
                {#if member.role !== "owner"}<button disabled={busy} onclick={() => unshare(member.user_id)}>Remove access for {member.name}</button>{/if}
              </div>
            {/each}
            <form onsubmit={share}>
              <label for="share-user">Person's user ID</label><input id="share-user" bind:value={memberId} required autocomplete="off" />
              <p class="hint">Ask the person to copy their user ID from Account settings. Entering an existing member updates their role.</p>
              <label for="share-role">Conversation role</label><select id="share-role" bind:value={memberRole}><option value="viewer">Viewer</option><option value="editor">Editor</option></select>
              <label class="consent"><input type="checkbox" bind:checked={historyConsent} />I agree to share the full history and future messages with this person.</label>
              <button disabled={busy || !historyConsent || !memberId.trim()}>Share full conversation</button>
            </form>
          </section>
        {/if}
        <div class="messages" aria-label="Saved conversation messages">
          {#each selected.messages ?? [] as message (message.id)}<article class={message.role}><strong>{message.role === "assistant" ? "Assistant" : "User"}</strong><div>{message.content}</div></article>{/each}
          {#if streaming}<article class="user"><strong>You · Saving after completion</strong><div>{pendingText}</div></article><article class="assistant"><strong>Assistant · Generating</strong><div>{answer}</div></article>{/if}
          {#if !selected.messages?.length && !streaming}<p class="hint">Send your first message. Complete turns are saved on the coordinator.</p>{/if}
        </div>
        {#if selected.permission === "viewer"}<p>This conversation is read-only. Ask its owner for editor access to send messages.</p>
        {:else}
          <form onsubmit={send} class="composer">
            <label for="team-message">Message</label><textarea id="team-message" bind:value={text} maxlength="32768" rows="3" disabled={busy || streaming} placeholder="Ask your model..."></textarea>
            <div class="row"><label for="team-max-tokens">Max tokens</label><input id="team-max-tokens" type="number" min="0" max="8192" bind:value={maxTokens} disabled={streaming} /><label for="team-temperature">Temperature</label><input id="team-temperature" type="number" min="0" max="2" step="0.1" bind:value={temperature} disabled={streaming} /></div>
            {#if streaming}<button type="button" onclick={stop}>Stop response</button>{:else}<button disabled={busy || !text.trim()}>Send message</button>{/if}
          </form>
        {/if}
      {:else}<div class="panel"><h2>Your conversations</h2><p>Select a conversation or create a personal one to start chatting.</p></div>{/if}
    </main>
  </div>
</div>

<style>
  .team-chat { max-width: 1200px; margin: auto; padding: 24px; }
  .heading, .row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .heading { justify-content: space-between; } h1 { margin: 0; } h2 { font-size: 17px; margin: 0 0 12px; }
  p { line-height: 1.5; } .heading p, .hint, .privacy { font-size: 12px; color: var(--text-secondary); }
  .workspace { display: grid; grid-template-columns: 230px minmax(0, 1fr); gap: 20px; margin-top: 20px; }
  aside { display: flex; flex-direction: column; align-items: stretch; gap: 5px; }
  aside button { text-align: left; } small { display: block; margin-top: 4px; color: var(--text-secondary); }
  .active { border-color: var(--success); } main { min-width: 0; }
  .panel, .composer { padding: 18px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 16px; }
  button { padding: 9px 12px; margin: 4px 5px 4px 0; background: var(--bg-secondary); color: var(--text-primary); border: 1px solid var(--border); border-radius: 5px; cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  input, textarea, select { background: var(--bg-input); color: var(--text-primary); border: 1px solid var(--border); border-radius: 5px; padding: 9px; min-width: 0; }
  label { display: block; margin: 10px 0 7px; font-size: 13px; }
  textarea, form > input { width: 100%; box-sizing: border-box; } textarea { resize: vertical; }
  .row input { max-width: 130px; } .consent { display: flex; align-items: flex-start; gap: 10px; line-height: 1.5; }
  .messages { min-height: 170px; } article { padding: 18px; border-bottom: 1px solid var(--border); }
  article strong { font-size: 12px; color: var(--text-secondary); } article div { white-space: pre-wrap; overflow-wrap: anywhere; margin-top: 8px; line-height: 1.6; }
  .error { color: var(--danger); } .member { padding: 10px 0; border-bottom: 1px solid var(--border); }
  code { display: block; overflow-wrap: anywhere; font-size: 12px; margin-top: 5px; }
  @media (max-width: 760px) { .workspace { grid-template-columns: 1fr; } .team-chat { padding: 14px; } }
</style>
