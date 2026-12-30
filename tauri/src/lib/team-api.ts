import { apiBaseUrl, authHeaders } from "./transport";
import { teamSession } from "./team-session";

export type Conversation = {
  id: string; title: string; owner_id: string; permission: "owner" | "editor" | "viewer";
  version: number; generating: boolean; system_prompt?: string;
  messages?: { id: string; role: string; content: string; author_id: string | null }[];
  members?: { user_id: string; name: string; role: string; active: boolean }[];
};

export async function teamRequest(path: string, method = "GET", body?: unknown, signal?: AbortSignal) {
  const token = teamSession.get()?.access_token;
  const response = await fetch(apiBaseUrl() + "/v1" + path, {
    method, headers: { ...authHeaders(), ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal, cache: "no-store",
  });
  if (token !== teamSession.get()?.access_token) throw new Error("Account changed; refresh to continue");
  if (response.status === 401 && token) teamSession.clear();
  if (!response.ok) {
    const value = await response.json().catch(() => ({}));
    const message = value?.error?.message ?? value?.detail;
    throw new Error(typeof message === "string" ? message : "Request failed (" + response.status + ")");
  }
  return response.status === 204 ? null : response.json();
}

export async function streamConversation(
  conversation: Conversation, content: string, maxTokens: number, temperature: number,
  onToken: (token: string) => void, signal: AbortSignal,
) {
  const token = teamSession.get()?.access_token;
  const response = await fetch(apiBaseUrl() + "/v1/conversations/" + conversation.id + "/messages", {
    method: "POST", headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ content, version: conversation.version, stream: true, max_tokens: maxTokens, temperature }),
    signal, cache: "no-store",
  });
  if (response.status === 401 && token === teamSession.get()?.access_token) teamSession.clear();
  if (!response.ok) {
    const value = await response.json().catch(() => ({}));
    const detail = value?.error?.message ?? value?.detail;
    throw new Error(typeof detail === "string" ? detail : "Generation failed (" + response.status + ")");
  }
  const reader = response.body?.getReader();
  if (!reader) throw new Error("No response stream");
  let buffer = "", committed = false;
  const decoder = new TextDecoder();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("Connection ended before the conversation was saved. Refresh before retrying.");
      if (signal.aborted || token !== teamSession.get()?.access_token) throw new DOMException("Account changed", "AbortError");
      buffer += decoder.decode(value, { stream: true });
      while (buffer.includes("\n\n")) {
        const index = buffer.indexOf("\n\n");
        const frame = buffer.slice(0, index); buffer = buffer.slice(index + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6);
          if (payload === "[DONE]") {
            if (!committed) throw new Error("The server did not confirm saving. Refresh before retrying.");
            return;
          }
          const data = JSON.parse(payload);
          if (data.error) throw new Error(data.error.message || "Generation failed");
          if (data.object === "conversation.committed") committed = true;
          const delta = data.choices?.[0]?.delta?.content;
          if (delta) onToken(delta);
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
