import { settingsStore } from "./stores/settings-store";

export type TeamUser = { id: string; name: string; role: "admin" | "member"; active: boolean };
export type TeamSession = { access_token: string; expires_at: number; user: TeamUser };
const STORAGE = "distllm-team-session";
const binding = () => JSON.stringify([
  location.origin, settingsStore.getSnapshot().apiEndpoint,
]);
let connection = binding();
let savedKey = settingsStore.getSnapshot().apiKey;
let current: TeamSession | null = null;
try {
  const saved = JSON.parse(sessionStorage.getItem(STORAGE) || "null");
  if (saved?.connection === connection && saved?.session?.access_token?.startsWith("dls_")
      && saved.session.expires_at * 1000 > Date.now()) current = saved.session;
} catch { /* Storage disabled or an expired session: sign in again. */ }
let listeners: ((session: TeamSession | null) => void)[] = [];
function update(session: TeamSession | null) {
  current = session;
  try {
    if (session) sessionStorage.setItem(STORAGE, JSON.stringify({ connection, session }));
    else sessionStorage.removeItem(STORAGE);
  } catch { /* The session still works in memory. */ }
  for (const listener of listeners) listener(current);
}
settingsStore.subscribe((settings) => {
  const next = binding();
  if (next !== connection || settings.apiKey !== savedKey) {
    connection = next; savedKey = settings.apiKey; update(null);
  }
});
export const teamSession = {
  get: () => current,
  set: (session: TeamSession) => update(session),
  clear: () => update(null),
  subscribe(listener: (session: TeamSession | null) => void) {
    listeners.push(listener);
    listener(current);
    return () => { listeners = listeners.filter((entry) => entry !== listener); };
  },
};
