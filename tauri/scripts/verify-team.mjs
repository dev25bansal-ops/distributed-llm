// Two independent browser contexts against real model workers. Never log tokens.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(path.join(process.env.DISTLLM_UI_FRONTEND_DIR, "package.json"));
const { chromium, expect } = require("@playwright/test");
const output = process.env.DISTLLM_UI_OUTPUT;
const url = process.env.DISTLLM_UI_URL;
const origin = new URL(url).origin;
const secrets = new Set([process.env.DISTLLM_UI_API_KEY]);
const checks = [];
function check(name, condition) { assert(condition, name); checks.push(name); }
const browser = await chromium.launch({ headless: true,
  ...(process.env.DISTLLM_UI_BROWSER_CHANNEL ? { channel: process.env.DISTLLM_UI_BROWSER_CHANNEL } : {}),
});
let alicePage, bobPage, report;
const errors = [];
try {
  const alice = await browser.newContext({ viewport: { width: 1440, height: 1050 } });
  const bob = await browser.newContext({ viewport: { width: 1440, height: 1050 } });
  for (const context of [alice, bob]) await context.addInitScript(() => localStorage.setItem("distllm_onboarded", "true"));
  alicePage = await alice.newPage(); bobPage = await bob.newPage();
  for (const page of [alicePage, bobPage]) page.on("pageerror", e => errors.push(e.message));
  await Promise.all([alicePage.goto(url), bobPage.goto(url)]);
  async function api(method, endpoint, body, token = process.env.DISTLLM_UI_API_KEY) {
    const response = await alice.request.fetch(origin + "/v1" + endpoint, {
      method, ...(body === undefined ? {} : { data: body }), headers: { Authorization: "Bearer " + token },
    });
    return { status: response.status(), body: response.status() === 204 ? null : await response.json() };
  }
  await alicePage.getByRole("button", { name: "Settings", exact: true }).click();
  await alicePage.getByLabel("API Key", { exact: true }).fill(process.env.DISTLLM_UI_API_KEY);
  await alicePage.getByRole("button", { name: "Save Settings", exact: true }).click();
  await expect(alicePage.getByText("Connected to coordinator", { exact: true })).toBeVisible();
  await alicePage.getByLabel("Person's name", { exact: true }).fill("Alice");
  await alicePage.getByLabel("Team role", { exact: true }).selectOption("admin");
  const issueResponse = alicePage.waitForResponse(r => r.url().endsWith("/v1/team/users") && r.request().method() === "POST");
  await alicePage.getByRole("button", { name: "Create person and invitation", exact: true }).click();
  const issued = await (await issueResponse).json();
  secrets.add(issued.invitation);
  const invitationField = alicePage.getByLabel("Single-use invitation", { exact: true });
  await expect(invitationField).toHaveAttribute("type", "password");
  check("admin issues a masked invitation through Settings", await invitationField.inputValue() === issued.invitation);
  check("invitation is absent from browser storage", !await alicePage.evaluate(secret => JSON.stringify(localStorage).includes(secret) || JSON.stringify(sessionStorage).includes(secret), issued.invitation));
  await alicePage.getByRole("button", { name: "Reveal invitation", exact: true }).click();
  await expect(invitationField).toHaveAttribute("type", "text");
  await alicePage.getByRole("button", { name: "Hide invitation", exact: true }).click();
  await alicePage.getByRole("button", { name: "Dismiss invitation", exact: true }).click();
  await expect(invitationField).toHaveCount(0);
  const bobIssued = await api("POST", "/team/users", { name: "Bob" });
  assert.equal(bobIssued.status, 201); secrets.add(bobIssued.body.invitation);
  async function signIn(page, invitation) {
    await page.getByLabel("Team invitation", { exact: true }).fill(invitation);
    const response = page.waitForResponse(r => r.url().endsWith("/v1/auth/invitation"));
    await page.getByRole("button", { name: "Sign in with invitation", exact: true }).click();
    const http = await response;
    assert.equal(http.status(), 200);
    const session = await http.json(); secrets.add(session.access_token);
    await expect(page.getByText("Your user ID:", { exact: false })).toBeVisible();
    check(session.user.name + " session is kept out of localStorage", !await page.evaluate(secret => JSON.stringify(localStorage).includes(secret), session.access_token));
    return session;
  }
  const aliceSession = await signIn(alicePage, issued.invitation);
  check("personal sign-in removes the saved service key", !await alicePage.evaluate(secret => JSON.stringify(localStorage).includes(secret), process.env.DISTLLM_UI_API_KEY));
  await bobPage.getByRole("button", { name: "Settings", exact: true }).click();
  const bobSession = await signIn(bobPage, bobIssued.body.invitation);
  const replay = await api("POST", "/auth/invitation", { invitation: issued.invitation });
  check("invitation is single-use over HTTP", replay.status === 401);
  for (const page of [alicePage, bobPage]) await page.getByRole("button", { name: "Chat", exact: true }).click();
  await alicePage.getByRole("button", { name: "New personal conversation", exact: true }).click();
  await alicePage.getByLabel("Conversation title", { exact: true }).fill("Alice private project");
  await alicePage.getByLabel("System instruction", { exact: true }).fill("You are a helpful assistant.");
  const newResponse = alicePage.waitForResponse(r => r.url().endsWith("/v1/conversations") && r.request().method() === "POST");
  await alicePage.getByRole("button", { name: "Create conversation", exact: true }).click();
  const created = await (await newResponse).json();
  await expect(alicePage.getByRole("heading", { name: "Alice private project", exact: true })).toBeVisible();
  await alicePage.getByLabel("Max tokens", { exact: true }).fill(process.env.DISTLLM_UI_MAX_TOKENS);
  await alicePage.getByLabel("Temperature", { exact: true }).fill("0");
  const prompt = process.env.DISTLLM_UI_PROMPT;
  await alicePage.getByLabel("Message", { exact: true }).fill(prompt);
  const generation = alicePage.waitForResponse(r => r.url().endsWith("/messages") && r.request().method() === "POST");
  await alicePage.getByRole("button", { name: "Send message", exact: true }).click();
  const generated = await generation;
  check("owned conversation uses real SSE inference", generated.status() === 200 && generated.headers()["content-type"].startsWith("text/event-stream"));
  const submitted = generated.request().postDataJSON();
  check("browser sends version and message without supplying history or owner", submitted.version === 0 && submitted.content === prompt && !("messages" in submitted) && !("owner_id" in submitted));
  await expect(alicePage.getByText("Conversation saved.", { exact: true })).toBeVisible({ timeout: 90000 });
  const saved = await api("GET", "/conversations/" + created.id, undefined, aliceSession.access_token);
  assert.equal(saved.status, 200);
  check("complete user and assistant pair is saved", saved.body.messages.length === 2 && saved.body.version === 1 && !saved.body.generating);
  const answer = saved.body.messages[1].content;
  check("saved assistant answer is nonempty", Boolean(answer.trim()));
  if (process.env.DISTLLM_UI_EXPECTED_TEXT) check("instruction answer matches expected text", answer === process.env.DISTLLM_UI_EXPECTED_TEXT);
  check("new chat contents are absent from localStorage", !await alicePage.evaluate(answer => JSON.stringify(localStorage).includes(answer), answer));
  await bobPage.getByRole("button", { name: "Refresh conversations", exact: true }).click();
  await expect(bobPage.getByRole("button", { name: "Alice private project", exact: false })).toHaveCount(0);
  check("uninvited user cannot fetch a known conversation ID", (await api("GET", "/conversations/" + created.id, undefined, bobSession.access_token)).status === 404);
  check("service admin key cannot fetch personal chat", (await api("GET", "/conversations/" + created.id)).status === 403);
  // Create Bob's personal conversation to test that Alice's admin role gives no bypass.
  const bobPrivate = await api("POST", "/conversations", { title: "Bob private" }, bobSession.access_token);
  check("team admin cannot open another user's unshared chat", (await api("GET", "/conversations/" + bobPrivate.body.id, undefined, aliceSession.access_token)).status === 404);
  await alicePage.reload({ waitUntil: "networkidle" });
  await alicePage.getByRole("button", { name: "Alice private project", exact: false }).click();
  await expect(alicePage.getByLabel("Saved conversation messages")).toContainText(answer);
  check("tab session and server chat survive reload", true);
  await alicePage.getByRole("button", { name: "Manage sharing", exact: true }).click();
  await alicePage.getByLabel("Person's user ID", { exact: true }).fill(bobSession.user.id);
  await expect(alicePage.getByRole("button", { name: "Share full conversation", exact: true })).toBeDisabled();
  await alicePage.getByLabel("I agree to share the full history and future messages with this person.", { exact: true }).check();
  await alicePage.getByRole("button", { name: "Share full conversation", exact: true }).click();
  await expect(alicePage.getByRole("button", { name: "Remove access for Bob", exact: true })).toBeVisible();
  check("owner explicitly acknowledges full history sharing", true);
  await bobPage.getByRole("button", { name: "Refresh conversations", exact: true }).click();
  await bobPage.getByRole("button", { name: "Alice private project", exact: false }).click();
  await expect(bobPage.getByLabel("Saved conversation messages")).toContainText(answer);
  await expect(bobPage.getByText("This conversation is read-only.", { exact: false })).toBeVisible();
  await expect(bobPage.getByLabel("Message", { exact: true })).toHaveCount(0);
  check("viewer sees shared history without composer or sharing controls", await bobPage.getByRole("button", { name: "Manage sharing", exact: true }).count() === 0);
  check("viewer cannot invoke owned generation directly", (await api("POST", "/conversations/" + created.id + "/messages", { content: "forbidden", version: 1 }, bobSession.access_token)).status === 403);
  await alicePage.getByLabel("Person's user ID", { exact: true }).fill(bobSession.user.id);
  await alicePage.getByLabel("Conversation role", { exact: true }).selectOption("editor");
  await alicePage.getByLabel("I agree to share the full history and future messages with this person.", { exact: true }).check();
  await alicePage.getByRole("button", { name: "Share full conversation", exact: true }).click();
  await expect(alicePage.getByLabel("Person's user ID", { exact: true })).toHaveValue("");
  await bobPage.getByRole("button", { name: "Refresh conversations", exact: true }).click();
  await expect(bobPage.getByLabel("Message", { exact: true })).toBeVisible();
  await bobPage.getByLabel("Rename conversation", { exact: true }).fill("Shared project");
  await bobPage.getByRole("button", { name: "Save title", exact: true }).click();
  await expect(bobPage.getByRole("heading", { name: "Shared project", exact: true })).toBeVisible();
  check("editor can rename but cannot change sharing", await bobPage.getByRole("button", { name: "Manage sharing", exact: true }).count() === 0);
  await bobPage.screenshot({ path: path.join(output, "team-shared-editor.png"), fullPage: true });
  await alicePage.getByRole("button", { name: "Remove access for Bob", exact: true }).click();
  await expect(alicePage.getByRole("button", { name: "Remove access for Bob", exact: true })).toHaveCount(0);
  await bobPage.getByRole("button", { name: "Refresh conversations", exact: true }).click();
  await expect(bobPage.getByLabel("Saved conversation messages")).toHaveCount(0);
  check("removal clears inaccessible chat after refresh", (await api("GET", "/conversations/" + created.id, undefined, bobSession.access_token)).status === 404);
  await alicePage.getByRole("button", { name: "Refresh conversations", exact: true }).click();
  await alicePage.screenshot({ path: path.join(output, "team-personal-owner.png"), fullPage: true });
  await bobPage.getByRole("button", { name: "Settings", exact: true }).click();
  await bobPage.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(bobPage.getByLabel("Team invitation", { exact: true })).toBeVisible();
  check("logout revokes the server session", (await api("GET", "/account", undefined, bobSession.access_token)).status === 401);
  check("logout clears tab session", !await bobPage.evaluate(token => JSON.stringify(sessionStorage).includes(token), bobSession.access_token));
  check("no unhandled browser errors", errors.length === 0);
  report = { passed: true, observed_at: new Date().toISOString(), scope: "Two isolated browser contexts and two real CPU workers on one computer",
    browser: browser.version(), model: process.env.DISTLLM_UI_MODEL, revision: process.env.DISTLLM_UI_REVISION,
    completion: answer, checks, errors, screenshots: ["team-shared-editor.png", "team-personal-owner.png"] };
} catch (error) {
  if (alicePage) await alicePage.screenshot({ path: path.join(output, "team-failure.png"), fullPage: true, mask: [alicePage.locator("#issued-invitation")] }).catch(() => {});
  let text = String(error.stack || error);
  for (const secret of secrets) text = text.replaceAll(secret, "[redacted]");
  throw new Error(text);
} finally { await browser.close(); }
fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + "\n");
console.log("Team account and shared conversation verification passed");
