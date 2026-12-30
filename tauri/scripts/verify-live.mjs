// Called by scripts/verify_launch_ui.py; credentials stay in the child environment.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { createHash, X509Certificate } from "node:crypto";

const frontend = process.env.DISTLLM_UI_FRONTEND_DIR;
const require = createRequire(path.join(frontend, "package.json"));
const { chromium, expect } = require("@playwright/test");
const output = process.env.DISTLLM_UI_OUTPUT;
const key = process.env.DISTLLM_UI_API_KEY;
const model = process.env.DISTLLM_UI_MODEL;
const revision = process.env.DISTLLM_UI_REVISION;
const prompt = process.env.DISTLLM_UI_PROMPT;
const maxTokens = Number(process.env.DISTLLM_UI_MAX_TOKENS);
const layers = Number(process.env.DISTLLM_UI_LAYERS || "8");
const uiUrl = process.env.DISTLLM_UI_URL || "http://127.0.0.1:1420";
const apiUrl = new URL(uiUrl).origin;
const builtUi = process.env.DISTLLM_UI_SERVING === "api";
const recordVideo = process.env.DISTLLM_UI_RECORD_VIDEO === "1";
const testServerCert = process.env.DISTLLM_UI_TEST_SERVER_CERT;
const browserArgs = [];
if (testServerCert) {
  assert.equal(new URL(uiUrl).hostname, "127.0.0.1", "Ephemeral certificate exception requires loopback");
  assert.equal(new URL(uiUrl).protocol, "https:");
  const certificate = new X509Certificate(fs.readFileSync(testServerCert));
  const spki = createHash("sha256").update(certificate.publicKey.export({ type: "spki", format: "der" })).digest("base64");
  // Chromium has no per-context CA option. Scope this test-only exception
  // to the generated server key; never disable certificate errors globally.
  browserArgs.push(`--ignore-certificate-errors-spki-list=${spki}`);
}
assert(key, "UI test credential is required");
const secrets = new Set([key]);
const phases = [];
function mark(phase) {
  const entry = { phase, at: new Date().toISOString() };
  phases.push(entry);
  fs.writeSync(1, JSON.stringify(entry) + String.fromCharCode(10));
}
mark("launching browser");
const browser = await chromium.launch({
  headless: true,
  args: browserArgs,
  ...(process.env.DISTLLM_UI_BROWSER_CHANNEL ? { channel: process.env.DISTLLM_UI_BROWSER_CHANNEL } : {}),
});
let page;
let report;
try {
  mark("browser started");
  const context = await browser.newContext({
    viewport: { width: 1440, height: 960 },
    ...(recordVideo ? { recordVideo: { dir: path.join(output, "recording"), size: { width: 1440, height: 960 } } } : {}),
  });
  // Bypass the desktop tour, but start with no saved endpoint or credential.
  await context.addInitScript(() => {
    localStorage.setItem("distllm_onboarded", "true");
  });
  page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const missingKeyResponse = page.waitForResponse(r => r.url().endsWith("/v1/models") && r.request().method() === "GET");
  await page.goto(uiUrl, { waitUntil: "networkidle" });
  if (builtUi) {
    assert.equal(await page.locator('script[src*="@vite/client"]').count(), 0);
    const scripts = await page.locator("script[src]").evaluateAll(scripts => scripts.map(s => s.src));
    assert(scripts.length > 0 && scripts.every(src => src.startsWith(`${apiUrl}/app/assets/`)), "Built assets must load from the API's /app/assets/ path");
  }
  assert.equal((await missingKeyResponse).status(), 401, "Fresh browser must require a credential");
  if (process.env.DISTLLM_UI_DEMO === "1") {
    await expect(page.locator(".nav-item")).toHaveCount(3);
    await expect(page.getByText("Connect to your demo", { exact: true })).toBeVisible();
    await expect(page.getByPlaceholder("Type a message...")).toBeDisabled();
    if (recordVideo) await page.waitForTimeout(1500);
    await page.getByRole("button", { name: "Open connection settings", exact: true }).click();
    for (const title of ["Cluster", "Downloads", "Notifications", "Software Updates"]) {
      await expect(page.getByRole("heading", { name: title, exact: true })).toHaveCount(0);
    }
  } else {
    await page.getByRole("button", { name: "Settings", exact: true }).click();
  }
  const credentialInput = page.getByLabel("API Key", { exact: true });
  await expect(credentialInput).toHaveAttribute("type", "password");
  await credentialInput.fill("distllm-ui-invalid-key");
  const wrongKeyResponse = page.waitForResponse(r => r.url().endsWith("/v1/models") && r.request().method() === "GET");
  await page.getByRole("button", { name: "Save Settings", exact: true }).click();
  assert.equal((await wrongKeyResponse).status(), 401, "Invalid credential must be rejected");
  await expect(page.getByText("Could not connect. Check the API endpoint and key, then save again.", { exact: true })).toBeVisible();
  if (recordVideo) await page.waitForTimeout(1500);
  await page.getByRole("button", { name: "Cluster", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Cluster Running", exact: true })).toHaveCount(0);
  await expect(page.locator(".worker-row")).toHaveCount(0);
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await credentialInput.fill(key);
  await page.getByRole("button", { name: "Save Settings", exact: true }).click();
  await expect(page.getByText("Connected to coordinator", { exact: true })).toBeVisible({ timeout: 10000 });
  // Reload proves settings persist without an injected credential or endpoint.
  await page.reload({ waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByRole("button", { name: "Load key list", exact: true }).click();
  await expect(page.getByRole("button", { name: "Refresh key list", exact: true })).toBeVisible();
  await page.getByLabel("Key label", { exact: true }).fill("browser-delegated");
  await page.getByLabel("Permission", { exact: true }).selectOption("inference-only");
  await page.getByLabel("Expires after", { exact: true }).selectOption("7");
  const createdResponse = page.waitForResponse(r => r.url().endsWith("/v1/api-keys") && r.request().method() === "POST");
  await page.getByRole("button", { name: "Create API key", exact: true }).click();
  const createdHttp = await createdResponse;
  assert.equal(createdHttp.status(), 201);
  const issued = await createdHttp.json();
  secrets.add(issued.key);
  assert.equal(issued.role, "inference-only");
  assert.equal(issued.persistent, true);
  assert(Date.parse(issued.expires_at) > Date.now() + 6 * 86400000);
  const generated = page.getByLabel("Generated key", { exact: true });
  await expect(generated).toHaveAttribute("type", "password");
  assert.equal(await generated.inputValue(), issued.key);
  assert.equal(await page.evaluate(secret => JSON.stringify(localStorage).includes(secret) || JSON.stringify(sessionStorage).includes(secret), issued.key), false);
  // A recorded walkthrough must never contain the raw generated credential.
  if (!recordVideo) {
    await page.getByRole("button", { name: "Reveal key", exact: true }).click();
    await expect(generated).toHaveAttribute("type", "text");
    await page.getByRole("button", { name: "Hide key", exact: true }).click();
  }
  await page.getByRole("button", { name: "Dismiss key", exact: true }).click();
  await expect(generated).toHaveCount(0);
  const restrictedList = await context.request.get(`${apiUrl}/v1/api-keys`, { headers: { Authorization: `Bearer ${issued.key}` } });
  assert.equal(restrictedList.status(), 403);
  await expect(page.getByRole("button", { name: "Revoke browser-delegated", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Revoke browser-delegated", exact: true }).scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(output, "api-access.png"), fullPage: true });
  await page.getByLabel("Key label", { exact: true }).fill("browser-one-time");
  const oneTimeResponse = page.waitForResponse(r => r.url().endsWith("/v1/api-keys") && r.request().method() === "POST");
  await page.getByRole("button", { name: "Create API key", exact: true }).click();
  const oneTimeHttp = await oneTimeResponse;
  assert.equal(oneTimeHttp.status(), 201);
  const oneTime = await oneTimeHttp.json();
  secrets.add(oneTime.key);
  await expect(generated).toBeVisible();
  await page.getByRole("button", { name: "Cluster", exact: true }).click();
  await expect(page.locator(".worker-row")).toHaveCount(2, { timeout: 10000 });
  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.getByTitle("Settings", { exact: true }).click();
  await page.getByLabel("System Prompt", { exact: true }).fill("");
  await page.locator("#max-tokens").fill(String(maxTokens));
  await page.locator("#temp").fill("0");
  await page.getByTitle("Settings", { exact: true }).click();
  await page.getByPlaceholder("Type a message...").fill(prompt);
  const responsePromise = page.waitForResponse(r => r.url().endsWith("/v1/chat/completions") && r.request().method() === "POST");
  await page.getByTitle("Send message", { exact: true }).click();
  const response = await responsePromise;
  assert.equal(response.status(), 200, "UI generation must return HTTP 200");
  assert.equal(response.headers()["content-type"].split(";")[0], "text/event-stream");
  if (builtUi) assert.equal((await response.request().allHeaders()).origin, apiUrl, "Same-origin browser requests retain Origin");
  const payload = response.request().postDataJSON();
  assert.equal(payload.temperature, 0);
  assert.equal(payload.max_tokens, maxTokens);
  assert.equal(payload.model, model);
  assert.deepEqual(payload.messages, [{ role: "user", content: prompt }]);
  await page.getByTitle("Send message", { exact: true }).waitFor({ timeout: 90000 });
  const answer = await page.locator(".message.assistant .msg-text").last().textContent();
  assert(answer.trim(), "UI generation must produce visible text");
  const defaultScenario = model === "roneneldan/TinyStories-1M"
    && revision === "77f1b168e219585646439073245fe87e56b3023e"
    && prompt === "Once upon a time" && maxTokens === 16;
  const expectedText = process.env.DISTLLM_UI_EXPECTED_TEXT
    || (defaultScenario ? ", there was a little girl named Lily. She loved to play outside and explore" : "");
  if (expectedText) assert.equal(answer, expectedText);
  const baseline = await context.request.post(`${apiUrl}/v1/chat/completions`, {
    data: { ...payload, stream: false }, headers: { Authorization: `Bearer ${issued.key}` },
  });
  assert.equal(baseline.status(), 200);
  assert.equal(answer, (await baseline.json()).choices[0].message.content);
  await page.screenshot({ path: path.join(output, "chat.png"), fullPage: true });
  if (recordVideo) await page.waitForTimeout(3000);
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await expect(page.getByLabel("Generated key", { exact: true })).toHaveCount(0);
  const clearedSecretKey = await context.request.delete(`${apiUrl}/v1/api-keys/${oneTime.id}`, { headers: { Authorization: `Bearer ${key}` } });
  assert.equal(clearedSecretKey.status(), 200);
  await page.getByRole("button", { name: "Load key list", exact: true }).click();
  const revoke = page.getByRole("button", { name: "Revoke browser-delegated", exact: true });
  await expect(revoke).toBeVisible();
  await revoke.click();
  const stillActive = await context.request.get(`${apiUrl}/v1/models`, { headers: { Authorization: `Bearer ${issued.key}` } });
  assert.equal(stillActive.status(), 200, "Opening confirmation must not revoke a credential");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await revoke.click();
  const revokedResponse = page.waitForResponse(r => r.url().endsWith(`/v1/api-keys/${issued.id}`) && r.request().method() === "DELETE");
  await page.getByRole("button", { name: "Confirm revocation", exact: true }).click();
  assert.equal((await revokedResponse).status(), 200);
  await expect(revoke).toHaveCount(0);
  const deniedInference = await context.request.post(`${apiUrl}/v1/chat/completions`, {
    data: { ...payload, stream: false }, headers: { Authorization: `Bearer ${issued.key}` },
  });
  assert.equal(deniedInference.status(), 401);
  assert.equal(await page.evaluate(secret => JSON.stringify(localStorage).includes(secret) || JSON.stringify(sessionStorage).includes(secret), issued.key), false);
  await page.getByRole("button", { name: "Cluster", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Cluster", exact: true })).toBeVisible();
  await expect(page.locator(".info-value")).toHaveText("2");
  await expect(page.locator(".worker-row")).toHaveCount(2);
  const expectedRanges = [`0-${Math.floor(layers / 2) - 1}`, `${Math.floor(layers / 2)}-${layers - 1}`];
  await expect(page.locator(".worker-layers")).toHaveText(expectedRanges);
  await page.screenshot({ path: path.join(output, "cluster.png"), fullPage: true });
  if (recordVideo) await page.waitForTimeout(3000);
  assert.deepEqual(errors, [], "Browser must not have unhandled runtime errors");
  mark("browser assertions passed");
  if (recordVideo) {
    const recording = page.video();
    // Closing the recorded page finalizes its video. Leave the context's
    // request client for the single browser teardown below.
    mark("closing recorded page");
    await page.close();
    mark("saving recording");
    await recording.saveAs(path.join(output, "demo.webm"));
    mark("deleting temporary recording");
    await recording.delete();
    mark("recording finalized");
  }
  report = {
    passed: true, created_at: new Date().toISOString(), errors, browser: browser.version(),
    model, revision, prompt, max_tokens: maxTokens,
    completion: answer, worker_layers: expectedRanges, demo_layout: process.env.DISTLLM_UI_DEMO === "1",
    scope: builtUi
      ? "Built Svelte UI served by the Python API with two real CPU workers on one host"
      : "Svelte UI in Vite browser mode with two real CPU workers on one host",
    ui_serving: builtUi ? "api" : "vite",
    verification_phases: phases,
    ...(testServerCert ? { browser_tls: "Ephemeral server SPKI exception scoped to this browser; strict CA and hostname verification checked separately by the Python runner" } : {}),
    ...(recordVideo ? { recording: "demo.webm" } : {}),
    checks: [...(process.env.DISTLLM_UI_BUILD_VERIFIED === "1" ? ["production UI build"] : []),
      ...(builtUi ? ["built assets served from the API without Vite", "same-origin browser POST accepted with Origin header"] : []),
      "fresh browser requires API key", "invalid key rejected without displaying a running cluster",
      "API key entered through Settings", "credential correction reconnects immediately",
      "saved credential survives page reload", "real model resolution",
      "admin creates expiring inference key through Settings", "generated key is masked and dismissed",
      ...(!recordVideo ? ["key reveal/hide controls"] : []),
      "newly issued key absent from browser storage", "issued key cannot manage credentials",
      "leaving Settings clears the generated secret",
      "issued key executes matching real inference", "revocation requires confirmation and can be canceled",
      "revoked key cannot invoke inference",
      "zero temperature preserved", "empty system prompt omitted", "real SSE completion",
      "greedy UI/HTTP equality", "two workers and their layer ranges displayed", "no unhandled browser errors"],
  };
} catch (error) {
  if (page) await page.screenshot({ path: path.join(output, "failure.png"), fullPage: true, mask: [page.locator("#created-key")] }).catch(() => {});
  // Playwright can include fill arguments in its errors; never emit the key.
  let failure = String(error.stack || error);
  for (const secret of secrets) failure = failure.replaceAll(secret, "[redacted]");
  throw new Error(failure);
} finally {
  mark("closing browser");
  await browser.close();
  mark("browser closed");
}
// A success report must include successful browser shutdown.
fs.writeFileSync(path.join(output, "report.json"), JSON.stringify(report, null, 2) + String.fromCharCode(10));
console.log("Real-model UI streaming verification passed");
