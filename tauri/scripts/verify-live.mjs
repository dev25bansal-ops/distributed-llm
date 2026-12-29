// Called by scripts/verify_launch_ui.py; credentials stay in the child environment.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const frontend = process.env.DISTLLM_UI_FRONTEND_DIR;
const require = createRequire(path.join(frontend, "package.json"));
const { chromium, expect } = require("@playwright/test");
const output = process.env.DISTLLM_UI_OUTPUT;
const key = process.env.DISTLLM_UI_API_KEY;
assert(key, "UI test credential is required");
const browser = await chromium.launch({
  headless: true,
  ...(process.env.DISTLLM_UI_BROWSER_CHANNEL ? { channel: process.env.DISTLLM_UI_BROWSER_CHANNEL } : {}),
});
let page;
try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  await context.addInitScript(({ key }) => {
    localStorage.setItem("distllm_onboarded", "true");
    localStorage.setItem("distllm_settings", JSON.stringify({ apiKey: key, apiEndpoint: "" }));
  }, { key });
  page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("http://127.0.0.1:1420", { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Chat", exact: true }).click();
  await page.getByTitle("Settings", { exact: true }).click();
  await page.getByLabel("System Prompt", { exact: true }).fill("");
  await page.locator("#max-tokens").fill("16");
  await page.locator("#temp").fill("0");
  await page.getByTitle("Settings", { exact: true }).click();
  await page.getByPlaceholder("Type a message...").fill("Once upon a time");
  const responsePromise = page.waitForResponse(r => r.url().endsWith("/v1/chat/completions") && r.request().method() === "POST");
  await page.getByTitle("Send message", { exact: true }).click();
  const response = await responsePromise;
  assert.equal(response.status(), 200, "UI generation must return HTTP 200");
  assert.equal(response.headers()["content-type"].split(";")[0], "text/event-stream");
  const payload = response.request().postDataJSON();
  assert.equal(payload.temperature, 0);
  assert.equal(payload.max_tokens, 16);
  assert.deepEqual(payload.messages, [{ role: "user", content: "Once upon a time" }]);
  await page.getByTitle("Send message", { exact: true }).waitFor({ timeout: 90000 });
  const answer = await page.locator(".message.assistant .msg-text").last().textContent();
  assert.equal(answer, ", there was a little girl named Lily. She loved to play outside and explore");
  const baseline = await context.request.post("http://127.0.0.1:1420/v1/chat/completions", {
    data: { ...payload, stream: false }, headers: { Authorization: `Bearer ${key}` },
  });
  assert.equal(baseline.status(), 200);
  assert.equal(answer, (await baseline.json()).choices[0].message.content);
  await page.screenshot({ path: path.join(output, "chat.png"), fullPage: true });
  await page.getByRole("button", { name: "Cluster", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Cluster", exact: true })).toBeVisible();
  await expect(page.locator(".info-value")).toHaveText("2");
  await page.screenshot({ path: path.join(output, "cluster.png"), fullPage: true });
  assert.deepEqual(errors, [], "Browser must not have unhandled runtime errors");
  fs.writeFileSync(path.join(output, "report.json"), JSON.stringify({
    passed: true, created_at: new Date().toISOString(), errors, browser: browser.version(),
    model: "roneneldan/TinyStories-1M", revision: "77f1b168e219585646439073245fe87e56b3023e",
    completion: answer, scope: "Svelte UI in Vite browser mode with two real CPU workers on one host",
    checks: ["production UI build", "configured API key", "real model resolution",
      "zero temperature preserved", "empty system prompt omitted", "real SSE completion",
      "greedy UI/HTTP equality", "two workers displayed", "no unhandled browser errors"],
  }, null, 2) + "\n");
  console.log("Real-model UI streaming verification passed");
} catch (error) {
  if (page) await page.screenshot({ path: path.join(output, "failure.png"), fullPage: true }).catch(() => {});
  throw error;
} finally {
  await browser.close();
}
