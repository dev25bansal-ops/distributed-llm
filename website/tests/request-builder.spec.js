import { test, expect } from '@playwright/test';

test('request builder preserves streaming state, zero values and message text', async ({ page }) => {
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('/playground.html');
    await expect(page.locator('#codeOutput')).toContainText('DISTLLM_REQUEST_JSON');
    await expect(page.locator('#streamDisplay')).toHaveText('true');
    await page.locator('#stream').focus();
    await page.keyboard.press('Home');
    await expect(page.locator('#streamDisplay')).toHaveText('false');
    const message = String.fromCharCode(39, 34, 92, 10, 38634) + '<img src=x onerror=alert(1)>';
    await page.locator('#message').fill(message);
    await page.getByRole('button', { name: 'JavaScript', exact: true }).click();
    const code = await page.locator('#codeOutput').textContent();
    const start = code.indexOf('body: JSON.stringify(') + 'body: JSON.stringify('.length;
    const payload = JSON.parse(code.slice(start, code.lastIndexOf('),')));
    expect(payload).toEqual({
        model: 'HuggingFaceTB/SmolLM2-135M-Instruct',
        messages: [{ role: 'user', content: message }],
        temperature: 0, max_tokens: 32, stream: false,
    });
    await expect(page.locator('#codeOutput img')).toHaveCount(0);
    await page.getByRole('button', { name: 'Python', exact: true }).click();
    await expect(page.locator('#codeOutput')).toContainText('json.loads(');
    await expect(page.locator('#codeOutput')).toContainText('sys.stdout.buffer.write');
    await expect(page.getByRole('button', { name: 'Python', exact: true })).toHaveAttribute('aria-pressed', 'true');
    expect(errors).toEqual([]);
});

test('request builder fits its viewport and keeps the generated code scrollable', async ({ page }, testInfo) => {
    await page.goto('/playground.html');
    await expect(page.locator('#codeOutput')).toContainText('curl --fail');
    const widths = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    expect(widths[0]).toBeLessThanOrEqual(widths[1]);
    await expect(page.locator('#responseArea')).toContainText('Start the local demo first');
    const code = page.getByRole('region', { name: 'Generated request example' });
    await code.focus();
    await page.keyboard.press('PageDown');
    await expect.poll(() => code.evaluate(element => element.scrollTop)).toBeGreaterThan(0);
    await code.evaluate(element => { element.scrollTop = 0; element.blur(); });
    await page.evaluate(() => scrollTo(0, 0));
    await page.screenshot({ path: testInfo.outputPath('request-builder.png'), fullPage: true });
});
