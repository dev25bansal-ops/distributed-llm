import { test, expect } from '@playwright/test';
import { buildRequestExample } from '../js/playground-page.js';

const payload = {
    model: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    messages: [{ role: 'user', content: 'What is the capital of France? Answer in one sentence.' }],
    temperature: 0, max_tokens: 32, stream: false,
};

test.beforeEach(async ({ page, baseURL }) => {
    await page.route('**/*', route => {
        if (new URL(route.request().url()).origin === new URL(baseURL).origin) return route.continue();
        return route.fulfill({ status: 200, body: '' });
    });
});

for (const name of ['api', 'learn']) {
    test(name + ' preview has working local links and fits the viewport', async ({ page, request, baseURL }, testInfo) => {
        const errors = [];
        const failedResources = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('response', response => {
            if (response.url().startsWith(baseURL) && response.status() >= 400) failedResources.push(response.url());
        });
        await page.goto('/' + name + '.html');
        await expect(page.locator('h1')).toBeVisible();
        await expect(page.locator('main')).toContainText('launch/readiness');
        const links = await page.locator('a[href]').evaluateAll(elements => [...new Set(elements.map(el => el.href))]);
        for (const link of links) {
            const url = new URL(link);
            if (url.origin !== new URL(baseURL).origin) continue;
            const response = await request.get(url.pathname);
            expect(response.ok(), link).toBe(true);
            if (url.hash) expect(await response.text(), link).toContain('id="' + url.hash.slice(1) + '"');
        }
        const widths = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
        expect(widths[0]).toBeLessThanOrEqual(widths[1]);
        const heading = await page.locator('h1').boundingBox();
        const nav = await page.locator('body > nav').boundingBox();
        expect(heading.y).toBeGreaterThanOrEqual(nav.y + nav.height);
        const cta = await page.locator('.nav-cta').boundingBox();
        expect(cta.y).toBeGreaterThanOrEqual(nav.y);
        expect(cta.y + cta.height).toBeLessThanOrEqual(nav.y + nav.height);
        if (name === 'api') {
            await expect(page.locator('#apiRequestCode')).toHaveText(buildRequestExample(payload));
            await expect(page.getByRole('link', { name: 'Open request builder', exact: true })).toHaveAttribute('href', 'playground.html');
            await expect(page.locator('#playgroundSend')).toHaveCount(0);
            await page.getByRole('region', { name: 'Chat request parameters' }).focus();
            await expect(page.getByRole('region', { name: 'Chat request parameters' })).toBeFocused();
        } else {
            await expect(page.getByRole('list', { name: 'Verified request path' }).locator('li')).toHaveCount(5);
            await expect(page.locator('main')).toContainText('Layers', { ignoreCase: true });
            await expect(page.locator('main')).toContainText('Ctrl+C');
            await expect(page.locator('.video-play, .terminal-output')).toHaveCount(0);
        }
        expect(errors).toEqual([]);
        expect(failedResources).toEqual([]);
        await page.evaluate(() => { document.activeElement.blur(); scrollTo(0, 0); });
        await page.screenshot({ path: testInfo.outputPath(name + '-reference.png'), fullPage: true });
    });
}

test('API reference copies the shared authenticated example', async ({ page }) => {
    await page.addInitScript(() => {
        Object.defineProperty(navigator, 'clipboard', { value: { writeText: async text => { window.copiedRequest = text; } } });
    });
    await page.goto('/api.html');
    await page.getByRole('button', { name: 'Copy chat request' }).click();
    await expect(page.getByRole('status')).toContainText('Request copied');
    expect(await page.evaluate(() => window.copiedRequest)).toBe(buildRequestExample(payload));
    await page.getByRole('link', { name: 'Open request builder', exact: true }).click();
    await expect(page).toHaveURL(/\/playground(?:\.html)?$/);
    await expect(page.locator('#codeOutput')).toContainText('DISTLLM_API_KEY');
});

test('API reference explains clipboard refusal without an unhandled error', async ({ page }) => {
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(() => {
        Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => { throw new Error('Denied'); } } });
    });
    await page.goto('/api.html');
    await page.getByRole('button', { name: 'Copy chat request' }).click();
    await expect(page.getByRole('status')).toContainText('copy the request manually');
    expect(errors).toEqual([]);
});
