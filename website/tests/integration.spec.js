/**
 * Playwright integration tests for DistLLM website.
 *
 * Tests navigation, interactive components, and responsive behavior.
 *
 * These tests target the current static homepage (website/index.html). That page
 * shows the engineering preview, configured worker ranges, setup steps and FAQ.
 */

import { test, expect } from '@playwright/test';

test.describe('Navigation', () => {
    test('should load homepage', async ({ page }) => {
        await page.goto('/');
        await expect(page).toHaveTitle(/DistLLM/);
    });

    test('should have working nav links', async ({ page }) => {
        await page.goto('/');
        // At mobile widths the primary nav collapses behind #menuBtn; open it
        // before asserting visibility so the check is viewport-agnostic.
        const menuBtn = page.locator('#menuBtn');
        if (await menuBtn.isVisible()) {
            await menuBtn.click();
        }
        const nav = page.locator('#mainNav');
        await expect(nav.locator('a[href="docs.html"]').first()).toBeVisible();
    });

    test('should have working GitHub link', async ({ page }) => {
        await page.goto('/');
        const menuBtn = page.locator('#menuBtn');
        if (await menuBtn.isVisible()) {
            await menuBtn.click();
        }
        // There are GitHub links in both the header actions and the nav; assert a
        // visible one exists rather than fixing on the first DOM match, whose
        // visibility differs between desktop and the collapsed mobile header.
        const githubLink = page.locator('a[href*="github.com"]:visible').first();
        await expect(githubLink).toBeVisible();
    });

    test('should navigate to docs', async ({ page }) => {
        await page.goto('/docs.html');
        await expect(page).toHaveTitle(/Documentation/);
    });

    test('should navigate to blog', async ({ page }) => {
        await page.goto('/blog.html');
        await expect(page).toHaveTitle(/Blog/);
    });

    test('should have a skip-to-content link', async ({ page }) => {
        await page.goto('/');
        const skip = page.locator('a.skip-link[href="#main"]');
        await expect(skip).toBeAttached();
        await expect(page.locator('#main')).toBeAttached();
    });
});

test.describe('Code Tabs', () => {
    test('should switch between install tabs', async ({ page }) => {
        await page.goto('/');
        const sourceTab = page.locator('#tab-source');
        const installTab = page.locator('#tab-install');
        await expect(sourceTab).toHaveAttribute('aria-selected', 'true');
        await expect(page.locator('#installCmd')).toContainText('--branch launch/readiness');
        await installTab.click();
        await expect(installTab).toHaveAttribute('aria-selected', 'true');
        await expect(sourceTab).toHaveAttribute('aria-selected', 'false');
        await expect(page.locator('#installCmd')).toContainText('python -m pip install');
        await installTab.press('ArrowRight');
        await expect(page.locator('#tab-verify')).toBeFocused();
        await expect(page.locator('#installCmd')).toHaveAttribute('aria-labelledby', 'tab-verify');
        await expect(page.locator('#installCmd')).toContainText('scripts/verify_launch.py --tls');
    });

    test('should have working copy button', async ({ page }) => {
        await page.goto('/');
        const copyBtn = page.locator('#copyBtn');
        await copyBtn.click();
        await expect(copyBtn).toHaveText('Copied');
    });
});

test.describe('FAQ', () => {
    test('FAQ items open on click', async ({ page }) => {
        await page.goto('/');
        // The FAQ is native <details>/<summary>: the first item starts closed and
        // opens when its summary is clicked. Assert the DOM `open` property, not
        // the attribute string — Firefox reflects a valueless boolean attribute
        // such that toHaveAttribute('open', '') is unreliable cross-browser.
        const firstItem = page.locator('#faq details').first();
        expect(await firstItem.evaluate((el) => el.open)).toBe(false);
        // Click the summary, then assert the toggled state through a poll: a
        // single synthesized click can race the native toggle on some engines.
        await firstItem.locator('summary').click();
        await expect.poll(() => firstItem.evaluate((el) => el.open)).toBe(true);
    });

    test('FAQ items are independent', async ({ page }) => {
        await page.goto('/');
        const items = page.locator('#faq details');
        await items.nth(0).locator('summary').click();
        expect(await items.nth(0).evaluate((el) => el.open)).toBe(true);
        // Native <details> do not auto-close each other.
        expect(await items.nth(1).evaluate((el) => el.open)).toBe(false);
    });
});

test.describe('Mobile Menu', () => {
    test.use({ viewport: { width: 375, height: 667 } });

    test('should toggle mobile menu', async ({ page }) => {
        await page.goto('/');
        const menuBtn = page.locator('#menuBtn');
        const navLinks = page.locator('#mainNav');
        await menuBtn.click();
        await expect(navLinks).toHaveClass(/open/);
        await expect(menuBtn).toHaveAttribute('aria-expanded', 'true');
    });
});

test.describe('Demo topology', () => {
    test('switches between the two verified checkpoint layouts', async ({ page }) => {
        await page.goto('/');
        const ranges = page.locator('#assignDevices .assign__dev-range');
        await expect(ranges).toHaveText(['layers 0–14', 'layers 15–29']);
        await expect(page.locator('#assignNote')).toContainText('12fd25f77366fa6b3b4b768ec3050bf629380bac');
        await page.locator('#assignModel').selectOption('8');
        await expect(ranges).toHaveText(['layers 0–3', 'layers 4–7']);
        await expect(page.locator('#assignMeta')).toHaveText('2 workers · 8 layers · 1 computer');
        await expect(page.locator('#assignNote')).toContainText('77f1b168e219585646439073245fe87e56b3023e');
        await expect(page.locator('#assignBar')).toHaveAccessibleName(/worker 0 layers 0–3, worker 1 layers 4–7/);
    });

    test('search metadata agrees with the visible FAQ', async ({ page }) => {
        await page.goto('/');
        const metadata = await page.locator('script[type="application/ld+json"]').evaluateAll(scripts =>
            scripts.map(script => JSON.parse(script.textContent)).find(item => item['@type'] === 'FAQPage'));
        const visible = await page.locator('#faq details').evaluateAll(items => items.map(item => ({
            question: item.querySelector('summary').textContent.trim(),
            answer: item.querySelector('p').textContent.trim(),
        })));
        expect(metadata.mainEntity.map(item => ({question: item.name, answer: item.acceptedAnswer.text}))).toEqual(visible);
    });
});

test.describe('Hero Section', () => {
    test('should show hero content', async ({ page }) => {
        await page.goto('/');
        const hero = page.locator('.hero');
        await expect(hero).toBeVisible();
        await expect(page.locator('.hero__heading')).toBeVisible();
    });

    test('should have working CTA buttons', async ({ page }) => {
        await page.goto('/');
        const cta = page.locator('a.btn--primary:visible').first();
        await expect(cta).toBeVisible();
        await expect(cta).toHaveAttribute('href', 'https://github.com/dev25bansal-ops/distributed-llm/blob/launch/readiness/docs/LAUNCH_DEMO.md');
    });});
