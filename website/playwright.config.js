import { defineConfig, devices } from '@playwright/test';

const port = Number(process.env.WEBSITE_TEST_PORT || 3000);
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('WEBSITE_TEST_PORT must be an integer from 1 to 65535');
}
const baseURL = 'http://127.0.0.1:' + port;

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.js',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : 4,
  reporter: 'html',
  use: {
    baseURL,
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
    // clipboard-* permissions are Chromium-only; declaring them globally makes
    // every firefox/webkit test fail at newContext ("Unknown permission").
    // They are granted per-project below instead.
  },
  projects: [
    // All four projects are exercised in CI (ci.yml website-tests installs every
    // browser engine). Locally, run `npx playwright install firefox webkit`
    // first — a cache holding a different Playwright version's binaries makes
    // only chromium launchable, which is why the suite can look chromium-only.
    {
      name: 'chromium',
      use: { browserName: 'chromium', permissions: ['clipboard-read', 'clipboard-write'] },
    },
    {
      name: 'firefox',
      use: { browserName: 'firefox' },
    },
    {
      name: 'mobile-chrome',
      use: {
        browserName: 'chromium',
        ...devices['Pixel 5'],
        permissions: ['clipboard-read', 'clipboard-write'],
      },
    },
    {
      name: 'mobile-safari',
      use: {
        browserName: 'webkit',
        ...devices['iPhone 13'],
      },
    },
  ],
  webServer: {
    // The site is static: pages are served as-is, exactly as GitHub Pages
    // serves them from the website/ directory. This used to run `vite dev`,
    // which meant the tests exercised a transformed bundle rather than the
    // files that actually ship.
    command: 'node node_modules/serve/build/main.js . -l tcp://127.0.0.1:' + port + ' --no-clipboard',
    url: baseURL,
    // An existing service on the port may belong to another project.
    reuseExistingServer: false,
  },
});
