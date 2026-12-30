import { beforeEach, describe, expect, it, vi } from 'vitest';
import { buildRequestExample, initRequestBuilder } from '../js/playground-page.js';

describe('request builder', () => {
    beforeEach(() => {
        document.body.innerHTML = `
            <select id="model"><option>demo-model</option></select>
            <textarea id="message">Hello</textarea>
            <input id="temperature" value="0">
            <input id="maxTokens" value="32">
            <input id="stream" type="range" min="0" max="1" value="1">
            <span id="streamDisplay"></span>
            <button class="code-tab" data-lang="curl"></button>
            <button class="code-tab" data-lang="javascript"></button>
            <button class="code-tab" data-lang="python"></button>
            <pre id="codeOutput"></pre>`;
        initRequestBuilder();
    });

    it('updates every control with the actual range input and missing optional labels', () => {
        const errors = [];
        const listener = event => errors.push(event.error);
        window.addEventListener('error', listener);
        try {
            for (const id of ['message', 'temperature', 'maxTokens', 'stream', 'model']) {
                document.getElementById(id).dispatchEvent(new Event('input'));
            }
            expect(errors).toEqual([]);
            expect(document.getElementById('streamDisplay').textContent).toBe('true');
            document.getElementById('stream').value = '0';
            document.getElementById('stream').dispatchEvent(new Event('input'));
            expect(document.getElementById('streamDisplay').textContent).toBe('false');
            expect(document.getElementById('codeOutput').textContent).toContain('"stream": false');
        } finally {
            window.removeEventListener('error', listener);
        }
    });

    it('renders message text safely and updates the active language', () => {
        const message = document.getElementById('message');
        message.value = '<img src=x onerror="throw Error()">';
        message.dispatchEvent(new Event('input'));
        document.querySelector('[data-lang="python"]').click();
        expect(document.getElementById('codeOutput').textContent).toContain('<img');
        expect(document.querySelectorAll('#codeOutput img')).toHaveLength(0);
        expect(document.querySelector('[data-lang="python"]').getAttribute('aria-pressed')).toBe('true');
        expect(document.querySelector('[data-lang="curl"]').getAttribute('aria-pressed')).toBe('false');
    });

    for (const stream of [false, true]) {
        it(`executes the generated JavaScript with stream=${stream} and complex text`, async () => {
            const payload = {
                model: 'demo-model', messages: [{ role: 'user', content: String.fromCharCode(39, 34, 92, 10, 38634) }],
                temperature: 0, max_tokens: 32, stream,
            };
            const output = [];
            const fetch = vi.fn(async (_url, options) => {
                expect(JSON.parse(options.body)).toEqual(payload);
                expect(options.headers.Authorization).toBe('Bearer test-only');
                return { ok: true, body: [new Uint8Array([65]), new Uint8Array([66, 233, 155]), new Uint8Array([170])] };
            });
            const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
            const execute = new AsyncFunction('fetch', 'process', 'TextDecoder', buildRequestExample(payload, 'javascript'));
            const { TextDecoder } = await import('node:util');
            await execute(fetch, { env: { DISTLLM_API_KEY: 'test-only' }, stdout: { write: chunk => output.push(chunk) } }, TextDecoder);
            expect(fetch).toHaveBeenCalledOnce();
            expect(output.join('')).toBe('AB雪');
        });
    }

    it('fails clearly for a refused generated request', async () => {
        const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
        const execute = new AsyncFunction('fetch', 'process', buildRequestExample({ stream: false }, 'javascript'));
        await expect(execute(async () => ({ ok: false, status: 403, text: async () => 'refused' }), { env: { DISTLLM_API_KEY: 'test-only' } })).rejects.toThrow('HTTP 403: refused');
    });
});
