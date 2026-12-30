// Execute all generated examples against an owned HTTP fixture, without a model.
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { buildRequestExample } from '../js/playground-page.js';

const run = promisify(execFile);
const directory = await mkdtemp(join(tmpdir(), 'distllm-request-examples-'));
const checks = [];
const fixtureErrors = [];
let expected;
let responseText;
let received = 0;
const server = createServer(async (request, response) => {
    try {
        assert.equal(request.method, 'POST');
        assert.equal(request.url, '/v1/chat/completions');
        assert.equal(request.headers.authorization, 'Bearer test-only');
        let body = '';
        for await (const chunk of request) body += chunk;
        assert.deepEqual(JSON.parse(body), expected);
        received++;
        response.writeHead(200, { 'Content-Type': expected.stream ? 'text/event-stream' : 'application/json' });
        const bytes = Buffer.from(responseText);
        for (let index = 0; index < bytes.length; index++) response.write(bytes.subarray(index, index + 1));
        response.end();
    } catch (error) {
        fixtureErrors.push(String(error));
        response.writeHead(400);
        response.end(String(error));
    }
});

try {
    await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(0, '127.0.0.1', resolve);
    });
    const base = 'http://127.0.0.1:' + server.address().port;
    for (const stream of [false, true]) {
        expected = {
            model: 'demo-model',
            messages: [{ role: 'user', content: String.fromCharCode(39, 34, 92, 10, 38634) + ' $(printf changed)' }],
            temperature: 0, max_tokens: 32, stream,
        };
        responseText = stream
            ? ['data: {"content":"雪"}', '', 'data: [DONE]', '', ''].join(String.fromCharCode(10))
            : '{"content":"雪"}';
        for (const language of ['curl', 'python', 'javascript']) {
            const extension = { curl: 'sh', python: 'py', javascript: 'mjs' }[language];
            const path = join(directory, language + '-' + stream + '.' + extension);
            await writeFile(path, buildRequestExample(expected, language).replaceAll('http://127.0.0.1:8000', base));
            const executable = {
                curl: process.env.REQUEST_EXAMPLE_BASH || (process.platform === 'win32' ? 'C:/Program Files/Git/bin/bash.exe' : 'bash'),
                python: process.env.REQUEST_EXAMPLE_PYTHON || (process.platform === 'win32' ? 'python' : 'python3'),
                javascript: process.execPath,
            }[language];
            const { stdout, stderr } = await run(executable, [path], {
                env: { ...process.env, DISTLLM_API_KEY: 'test-only' }, timeout: 10000, windowsHide: true,
            });
            assert.equal(stdout, responseText, language + ': response mismatch');
            assert.equal(stderr, '', language + ': stderr');
            checks.push({ language, stream, passed: true });
        }
    }
    assert.deepEqual(fixtureErrors, []);
    assert.equal(received, 6);
} finally {
    const closed = new Promise(resolve => server.close(resolve));
    server.closeAllConnections();
    await closed;
    await rm(directory, { recursive: true, force: true });
}
console.log(JSON.stringify({ passed: true, scope: 'Generated code against an authenticated loopback HTTP fixture; no model inference', checks, received }));
