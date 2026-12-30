// Examples print the raw JSON or SSE response and read credentials at runtime.
export function buildRequestExample(payload, language = 'curl') {
    const body = JSON.stringify(payload, null, 2);
    if (language === 'python') {
        return `import json
import os
import sys
import urllib.request

payload = json.loads(` + JSON.stringify(body) + `)
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["DISTLLM_API_KEY"],
    },
)
with urllib.request.urlopen(request) as response:
    for line in response:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()`;
    }
    if (language === 'javascript') {
        return `// Run with Node.js 24. Prints raw JSON or SSE.
const apiKey = process.env.DISTLLM_API_KEY;
if (!apiKey) throw new Error("Set DISTLLM_API_KEY first");
const response = await fetch("http://127.0.0.1:8000/v1/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer " + apiKey,
  },
  body: JSON.stringify(` + body + `),
});
if (!response.ok) throw new Error("HTTP " + response.status + ": " + await response.text());
const decoder = new TextDecoder();
for await (const chunk of response.body) {
  process.stdout.write(decoder.decode(chunk, { stream: true }));
}
process.stdout.write(decoder.decode());`;
    }
    return 'curl --fail --no-buffer --silent --show-error http://127.0.0.1:8000/v1/chat/completions \\\n'
        + '  -H "Content-Type: application/json" \\\n'
        + '  -H "Authorization: Bearer $DISTLLM_API_KEY" \\\n'
        + "  --data-binary @- <<'DISTLLM_REQUEST_JSON'\n"
        + body + '\nDISTLLM_REQUEST_JSON';
}

export function initRequestBuilder(root = document) {
    const elements = Object.fromEntries(
        ['model', 'message', 'temperature', 'maxTokens', 'stream', 'codeOutput']
            .map(id => [id, root.getElementById(id)]),
    );
    if (Object.values(elements).some(element => !element)) return;
    let language = 'curl';
    const update = () => {
        const payload = {
            model: elements.model.value,
            messages: [{ role: 'user', content: elements.message.value }],
            temperature: Number(elements.temperature.value),
            max_tokens: Number(elements.maxTokens.value),
            stream: elements.stream.value === '1',
        };
        for (const [id, value] of Object.entries({
            tempVal: payload.temperature, tempDisplay: payload.temperature,
            maxTokensVal: payload.max_tokens, maxDisplay: payload.max_tokens,
            streamDisplay: payload.stream,
        })) {
            const label = root.getElementById(id);
            if (label) label.textContent = String(value);
        }
        elements.codeOutput.textContent = buildRequestExample(payload, language);
    };
    for (const tab of root.querySelectorAll('.code-tab')) {
        tab.setAttribute('aria-pressed', String(tab.dataset.lang === language));
        tab.addEventListener('click', () => {
            language = tab.dataset.lang;
            for (const button of root.querySelectorAll('.code-tab')) {
                button.classList.toggle('active', button === tab);
                button.setAttribute('aria-pressed', String(button === tab));
            }
            update();
        });
    }
    for (const id of ['model', 'message', 'temperature', 'maxTokens', 'stream']) {
        elements[id].addEventListener('input', update);
    }
    update();
}

if (typeof document !== 'undefined') initRequestBuilder();
