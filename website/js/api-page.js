import { buildRequestExample } from './playground-page.js';

const example = document.getElementById('apiRequestCode');
if (example) {
    example.textContent = buildRequestExample({
        model: 'HuggingFaceTB/SmolLM2-135M-Instruct',
        messages: [{ role: 'user', content: 'What is the capital of France? Answer in one sentence.' }],
        temperature: 0,
        max_tokens: 32,
        stream: false,
    });
}

for (const button of document.querySelectorAll('[data-copy-target]')) {
    button.addEventListener('click', async () => {
        const status = document.getElementById('copyStatus');
        const code = document.getElementById(button.dataset.copyTarget);
        try {
            await navigator.clipboard.writeText(code.textContent);
            button.textContent = 'Copied!';
            if (status) status.textContent = 'Request copied. Run it in Bash with your local credential.';
        } catch {
            if (status) status.textContent = 'Select and copy the request manually; clipboard access is unavailable.';
        }
    });
}
