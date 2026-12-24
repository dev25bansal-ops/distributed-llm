// Pipeline animation
        document.getElementById('pipelinePlay')?.addEventListener('click', async () => {
            const tokens = ['token1', 'token2', 'token3', 'token4'];
            for (let i = 0; i < tokens.length; i++) {
                const el = document.getElementById(tokens[i]);
                if (el) {
                    el.textContent = '●';
                    el.style.opacity = '1';
                    await new Promise(r => setTimeout(r, 800));
                    if (i < tokens.length - 1) {
                        el.style.opacity = '0.3';
                    }
                }
            }
            // Reset after animation
            setTimeout(() => {
                tokens.forEach(id => {
                    const el = document.getElementById(id);
                    if (el) {
                        el.textContent = id === 'token1' ? 'Token' : '';
                        el.style.opacity = id === 'token1' ? '1' : '0';
                    }
                });
            }, 2000);
        });

        // Copy buttons (terminal snippets)
        document.querySelectorAll('.terminal-copy').forEach(btn => {
            btn.addEventListener('click', () => {
                navigator.clipboard.writeText(btn.dataset.copy).then(() => {
                    const original = btn.textContent;
                    btn.textContent = 'Copied!';
                    setTimeout(() => { btn.textContent = original; }, 2000);
                });
            });
        });
