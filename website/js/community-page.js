// Load contributors from GitHub API
        async function loadContributors() {
            const grid = document.getElementById('contributorsGrid');
            try {
                const response = await fetch('https://api.github.com/repos/dev25bansal-ops/distributed-llm/contributors?per_page=30');
                if (!response.ok) throw new Error('API error');
                const contributors = await response.json();

                grid.innerHTML = contributors.map((c, i) => `
                    <a href="${c.html_url}" target="_blank" rel="noopener noreferrer" class="contributor-card" title="${c.login}">
                        <img src="${c.avatar_url}" alt="${c.login}" loading="lazy" width="48" height="48">
                        <span class="contributor-name">${c.login}</span>
                        <span class="contributor-commits">${c.contributions} commits</span>
                    </a>
                `).join('');
            } catch (e) {
                grid.innerHTML = '<p style="color: var(--dim);">Unable to load contributors. <a href="https://github.com/dev25bansal-ops/distributed-llm/graphs/contributors" style="color: var(--green);">View on GitHub</a></p>';
            }
        }

        // Initialize
        loadContributors();
