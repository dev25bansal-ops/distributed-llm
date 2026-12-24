// Network status detection
        const statusEl = document.getElementById('networkStatus');
        const statusText = document.getElementById('statusText');
        const connectionStatus = document.getElementById('connectionStatus');

        function updateNetworkStatus() {
            if (navigator.onLine) {
                statusEl.className = 'network-status online';
                statusText.textContent = 'Online';
                connectionStatus.textContent = 'Connected — redirecting...';
                setTimeout(() => window.location.href = '/', 1000);
            } else {
                statusEl.className = 'network-status offline';
                statusText.textContent = 'Offline';
                connectionStatus.textContent = 'No internet connection';
            }
        }

        window.addEventListener('online', updateNetworkStatus);
        window.addEventListener('offline', updateNetworkStatus);
        updateNetworkStatus();

        // Populate cached pages
        async function loadCachedPages() {
            const container = document.getElementById('cachedPages');
            try {
                const cache = await caches.open('distllm-v0.6.2.2');
                const requests = await cache.keys();
                const pages = requests
                    .filter(r => r.url.endsWith('.html') || r.url.endsWith('/'))
                    .map(r => {
                        const url = new URL(r.url);
                        const path = url.pathname;
                        const name = path === '/' ? 'Home' : path.replace('.html', '').replace('/', '').replace(/-/g, ' ');
                        return { path, name: name.charAt(0).toUpperCase() + name.slice(1) };
                    });

                if (pages.length === 0) {
                    container.innerHTML = '<p style="color: var(--text-secondary); font-size: 13px;">No cached pages available</p>';
                    return;
                }

                container.innerHTML = pages.map(page => `
                    <a href="${page.path}" class="page-link">
                        <span class="page-name">${page.name}</span>
                        <span class="page-desc">Available offline</span>
                    </a>
                `).join('');
            } catch (e) {
                container.innerHTML = '<p style="color: var(--text-secondary); font-size: 13px;">Unable to load cached pages</p>';
            }
        }

        loadCachedPages();

        // Auto-retry connection every 30 seconds
        setInterval(() => {
            if (navigator.onLine) {
                window.location.reload();
            }
        }, 30000);

// Reload button (was inline onclick="window.location.reload()", blocked by
// the page's Content-Security-Policy script-src 'self').
document.querySelectorAll('[data-reload]').forEach((btn) => {
    btn.addEventListener('click', () => window.location.reload());
});
