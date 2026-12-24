// Tutorials page — open each tutorial card's target in a new tab.
// Previously an inline onclick="window.open(...)" attribute, which the page's
// Content-Security-Policy (script-src 'self') blocks. The URL now lives in
// data-href and is wired here; cards are keyboard-operable (role=link/tabindex)
// because an inline handler gave no keyboard path anyway.
function initTutorialCards() {
    const cards = document.querySelectorAll('.tutorial[data-href]');
    cards.forEach((card) => {
        if (!card.hasAttribute('tabindex')) card.setAttribute('tabindex', '0');
        if (!card.hasAttribute('role')) card.setAttribute('role', 'link');
        const open = () => window.open(card.dataset.href, '_blank', 'noopener');
        card.addEventListener('click', open);
        card.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                open();
            }
        });
    });
}

initTutorialCards();
