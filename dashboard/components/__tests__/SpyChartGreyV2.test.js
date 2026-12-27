/**
 * /v2's SPY price chart is grey hairlines with ONE lit line (price, the card's blue); his 27 Dec pick.
 * The classic page (no `lenses`) keeps its green / orange / red colours. Same lines, legend and cross marker on both.
 */
import { render } from '@testing-library/react';
import SpyChart from '../SpyChart';

const iso = (t) => new Date(t).toISOString().slice(0, 10);
// a death cross inside the window, so the marker draws
const live = Array.from({ length: 302 }, (_, i) => ({ date: iso(Date.UTC(2026, 8, 25) - (301 - i) * 864e5), price: 600 + i * 0.1, ma50: i < 200 ? 610 : 590, ma200: 600 }));
const recessions = [{ start: iso(Date.UTC(2026, 0, 5)), end: iso(Date.UTC(2026, 2, 5)) }];
const BRIGHT = /#4ade80|#fb923c|#ef4444|239,\s*68,\s*68/;

beforeEach(() => { global.fetch = jest.fn(() => Promise.resolve({ ok: false, status: 503 })); });

const chart = (lenses) => render(<SpyChart chartHistory={live} recessions={recessions} current={630} lenses={lenses} />).container;

test('v2: price is the only coloured line; MAs, recession band, cross marker and their legend are grey', () => {
    const c = chart({ peNow: null });
    const svg = c.querySelector('.mini-chart svg').outerHTML;
    expect(svg).not.toMatch(BRIGHT);
    expect(c.querySelectorAll('.mini-chart polyline')).toHaveLength(3);
    expect(c.querySelectorAll('.mini-chart polyline')[2].getAttribute('stroke')).toBe('#38bdf8');
    expect(c.querySelector('.mini-chart rect').getAttribute('fill')).toBe('rgba(255,255,255,0.05)');
    expect(c.querySelector('.mini-chart circle')).toBeTruthy();
    for (const k of ['━ 50d MA', '━ 200d MA', '█ Recessions']) {
        const el = [...c.querySelectorAll('span')].find((s) => s.textContent === k);
        expect(el.getAttribute('style')).not.toMatch(/74, 222, 128|251, 146, 60|239, 68, 68/);
    }
});

test('classic page keeps its colours', () => {
    const svg = chart(null).querySelector('.mini-chart svg').outerHTML;
    for (const col of ['#4ade80', '#fb923c', '#ef4444', 'rgba(239,68,68,0.08)']) expect(svg).toContain(col);
});
