/**
 * v2 (app/v2/page.js) keeps v1's loading guarantees: a bad or missing feed breaks only
 * its own panel, one hung route never holds the header, refresh skips the edge cache,
 * and every chip that jumps to a card (What moved, the read, status line) finds it.
 */
import { render, screen, fireEvent, waitFor, act, within } from '@testing-library/react';
import DashboardV2 from '../page';
import TodayCard from '../../../components/TodayCard';
import chartsFeed from '../../../lib/__tests__/own.charts.fixture.json';
import { writeSnap } from '../../../lib/snapshot';
import { plusMonthsIso } from '../../../lib/signalStudy';

const spyPayload = {
    current: 612.34,
    ma200: { value: 580.1, pct: 5.56 },
    week52High: { value: 620.5, pct: -1.3 },
    return3y: 81.05,
    rsi: 55.2,
    dailyChange: { value: 1.2, pct: 0.2 },
    chartHistory: [{ date: '2026-01-02', price: 600, ma50: 594.5, ma200: 578.4 }, { date: '2026-01-05', price: 612.34, ma50: 596.2, ma200: 580.1 }],
    _meta: { source: 'Polygon', hasErrors: false },
};

function mockRoutes(overrides = {}) {
    const never = new Promise(() => {});
    global.fetch = jest.fn((url) => {
        const path = String(url).split('?')[0];
        if (path in overrides) return overrides[path];
        if (path === '/api/spy') return Promise.resolve({ status: 200, json: async () => spyPayload });
        if (path === '/api/market-extra') return never;
        return Promise.resolve({ status: 200, json: async () => ({}) });
    });
}

beforeEach(() => {
    window.localStorage.clear();
    window.scrollTo = jest.fn();
});
afterEach(() => jest.restoreAllMocks());

it('draws SPY as soon as its feed answers, while other feeds are empty or hung', async () => {
    mockRoutes();
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('$612.34')).toBeInTheDocument());
    expect(screen.getByRole('heading', { name: 'Signals' })).toBeInTheDocument();
    expect(screen.getByText('+5.56%')).toBeInTheDocument();
});

it('every route failing with a 500 still draws the page, with no NaN', async () => {
    global.fetch = jest.fn(() => Promise.resolve({ status: 500, json: async () => ({ message: 'boom' }) }));
    jest.useFakeTimers();
    render(<DashboardV2 />);
    await act(async () => { await jest.advanceTimersByTimeAsync(4000); });
    jest.useRealTimers();
    expect(screen.getByText('SPY unavailable · tap ↻')).toBeInTheDocument();
    expect(screen.getByText('F&G unavailable · tap ↻')).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/NaN/);
});

it('a hung market-extra never holds the header on "Loading"', async () => {
    mockRoutes();
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText(/just now|ago/)).toBeInTheDocument());
    expect(document.querySelector('[data-jump="Markets"] .skeleton')).not.toBeNull();
});

it('automatic loads carry no cache-buster; the refresh button does', async () => {
    mockRoutes({ '/api/market-extra': Promise.resolve({ status: 200, json: async () => ({}) }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('$612.34')).toBeInTheDocument());
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    expect(global.fetch.mock.calls.every(([u]) => !/[?&]_t=/.test(String(u)))).toBe(true);
    global.fetch.mockClear();
    fireEvent.click(screen.getByLabelText('Refresh all data'));
    await waitFor(() => expect(global.fetch).toHaveBeenCalled());
    expect(global.fetch.mock.calls.some(([u]) => /[?&]_t=/.test(String(u)))).toBe(true);
});

it('keeps every jump target v1 has, so chips land on the right panel', async () => {
    mockRoutes();
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('$612.34')).toBeInTheDocument());
    const jumps = new Set([...document.querySelectorAll('[data-jump]')].map((e) => e.getAttribute('data-jump')));
    for (const label of ['SPY overview', 'Fear & Greed', 'Indicators', 'Yield curve', 'Profit margin', 'S&P 500 EPS',
        'Economy', 'Recession watch', 'Rubber band', 'SPY chart', 'Volatility', 'Bull checklist', 'Markets', 'Polymarket']) {
        expect([label, jumps.has(label)]).toEqual([label, true]);
    }
});

it('each economy chart says what stands out vs its whole history, and lights up when it matters', async () => {
    const months = (n, f) => Array.from({ length: n }, (_, i) => ({ date: `${2000 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, value: f(i) }));
    const fred = {
        yieldCurve: { current: -0.2, asOf: '2004-12-01', history: months(60, (i) => (i < 54 ? 1 : -0.2)) },
        profitMargin: { current: 12, asOf: '2004-12-01', history: months(60, (i) => (i === 59 ? 12 : 5 + (i % 7))) },
        spEps: { current: 90, asOf: '2004-12-01', history: months(60, (i) => (i === 59 ? 90 : 100)) },
        recessions: [],
    };
    mockRoutes({ '/api/fred': Promise.resolve({ status: 200, json: async () => fred }) });
    render(<DashboardV2 />);
    const tile = (jump) => document.querySelector(`.v2-fred[data-jump="${jump}"]`);
    await waitFor(() => expect(tile('Yield curve').querySelector('.v2-fred-badge').textContent).toBe('Inverted since Jul 2004'));
    expect(tile('Yield curve').className).toMatch(/lit-bad is-lit/);
    expect(tile('Profit margin').querySelector('.v2-fred-badge').textContent).toBe('Record high since 2000');
    expect(tile('S&P 500 EPS').querySelector('.v2-fred-badge').textContent).toBe('10% off high · −10% y/y');
    expect(tile('S&P 500 EPS').className).toMatch(/lit-bad is-lit/);
});

it('USD/BDT adds the compound yearly rise (and its dashed steady path) on 5Y and longer only', async () => {
    const baked = { from: '2016-10-30', t: [0, 1820, 3400, 3653], v: [80, 100, 150, 160] };
    mockRoutes({ '/v2/usdbdt.json': Promise.resolve({ ok: true, status: 200, json: async () => baked }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-taka-now')).not.toBeNull());
    const card = within(document.querySelector('.v2-taka'));
    expect(document.querySelector('.v2-taka-cagr')).toBeNull(); // 1Y
    expect(document.querySelector('.v2-taka-chg').textContent).toBe('▲ 6.7% 1Y'); // the arrow alone, as the page's other chips: no '+'
    fireEvent.click(card.getByRole('button', { name: '5Y' }));
    expect(document.querySelector('.v2-taka-cagr').textContent).toBe('+9.8%/yr'); // 100 → 160 in 1,833 days
    fireEvent.click(card.getByRole('button', { name: 'All' }));
    expect(document.querySelector('.v2-taka-cagr').textContent).toBe('+7.2%/yr'); // 80 → 160 in 10.0 years
    expect(document.querySelector('.v2-taka-pace')).not.toBeNull();
});

it('Fear & Greed draws its Prev / 1W / 1M / 1Y readings as one trail, each with its move to now', async () => {
    const fg = { score: 26.2, rating: 'FEAR', previousClose: 34.6, previousWeek: 16.7, previousMonth: 30.3, previousYear: 'N/A', asOf: '2026-10-30T23:59:48+00:00', _meta: { source: 'CNN' } };
    mockRoutes({ '/api/fear-greed': Promise.resolve({ status: 200, json: async () => fg }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-fgt')).not.toBeNull());
    expect([...document.querySelectorAll('.v2-fgt-axis span')].map((e) => e.textContent)).toEqual(['1M▼4', '1W▲9', '1D▼9', 'Now']); // no 1Y: the proxy tier's 'N/A'
    expect([...document.querySelectorAll('.v2-fgt-pt b')].map((e) => e.textContent)).toEqual(['30', '17', '35']);
    expect(document.querySelector('.v2-fgt-pt.is-now').className).toMatch(/tone-caution/);
});

it.each([[26.2, 'fear'], [61, null]])('the page glow follows Fear & Greed: %s → mood %s', async (score, mood) => {
    mockRoutes({ '/api/fear-greed': Promise.resolve({ status: 200, json: async () => ({ score, rating: 'X', previousClose: 34.6, asOf: '2026-10-30T23:59:48+00:00', _meta: { source: 'CNN' } }) }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-fgt')).not.toBeNull());
    expect(document.querySelector('.v2').getAttribute('data-mood')).toBe(mood);
});

it('the AAII tile opens what SPY did after every 20+ reading', async () => {
    const aaii = { from: '2020-01-02', t: [0, 7], v: [21, 5] };
    const spy = { from: '2020-01-01', t: Array.from({ length: 500 }, (_, i) => i), v: Array.from({ length: 500 }, (_, i) => 100 + i) };
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    mockRoutes({ '/api/sheets': ok({ AAIIDiff: '3.60%' }), '/history/aaiiDiff.json': ok(aaii), '/history/spy-daily.json': ok(spy) });
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('AAII', { selector: '.v2-signal-label span' }).closest('[role="button"]')).not.toBeNull()); // tappable once the sheet lands
    const tile = screen.getByText('AAII', { selector: '.v2-signal-label span' }).closest('[role="button"]');
    fireEvent.click(tile);
    const dialog = await screen.findByRole('dialog', { name: 'AAII fear at 20+' });
    await waitFor(() => expect(within(dialog).getAllByText('+180.2%')).toHaveLength(2)); // avg + median: Jan 2 (101) → Jul 2 (283)
    expect(within(dialog).getByText('100%')).toBeInTheDocument();
    expect(within(dialog).getAllByRole('button', { name: /SPY \+180\.2%/ })).toHaveLength(1);
    fireEvent.click(within(dialog).getByRole('button', { name: '12M' }));
    expect(window.localStorage.getItem('v2-aaii-months')).toBe('12');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'AAII fear at 20+' })).toBeNull();
});

it('What moved draws each move as its last month against a normal day (30 Oct: a stray USD/BDT line crashed the strip)', async () => {
    const day = (i) => new Date(Date.now() - (30 - i) * 86400000).toISOString().slice(0, 10);
    const chartHistory = Array.from({ length: 30 }, (_, i) => ({ date: day(i), price: i % 2 ? 101 : 100, ma50: 100.5, ma200: 100.5 }));
    const spy = { ...spyPayload, current: 102, dailyChange: { value: 2, pct: 2 }, chartHistory };
    mockRoutes({ '/api/spy': Promise.resolve({ status: 200, json: async () => spy }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-mv-past')).not.toBeNull());
    expect(document.querySelector('.v2-mv-past').getAttribute('d')).not.toMatch(/NaN/);
    expect(screen.queryByText(/Component Error/)).toBeNull();
});

it('the VIX / 3M tile opens what SPY did after each day VIX closed over VIX 3M, 1 month out first', async () => {
    const ratio = { from: '2020-01-02', t: [0, 1], v: [1.05, 0.9] };
    const spy = { from: '2020-01-01', t: Array.from({ length: 500 }, (_, i) => i), v: Array.from({ length: 500 }, (_, i) => 100 + i) };
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    mockRoutes({ '/api/sheets': ok({ VIX: { current: '19.42', threeMonth: '20.78' } }), '/history/vix-ratio-daily.json': ok(ratio), '/history/spy-daily.json': ok(spy) });
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('VIX / 3M')).toBeInTheDocument());
    fireEvent.click(screen.getByText('VIX / 3M').closest('[role="button"]'));
    const dialog = await screen.findByRole('dialog', { name: 'VIX over VIX 3M' });
    expect(within(dialog).getByText('Now 19.42 / 20.78 · 0.93')).toBeInTheDocument();
    await waitFor(() => expect(within(dialog).getAllByText('+30.7%')).toHaveLength(2)); // Jan 2 (101) → Feb 2 (132)
    expect(within(dialog).getByRole('button', { name: '1M' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(within(dialog).getByRole('button', { name: /Jan 2, 2020/ }));
    expect(within(dialog).getByText('VIX/3M 1.050')).toBeInTheDocument();
});

it('After spikes on the Volatility card opens SPY 1M / 3M / 6M / 1Y after every VIX 30+ spike, the newest open on its year', async () => {
    const vix = { from: '2020-01-02', t: [0, 8, 60], v: [31, 45, 12] }; // one spike, peak 45 on Jan 10
    const spy = { from: '2020-01-01', t: Array.from({ length: 500 }, (_, i) => i), v: Array.from({ length: 500 }, (_, i) => 100 + i) };
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    mockRoutes({ '/api/vol': ok({ vixYear: [20, 31], vixYearDates: ['2026-10-29', '2026-10-30'] }), '/history/vix-daily.json': ok(vix), '/history/spy-daily.json': ok(spy) });
    render(<DashboardV2 />);
    // text queries on the page: a role query walks the whole page per poll (5 s timeouts on a busy Mac)
    await waitFor(() => expect(screen.getByText('After spikes')).toHaveClass('tone-bad')); // VIX 31 now
    fireEvent.click(screen.getByText('After spikes'));
    const dialog = (await screen.findByText('After VIX spikes')).closest('[role="dialog"]');
    expect(dialog).toHaveAttribute('aria-labelledby', 'v2-vs-title');
    expect(within(dialog).getByText('VIX 31.0 now · a spike is on')).toBeInTheDocument();
    // Jan 2 (101) → Feb 2 (132), Apr 2 (192), Jul 2 (283), Jan 2 2021 (467)
    const row = await within(dialog).findByRole('button', { name: 'Jan 2, 2020 · peak 45.0 · 1M +30.7%, 3M +90.1%, 6M +180.2%, 1Y +362.4%' });
    expect(within(dialog).getAllByText('+30.7%')).toHaveLength(2); // the median row + the spike's cell
    expect(row).toHaveAttribute('aria-expanded', 'true');
    expect(within(dialog).getByText('1Y +362.4%')).toBeInTheDocument();
    expect(dialog.querySelector('.v2-vs-line').getAttribute('d')).not.toMatch(/NaN/);
    fireEvent.click(row);
    expect(row).toHaveAttribute('aria-expanded', 'false');
    expect(dialog.querySelector('.v2-vs-year')).toBeNull();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByText('After VIX spikes')).toBeNull();
});

it('After spikes says Unavailable when its VIX file fails, never a blank sheet', async () => {
    mockRoutes({ '/history/vix-daily.json': Promise.resolve({ ok: false, status: 404, json: async () => ({}) }) });
    render(<DashboardV2 />);
    fireEvent.click(await screen.findByText('After spikes'));
    const dialog = (await screen.findByText('After VIX spikes')).closest('[role="dialog"]');
    expect(await within(dialog).findByText('Unavailable · try again shortly')).toBeInTheDocument();
    expect(screen.getByText('After spikes')).not.toHaveClass('tone-bad');
});

it('Risk: each card gives one answer closed, and More opens the proof (loop, fuses, each tell since 2000)', async () => {
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    const monthly = (f) => Array.from({ length: 322 }, (_, i) => ({ date: `${2000 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, value: f(i) }));
    const history = Array.from({ length: 40 }, (_, i) => ({ d: `2026-0${1 + Math.floor(i / 10)}-${10 + (i % 10)}`, slow: 0.5, fast: 0.4, rip: -0.1 }));
    const rb = {
        asOf: '2026-10-30', history,
        verdict: { colour: 'green', text: 'Working' },
        dials: {
            slow: { colour: 'green', excess_pct: 0.66, hit: 0.633, red_days: 0, stop_after: 45, window: 60, n: 30, se_pct: 0.5 },
            fast: { colour: 'green', excess_pct: 0.641, n: 20, se_pct: 0.7 },
            age: { colour: 'green', years: 2.5, amber_years: 3.3, red_years: 4 },
            rip: { colour: 'green', excess_pct: -0.06, hot_days: 0, red_after: 45, window: 60, n: 30, se_pct: 0.2, hit: 0.5 },
            machines: { colour: 'green', reasons: [], legs: [{ name: 'C3', line_pct: -54, dd_pct: -1.48 }, { name: 'hedges', role: 'hedge', dd_pct: -15.9 }] },
        },
        defensive: { mode: 'INVESTED', streak: { machines: 0 }, green_streak: 39, rules: { fire_after: { slow: 1, rip: 1, machines: 5 }, reentry_closes: 10, reentry_edge_pct: 0.2 } },
    };
    const fred = {
        horsemen: {
            claims: { current: 200000, history: monthly(() => 200000) },
            unemployment: { current: 4.2, history: monthly(() => 4.2) },
            bankruptcies: { current: 23000, history: monthly((i) => (i === 321 ? 23000 : 20000)) },
        },
        yieldCurve: { current: 0.38, history: monthly(() => 0.38) },
        indicators: { sahmRule: { value: 0 } },
        recessions: [{ start: '2008-01-01', end: '2009-07-01' }, { start: '2020-03-01', end: '2020-05-01' }],
    };
    mockRoutes({ '/api/rubber-band': ok(rb), '/api/fred': ok(fred) });
    const { container } = render(<DashboardV2 />);
    const slot = (jump) => container.querySelector(`[data-jump="${jump}"]`);

    await waitFor(() => expect(within(slot('Rubber band')).getByText('Stay invested')).toBeInTheDocument());
    expect(slot('Rubber band')).toHaveTextContent('Do dips bounce back?+0.66%');
    expect(slot('Rubber band')).toHaveTextContent('Do rallies cool off?−0.06%');
    expect(slot('Rubber band')).toHaveTextContent('Machines healthy?2 of 2');
    fireEvent.click(within(slot('Rubber band')).getByRole('button', { name: 'More' }));
    expect(within(slot('Rubber band')).getByText('39 green days')).toBeInTheDocument();
    expect(slot('Rubber band')).toHaveTextContent('0/45 bad days');
    expect(slot('Rubber band')).toHaveTextContent('0/45 hot days');
    expect(slot('Rubber band')).toHaveTextContent('0/5 red closes');
    expect(within(slot('Rubber band')).getByText('trips at −54%')).toBeInTheDocument();
    expect(within(slot('Rubber band')).getByText('no limit yet')).toBeInTheDocument();

    await waitFor(() => expect(within(slot('Recession watch')).getByText('1 of 4 riding')).toBeInTheDocument());
    expect(within(slot('Recession watch')).getByText('▲ 15.0% vs 1y')).toBeInTheDocument();
    expect(within(slot('Recession watch')).getByText('Normal')).toBeInTheDocument();
    fireEvent.click(within(slot('Recession watch')).getByRole('button', { name: 'More' }));
    expect(within(slot('Recession watch')).getByText('200K now')).toBeInTheDocument();
    expect(slot('Recession watch')).toHaveTextContent('4.20% now · Sahm 0.00');
    expect(within(slot('Recession watch')).getByText('where past ones began')).toBeInTheDocument();
    expect(slot('Recession watch').querySelectorAll('.rk-band').length).toBeGreaterThanOrEqual(8); // 2 recessions × 4 charts
});

it('the yield curve badge joins a short blip into its inversion, as Recession watch does (audit C13)', async () => {
    const months = (n, f) => Array.from({ length: n }, (_, i) => ({ date: `${2000 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, value: f(i) }));
    const fred = { yieldCurve: { current: -0.2, asOf: '2004-12-01', history: months(60, (i) => (i < 40 ? 1 : i === 55 ? 0.1 : -0.2)) }, recessions: [] };
    mockRoutes({ '/api/fred': Promise.resolve({ status: 200, json: async () => fred }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-fred[data-jump="Yield curve"] .v2-fred-badge')?.textContent).toBe('Inverted since May 2003')); // not Sep 2004, after the one-month blip
});

describe('the top line', () => {
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    const calm = { NotSoBoring: 'ON', FrontRunner: 'BIL (T-Bill ETF)', AAIIDiff: '3.60%', VIX: { current: '19.42', threeMonth: '20.78' } };
    const daysAgo = (n) => new Date(Date.now() - n * 864e5).toLocaleDateString('en-CA');
    const KEYS = ['aaiiDiff', 'cl', 'claims', 'usdcad', 'vixCurrent', 'housing', 'peRatio', 'tnx', 'spy-daily'];
    // Baked files: weekly for 90 weeks, ending 70 days ago (as live: rebuilt now and then). The sheet carries the last 60 days.
    const flat = { from: daysAgo(700), t: Array.from({ length: 91 }, (_, i) => i * 7), v: Array(91).fill(5) };
    const files = Object.fromEntries(KEYS.map((k) => [`/history/${k}.json`, ok(flat)]));
    const sheet = (v = {}, last = 0) => ok({ metrics: {}, series: { from: daysAgo(59 + last), v: Object.fromEntries(KEYS.map((k) => [k, v[k] || Array(60).fill(5)])) } });
    const combosSettled = () => waitFor(() => expect([...document.querySelectorAll('.v2-cb-now')].every((e) => e.textContent !== '…')).toBe(true));

    it('says Nothing firing, and the closest signal, only when every signal was read', async () => {
        mockRoutes({ '/api/sheets': ok(calm), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        expect(document.querySelector('.v2-today button').textContent).toBe('closest VIX/3M 0.93 → 1');
    });

    // Each of these once said "Nothing firing" on numbers that were not today's.
    it.each([
        ['the sheet history failed (AAII could have fired in the last 6 months)', {}, false],
        ['the sheet stopped 8 days ago', { '/api/history': sheet({}, 8) }, false],
        ['the sheets feed is a saved copy from the last visit', { '/api/history': sheet(), '/api/sheets': new Promise(() => {}) }, true],
        ['the server marks VIX stale', { '/api/history': sheet(), '/api/sheets': ok({ ...calm, _meta: { staleFields: ['vixCurrent'] } }) }, false],
        ['FrontRunner could not be read', { '/api/history': sheet(), '/api/sheets': ok({ ...calm, FrontRunner: 'N/A' }) }, false],
    ])('no Nothing firing when %s', async (_, routes, savedCopy) => {
        if (savedCopy) writeSnap('sheets', calm, Date.now() - 3600e3); // an hour-old copy paints first
        mockRoutes({ '/api/sheets': ok(calm), ...files, ...routes });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('19.42')).toBeInTheDocument());
        await combosSettled();
        await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
        expect(document.querySelector('.v2-today')).not.toBeNull();
        expect(screen.queryByText('Nothing firing')).toBeNull();
    });

    it.each([
        ['Nothing firing', calm],
        ['FrontRunner dip buy', { ...calm, FrontRunner: 'Select bottom 2 RSI assets from (SOXL, TECL, TQQQ, FNGU)', VIX: { current: 'N/A', threeMonth: 'N/A' } }],
    ])('a refresh that fails (the page falls back to its copy) drops "%s"', async (text, first) => {
        const rest = { '/api/history': sheet(), '/api/market-extra': ok({}), ...files };
        mockRoutes({ '/api/sheets': ok(first), ...rest });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText(text)).toBeInTheDocument());
        mockRoutes({ '/api/sheets': Promise.resolve({ status: 500, json: async () => ({ message: 'FAKE outage' }) }), ...rest });
        await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
        fireEvent.click(screen.getByLabelText('Refresh all data'));
        await waitFor(() => expect(document.querySelector('[data-jump="Indicators"]').getAttribute('data-cached')).toBeTruthy(), { timeout: 4000 }); // after getJson's one retry
        expect(screen.getAllByText(first.FrontRunner).length).toBeGreaterThan(0); // the copy still shows on its tile, tagged as a copy
        await waitFor(() => expect(document.querySelector('.v2-today').textContent).not.toContain(text));
    }, 10000);

    it('an AAII fire from the sheet still shows when this week\'s reading is far from the sheet\'s last (no chart that day)', async () => {
        // 25 for a week 40 days ago, then 10 to yesterday; today's survey says 3.6 (64% off the sheet's last → its chart is off)
        const aaii = Array.from({ length: 60 }, (_, i) => (i >= 19 && i < 26 ? 25 : 10));
        mockRoutes({ '/api/sheets': ok(calm), '/api/history': sheet({ aaiiDiff: aaii }), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toMatch(/^AAII bullish to [A-Z][a-z]{2} \d+$/));
        expect(screen.queryByText('Nothing firing')).toBeNull();
        expect(document.querySelector('[data-jump="Indicators"] .tone-good')?.textContent).toMatch(/^Bullish to /); // the tile agrees
    });

    it('a FrontRunner trade shows first, in the tiles\' amber; NotSoBoring OFF is off the line (its tile left 14 Nov 2026)', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, NotSoBoring: 'OFF', FrontRunner: 'Select bottom 2 RSI assets from (SOXL, TECL, TQQQ, FNGU)' }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect([...document.querySelectorAll('.v2-today button')].map((b) => b.textContent)).toEqual(['FrontRunner dip buy']));
        expect([...document.querySelectorAll('.v2-today button')].every((b) => b.classList.contains('is-warn'))).toBe(true);
        expect(document.querySelector('.v2-today').className).toMatch(/\bis-warn\b/); // the dot goes amber, not green
    });

    it.each([['VIX (VIX hedge)', 'FrontRunner VIX hedge'], ['LABD', 'FrontRunner biotech short']])('FrontRunner %s reads "%s"', async (fr, text) => {
        mockRoutes({ '/api/sheets': ok({ ...calm, FrontRunner: fr }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toBe(text));
    });

    it.each([
        ['FrontRunner QQQ RSI 77.5', { FrontRunner: { detail: { QQQ: 77.5, SOXL: 40 } } }, 'closest FrontRunner QQQ RSI 77.5 → 79'],
    ])('a quiet %s can be the closest signal', async (_, fields, text) => {
        mockRoutes({ '/api/sheets': ok({ ...calm, _meta: { fields } }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        expect(document.querySelector('.v2-today button').textContent).toBe(text);
    });

    describe('the Main / Shartino split tile', () => {
        const today = new Date().toISOString().slice(0, 10);
        const snap = { asOf: '2099-01-02', main: 71.1, target: 70, band: 10, anchored: today };
        const tile = () => document.querySelector('[data-jump="Indicators"] .v2-signal');
        const show = async (split) => {
            mockRoutes({ '/api/sheets': ok(calm), '/api/history': sheet(), '/api/split': ok(split), ...files });
            render(<DashboardV2 />);
            await waitFor(() => expect(tile().textContent).not.toContain('…'));
            return tile();
        };
        it('shows the split, the target and the day, quiet inside the band', async () => {
            const t = await show(snap);
            expect(t.textContent).toMatch(/Main \/ Opposite 371 \/ 29Target 70 \/ 30 · Jan 2/);
            expect(t.className).not.toContain('is-alert');
        });
        it('alerts at 10+ points off target, says how much to move, and leads the top line', async () => {
            const t = await show({ ...snap, main: 82 });
            expect(t.className).toContain('is-alert');
            expect(t.textContent).toContain('Move 15% of Main → Opposite 3'); // 12 of 82
            await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toBe('Split 82 / 18'));
            expect(document.querySelector('.v2-today button').className).toContain('is-warn');
        });
        it('too little Main: the move runs the other way', async () => {
            expect((await show({ ...snap, main: 58 })).textContent).toContain('Move 29% of Opposite 3 → Main'); // 12 of 42
        });
        it('names the ballast seat from the data (22 Nov: he swaps Shartino for Opposite 3)', async () => {
            expect((await show({ ...snap, main: 82, other: 'Opposite 3' })).textContent).toMatch(/Main \/ Opposite 3.*Move 15% of Main → Opposite 3/);
        });
        it('a split the Mac could not confirm: the number, "Not confirmed" and never a move (24 Dec 2026)', async () => {
            const history = [['2098-12-31', 80], ['2099-01-01', 81], ['2099-01-02', 82]]; // FAKE
            const t = await show({ ...snap, main: 82, flag: "Main: Composer's curve ends 2026-12-18", logFrom: '2098-12-31', history });
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
            expect(t.textContent).toMatch(/82 \/ 18Not confirmed/);
            expect(document.body.textContent).not.toContain('Move ');
            expect(t.querySelector('.tone-caution').title).toMatch(/Composer's curve ends/);
            expect(document.querySelector('.v2-today').textContent).not.toContain('Split 82');
            fireEvent.click(t.closest('button') || t);
            expect(within(await screen.findByRole('dialog')).getByText(/^Not confirmed · Main: Composer's curve ends 2026-12-18/)).toBeInTheDocument();
            expect(screen.getByRole('dialog').textContent).not.toContain('move money');
            fireEvent.click(screen.getByRole('button', { name: 'Close' }));
            fireEvent.click(await screen.findByRole('button', { name: 'Split not confirmed' }));
            expect((await screen.findByRole('dialog')).textContent).toContain("Not confirmed · Main: Composer's curve ends 2026-12-18.");
        });
        it('inside the band it stays off the top line: Nothing firing', async () => {
            await show(snap);
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        });
        it('an old split never speaks on the top line, however far off', async () => {
            await show({ ...snap, main: 82, asOf: '2026-01-02' });
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
            expect(document.querySelector('.v2-today').textContent).not.toContain('Split');
        });
        it('says Old when the split is not the newest close', async () => {
            expect((await show({ ...snap, asOf: '2026-01-02' })).textContent).toContain('Old · Jan 2');
        });
        it('asks for a re-check once the totals are over a month old', async () => {
            expect((await show({ ...snap, anchored: '2026-01-02' })).textContent).toMatch(/Totals \d+d old · re-check/);
        });
        it('a tap opens its history against the target; no history = no tap', async () => {
            const t = await show({ ...snap, logFrom: '2026-11-13', history: [['2026-11-11', 69.5], ['2026-11-12', 71.09], ['2026-11-13', 71.12], ['2026-11-16', 72.4]] });
            fireEvent.click(t);
            const d = await screen.findByRole('dialog');
            expect(d.textContent).toContain('Main 71.1% now · target 70%'); // the tile's own number
            expect(d.textContent).toContain('High 72.4% · Nov 16, 2026');
            expect(d.textContent).toContain('Low 69.5% · Nov 11, 2026');
            expect(d.textContent).toContain('Dashed = before Nov 13, 2026');
            expect(d.querySelectorAll('polyline')).toHaveLength(2);
            expect(d.textContent).toContain('Shaded = fine (60–80%)');
            expect(d.querySelector('.v2-sh-zone')).not.toBeNull();
        });
        it('without a history the tile is not a button', async () => {
            expect((await show(snap)).getAttribute('role')).toBeNull();
        });
        it('an unread or broken answer is N/A, never a number', async () => {
            const t = await show({ asOf: null, main: null, target: null, band: null });
            expect(t.textContent).toContain('N/A');
            expect(t.textContent).not.toMatch(/\d+ \/ \d+/);
        });
    });

    describe('the Centred strip (synthetic feed)', () => {
        const now = new Date().toISOString();
        const feed = { v: 1, generated_at: now, prices_to: '2026-11-13', state: 'centred', note: '', checked: 5, off: 0, edge: 0, since: '2026-11-08',
            verdict: 'not judged', delta: null, history: [{ date: '2026-11-12', off: 0, checked: 5 }, { date: '2026-11-13', off: 0, checked: 5 }] };
        const tile = () => document.querySelector('[data-jump="Indicators"] .v2-cstrip button');
        const show = async (c) => {
            mockRoutes({ '/api/sheets': ok(calm), '/api/history': sheet(), '/api/centred': ok(c), ...files });
            render(<DashboardV2 />);
            await waitFor(() => expect(tile().textContent).not.toContain('…'));
            return tile();
        };
        it('all centred: calm green, off the top line, and the 4-tile grid is untouched', async () => {
            const t = await show(feed);
            expect(t.textContent).toBe('Centredall 5 in the middle');
            expect(t.className).toContain('tone-good');
            expect(document.querySelectorAll('[data-jump="Indicators"] .v2-signal')).toHaveLength(4); // the tile grid is untouched
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        });
        it('none off but some at an edge: says how many are in the middle, never "all"', async () => {
            const t = await show({ ...feed, edge: 2 });
            expect(t.textContent).toBe('Centred3 of 5 in the middle');
            expect(t.className).not.toContain('tone-good');
            expect(t.className).not.toContain('tone-caution');
        });
        it('off centre: amber, and it leads the top line', async () => {
            const t = await show({ ...feed, state: 'off', off: 2 });
            expect(t.textContent).toContain('Off centre · 2 of 5');
            expect(t.className).toContain('tone-caution');
            expect(t.querySelectorAll('.v2-cbar-row i.is-off')).toHaveLength(2);
            await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toBe('Off centre 2'));
            expect(document.querySelector('.v2-today button').className).toContain('is-warn');
        });
        it('not checked: quiet, never blocks Nothing firing', async () => {
            const t = await show({ ...feed, state: 'unknown', checked: 0, history: [] });
            expect(t.textContent).toBe('Centrednot checked');
            expect(t.className).not.toMatch(/tone-/); // quiet
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        });
        it('not checked with a stray off count: no ticks drawn', async () => {
            const t = await show({ ...feed, state: 'unknown', off: 2 });
            expect(t.textContent).toBe('Centrednot checked');
            expect(t.querySelector('.v2-cbar-row')).toBeNull();
        });
        it('older than 30 h: Old, and off the top line even when off', async () => {
            const t = await show({ ...feed, state: 'off', off: 2, generated_at: '2026-01-02T04:10:00-05:00' });
            expect(t.textContent).toContain('Old · Jan 2');
            await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
        });
        it('a broken feed says so, never a calm day', async () => {
            const t = await show({ v: 1, state: 'off' });
            expect(t.textContent).toBe('Centredno feed');
            expect(t.className).toContain('tone-caution');
            expect(t.disabled).toBe(true);
        });
        it('a tap opens the details: the table, the levels, verdict, nights and ONE link to the Centred tab', async () => {
            const t = await show({ ...feed, state: 'off', off: 2, verdict: 'no harm', delta: { cagr: -0.4, maxdd: 0.9, sharpe: 0.01 },
                history: [{ date: '2026-11-12', off: 0, checked: 5 }, { date: '2026-11-13', off: 2, checked: 5 }] });
            fireEvent.click(t);
            const d = await screen.findByRole('dialog');
            expect(d.textContent).toContain('Off centre · 2 of 5');
            expect(d.textContent).toContain('Since Nov 8, 2026');
            expect(d.querySelectorAll('.v2-cd-ball')).toHaveLength(5);                 // the table: one marble per setting
            expect(d.querySelectorAll('.v2-cd-ball.is-off')).toHaveLength(2);
            expect(d.querySelector('.v2-cd-three').textContent).toBe('3in the middle0at an edge2off centre');
            fireEvent.click(within(d).getByRole('button', { name: /off centre/ }));      // a count taps: its marbles light, one line says why
            expect(d.querySelector('.v2-cd-table').getAttribute('class')).toContain('sel-off');
            expect(d.querySelector('.v2-cd-why').textContent).toBe('A steadier spot was proven nearby');
            fireEvent.click(within(d).getByRole('button', { name: /off centre/ }));
            expect(d.querySelector('.v2-cd-why')).toBeNull();
            expect(d.querySelector('.v2-cd-levels').textContent).toBe('Gain−0.4 %/yrWorst fall0.9 pts smallerSharpe+0.01');
            expect(d.querySelector('.v2-cd-chip').textContent).toBe('no harm');
            expect(d.querySelectorAll('.v2-cd-nights i')).toHaveLength(30);            // the nights strip: 2 checked, 1 of them off
            expect(d.querySelectorAll('.v2-cd-nights i.is-off')).toHaveLength(1);
            expect(d.querySelectorAll('.v2-cd-nights i.is-ok')).toHaveLength(1);
            expect([...d.querySelectorAll('.v2-cd-nights i')].map((i) => (i.className ? 1 : 0)).join('')).toBe('0'.repeat(28) + '11');   // newest night at the right end
            expect([...d.querySelectorAll('.v2-cd-nights i')].slice(-2).map((i) => i.title)).toEqual(['Nov 12, 2026 · 0 off centre', 'Nov 13, 2026 · 2 off centre']);   // each night says its count in words, not colour alone
            expect(d.textContent).toContain('Last 2 nights');
            expect(d.textContent).toContain('The conditions are on the Centred tab');
            const links = d.querySelectorAll('a');
            expect(links).toHaveLength(1);
            expect(links[0].textContent).toBe('Open Centred tab ↗');
            expect(links[0].getAttribute('href')).toBe('https://nuts-radar.vercel.app/#centred');
            expect(links[0].getAttribute('target')).toBe('_blank');
            expect(links[0].getAttribute('rel')).toBe('noopener noreferrer');
        });
    });

    describe('the Today card (synthetic feeds)', () => {
        const ownFeed = { v: 1, made: new Date().toISOString(), asof: '2026-11-27', holds: [{ kind: 'bonds', pct: 50 }, { kind: 'cash', pct: 50 }], near: { gap: 11.1, side: 'hot' }, alarms: [
            { id: 'ballast1', name: 'Ballast slide', state: 'ok', note: '6 months −1%' }, { id: 'ballast2', name: 'Ballast in falls', state: 'ok', note: '0 of 2 strikes' },
            { id: 'ballast3', name: 'Book v old ballast', state: 'ok', note: '0 of 2 strikes' }, { id: 'dip', name: 'Dip engine', state: 'ok', note: 'last 40 dip days +165' }],
            race: { start: '2026-11-27', day: 1, rows: [{ id: 'r1', name: 'Faster dip', vs: 1.2, fall: -0.4 }, { id: 'r2', name: 'Guard off', vs: -0.3, fall: 0 },
                { id: 'r3', name: 'From scratch', vs: 0, fall: 0 }, { id: 'r4', name: 'Simple', vs: 0.5, fall: 0.2 }] } };
        const splitSnap = { asOf: '2099-01-02', main: 71.1, target: 70, band: 10, anchored: new Date().toISOString().slice(0, 10), other: 'Opposite 3' };
        const centredFeed = { v: 1, generated_at: new Date().toISOString(), prices_to: '2026-11-13', state: 'centred', note: '', checked: 5, off: 0, edge: 0, history: [] };
        const card = () => document.querySelector('.v2-tc');
        const verdict = () => card().querySelector('.v2-tc-verdict').textContent;
        const show = async (routes = {}, sheets = calm) => {
            mockRoutes({ '/api/sheets': ok(sheets), '/api/history': sheet(), '/api/split': ok(splitSnap), '/api/centred': ok(centredFeed), '/api/own': ok(ownFeed), ...files, ...routes });
            render(<DashboardV2 />);
            await waitFor(() => expect(card().querySelector('.is-race').textContent).not.toContain('…'));
            await waitFor(() => expect(verdict()).not.toBe('…'));
            return card();
        };
        it('every source read and quiet: Nothing to do, five one-line cells and four links, right under the top line', async () => {
            const c = await show();
            await waitFor(() => expect(verdict()).toBe('Nothing to do'));
            expect(c.className).toContain('is-quiet');
            expect([...c.querySelectorAll('.v2-tc-cell')].map((b) => b.textContent)).toEqual(['HoldsBonds 50 · Cash 50', 'Hot rule11.1 pts · Nov 27', 'Split71 / 29', 'Alarms4 quiet', 'Raceday 1 · 2 of 4 ahead']);
            expect([...c.querySelectorAll('.v2-tc-links a')].map((a) => [a.textContent, a.getAttribute('href'), a.getAttribute('target'), a.getAttribute('rel')])).toEqual([
                ['NUTS ↗', 'https://nuts-sooty.vercel.app', '_blank', 'noopener noreferrer'], ['Radar ↗', 'https://nuts-radar.vercel.app', '_blank', 'noopener noreferrer'],
                ['Night Shift ↗', 'https://nightshift-jalal.vercel.app', '_blank', 'noopener noreferrer'], ['Wayback ↗', 'https://wayback-backtester.vercel.app', '_blank', 'noopener noreferrer']]);
            expect(c.previousElementSibling.className).toMatch(/\bv2-today\b/);           // directly under the top line
            expect(screen.getByText('Nothing firing')).toBeInTheDocument();               // the top line is untouched
        });
        it.each([
            ['the own feed is missing', { '/api/own': ok({ v: 1, made: null, asof: null, alarms: [], race: null }) }, 'Own feed unread'],
            ['the own feed is older than 30 h', { '/api/own': ok({ ...ownFeed, made: '2026-01-02T06:25:00-05:00', asof: '2026-01-01' }) }, 'Own feed unread'],
            ['the own feed is v 2', { '/api/own': ok({ ...ownFeed, v: 2 }) }, 'Own feed unread'],
            ['the split is unread', { '/api/split': ok({ asOf: null, main: null, target: null, band: null }) }, 'Split unread'],
            ['the split is old', { '/api/split': ok({ ...splitSnap, asOf: '2020-01-02' }) }, 'Split unread'],
            ['the Centred feed is old', { '/api/centred': ok({ ...centredFeed, generated_at: new Date(Date.now() - 72 * 3600e3).toISOString() }) }, 'Centred unread'],
            ['Centred was not checked (unknown)', { '/api/centred': ok({ ...centredFeed, state: 'unknown', checked: 0, edge: null }) }, 'Centred unread'],
            ['the race is null', { '/api/own': ok({ ...ownFeed, race: null }) }, 'Race unread'],
        ])('never Nothing to do when %s: says what could not be read, in grey', async (_, routes, text) => {
            const c = await show(routes);
            await waitFor(() => expect(verdict()).toBe(text));
            expect(c.className).not.toMatch(/is-quiet|is-warn/);
            expect(c.textContent).not.toContain('Nothing to do');
        });
        it('a tripped alarm leads the verdict by its name; the cell and its sheet say which', async () => {
            const c = await show({ '/api/own': ok({ ...ownFeed, alarms: ownFeed.alarms.map((a) => (a.id === 'ballast2' ? { ...a, state: 'tripped', note: '2 of 2 strikes' } : a)) }) });
            await waitFor(() => expect(verdict()).toBe('Ballast in falls'));
            expect(c.className).toContain('is-warn');
            expect(c.querySelector('.is-alarms').textContent).toBe('Alarms1 tripped');
            fireEvent.click(c.querySelector('.is-alarms'));
            const d = await screen.findByRole('dialog');
            expect(d.querySelector('.v2-aa-title p').textContent).toBe('1 tripped · as of Nov 27');
            expect([...d.querySelectorAll('.v2-tc-row')].map((r) => r.textContent)).toEqual([
                'Ballast slidequiet6 months −1%', 'Ballast in fallstripped2 of 2 strikes', 'Book v old ballastquiet0 of 2 strikes', 'Dip enginequiet' + 'last 40 dip days +165']);
        });
        it('Dip day comes from Main\'s own rule (gap 0, dip side), never the FrontRunner sheet; out of band the split leads', async () => {
            await show({ '/api/split': ok({ ...splitSnap, main: 82 }), '/api/own': ok({ ...ownFeed, near: { gap: 0, side: 'dip' } }) });
            await waitFor(() => expect(verdict()).toBe('Split 82 / 18Dip day')); // the · between is CSS
            fireEvent.click(within(card()).getByRole('button', { name: 'Dip day' }));
            expect((await screen.findByRole('dialog')).textContent).toContain('Dip/hot rule');
        });
        it('a FrontRunner dip buy on the sheet changes nothing on the card (a different algo); its tile and the top line keep it', async () => {
            await show({}, { ...calm, FrontRunner: 'Select bottom 2 RSI assets from (SOXL, TECL, TQQQ, FNGU)' });
            await waitFor(() => expect(verdict()).toBe('Nothing to do'));
            expect(card().querySelector('.is-holds').textContent).toBe('HoldsBonds 50 · Cash 50');
            expect(document.querySelector('.v2-today button').textContent).toBe('FrontRunner dip buy');
        });
        it('tripped and unread together: the cell and its sheet say both', async () => {
            const c = await show({ '/api/own': ok({ ...ownFeed, alarms: ownFeed.alarms.map((a) => ({ ...a, state: { ballast2: 'tripped', dip: 'unread' }[a.id] || a.state })) }) });
            await waitFor(() => expect(verdict()).toBe('Ballast in falls1 alarm unread'));
            expect(c.querySelector('.is-alarms').textContent).toBe('Alarms1 tripped · 1 unread');
            fireEvent.click(c.querySelector('.is-alarms'));
            expect((await screen.findByRole('dialog')).querySelector('.v2-aa-title p').textContent).toBe('1 tripped · 1 unread · as of Nov 27');
        });
        it('a failed refresh keeps the last good read, never drops to unread', async () => {
            const calmSig = { split: { main: 71, out: false, totalsOld: false }, centred: { off: 0 } };
            mockRoutes({ '/api/own': ok(ownFeed) });
            const { rerender } = render(<TodayCard sig={calmSig} tick={1} />);
            await waitFor(() => expect(verdict()).toBe('Nothing to do'));
            mockRoutes({ '/api/own': ok({ v: 1, made: null, asof: null, holds: null, near: null, alarms: [], race: null }) });
            rerender(<TodayCard sig={calmSig} tick={2} />);
            await waitFor(() => expect(global.fetch).toHaveBeenCalled());
            await act(async () => { await new Promise((r) => setTimeout(r, 20)); });
            expect(verdict()).toBe('Nothing to do');
            expect(card().querySelector('.is-alarms').textContent).toBe('Alarms4 quiet');
        });
        it('no holds in the feed: Holds N/A and Holds unread, the rest still reads', async () => {
            await show({ '/api/own': ok({ ...ownFeed, holds: null }) });
            await waitFor(() => expect(verdict()).toBe('Holds unread'));
            expect(card().querySelector('.is-holds').textContent).toBe('HoldsN/A');
            fireEvent.click(card().querySelector('.is-holds'));
            expect((await screen.findByRole('dialog')).textContent).toContain('What Main held at the last close.');
        });
        it.each([
            [{ gap: 0, side: 'hot' }, 'Hot ruleon · Nov 27', true, 'Hot day'], [{ gap: 0, side: 'dip' }, 'Dip ruleon · Nov 27', true, 'Dip day'], [null, 'Dip/hot ruleN/A', false, 'Dip/hot unread'],
        ])('Main\'s nearest dip / hot rule %j reads its own words, never the top line\'s signal', async (near, text, lit, said) => {
            const c = await show({ '/api/own': ok({ ...ownFeed, near }) });
            await waitFor(() => expect(verdict()).toBe(said));                              // the verdict agrees with the cell
            expect(c.querySelector('.is-near').textContent).toBe(text);
            expect(c.querySelector('.is-near').classList.contains('is-warn')).toBe(lit);
            fireEvent.click(c.querySelector('.is-near'));
            const d = await screen.findByRole('dialog');
            expect(d.textContent).toContain("Main's closest top dip or hot rule, at the last close.");
            expect(d.textContent).toContain("Main's other rules can change it sooner."); // never sold as Main's closest change
            expect(d.textContent).toContain('Live readings are on NUTS.');
        });
        it('the race sheet: each runner v Main in points, and one line that it is a watch', async () => {
            const c = await show();
            fireEvent.click(c.querySelector('.is-race'));
            const d = await screen.findByRole('dialog');
            expect([...d.querySelectorAll('.v2-tc-row')].map((r) => r.textContent)).toEqual(['v Main, pointsreturnfall', 'Faster dip+1.2−0.4', 'Guard off−0.30.0', 'From scratch0.00.0', 'Simple+0.5+0.2']);
            expect(d.textContent).toContain('A watch, not evidence. Quarterly check.');
        });
        it('the refresh button busts /api/own too; automatic loads do not', async () => {
            const routes = { '/api/history': sheet(), '/api/split': ok(splitSnap), '/api/centred': ok(centredFeed), '/api/own': ok(ownFeed), ...files,
                '/api/market-extra': Promise.resolve({ status: 200, json: async () => ({}) }) };
            Object.defineProperty(routes, '/api/sheets', { get: () => Promise.resolve({ status: 200, json: async () => ({ ...calm }) }) });   // a new answer each load, as live
            mockRoutes(routes);
            render(<DashboardV2 />);
            await waitFor(() => expect(card().querySelector('.is-race').textContent).not.toContain('…'));
            await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
            expect(global.fetch.mock.calls.filter(([u]) => String(u).startsWith('/api/own')).every(([u]) => !/_t=/.test(String(u)))).toBe(true);
            global.fetch.mockClear();
            fireEvent.click(screen.getByLabelText('Refresh all data'));
            await waitFor(() => expect(global.fetch.mock.calls.some(([u]) => /^\/api\/own\?_t=\d+/.test(String(u)))).toBe(true));
        });
        it('a tripped dip alarm: its sheet says what it means in three plain lines; a quiet one does not', async () => {
            const tripDip = { ...ownFeed, alarms: ownFeed.alarms.map((a) => (a.id === 'dip' ? { ...a, state: 'tripped', note: 'low −158 market 55% off high' } : a)) };
            const c = await show({ '/api/own': ok(tripDip) });
            fireEvent.click(c.querySelector('.is-alarms'));
            const lines = [...(await screen.findByRole('dialog')).querySelectorAll('.v2-aa-foot')].map((p) => p.textContent);
            expect(lines).toEqual(['Checked each morning on what you own.', 'Dip engine: the dip buys added up to a loss.', 'Normal only in a crash like 2001 or 2008.', 'Stays lit about 2 months after.']);
        });
        it('the split sheet\'s fine zone says what the tile does: 10 off the target is out (main 80, target 70, band 10)', async () => {
            const c = await show({ '/api/split': ok({ ...splitSnap, main: 80 }) });
            fireEvent.click(c.querySelector('.is-split'));
            const d = await screen.findByRole('dialog');
            expect(d.textContent).toContain('Main above 60 and below 80');
            expect(d.textContent).toContain('Out of the fine zone today.');
        });
        describe('with the charts block (made-up numbers)', () => {
            const feed = { ...chartsFeed, made: new Date().toISOString() };
            const open = async (cell, f = feed) => {
                mockRoutes({ '/api/own': ok(f) });
                render(<TodayCard sig={{ split: { main: 71, other: 'Opposite 3', target: 70, band: 10, asOf: '2026-11-27', out: false, history: [['2026-11-25', 70.2], ['2026-11-26', 71.5], ['2026-11-27', 71]], logFrom: '2026-11-26' }, centred: { off: 0 } }} tick={1} />);
                await waitFor(() => expect(card().querySelector('.is-race').textContent).not.toContain('…'));
                fireEvent.click(card().querySelector(`.is-${cell}`));
                return screen.findByRole('dialog');
            };
            const rows = (d) => [...d.querySelectorAll('.v2-sh-row')].map((r) => r.textContent);
            it('Nearest: every rule on a ruler, the nearest line with its readout, and the stat rows; NUTS is a link', async () => {
                const d = await open('near');
                expect(d.querySelector('.v2-aa-title').textContent).toMatch(/^Dip\/hot rule.* pts · hot side · Nov 27 close$/);
                expect(d.textContent).toContain("Main's other rules can change it sooner.");
                expect(d.querySelector('.v2-tcc-rules').getAttribute('aria-label')).toMatch(/^Main's top rules, points from firing: dip /);
                expect(d.querySelector('.v2-tcc-read').textContent).toBe('Nov 27 · 1.7 pts · hot side');
                expect(rows(d)).toEqual(expect.arrayContaining(['Last dip dayAug 5', 'Last hot dayOct 27', 'On, last yeardip 4 · hot 11 days']));
                expect(within(d).getByRole('link', { name: 'NUTS' }).getAttribute('href')).toBe('https://nuts-sooty.vercel.app');
            });
            it('Nearest read at another close than asof (the price pack a close ahead): no date on the cell or the sheet', async () => {
                const d = await open('near', { ...feed, near: { gap: 5, side: 'hot' } });
                expect(card().querySelector('.is-near').textContent).toBe('Hot rule5.0 pts · hot side');
                expect(d.querySelector('.v2-aa-title').textContent).toBe('Dip/hot rule5.0 pts · hot side');
            });
            it('Holds: today\'s mix, one lane per kind, since / per kind / switches', async () => {
                const d = await open('holds');
                expect(d.querySelector('.v2-tcc-mix').getAttribute('aria-label')).toBe('Today: Bonds 50%, Cash 50%');
                expect([...d.querySelectorAll('.v2-tcc-lanenames span')].map((x) => x.textContent)).toEqual(['Stocks 3x', 'Bonds', 'Cash']);
                expect(rows(d)[0]).toMatch(/^This mix since[A-Z][a-z]{2} \d+ · \d+ closes$/);
                expect(rows(d).at(-1)).toMatch(/^Switches\d+$/);
            });
            it('Split: the fine-zone ruler and the history chart above the rows', async () => {
                const d = await open('split');
                expect(d.querySelector('.v2-tcc-zone').getAttribute('aria-label')).toBe('Main 71%: inside the fine zone, 60 to 80%');
                expect(d.querySelector('.v2-sh svg')).not.toBeNull();
                expect(d.textContent).toContain('Inside the fine zone.');
            });
            it('Alarms: a chart under each read alarm, the dip stats, the live-day legend; a tap says what trips it', async () => {
                const d = await open('alarms');
                expect(d.querySelectorAll('.v2-tcc-plot')).toHaveLength(4);
                expect(rows(d)).toEqual(expect.arrayContaining(['Won' + `${feed.charts.dips.filter((x) => x[1] > 0).length} of 40`, 'Last dip dayJul 28']));
                expect(d.textContent).toContain('Dashed = before the ballast went live · not counted');
                expect(d.querySelector('.v2-tcc-why')).toBeNull();
                fireEvent.click(within(d).getByRole('button', { name: /Ballast slide/ }));
                expect(d.querySelector('.v2-tcc-why').textContent).toBe('Trips when the ballast is down 25%+ in 6 months or 33%+ in 12.');
            });
            // red team r2 29 Nov: a why-line is one line that fits 390 px (no ellipsis), and a quiet row says what trips it, never as a fact
            it('Alarms: the book and dip why-lines fit one short line each; the dip one is worded as the condition', async () => {
                const d = await open('alarms');
                const why = (name) => { fireEvent.click(within(d).getByRole('button', { name })); return [...d.querySelectorAll('.v2-tcc-why')].map((p) => p.textContent); };
                expect(why(/Book v old ballast/)).toEqual(['A strike: in a Main fall, your book ends', "3+ pts behind the old ballast's.", 'Two strikes inside 3 years trips it.']);
                fireEvent.click(within(d).getByRole('button', { name: /Book v old ballast/ }));
                expect(why(/Dip engine/)).toEqual(['Trips when the last 40 dip days add up to a loss.', 'Normal only in a crash like 2001 or 2008.', 'Stays lit about 2 months after.']);
            });
            it('Alarms: a tripped alarm starts open in amber; an unread one is its row only', async () => {
                const f = { ...feed, alarms: feed.alarms.map((a) => ({ ...a, state: { ballast1: 'tripped', ballast3: 'unread' }[a.id] || a.state, note: a.id === 'ballast3' ? 'old ballast behind' : a.note })) };
                const d = await open('alarms', f);
                expect(d.querySelectorAll('.v2-tcc-plot')).toHaveLength(3);
                expect(d.querySelector('.v2-tcc-plot').classList.contains('is-warn')).toBe(true);
                expect(d.querySelector('.v2-tcc-why').textContent).toMatch(/^Trips when/);
            });
            it('Race: progress to the check, a spark per runner, and a tap says what the runner is', async () => {
                const d = await open('race');
                expect(d.querySelector('.v2-tcc-prog').textContent).toBe('Day 0Check Jan 22');
                expect(d.querySelectorAll('.v2-tcc-race svg')).toHaveLength(4);
                fireEvent.click(within(d).getByRole('button', { name: /^Faster dip/ }));
                expect(d.querySelector('.v2-tcc-why').textContent).toBe('Main with a quicker dip rule.');
                expect(d.textContent).toContain('A watch, not evidence. Quarterly check.');
                expect(d.textContent).toContain('ahead on return · fall no bigger · 6+ dip days');
            });
            it('a race with no close yet is not a blank table: it says so, says what each runner is, and what counts at the check', async () => {
                const one = { ...feed, race: { ...feed.race, start: '2026-11-27', day: 0 }, charts: { ...feed.charts, race: { ...feed.charts.race, days: ['2026-11-27'], lead: { r1: [0], r2: [0], r3: [0], r4: [0] } } } };
                const d = await open('race', one);
                expect(d.querySelectorAll('.v2-tcc-race svg')).toHaveLength(0);
                expect(d.textContent).not.toContain('0.0');
                expect(d.textContent).toContain('No close since Nov 27 yet · numbers start after the next');
                expect([...d.querySelectorAll('.v2-tcc-race.is-what')].map((e) => e.textContent)).toEqual(['Faster dipMain with a quicker dip rule.', 'Guard offMain with one hot rule off.', 'From scratchA different tree, built from scratch.', "SimpleMain's top rules on a simple body."]);
                expect(d.textContent).toContain('ahead on return · fall no bigger · 6+ dip days');
            });
        });
        it('a sheet closed after its verdict part went away gives focus to the cell', async () => {
            const tripped = { ...ownFeed, alarms: ownFeed.alarms.map((a) => (a.id === 'ballast2' ? { ...a, state: 'tripped', note: '2 of 2 strikes' } : a)) };
            mockRoutes({ '/api/own': ok(tripped) });
            const calmSig = { split: { main: 71, out: false, totalsOld: false }, centred: { off: 0 } };
            const { rerender } = render(<TodayCard sig={calmSig} tick={1} />);
            const part = await within(card()).findByRole('button', { name: 'Ballast in falls' });
            part.focus();
            fireEvent.click(part);
            await screen.findByRole('dialog');
            mockRoutes({ '/api/own': ok(ownFeed) });
            rerender(<TodayCard sig={calmSig} tick={2} />);
            await waitFor(() => expect(within(card()).queryByRole('button', { name: 'Ballast in falls' })).toBeNull());
            fireEvent.keyDown(document, { key: 'Escape' });
            await waitFor(() => expect(document.activeElement).toBe(card().querySelector('.v2-tc-cell.is-alarms')));
        });
    });

    it('an unread NotSoBoring or FrontRunner (N/A) is no alert on its tile, and no "Dip buy"', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, NotSoBoring: 'N/A', FrontRunner: 'N/A' }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('19.42')).toBeInTheDocument());
        expect(document.querySelectorAll('[data-jump="Indicators"] .v2-signal.is-alert')).toHaveLength(0);
        expect(document.querySelector('[data-jump="Indicators"]').textContent).not.toMatch(/Dip buy/);
    });

    it('NotSoBoring ON > 8.5% (or NEG MOVE) is read: the line can still say Nothing firing (audit C3)', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, NotSoBoring: 'ON > 8.5%' }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('Nothing firing')).toBeInTheDocument());
    });

    it('a stuck AAII 20+ on a stopped sheet is not bullish from today (audit C7)', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, AAIIDiff: '25.00%' }), '/api/history': sheet({}, 8), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('19.42')).toBeInTheDocument());
        await combosSettled();
        await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
        expect(document.querySelector('.v2-today').textContent).not.toMatch(/AAII bullish/);
        expect(document.querySelector('[data-jump="Indicators"]').textContent).not.toMatch(/Bullish to/);
    });

    it('a dated AAII 20+ is bullish to 6 months after its survey, even with the sheet history down', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, AAIIDiff: '25.00%', AAII: { as_of: daysAgo(3) } }), ...files });
        render(<DashboardV2 />);
        const until = new Date(`${plusMonthsIso(daysAgo(3), 6)}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
        await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toBe(`AAII bullish to ${until}`));
    });

    it('a 20+ survey from 7 months ago is not bullish any more', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, AAIIDiff: '25.00%', AAII: { as_of: daysAgo(214) } }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('19.42')).toBeInTheDocument());
        await combosSettled();
        expect(document.querySelector('.v2-today').textContent).not.toMatch(/AAII bullish/);
    });

    it('VIX level with VIX 3M fires, as in the study and the ping (ratio ≥ 1)', async () => {
        mockRoutes({ '/api/sheets': ok({ ...calm, VIX: { current: '20.00', threeMonth: '20.00' } }), '/api/history': sheet(), ...files });
        render(<DashboardV2 />);
        await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toBe('VIX over 3M'));
    });

    it('a feed that failed is not a calm one: no Nothing firing while the combos are unread', async () => {
        mockRoutes({ '/api/sheets': ok(calm) });
        render(<DashboardV2 />);
        await waitFor(() => expect(screen.getByText('19.42')).toBeInTheDocument());
        await combosSettled();
        expect(document.querySelector('.v2-today')).not.toBeNull(); // the line is there, holding its place
        expect(screen.queryByText('Nothing firing')).toBeNull();
    });

    it.each([['failed', undefined], ['hangs', new Promise(() => {})]])('a signal that fires still shows when the combos feed %s', async (_, combos) => {
        mockRoutes({ '/api/sheets': ok({ ...calm, AAIIDiff: '25.00%' }), '/api/history': sheet(), ...(combos && { '/history/spy-daily.json': combos }) }); // a live sheet: AAII is read (audit C7)
        render(<DashboardV2 />);
        await waitFor(() => expect(document.querySelector('.v2-today button')?.textContent).toMatch(/^AAII bullish to [A-Z][a-z]{2} \d+$/));
    });
});

describe.each([
    ['fails outright', () => Promise.reject(new TypeError('Failed to fetch'))],
    ['answers an error', () => Promise.resolve({ status: 200, json: async () => ({ error: 'FRED temporarily unavailable' }) })],
])('a fred feed that %s', (_, fredAnswer) => {
    it('leaves no economy card shimmering: each says unavailable (audit D1)', async () => {
        mockRoutes();
        const base = global.fetch.getMockImplementation();
        global.fetch.mockImplementation((url) => (String(url).startsWith('/api/fred') ? fredAnswer() : base(url)));
        jest.useFakeTimers();
        render(<DashboardV2 />);
        await act(async () => { await jest.advanceTimersByTimeAsync(4000); });
        jest.useRealTimers();
        for (const jump of ['Yield curve', 'Profit margin', 'S&P 500 EPS', 'Bull checklist', 'Economy']) {
            expect([jump, document.querySelector(`[data-jump="${jump}"] .skeleton`)]).toEqual([jump, null]);
            expect([jump, document.querySelector(`[data-jump="${jump}"]`).textContent]).toEqual([jump, expect.stringMatching(/unavailable/i)]);
        }
    });
});

it.each([[false, 1], [true, 0]])('Global markets: a row with stale=%s wears %i new-print marks (audit D2)', async (stale, n) => {
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    const history = { today: '2026-11-01', metrics: { mortgageRate: { baseline: 6.3, dp: 2 } } };
    const extra = { rates: { mortgageRate: { current: 6.85, stale, savedAt: '2026-10-10T12:00:00Z', history: [] } }, fx: {}, commodities: {} };
    mockRoutes({ '/api/market-extra': ok(extra), '/api/history': ok(history) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('[data-jump="Markets"] .v2-mk')).not.toBeNull());
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    expect(document.querySelectorAll('[data-jump="Markets"] [data-mark]')).toHaveLength(n);
});

it('USD/BDT never shows a stale last-good rate as today\'s: it wears the 🕐 tag instead (audit D4)', async () => {
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    const baked = { from: '2016-10-30', t: [0, 1820, 3400, 3653], v: [80, 100, 120, 110] };
    const extra = { fx: { usdbdt: { current: 130, stale: true, savedAt: '2026-10-10T12:00:00Z' } } };
    mockRoutes({ '/v2/usdbdt.json': ok(baked), '/api/market-extra': ok(extra) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('.v2-taka-now')).not.toBeNull());
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    const card = document.querySelector('[data-jump="USD/BDT"]');
    expect(card.querySelector('.v2-taka-now').textContent).toBe('110.00');
    expect(card.textContent).not.toMatch(/All-time high/);
    expect(card.textContent).toMatch(/🕐 Oct 10/);
});

it('USD/BDT\'s live rate is dated New York\'s day: Tue 08:00 in Dhaka (Mon 21:00 ET) replaces Monday\'s point, adds no Tuesday', async () => {
    jest.useFakeTimers({ now: Date.parse('2027-01-12T02:00:00Z'), doNotFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'setImmediate', 'clearImmediate', 'queueMicrotask', 'nextTick', 'requestAnimationFrame', 'cancelAnimationFrame', 'requestIdleCallback', 'cancelIdleCallback', 'performance', 'hrtime'] });
    try {
        const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
        const baked = { from: '2025-01-01', t: [0, 375, 376, 740], v: [90, 100, 50, 110] }; // … Jan 11 2026: 100, Jan 12: 50 … Jan 11 2027: 110
        mockRoutes({ '/v2/usdbdt.json': ok(baked), '/api/market-extra': ok({ fx: { usdbdt: { current: 125 } } }) });
        render(<DashboardV2 />);
        await waitFor(() => expect(document.querySelector('.v2-taka-now')?.textContent).toBe('125.00'));
        // 1Y back from Jan 11 2027 starts at Jan 11 2026 (100): +25%. A point dated Jan 12 would start it at 50: 2.5×.
        expect(document.querySelector('.v2-taka-chg').textContent).toBe('▲ 25.0% 1Y');
    } finally { jest.useRealTimers(); }
});

it('USD/BDT with its history file and the sheet both failing says unavailable, not a skeleton forever', async () => {
    mockRoutes({ '/v2/usdbdt.json': Promise.reject(new TypeError('Failed to fetch')), '/api/market-extra': Promise.resolve({ ok: true, status: 200, json: async () => ({}) }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('[data-jump="USD/BDT"]').textContent).toMatch(/Unavailable · source busy/));
});

it('a market-extra feed that fails outright leaves a tap-to-retry line in Global markets, not an empty card (audit D6)', async () => {
    mockRoutes({ '/api/market-extra': Promise.reject(new TypeError('Failed to fetch')) });
    jest.useFakeTimers();
    render(<DashboardV2 />);
    await act(async () => { await jest.advanceTimersByTimeAsync(4000); });
    jest.useRealTimers();
    expect(document.querySelector('[data-jump="Markets"] .card-unavailable').textContent).toBe('Markets unavailable · tap ↻');
});

it.each([[{ enabled: true, pills: null }], [{ enabled: false }]])('no empty Regime card when jev-pills has no pills: %j (audit D9)', async (jev) => {
    mockRoutes({ '/api/jev-pills': Promise.resolve({ ok: true, status: 200, json: async () => jev }), '/api/market-extra': Promise.resolve({ ok: true, status: 200, json: async () => ({}) }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(global.fetch.mock.calls.some(([u]) => String(u).startsWith('/api/jev-pills'))).toBe(true));
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    expect(document.querySelector('.v2-rg-row')).toBeNull();
});

it('only a side feed landing live never stamps the header "Updated" (audit D10)', async () => {
    mockRoutes({
        '/api/spy': Promise.resolve({ status: 200, json: async () => ({ error: 'SPY temporarily unavailable' }) }),
        '/api/market-extra': Promise.resolve({ status: 200, json: async () => ({ rates: { tnx: { current: 4.1 } } }) }),
    });
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    expect(document.querySelector('header').textContent).not.toMatch(/Updated|just now|ago/);
});

it('a cached last-good answer (_meta.stale) never stamps the header "Updated"', async () => {
    mockRoutes({
        '/api/spy': Promise.resolve({ status: 200, json: async () => ({ ...spyPayload, _meta: { source: 'Polygon', stale: true, hasErrors: true } }) }),
        '/api/market-extra': Promise.resolve({ status: 200, json: async () => ({}) }),
    });
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByText('$612.34')).toBeInTheDocument());   // still drawn: only the stamp waits
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    expect(document.querySelector('header').textContent).not.toMatch(/Updated|just now|ago/);
});

it('the Volatility card reads VIX on its fear zones, with the peak day and how much SPY really moved, and which way', async () => {
    const days = [];
    for (let d = new Date('2026-10-30T12:00:00Z'); days.length < 300; d = new Date(d - 864e5)) if (d.getUTCDay() % 6) days.unshift(d.toISOString().slice(0, 10));
    const dates = days.slice(-253);
    const year = dates.map((_, i) => (i === 100 ? 31.2 : i === 252 ? 19.42 : 14 + (i % 10) / 2));
    const chartHistory = days.map((date, i) => ({ date, price: 600 + (i % 2 ? 3 : -3), ma50: 600, ma200: 600 }));
    const ok = (body) => Promise.resolve({ ok: true, status: 200, json: async () => body });
    const spy = { ticker: 'SPY', iv: 19.42, ivRank1y: 33.8, ivPctile1y: 77.8, rv21: 11.7, vrp: 7.7, live: false, asOf: '2026-10-30' };
    mockRoutes({ '/api/vol': ok({ tickers: [spy], vixYear: year, vixYearDates: dates }), '/api/spy': ok({ ...spyPayload, chartHistory }) });
    render(<DashboardV2 />);
    await waitFor(() => expect(document.querySelector('[data-jump="Volatility"] .v2-ivy-key')).not.toBeNull());
    const card = document.querySelector('[data-jump="Volatility"] .v2-ivy');
    expect(card.querySelector('.v2-ivy-key').textContent).toMatch(/^VIX 19\.4 normalSPY moved \d+\.\d ▲1\.0%$/); // 603 vs 597 21 sessions back
    expect(card.querySelector('.v2-ivy-key em.tone-good').textContent).toBe(' ▲1.0%');
    expect(card.querySelector('.v2-ivy-real').getAttribute('stroke')).toBe('url(#v2-ivy-way)'); // inked by SPY's month, day by day
    expect(card.querySelectorAll('#v2-ivy-way stop').length).toBeGreaterThan(2);
    expect([...card.querySelectorAll('.v2-ivy-zname')].map((e) => e.textContent)).toEqual(expect.arrayContaining(['normal', 'nervous']));
    const peakDay = new Date(`${dates[100]}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
    expect(card.querySelector('.v2-ivy-flag').textContent).toBe(`31 · ${peakDay}`);
    expect(card.querySelector('.v2-ivy-axis').textContent).toMatch(/^[A-Z][a-z]{2} 2025[A-Z][a-z]{2}Now$/);
    const plot = card.querySelector('.v2-ivy-plot');
    plot.getBoundingClientRect = () => ({ left: 0, width: 100, top: 0, height: 150 });
    fireEvent.pointerMove(plot); // jsdom has no PointerEvent, so no clientX: the card must survive it
    expect(card.querySelector('.v2-ivy-read')).toBeNull();
    fireEvent(plot, new MouseEvent('pointermove', { bubbles: true, clientX: 100 }));
    expect(card.querySelector('.v2-ivy-read').textContent).toMatch(/^Oct 30 · VIX 19\.4 · SPY moved \d+\.\d ▲1\.0%$/);
});

it('on a narrow phone the tab row slides so the lit tab stays in view, and back to the start for Now', async () => {
    let seen;
    window.IntersectionObserver = class { constructor(cb, o) { if (o?.rootMargin === '-120px 0px -60% 0px') seen = cb; } observe() {} unobserve() {} disconnect() {} };
    const order = ['Now', 'Signals', 'Market', 'Risk', 'Economy', 'World', 'Crowd'];
    jest.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function w() { return this.classList.contains('v2-tab') ? 60 : 0; });
    jest.spyOn(HTMLElement.prototype, 'offsetLeft', 'get').mockImplementation(function l() { return 62 * order.indexOf(this.textContent); });
    mockRoutes();
    render(<DashboardV2 />);
    const row = document.querySelector('.v2-tabs-row');
    Object.defineProperty(row, 'clientWidth', { value: 300 });
    row.scrollTo = jest.fn((o) => { row.scrollLeft = Math.max(0, o.left); });
    const light = (id) => act(() => seen([{ isIntersecting: true, target: document.getElementById(id), boundingClientRect: { top: 0 } }]));
    light('market'); // already in view: the row stays put
    expect(row.scrollTo).not.toHaveBeenCalled();
    light('crowd');
    expect(row.scrollTo).toHaveBeenLastCalledWith({ left: 62 * 6 - 16, behavior: 'smooth' });
    light('now');
    expect(row.scrollTo).toHaveBeenLastCalledWith({ left: -16, behavior: 'smooth' });
    expect(row.scrollLeft).toBe(0);
    delete window.IntersectionObserver;
});

it('the closed Polymarket card says what its ▲/▼ numbers are, on its title row', async () => {
    mockRoutes();
    render(<DashboardV2 />);
    const title = document.querySelector('[data-jump="Polymarket"] .v2-slot-title');
    expect(title.querySelector('.v2-slot-cap').textContent).toBe('30d change');
    expect(document.querySelector('[data-jump="Polymarket"]').className).toMatch(/is-calm/);
});

it('one open, and each refresh, asks /api/own, /api/split and /api/centred once each (CPU is billed per run)', async () => {
    const sheetsOk = Promise.resolve({ status: 200, json: async () => ({ NotSoBoring: 'ON', FrontRunner: 'BIL (T-Bill ETF)', AAIIDiff: '3.60%' }) });
    writeSnap('sheets', { NotSoBoring: 'ON', FrontRunner: 'BIL (T-Bill ETF)', AAIIDiff: '2.00%' }); // last visit's copy paints first, then the live one lands
    mockRoutes({ '/api/market-extra': Promise.resolve({ status: 200, json: async () => ({}) }), '/api/sheets': sheetsOk });
    const count = () => Object.fromEntries(['/api/own', '/api/split', '/api/centred']
        .map((p) => [p, global.fetch.mock.calls.filter(([u]) => String(u).split('?')[0] === p).length]));
    render(<DashboardV2 />);
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
    expect(count()).toEqual({ '/api/own': 1, '/api/split': 1, '/api/centred': 1 });
    fireEvent.click(screen.getByLabelText('Refresh all data'));
    await waitFor(() => expect(screen.getByLabelText('Refresh all data')).not.toBeDisabled());
    await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
    expect(count()).toEqual({ '/api/own': 2, '/api/split': 2, '/api/centred': 2 });
});
