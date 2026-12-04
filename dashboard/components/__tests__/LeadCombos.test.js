import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import LeadCombos from '../LeadCombos';
import { loadFwd } from '../ValuationLens';

jest.mock('../MarkProvider', () => ({ useSeries: () => null }));
jest.mock('../ValuationLens', () => ({ loadFwd: jest.fn() }));

// 501 daily readings ending today; `steps` = [[days ago, value], …] changes the value from that day on
const DAY = 86400000;
const from = new Date(Date.now() - 500 * DAY).toISOString().slice(0, 10);
const file = (base, steps = []) => ({
    from, t: Array.from({ length: 501 }, (_, i) => i),
    v: Array.from({ length: 501 }, (_, i) => steps.reduce((v, [ago, x]) => (i >= 500 - ago ? x : v), base)),
});
const FILES = {
    aaiiDiff: file(5), cl: file(100), // fear + oil: neither leg lit
    claims: file(100, [[420, 88], [360, 100], [30, 90]]), usdcad: file(1.3, [[420, 1.4], [360, 1.3], [30, 1.4]]), // fired 420 and 30 days ago
    vixCurrent: file(30), housing: file(1500), // VIX lit, housing flat
    peRatio: file(25), tnx: file(4),
    'spy-daily': { from, t: Array.from({ length: 501 }, (_, i) => i), v: Array.from({ length: 501 }, (_, i) => 100 + i / 10) },
};

const serve = (files) => {
    global.fetch = jest.fn((url) => {
        const key = String(url).match(/\/history\/(.+)\.json/)?.[1];
        return Promise.resolve(key in files ? { ok: true, json: async () => files[key] } : { ok: false });
    });
};
beforeEach(() => { serve(FILES); loadFwd.mockResolvedValue(null); });
// FactSet reports 200 and 3 days ago: SPY rose 100 → 150 while the forward P/E fell 20 → 16 (≈ −8% in 3 months)
const ago = (n) => new Date(Date.now() - n * DAY).toISOString().slice(0, 10);
const FWD_ROWS = [{ date: ago(200), pe: 20, a5: 19, a10: 18 }, { date: ago(3), pe: 16, a5: 19, a10: 18 }];
// The same files, ending 8 days ago: the sheet that should carry them to today has stopped (or not landed yet).
const OLD = Object.fromEntries(Object.entries(FILES).map(([k, f]) => [k, { ...f, from: new Date(Date.parse(f.from) - 8 * DAY).toISOString().slice(0, 10) }]));

const row = (name) => screen.getByText(name).closest('button');

it('shows each pair: both legs against their lines, its record, and today', async () => {
    render(<LeadCombos spy={null} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump').textContent).toMatch(/Bullish to/));
    const cu = row('Jobs fine + CAD slump');
    expect(cu.className).toMatch(/is-on/);
    expect(cu.querySelectorAll('.v2-cb-leg.is-lit')).toHaveLength(2);
    expect(cu.querySelector('.v2-cb-rec').textContent).toMatch(/^\+\d+% 1×$/); // the 30-day-old one is still live, out of the record
    expect(row('Fear + oil crash').querySelector('.v2-cb-now').textContent).toBe('0 of 2');
    expect(row('Panic + housing boom').querySelector('.v2-cb-now').textContent).toBe('1 of 2');
    expect(row('Selloff + falling rates').querySelector('.v2-cb-now').textContent).toBe('0 of 2');
});

it('a tap opens the proof for that pair', async () => {
    render(<LeadCombos spy={null} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump')).not.toBeDisabled());
    fireEvent.click(row('Jobs fine + CAD slump'));
    expect(await screen.findByRole('dialog', { name: 'Jobs fine + CAD slump' })).toBeInTheDocument();
});

it('a pair whose newest reading is over 5 days old says N/A and is unread for the top line; a fire stays true', async () => {
    serve(OLD);
    const onState = jest.fn();
    render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(screen.getAllByText('N/A')).toHaveLength(4));
    expect(row('Jobs fine + CAD slump').querySelector('.v2-cb-now').textContent).toMatch(/^Bullish to /); // fired 38 days ago
    const [fo, cu, hv, pt, pf] = onState.mock.calls.at(-1)[0];
    expect([fo, hv, pt, pf]).toEqual([null, null, null, undefined]); // the young pair: only while it fires
    expect(cu).toEqual({ jump: 'Lead combos', fire: expect.stringMatching(/^Jobs fine \+ CAD slump bullish to /) });
});

it('a pair with one leg frozen 40 days says N/A, though the other leg runs to today (audit C1)', async () => {
    const cut = (f, n) => ({ ...f, t: f.t.slice(0, -n), v: f.v.slice(0, -n) });
    serve({ ...FILES, usdcad: cut(FILES.usdcad, 40) });
    const onState = jest.fn();
    render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump').querySelector('.v2-cb-now').textContent).toBe('N/A'));
    expect(onState.mock.calls.at(-1)[0][1]).toBeNull();
});

it('a pair past both lines for 8+ months is still firing: its fire runs 6 months from today (audit C2)', async () => {
    const trend = (base, r) => ({ ...FILES.claims, v: FILES.claims.v.map((_, i) => base * Math.exp((r * i) / 91)) });
    serve({ ...FILES, claims: trend(100, -0.1), usdcad: trend(1.3, 0.05) }); // −9.5% and +5.1% in every 3 months, for 16 months
    const onState = jest.fn();
    render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump').querySelector('.v2-cb-now').textContent).toMatch(/^Bullish to /));
    expect(onState.mock.calls.at(-1)[0][1]).toMatchObject({ fire: expect.stringMatching(/^Jobs fine \+ CAD slump bullish to /) });
});

it('waits (…) while the sheet is on its way, instead of N/A on old files', async () => {
    serve(OLD);
    const { rerender } = render(<LeadCombos spy={null} waiting />);
    await act(async () => { await new Promise((r) => setTimeout(r, 20)); });
    expect(screen.getAllByText('…')).toHaveLength(4);
    rerender(<LeadCombos spy={null} />);
    expect(screen.getAllByText('N/A')).toHaveLength(4);
});

it('unmounting (a crash, a refresh) leaves the top line unread, never the last state', async () => {
    const onState = jest.fn();
    const { unmount } = render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(onState.mock.calls.at(-1)?.[0]?.[1]?.fire).toMatch(/^Jobs fine \+ CAD slump bullish to /));
    unmount();
    expect(onState).toHaveBeenLastCalledWith(null);
});

it('the young pair: tagged young, its forward P/E leg built from FactSet rows + SPY; in the top line only while it fires', async () => {
    loadFwd.mockResolvedValue(FWD_ROWS);
    const onState = jest.fn();
    const { unmount } = render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(row('Fwd selloff + rates').querySelector('.v2-cb-now').textContent).toBe('1 of 2'));
    const pf = row('Fwd selloff + rates');
    expect(pf.querySelector('.v2-cb-young').textContent).toBe('young');
    expect(pf.querySelector('.v2-cb-leg.is-lit').textContent).toMatch(/^Fwd P\/E 3m −7\.\d% → −6\.5%/);
    expect(onState.mock.calls.at(-1)[0]).toHaveLength(4); // quiet: never holds back "Nothing firing"
    fireEvent.click(pf);
    expect(await screen.findByRole('dialog', { name: 'Fwd selloff + rates' })).toBeInTheDocument();
    unmount();

    serve({ ...FILES, tnx: file(4, [[60, 3.5]]) }); // the 10Y fell 0.5 pts 60 days ago: both legs past their lines
    render(<LeadCombos spy={null} onState={onState} />);
    await waitFor(() => expect(row('Fwd selloff + rates').querySelector('.v2-cb-now').textContent).toMatch(/^Bullish to /));
    expect(onState.mock.calls.at(-1)[0][4]).toMatchObject({ jump: 'Lead combos', fire: expect.stringMatching(/^Fwd selloff \+ rates bullish to /) });
});

it('Track record lists every fire, the ones since the pairs were picked on top, and a row opens that proof', async () => {
    render(<LeadCombos spy={null} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump').textContent).toMatch(/Bullish to/));
    fireEvent.click(screen.getByRole('button', { name: 'Track record' }));
    const sheet = await screen.findByRole('dialog', { name: 'Track record' });
    const lines = [...sheet.querySelectorAll('.v2-cr-row')];
    expect(lines.length).toBeGreaterThan(0);
    expect(lines.map((l) => l.firstChild.textContent)).toEqual([...lines].map((l) => l.firstChild.textContent).sort((a, b) => new Date(b) - new Date(a))); // newest first
    expect(sheet.querySelectorAll('.v2-cr-row:not(.is-old)').length).toBe(lines.filter((l) => new Date(l.firstChild.textContent) > new Date('2026-10-31T23:59:59Z')).length);
    expect(sheet.querySelector('.v2-aa-title p').textContent).toMatch(/^Since picked Oct 31, 2026 · \d+ fired · \d+ finished/);
    fireEvent.click(lines[0]);
    expect(await screen.findByRole('dialog', { name: lines[0].querySelector('.v2-cr-name').textContent })).toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: 'Track record' })).toBeNull();
});

it('Track record shows a fire newer than the last SPY close as new, not missing', async () => {
    const spy = FILES['spy-daily'];
    serve({ ...FILES, 'spy-daily': { ...spy, t: spy.t.slice(0, 461), v: spy.v.slice(0, 461) } }); // SPY stops 40 days ago
    render(<LeadCombos spy={null} />);
    await waitFor(() => expect(row('Jobs fine + CAD slump').textContent).toMatch(/Bullish to/));
    fireEvent.click(screen.getByRole('button', { name: 'Track record' }));
    const top = (await screen.findByRole('dialog', { name: 'Track record' })).querySelector('.v2-cr-row');
    expect(top.querySelector('.v2-cr-name').textContent).toBe('Jobs fine + CAD slump'); // the 30-day-old fire
    expect(top.lastChild.textContent).toBe('new');
});

it('says N/A when a file is missing, and never crashes', async () => {
    delete FILES.tnx;
    render(<LeadCombos spy={null} />);
    await waitFor(() => expect(screen.getAllByText('N/A')).toHaveLength(5));
});
