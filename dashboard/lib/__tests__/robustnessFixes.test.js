/**
 * @jest-environment node
 *
 * Robustness fixes (20 Dec 2026): a stalled CBOE or Google Sheet can no longer hold its route, the split and
 * rubber-band gists have a timeout, Factor YTD shows on the year's first session, SPY's ex-dividend window starts
 * on the Thursday when the third Friday is a holiday, and one jev-pills sibling's bad body fails only that sibling.
 * Every fetch is mocked; nothing leaves the machine.
 */
jest.mock('fs', () => ({
    ...jest.requireActual('fs'),
    writeFileSync: jest.fn(),
    existsSync: jest.fn(() => false),
    readFileSync: jest.fn(() => { throw new Error('no /tmp in tests'); }),
}));
import * as vol from '../../app/api/vol/route';
import * as history from '../../app/api/history/route';
import { GET as splitGET } from '../../app/api/split/route';
import { GET as rubberGET } from '../../app/api/rubber-band/route';
import { fetchSibling } from '../../app/api/jev-pills/route';
import { computeWindow } from '../factors';
import { exDividendSession } from '../glance';

const hang = () => new Promise(() => {});   // a server that never finishes, and ignores the abort (Next's cache fill)
afterEach(() => { delete global.fetch; jest.useRealTimers(); });

describe('/api/vol: CBOE has a deadline', () => {
    it('a stalled CBOE rejects after 6 s instead of holding the route', async () => {
        jest.useFakeTimers();
        global.fetch = jest.fn(hang);
        const p = vol.fetchCboe('VIX');
        const settled = expect(p).rejects.toThrow(/timed out/);
        await jest.advanceTimersByTimeAsync(6000);
        await settled;
    });
    it('a bad status still throws', async () => {
        global.fetch = jest.fn(async () => ({ ok: false, status: 503, statusText: 'Unavailable' }));
        await expect(vol.fetchCboe('VIX')).rejects.toThrow(/503/);
    });
    it('keeps trading sessions only: a holiday row Cboe dates (Juneteenth) never enters the series', async () => {
        const csv = 'DATE,OPEN,HIGH,LOW,CLOSE\n06/18/2026,15,16,14,15.5\n06/19/2026,15,16,14,17.9\n06/22/2026,15,16,14,16.1\n';
        global.fetch = jest.fn(async () => ({ ok: true, text: async () => csv }));
        expect((await vol.fetchCboe('VIX')).map((p) => p.date)).toEqual(['2026-06-18', '2026-06-22']);
    });
    it('declares a maxDuration that fits its worst case (~96 s)', () => {
        expect(vol.maxDuration).toBeGreaterThanOrEqual(100);
        expect(vol.maxDuration).toBeLessThanOrEqual(300);
    });
});

describe('/api/history: the sheet has a deadline Next cannot ignore', () => {
    it('a stalled sheet ends at 12 s with the empty digest', async () => {
        jest.useFakeTimers();
        global.fetch = jest.fn(hang);
        const p = history.GET(new Request('http://x/api/history'));
        await jest.advanceTimersByTimeAsync(12500);
        const body = await (await p).json();
        expect(body.metrics).toEqual({});
        expect(history.maxDuration).toBe(30);
    });
});

describe('split and rubber-band gists time out at 8 s', () => {
    it.each([['split', splitGET], ['rubber-band', rubberGET]])('%s passes a timeout signal', async (name, GET) => {
        global.fetch = jest.fn(async () => ({ ok: false, status: 500, json: async () => ({}) }));
        await GET(new Request(`http://x/api/${name}`));
        expect(global.fetch.mock.calls[0][1].signal).toBeInstanceOf(AbortSignal);
    });
});

describe('Factor YTD on the first session of a year', () => {
    const series = [
        { date: '2026-12-29', f: 100, b: 100 }, { date: '2026-12-30', f: 101, b: 100 },
        { date: '2026-12-31', f: 102, b: 100 }, { date: '2027-01-04', f: 104.04, b: 101 },
    ];
    it('two points (31 Dec close + today) make a YTD window', () => {
        const w = computeWindow(series, 'YTD');
        expect(w).toMatchObject({ from: '2026-12-31', to: '2027-01-04', f: 2, b: 1, rel: 0.99 });
        expect(w.spark).toEqual([0, 0.99]);
    });
    it('other windows still need three points', () => {
        expect(computeWindow(series.slice(2), '1M')).toBeNull();
    });
});

describe('exDividendSession: a holiday third Friday moves the ex-date to Thursday', () => {
    const at = (d) => new Date(`${d}T16:00:00Z`);   // noon in New York
    it.each([
        ['2026-06-18', true],    // Thu before Juneteenth (Fri 19 Jun 2026)
        ['2027-06-17', true],    // Thu before Juneteenth (Fri 18 Jun 2027)
        ['2026-06-22', true],    // the Monday after still shows that move
        ['2026-12-18', true],    // an ordinary third Friday
        ['2026-12-17', false],   // an ordinary Thursday before it
        ['2026-12-10', false],   // any other Thursday
    ])('%s → %s', (d, want) => expect(exDividendSession(at(d))).toBe(want));
});

describe('jev-pills: one sibling with a bad body fails alone', () => {
    it('a body that will not parse is null, not a rejection', async () => {
        global.fetch = jest.fn(async () => ({ ok: true, json: () => Promise.reject(new SyntaxError('Unexpected token <')) }));
        await expect(fetchSibling('http://x', '/api/spy', new Set())).resolves.toBeNull();
    });
});
