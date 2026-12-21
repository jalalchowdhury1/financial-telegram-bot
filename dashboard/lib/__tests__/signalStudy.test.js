import { signalEpisodes, signalStudy, spikeStudy, SPIKE_MONTHS, plusMonthsIso, comboSeries, signalStates, SIGNALS, COMBOS, aaiiOutlook } from '../signalStudy';

// SPY: 100 on Jan 1 2020, +1 every day (a trading day every day keeps the math readable)
const spy = Array.from({ length: 500 }, (_, i) => ({ date: new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10), price: 100 + i }));

describe('signalEpisodes', () => {
    it('counts a run of 20+ readings once, and again only after 3 quiet months', () => {
        const eps = signalEpisodes([
            { date: '2020-01-02', value: 21 },
            { date: '2020-01-09', value: 30 }, // same run
            { date: '2020-02-06', value: 5 },
            { date: '2020-04-02', value: 22 }, // 84 days after the last 20+: same episode
            { date: '2020-08-06', value: 25 }, // 126 days quiet: new episode
        ], 20);
        expect(eps).toEqual([{ date: '2020-01-02', value: 21 }, { date: '2020-08-06', value: 25 }]);
    });
});

describe('signalStudy', () => {
    const aaii = [{ date: '2019-06-01', value: 40 }, { date: '2020-01-02', value: 21 }, { date: '2021-03-01', value: 25 }];
    const s = signalStudy(aaii, spy, 6, 20);

    it('skips signals before SPY starts and measures SPY from the signal day to 6 months on', () => {
        expect(s.episodes.map((e) => e.date)).toEqual(['2020-01-02', '2021-03-01']);
        const [done] = s.episodes;
        expect(done.live).toBe(false);
        // Jan 2 (101) → Jul 2 (283)
        expect(done.ret).toBeCloseTo(283 / 101 - 1, 6);
        expect(done.path[0]).toEqual({ x: 0, r: 0 });
        expect(done.path[done.path.length - 1].x).toBeCloseTo(1, 6);
    });

    it('keeps a signal whose window has not ended as live, out of the stats', () => {
        const live = s.episodes[1];
        expect(live.live).toBe(true);
        expect(s.stats.n).toBe(1);
        expect(s.stats.win).toBe(1);
        expect(s.avgPath[s.avgPath.length - 1].r).toBeCloseTo(s.episodes[0].ret, 6);
    });

    it('compares against the same window started on every day', () => {
        // every 6-month window that fits: first one Jan 1 → Jul 1 (100 → 282)
        expect(s.base.n).toBeGreaterThan(300);
        expect(s.base.win).toBe(1);
        expect(s.base.avg).toBeGreaterThan(0);
    });

    it('returns null without data', () => {
        expect(signalStudy([], spy, 6, 20)).toBeNull();
    });
});

describe('spikeStudy', () => {
    const vix = [
        { date: '2019-06-01', value: 40 }, // before SPY starts
        { date: '2020-01-02', value: 31 }, { date: '2020-01-10', value: 45 }, { date: '2020-03-01', value: 50 },
        { date: '2020-05-01', value: 60 }, // same spike (61 quiet days), past its 3-month peak window
        { date: '2021-03-01', value: 33 }, // a new spike, 304 quiet days later; SPY ends 14 May 2021
    ];
    const s = spikeStudy(vix, spy, 30);

    it('lists each spike newest first, with its peak in the 3 months after it first hit the line', () => {
        expect(s.rows.map((r) => [r.date, r.value, r.peak])).toEqual([['2021-03-01', 33, 33], ['2020-01-02', 31, 50]]);
    });

    it('each cell is exactly signalStudy\'s window for that horizon, live until it ends', () => {
        SPIKE_MONTHS.forEach((m, k) => {
            const one = signalStudy(vix, spy, m, 30);
            for (const row of s.rows) {
                const e = one.episodes.find((x) => x.date === row.date);
                expect([row.at[k].ret, row.at[k].live]).toEqual([e.ret, e.live]);
            }
            expect(s.cols[k]).toEqual({ stats: one.stats, base: one.base });
        });
        expect(s.rows[1].at[0].ret).toBeCloseTo(132 / 101 - 1, 6); // Jan 2 (101) → Feb 2 (132)
        expect(s.rows[0].at.map((c) => c.live)).toEqual([false, true, true, true]);
        expect(s.cols.map((c) => c.stats.n)).toEqual([2, 1, 1, 1]);
    });

    it('carries the year\'s path and low for the tap-open row', () => {
        const year = signalStudy(vix, spy, 12, 30).episodes[0];
        expect([s.rows[1].path, s.rows[1].low, s.rows[1].live]).toEqual([year.path, year.low, false]);
        expect(s.rows[0].live).toBe(true);
    });

    it('returns null with no spike or no data', () => {
        expect(spikeStudy([{ date: '2020-01-02', value: 12 }], spy, 30)).toBeNull();
        expect(spikeStudy([], spy, 30)).toBeNull();
        expect(spikeStudy(vix, [], 30)).toBeNull();
    });
});

describe('plusMonthsIso', () => {
    it('stops at the month end instead of rolling into the next month', () => {
        expect(plusMonthsIso('2025-08-31', 6)).toBe('2026-02-28');
        expect(plusMonthsIso('2023-08-31', 6)).toBe('2024-02-29');
        expect(plusMonthsIso('2026-01-15', 6)).toBe('2026-07-15');
    });
});

describe('signalStudy: a SPY gap longer than the horizon (audit C9)', () => {
    it('skips that episode instead of throwing', () => {
        const gap = spy.filter((p) => p.date < '2020-01-02' || p.date > '2020-03-01');
        const out = signalStudy([{ date: '2020-01-05', value: 25 }, { date: '2020-08-06', value: 25 }], gap, 1, 20);
        expect(out.episodes.map((e) => e.date)).toEqual(['2020-08-06']);
    });
});

describe('comboSeries', () => {
    const combo = { legs: [{ key: 'a', line: 20 }, { key: 'b', days: 365, pct: true, line: -15 }] };
    // leg a: weekly-ish readings; leg b: weekly through 2020 at 100, then daily in 2021 at 80 (oil's real spacing change)
    const a = [{ date: '2021-01-04', value: 25 }, { date: '2021-01-11', value: 10 }, { date: '2021-04-01', value: 30 }];
    const day = (y, m, d) => new Date(Date.UTC(y, m, d)).toISOString().slice(0, 10);
    const b = [...Array.from({ length: 53 }, (_, i) => ({ date: day(2020, 0, 1 + 7 * i), value: 100 })),
        ...Array.from({ length: 120 }, (_, i) => ({ date: day(2021, 0, 1 + i), value: 80 }))];
    const out = comboSeries(combo, a, b);
    const on = (d) => out.find((p) => p.date === d);

    it('takes a change against the reading a year earlier by date, never by row', () => {
        expect(out.every((p) => Math.abs(p.legs[1] + 20) < 1e-9)).toBe(true); // a row shift would compare daily 80 with daily 80
    });

    it('scores the weaker leg against its line, and starts when both legs have a reading', () => {
        expect(out[0]).toEqual({ date: '2021-01-04', asOf: '2021-01-04', value: 1.25, legs: [25, expect.any(Number)] });
        expect(on('2021-01-11').value).toBe(0.5);
        expect(on('2021-04-01').value).toBeCloseTo(4 / 3, 9);
    });

    it('asOf = the oldest leg\'s own date: a leg frozen 40 days is never read as today\'s (audit C1)', () => {
        const cu = COMBOS.find((c) => c.id === 'cu');
        const daily = (from, n, f) => Array.from({ length: n }, (_, i) => ({ date: day(2026, 0, from + i), value: f(i) }));
        const claims = daily(1, 305, (i) => 100 - i / 10); // to 2026-11-01
        const usdcad = daily(1, 265, (i) => 1.3 + i / 1000); // stops 2026-09-22
        const pts = comboSeries(cu, claims, usdcad);
        expect(pts.at(-1)).toMatchObject({ date: '2026-11-01', asOf: '2026-09-22' });
        expect(signalStates({ claims, usdcad }, spy).find((g) => g.id === 'cu').asOf).toBe('2026-09-22');
    });

    it('drops days where a leg has not printed for 45+ days', () => {
        expect(on('2021-02-25')).toBeTruthy();
        expect(out.some((p) => p.date > '2021-02-25' && p.date < '2021-04-01')).toBe(false);
    });
});

describe('signalStates', () => {
    it('gives every signal its last fire, newest reading vs its line, and record; a missing file is no fire', () => {
        const aaiiDiff = [{ date: '2020-01-02', value: 25 }, { date: '2020-03-05', value: 4 }, { date: '2020-08-06', value: 21 }, { date: '2020-08-13', value: 10 }];
        const st = signalStates({ aaiiDiff }, spy);
        expect(st.map((g) => g.id)).toEqual(SIGNALS.map((g) => g.id));
        expect(st[0]).toMatchObject({ id: 'aaii', fired: '2020-08-06', asOf: '2020-08-13', share: 0.5, n: 2, win: 1 });
        expect(st[1]).toMatchObject({ id: 'vix', fired: null, asOf: null, share: null, n: 0 });
        expect(st.find((g) => g.id === 'cu')).toMatchObject({ fired: null, share: null });
    });
    it('a young combo is on the card but never pinged', () => {
        expect(COMBOS.filter((c) => c.young).map((c) => c.id)).toEqual(['pf']);
        expect(SIGNALS.map((g) => g.id)).toEqual(['aaii', 'vix', 'fo', 'cu', 'hv', 'pt']);
    });
});

// One rule for v2's AAII tile and v1's pill (20 Dec 2026: v1 said 'Neutral → Jun 2027' where v2 said 'Bullish to May 12').
describe('aaiiOutlook', () => {
    const days = (start, vals) => vals.map((value, i) => ({ date: new Date(Date.parse(`${start}T00:00:00Z`) + i * 864e5).toISOString().slice(0, 10), value }));
    const now = Date.parse('2026-12-17T20:00:00Z'); // Thu 15:00 ET
    it('a 20+ run six weeks ago, today 1.0: bullish to 6 months after its last survey, never neutral', () => {
        const p = days('2026-11-01', [...Array(4).fill(10), ...Array(7).fill(24.5), ...Array(7).fill(21), ...Array(29).fill(1)]); // 20+ Nov 5-18
        expect(aaiiOutlook(p, 1, '2026-12-17', { now })).toEqual({ until: '2027-05-12', fired: { on: '2026-11-05', until: '2027-05-12' }, read: true });
    });
    it('no 20+ run: nothing open, a fresh read', () => {
        expect(aaiiOutlook(days('2026-11-01', Array(47).fill(8)), 8, '2026-12-17', { now })).toEqual({ until: null, fired: null, read: true });
    });
    it('a 20+ survey speaks for 6 months from its day; a stuck one runs out; undated only when its days are recent', () => {
        const quiet = days('2026-11-01', Array(47).fill(8));
        expect(aaiiOutlook(quiet, 25, '2026-12-10', { now }).until).toBe('2027-06-10');
        expect(aaiiOutlook(quiet, 25, '2026-03-12', { now }).until).toBeNull();
        expect(aaiiOutlook(quiet, 25, undefined, { now }).until).toBe('2027-06-17');
        expect(aaiiOutlook([], 25, undefined, { now })).toEqual({ until: null, fired: null, read: false });
    });
});
