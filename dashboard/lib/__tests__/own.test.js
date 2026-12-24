/**
 * @jest-environment node
 *
 * Own watch: the allow-list that rebuilds the public feed, its 30 h unread rule / freshness item, /api/own (good,
 * junk stripped, bad, gist down → last good, nothing at all → unread), and the Today card's verdict. Synthetic feeds only.
 */
import fs from 'fs';
import { publicOwn, validateOwn } from '../own';
import { ownItem, ownStale } from '../servedFreshness';
import { saveLastGood, loadLastGood } from '../store';
import { todayVerdict, ownRead, nearText, holdsText } from '../../components/TodayCard';
import { strikes, holdStats, mixOf, closest, dipStats, liveFrom } from '../../components/TodayCharts';
import { GET, POST } from '../../app/api/own/route';
import { CDN_POLICY, cacheHeaders, DEGRADED_MAX_AGE } from '../cdn';
import fixture from './own.fixture.json';
import withCharts from './own.charts.fixture.json';

const NOW = Date.parse('2026-11-28T12:00:00Z');

describe('publicOwn: the allow-list', () => {
    it('keeps the contract fixture as is, charts and all (the morning job wrote it: ~/.local/bin/test_own_watch.py builds the same file)', () => {
        expect(publicOwn(fixture, NOW)).toEqual({ ...fixture, src: null });
        expect(Object.keys(fixture.charts)).toEqual(['cal', 'live', 'holds', 'rules', 'near', 'on', 'dips', 'slide', 'fall', 'book', 'race']);
        expect(publicOwn({ ...fixture, charts: undefined }, NOW).charts).toBeNull();
    });
    it('drops every field it does not know, at every level', () => {
        const junk = { ...fixture, sid: 'ABCDEF123', dollars: 123456, conditions: ['AAA RSI(10) < 30'],
            alarms: fixture.alarms.map((a) => ({ ...a, threshold: 30, ticker: 'AAA' })),
            race: { ...fixture.race, symphony: 'xyz', rows: fixture.race.rows.map((r) => ({ ...r, sid: 'abc', usd: 99 })) } };
        const out = publicOwn(junk, NOW);
        expect(out).toEqual({ ...fixture, src: null });
        expect(JSON.stringify(out)).not.toMatch(/"sid"|dollars|conditions|threshold|ticker|symphony|usd|AAA|ABCDEF/);
    });
    it('relays src only as the exact word backup (the job\'s own engine stood in for Composer); anything else reads null, never fails the feed', () => {
        expect(publicOwn({ ...fixture, src: 'backup' }, NOW).src).toBe('backup');
        for (const src of [undefined, null, 'Backup', 'backup ', 'composer', 1, true, { a: 1 }, ['backup']]) expect(publicOwn({ ...fixture, src }, NOW).src).toBeNull();
    });
    it.each([
        ['v != 1', { ...fixture, v: 2 }],
        ['no made', { ...fixture, made: undefined }],
        ['made as free text', { ...fixture, made: 'yesterday' }],
        ['made far in the future', { ...fixture, made: '2026-12-30T06:25:00-05:00' }],
        ['made with 10 fraction digits', { ...fixture, made: '2026-11-28T06:25:40.1234567890-05:00' }],
        ['made with a 5,000-digit fraction', { ...fixture, made: `2026-11-28T06:25:40.${'1'.repeat(5000)}Z` }],
        ['made on 30 Feb', { ...fixture, made: '2026-02-30T06:25Z', asof: '2026-02-27' }],
        ['no alarms', { ...fixture, alarms: [] }],
        ['an unknown alarm state', { ...fixture, alarms: [{ ...fixture.alarms[0], state: 'fine' }] }],
        ['a ticker in an alarm name', { ...fixture, alarms: [{ ...fixture.alarms[0], name: 'SOXL slide' }] }],
        ['a name too long', { ...fixture, alarms: [{ ...fixture.alarms[0], name: 'x'.repeat(29) }] }],
        ['a full-width name', { ...fixture, alarms: [{ ...fixture.alarms[0], name: 'Ｂａｌｌａｓｔ slide' }] }],
        ['two alarms with one id', { ...fixture, alarms: [fixture.alarms[0], { ...fixture.alarms[1], id: fixture.alarms[0].id }] }],
    ])('refuses a feed with %s', (_, s) => {
        expect(publicOwn(s, NOW)).toBeNull();
        expect(validateOwn(s, NOW)).toBe(false);
    });
    const withAlarm = (i, a) => ({ ...fixture, alarms: fixture.alarms.map((x, j) => (j === i ? { ...x, ...a } : x)) });
    it('a note off the job\'s list fails the whole feed (conditions, dollars, a lone $, empty, too long)', () => {
        for (const note of ['AAA under 30', 'RSI(10) < 30', '$12,000 down', '$', '', 'x'.repeat(29), '€12,345', '12,345 usd', 'ｄｏｗｎ 3%', 'a_b',
            'fell 12400 usd', 'rsi 10 below 30', 'low 40', '6 months 11%', '3 of 2 strikes', 'low −5 market 9% off high now']) {
            expect(publicOwn(withAlarm(0, { note }), NOW)).toBeNull();
        }
    });
    it('every note the job can write passes as written, on any alarm', () => {
        const notes = ['6 months +11%', '6 months −23%', '0 of 2 strikes', '1 of 2 strikes', '2 of 2 strikes', 'last 40 dip days +165', 'last 40 dip days −0',
            'low −158', 'low −158 market 55% off high', 'low +3', 'price pack behind', 'not read', 'Main rules changed', 'old ballast not served',
            'old ballast behind', 'history short', 'numbers old'];
        for (let i = 0; i < 4; i++) for (const note of notes) expect(publicOwn(withAlarm(i, { state: 'tripped', note }), NOW).alarms[i]).toEqual({ ...fixture.alarms[i], state: 'tripped', note });
    });
    it.each([
        ['a lowercase made-up ticker as a name', withAlarm(0, { name: 'aaa under 30' })],
        ['a mixed-case made-up ticker as a name', withAlarm(0, { name: 'Bbbq rsi 79' })],
        ['spaced capitals as a name', withAlarm(0, { name: 'A A A' })],
        ['another alarm\'s name', withAlarm(0, { name: 'Dip engine' })],
        ['a name 28 chars of minus signs', withAlarm(0, { name: '−'.repeat(28) })],
        ['an unknown alarm id', withAlarm(0, { id: 'ballast9' })],
        ['an uppercase alarm id', withAlarm(0, { id: 'BALLAST1' })],
        ['a prototype key as an id', withAlarm(0, { id: 'constructor' })],
        ['a state in capitals', withAlarm(0, { state: 'Tripped' })],
        ['three alarms', { ...fixture, alarms: fixture.alarms.slice(0, 3) }],
        ['five alarms', { ...fixture, alarms: [...fixture.alarms, fixture.alarms[0]] }],
        ['nine alarms', { ...fixture, alarms: Array(9).fill(fixture.alarms[0]) }],
        ['one alarm twice (four in all)', { ...fixture, alarms: [fixture.alarms[0], fixture.alarms[0], fixture.alarms[2], fixture.alarms[3]] }],
        ['a made-up ticker as a runner name', { ...fixture, race: { ...fixture.race, rows: fixture.race.rows.map((r, i) => (i ? r : { ...r, name: 'aaa' })) } }],
        ['a runner off the list', { ...fixture, race: { ...fixture.race, rows: [...fixture.race.rows.slice(0, 3), { id: 'r5', name: 'Simple', vs: 0, fall: 0 }] } }],
        ['a runner twice', { ...fixture, race: { ...fixture.race, rows: [...fixture.race.rows, fixture.race.rows[0]] } }],
        ['60 runners', { ...fixture, race: { ...fixture.race, rows: Array(60).fill(fixture.race.rows[0]) } }],
        ['a holds kind twice', { ...fixture, holds: [{ kind: 'cash', pct: 50 }, { kind: 'cash', pct: 50 }] }],
        ['seven holds', { ...fixture, holds: Array(7).fill({ kind: 'cash', pct: 10 }) }],
        ['60 holds', { ...fixture, holds: Array(60).fill({ kind: 'cash', pct: 2 }) }],
        ['asof that is no calendar date', { ...fixture, asof: '9999-99-99' }],
        ['asof 30 Feb', { ...fixture, asof: '2026-02-30' }],
        ['asof after the day it was made', { ...fixture, asof: '2026-11-29' }],
    ])('refuses a feed with %s', (_, s) => expect(publicOwn(s, NOW)).toBeNull());
    it('every runner on the list passes, in any order', () => {
        const rows = [...fixture.race.rows].reverse();
        expect(publicOwn({ ...fixture, race: { ...fixture.race, rows } }, NOW).race.rows.map((r) => r.id)).toEqual(['r4', 'r3', 'r2', 'r1']);
        expect(publicOwn({ ...fixture, asof: '2026-11-28' }, NOW).asof).toBe('2026-11-28');   // made that same morning
        expect(publicOwn({ ...fixture, made: '2026-11-28T06:25:40.123456789-05:00' }, NOW).made).toBe('2026-11-28T06:25:40.123456789-05:00');   // up to 9 fraction digits
    });
    it('near: a gap above 0 never rounds down to 0 ("on"); 0 stays 0', () => {
        expect(publicOwn({ ...fixture, near: { gap: 0.04, side: 'dip' } }, NOW).near).toEqual({ gap: 0.1, side: 'dip' });
        expect(publicOwn({ ...fixture, near: { gap: 0.001, side: 'hot' } }, NOW).near).toEqual({ gap: 0.1, side: 'hot' });
        expect(publicOwn({ ...fixture, near: { gap: 0, side: 'dip' } }, NOW).near).toEqual({ gap: 0, side: 'dip' });
    });
    it('near: gap 0..100 rounded to 1 decimal, side dip or hot; anything else (or missing) is null, the feed still reads', () => {
        expect(publicOwn({ ...fixture, near: { gap: 11.14, side: 'hot', ticker: 'AAA', level: 30 } }, NOW).near).toEqual({ gap: 11.1, side: 'hot' });
        const { near: _, ...without } = fixture;
        for (const n of [undefined, null, { gap: -1, side: 'dip' }, { gap: 101, side: 'dip' }, { gap: '4', side: 'dip' }, { gap: NaN, side: 'dip' }, { gap: 4, side: 'DIP' }, { gap: 4 }]) {
            const out = publicOwn(n === undefined ? without : { ...fixture, near: n }, NOW);
            expect(out.near).toBeNull();
            expect(out.alarms).toHaveLength(4);
        }
    });
    it('holds summing to 95..105 pass (rounding), outside that they are dropped alone', () => {
        expect(publicOwn({ ...fixture, holds: [{ kind: 'bonds', pct: 50 }, { kind: 'cash', pct: 45 }] }, NOW).holds).toHaveLength(2);
        expect(publicOwn({ ...fixture, holds: [{ kind: 'bonds', pct: 55 }, { kind: 'cash', pct: 50 }] }, NOW).holds).toHaveLength(2);
    });
    it('holds: 1 to 6 known kinds with whole-number shares; anything else (or missing) is null, the feed still reads', () => {
        expect(publicOwn({ ...fixture, holds: [{ kind: 'stocks', pct: 100, ticker: 'AAA' }] }, NOW).holds).toEqual([{ kind: 'stocks', pct: 100 }]);
        const { holds: _, ...without } = fixture;
        for (const h of [undefined, null, [], [{ kind: 'gold', pct: 50 }], [{ kind: 'bonds', pct: 50.5 }], [{ kind: 'bonds', pct: 101 }], [{ kind: 'bonds', pct: -1 }],
            [{ kind: 'bonds' }], 'bonds', [{ kind: 'bonds', pct: 50 }, { kind: 'cash', pct: 44 }], [{ kind: 'bonds', pct: 60 }, { kind: 'cash', pct: 46 }]]) {
            const out = publicOwn(h === undefined ? without : { ...fixture, holds: h }, NOW);
            expect(out.holds).toBeNull();
            expect(out.alarms).toHaveLength(4);
        }
    });
    it('a broken race is dropped alone; the alarms still read', () => {
        for (const race of [null, { ...fixture.race, rows: [] }, { ...fixture.race, rows: [{ ...fixture.race.rows[0], vs: 'up' }] }, { ...fixture.race, day: -1 },
            { ...fixture.race, start: '2026-99-99' }, { ...fixture.race, start: '2026-02-30' }, { ...fixture.race, start: '2026-11-28' }]) {   // the last: after asof
            const out = publicOwn({ ...fixture, race }, NOW);
            expect(out.race).toBeNull();
            expect(out.alarms).toHaveLength(4);
        }
    });
});

describe('publicOwn: the optional charts block (each part checked and dropped alone)', () => {
    const C = withCharts.charts, N = C.cal.length;
    const PARTS = ['cal', 'live', 'holds', 'rules', 'near', 'on', 'dips', 'slide', 'fall', 'book', 'race'];
    const out = (charts, extra = {}) => publicOwn({ ...withCharts, ...extra, charts }, NOW);
    const set = (k, v) => out({ ...C, [k]: v });
    const kept = (o) => PARTS.filter((k) => o.charts?.[k]);
    it('a good block passes whole, rebuilt from the allow-list (junk dropped at every level)', () => {
        expect(out(C).charts).toEqual(C);
        const junk = out({ ...C, sid: 'ABC', holds: { ...C.holds, tickers: ['AAA'] }, slide: { ...C.slide, fund: 'AAA' }, race: { ...C.race, sid: 'x' } });
        expect(junk.charts).toEqual(C);
        expect(JSON.stringify(junk)).not.toMatch(/"sid"|tickers|"fund"|AAA/);
    });
    it('missing or not an object → charts null, the feed reads', () => {
        for (const c of [undefined, null, 'x', 3, []]) { const o = out(c); expect(o.charts).toBeNull(); expect(o.alarms).toHaveLength(4); }
    });
    it.each([
        ['one day', C.cal.slice(-1)], ['121 days', ['2026-06-01', ...C.cal]], ['a day that is no date', [...C.cal.slice(0, -2), '2026-02-30', C.cal[N - 1]]],
        ['days not increasing', [C.cal[1], C.cal[0], ...C.cal.slice(2)]], ['a repeated day', [...C.cal.slice(0, -2), C.cal[N - 3], C.cal[N - 1]]],
        ['last day not asof', C.cal.slice(0, -1)], ['not an array', 'cal'],
    ])('a bad cal (%s) drops cal and every part counted on it; the rest survive', (_, cal) => {
        const o = set('cal', cal);
        expect(kept(o)).toEqual(['live', 'rules', 'on', 'dips', 'race']);
        expect(o.alarms).toHaveLength(4);
        expect(o.race).not.toBeNull();
    });
    it('a short history (2 days) passes', () => {
        const cal = C.cal.slice(-2), cut = (a) => a.slice(-2);
        const o = out({ ...C, cal, holds: { ...C.holds, pct: cut(C.holds.pct) }, near: { gap: cut(C.near.gap), side: C.near.side.slice(-2) },
            slide: { ...C.slide, r6: cut(C.slide.r6) }, fall: { ...C.fall, main: cut(C.fall.main) }, book: { vs: cut(C.book.vs) } });
        expect(kept(o)).toEqual(PARTS);
    });
    const bad = {
        live: ['2026-02-30', 'soon', 20261123, ['2026-11-23'], '2026-11-28'],   // the last: after asof
        holds: [{ ...C.holds, kinds: ['stocks', 'gold', 'cash'] }, { ...C.holds, kinds: ['stocks', 'stocks', 'cash'] }, { ...C.holds, kinds: [] },
            { ...C.holds, pct: C.holds.pct.slice(1) }, { ...C.holds, pct: [[50, 40, 0], ...C.holds.pct.slice(1)] }, { ...C.holds, pct: [[50.5, 49.5, 0], ...C.holds.pct.slice(1)] },
            { ...C.holds, pct: [[50, 50], ...C.holds.pct.slice(1)] }, { ...C.holds, pct: [[101, 0, 0], ...C.holds.pct.slice(1)] }],
        rules: [{ ...C.rules, dip: [] }, { ...C.rules, dip: [5, 3] }, { ...C.rules, hot: Array(13).fill(1) }, { ...C.rules, dip: [-1] }, { ...C.rules, hot: [101] }, { ...C.rules, dip: ['1'] }, { dip: C.rules.dip }],
        near: [{ ...C.near, gap: C.near.gap.slice(1) }, { ...C.near, side: C.near.side.slice(1) }, { ...C.near, gap: [101, ...C.near.gap.slice(1)] },
            { ...C.near, side: `x${C.near.side.slice(1)}` }, { ...C.near, gap: [null, ...C.near.gap.slice(1)] }, { ...C.near, side: ['h'] }],
        on: [{ ...C.on, dip: { last: '2026-02-30', year: 4 } }, { ...C.on, hot: { last: '2026-11-29', year: 4 } }, { ...C.on, hot: { last: null, year: 253 } }, { ...C.on, hot: { last: null, year: 1.5 } }, { dip: C.on.dip }],
        dips: [[], Array(41).fill(C.dips[0]), [C.dips[1], C.dips[0]], [[C.dips[0][0], 1000]], [['2026-13-01', 1]], [[C.dips[0][0], '4']], [...C.dips, ['2026-11-29', 1]].slice(-40)],   // the last, as in on and race: after the day the feed was made
        slide: [{ ...C.slide, r6: C.slide.r6.slice(1) }, { ...C.slide, line: 25 }, { ...C.slide, line12: 0 }, { ...C.slide, r12: 'x' }, { ...C.slide, r6: [1000, ...C.slide.r6.slice(1)] }],
        fall: [{ ...C.fall, main: [1, ...C.fall.main.slice(1)] }, { ...C.fall, main: [-101, ...C.fall.main.slice(1)] }, { ...C.fall, line: 15 }, { ...C.fall, main: C.fall.main.slice(1) }],
        book: [{ vs: C.book.vs.slice(1) }, { vs: [1000, ...C.book.vs.slice(1)] }, { vs: [null, ...C.book.vs.slice(1)] }],
        race: [{ ...C.race, days: [] }, { ...C.race, days: [C.race.days[1], C.race.days[0], ...C.race.days.slice(2)] }, { ...C.race, check: 'soon' },
            { ...C.race, check: '2027-02-30' }, { ...C.race, check: withCharts.race.start }, { ...C.race, days: [...C.race.days.slice(0, -1), '2026-11-29'] },   // check not after the start; a day after the feed was made
            { ...C.race, lead: { ...C.race.lead, r5: C.race.lead.r1 } }, { ...C.race, lead: { r1: C.race.lead.r1 } }, { ...C.race, lead: { ...C.race.lead, r2: C.race.lead.r2.slice(1) } }],
    };
    it('a date one close past asof stays: the price pack can be a day ahead of the curves (made on the 28th, asof the 27th)', () => {
        for (const [k, v] of [['on', { ...C.on, hot: { last: '2026-11-28', year: 4 } }], ['dips', [...C.dips, ['2026-11-28', 1]].slice(-40)], ['race', { ...C.race, days: [...C.race.days.slice(0, -1), '2026-11-28'] }]]) {
            expect(kept(set(k, v))).toEqual(PARTS);
        }
    });
    it.each(Object.entries(bad))('a bad %s part is dropped alone; every other part and the feed survive', (k, vs) => {
        for (const v of vs) {
            const o = set(k, v);
            expect(kept(o)).toEqual(PARTS.filter((p) => p !== k));
            expect(o.alarms).toHaveLength(4);
        }
    });
    it('near: a null day passes only with "-" on that day; rules may hold 0 (a rule on)', () => {
        const gap = [null, ...C.near.gap.slice(1)], side = `-${C.near.side.slice(1)}`;
        expect(set('near', { gap, side }).charts.near).toEqual({ gap, side });
        expect(set('rules', { dip: [0, 3], hot: [0] }).charts.rules).toEqual({ dip: [0, 3], hot: [0] });
        expect(set('on', { dip: { last: null, year: 0 }, hot: C.on.hot }).charts.on.dip).toEqual({ last: null, year: 0 });
        expect(set('slide', { ...C.slide, r12: null, r6: [null, ...C.slide.r6.slice(1)] }).charts.slide.r12).toBeNull();
    });
    it('charts.race only when the feed\'s own race survived', () => {
        const o = out(C, { race: { ...withCharts.race, day: -1 } });
        expect(o.race).toBeNull();
        expect(kept(o)).toEqual(PARTS.filter((p) => p !== 'race'));
    });
});

describe('the pop-ups\' derived stats', () => {
    const cal = ['2026-11-20', '2026-11-23', '2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27'];
    it('strike pips come only from an "N of 2 strikes" note', () => {
        expect(['0 of 2 strikes', '1 of 2 strikes', '2 of 2 strikes', '6 months +3%', 'not read', undefined].map(strikes)).toEqual([0, 1, 2, null, null, null]);
    });
    it('holds: this mix since (and how many closes), closes held per kind, switches', () => {
        const pct = [[100, 0, 0], [100, 0, 0], [0, 50, 50], [0, 100, 0], [0, 50, 50], [0, 50, 50]];
        expect(holdStats({ kinds: ['stocks', 'bonds', 'cash'], pct }, cal)).toEqual({ since: '2026-11-26', n: 2, held: [['stocks', 2], ['bonds', 4], ['cash', 3]], switches: 3 });
        expect(holdStats({ kinds: ['cash'], pct: cal.map(() => [100]) }, cal)).toEqual({ since: '2026-11-20', n: 6, held: [['cash', 6]], switches: 0 });
    });
    it('mixOf: a day reads biggest first, and equal shares keep the order the card shows', () => {
        const h = { kinds: ['stocks', 'cash', 'fear', 'bonds'], pct: [[50, 50, 0, 0], [0, 50, 0, 50], [0, 30, 70, 0]] };
        const card = [{ kind: 'bonds', pct: 50 }, { kind: 'cash', pct: 50 }];
        expect(mixOf(h, 1, card)).toEqual([['bonds', 50], ['cash', 50]]);   // today: the card says Bonds 50 · Cash 50
        expect(mixOf(h, 0, card)).toEqual([['cash', 50], ['stocks', 50]]);  // a kind on the card comes before one that is not
        expect(mixOf(h, 2, card)).toEqual([['fear', 70], ['cash', 30]]);
        expect(mixOf(h, 0, null)).toEqual([['stocks', 50], ['cash', 50]]);  // no card order: the lanes' order
    });
    it('closest: the smallest gap in the window, the latest day on a tie, null days skipped', () => {
        expect(closest([5, null, 2.1, 3, 2.1, 9], cal)).toEqual({ gap: 2.1, date: '2026-11-26' });
        expect(closest([null, null, null, null, null, 0], cal)).toEqual({ gap: 0, date: '2026-11-27' });
    });
    it('dip engine: won, total of the bars, last dip day', () => {
        expect(dipStats([['2026-08-01', 0.05], ['2026-08-03', -0.01]])).toMatchObject({ won: 1, n: 2 });   // two decimals: a tiny gain is a gain
        expect(dipStats([['2026-08-01', 4.2], ['2026-08-03', -1.5], ['2026-08-05', 0], ['2026-08-07', 2]])).toEqual({ won: 2, n: 4, total: 4.7, last: '2026-08-07' });
    });
});

describe('the ballast\'s live day on its charts', () => {
    const cal = ['2026-11-20', '2026-11-23', '2026-11-24', '2026-11-25'];
    it('dashed before it, solid from it; none, or not after the first day = all solid; after the last day = all dashed', () => {
        expect(liveFrom({ cal, live: '2026-11-23' })).toBe(1);
        expect(liveFrom({ cal, live: '2026-11-22' })).toBe(1);
        expect(liveFrom({ cal, live: null })).toBe(0);
        expect(liveFrom({ cal, live: '2026-11-20' })).toBe(0);
        expect(liveFrom({ cal, live: '2026-01-01' })).toBe(0);
        expect(liveFrom({ cal, live: '2026-11-26' })).toBe(4);
    });
});

describe('30 h unread rule + freshness item', () => {
    it('fresh under 30 h, red past it', () => {
        expect(ownItem(fixture, NOW)).toEqual({ name: 'own', inputAgeH: null, servedAgeH: 0.6, graceH: 30, maxAgeH: 30 });
        expect(ownStale(fixture, NOW)).toBe(false);
        expect(ownStale(fixture, NOW + 30 * 3600e3)).toBe(true);
    });
    it('nothing served (the route\'s fallback): no age, the cap stays, and it reads as unread', () => {
        const none = { v: 1, made: null, asof: null, holds: null, near: null, alarms: [], race: null };
        expect(ownItem(none, NOW)).toMatchObject({ servedAgeH: null, maxAgeH: 30 });
        expect(ownStale(none, NOW)).toBe(true);
        expect(ownRead(none, NOW)).toBeNull();
        expect(ownRead(undefined, NOW)).toBeUndefined();
        expect(ownRead(fixture, NOW)).toBe(fixture);
        expect(ownRead(fixture, NOW + 31 * 3600e3)).toBeNull();
    });
});

describe('the Today verdict', () => {
    const calm = { split: { main: 71, out: false, totalsOld: false }, centred: { off: 0 } };
    const tripped = { ...fixture, alarms: fixture.alarms.map((a) => (a.id === 'ballast2' ? { ...a, state: 'tripped' } : a)) };
    const texts = (v) => v.parts.map((p) => `${p.tone}:${p.text}`);
    it('everything read and quiet → Nothing to do', () => expect(todayVerdict(calm, fixture)).toEqual({ quiet: true, parts: [] }));
    it('feed missing → never quiet: Own feed unread, in grey', () => expect(texts(todayVerdict(calm, null))).toEqual(['unread:Own feed unread']));
    it('split unread → Split unread', () => expect(texts(todayVerdict({ ...calm, split: null }, fixture))).toEqual(['unread:Split unread']));
    it('one alarm unread inside a read feed → never quiet; two say alarms', () => {
        const one = { ...fixture, alarms: fixture.alarms.map((a, i) => (i === 0 ? { ...a, state: 'unread' } : a)) };
        expect(texts(todayVerdict(calm, one))).toEqual(['unread:1 alarm unread']);
        const two = { ...fixture, alarms: fixture.alarms.map((a, i) => (i < 2 ? { ...a, state: 'unread' } : a)) };
        expect(texts(todayVerdict(calm, two))).toEqual(['unread:2 alarms unread']);
    });
    it('Split totals old is said, in amber', () => expect(texts(todayVerdict({ ...calm, split: { ...calm.split, totalsOld: true } }, fixture))).toEqual(['warn:Split totals old']));
    it.each([['holds', 'Holds unread', 'holds'], ['near', 'Dip/hot unread', 'near'], ['race', 'Race unread', 'race']])('a read feed with %s null → never quiet: %s, in grey', (k, text, cell) => {
        expect(todayVerdict(calm, { ...fixture, [k]: null })).toEqual({ quiet: false, parts: [{ text, cell, tone: 'unread' }] });
    });
    it('the worst day: every part on one list, amber first', () => {
        const v = todayVerdict({ ...calm, split: { ...calm.split, totalsOld: true } }, { ...tripped, holds: null, race: null, alarms: tripped.alarms.map((a) => (a.id === 'dip' ? { ...a, state: 'unread' } : a)) });
        expect(texts(v)).toEqual(['warn:Ballast in falls', 'warn:Split totals old', 'unread:1 alarm unread', 'unread:Holds unread', 'unread:Race unread']);
    });
    it('a tripped alarm speaks by its name', () => expect(texts(todayVerdict(calm, tripped))).toEqual(['warn:Ballast in falls']));
    it('most important first: split, alarms, dip day, off centre, then the unread ones', () => {
        const v = todayVerdict({ split: { main: 82, out: true }, centred: { off: 1 } }, { ...tripped, near: { gap: 0, side: 'dip' } });
        expect(texts(v)).toEqual(['warn:Split 82 / 18', 'warn:Ballast in falls', 'warn:Dip day', 'warn:1 off centre']);
        expect(texts(todayVerdict({ ...calm, split: { main: 82, out: true } }, null))).toEqual(['warn:Split 82 / 18', 'unread:Own feed unread']);
    });
    it('a crashed Signals card (null) reads as unread everywhere, never quiet', () => {
        expect(texts(todayVerdict(null, fixture))).toEqual(['unread:Split unread', 'unread:Centred unread']);
    });
    it('still loading with nothing to say → null (the card shows …)', () => {
        expect(todayVerdict(undefined, fixture)).toBeNull();
        expect(todayVerdict(calm, undefined)).toBeNull();
    });
    it('the Dip/hot rule sheet head: points and side, "on" at 0, null when not read', () => {
        expect(nearText({ gap: 11.1, side: 'hot' })).toBe('11.1 pts · hot side');
        expect(nearText({ gap: 3, side: 'dip' })).toBe('3.0 pts · dip side');
        expect(nearText({ gap: 0, side: 'dip' })).toBe('on · dip side');
        expect(nearText(null)).toBeNull();
    });
    it('near off its line adds no verdict item', () => {
        for (const near of [{ gap: 0.1, side: 'hot' }, { gap: 0.1, side: 'dip' }]) expect(todayVerdict(calm, { ...fixture, near })).toEqual({ quiet: true, parts: [] });
    });
    it('Hot day: gap 0 on the hot side, amber like Dip day, tapping opens Dip/hot rule (the cell is amber too)', () => {
        expect(todayVerdict(calm, { ...fixture, near: { gap: 0, side: 'hot' } }).parts).toEqual([{ text: 'Hot day', cell: 'near', tone: 'warn' }]);
    });
    it('Dip day comes only from Main\'s own rule: gap 0 on the dip side, amber, tapping opens Dip/hot rule', () => {
        expect(todayVerdict(calm, { ...fixture, near: { gap: 0, side: 'dip' } }).parts).toEqual([{ text: 'Dip day', cell: 'near', tone: 'warn' }]);
    });
    it('the Holds cell: one kind = its label, more = top 3 with shares then +N, null = not read', () => {
        expect(holdsText([{ kind: 'stocks', pct: 100 }])).toBe('Stocks 3x');
        expect(holdsText(fixture.holds)).toBe('Bonds 50 · Cash 50');
        expect(holdsText([{ kind: 'stocks', pct: 50 }, { kind: 'fear', pct: 25 }, { kind: 'bonds', pct: 25 }])).toBe('Stocks 3x 50 · Fear fund 25 · Bonds 25');
        expect(holdsText([{ kind: 'stocks', pct: 40 }, { kind: 'bonds', pct: 30 }, { kind: 'cash', pct: 20 }, { kind: 'short', pct: 10 }])).toBe('Stocks 3x 40 · Bonds 30 · Cash 20 +1');
        expect(holdsText(null)).toBeNull();
    });
});

describe('/api/own', () => {
    it('the edge keeps a copy at most 11 min (an alarm ping links straight to the card)', () => expect(CDN_POLICY.own).toEqual([300, 360]));
    it.each([['a weekday 06:25 ET (the alarm ping)', '2026-12-01T11:25:00Z'], ['a Sunday 06:25 ET', '2026-11-29T11:25:00Z'], ['a weekday 23:00 ET', '2026-12-02T04:00:00Z']])(
        'on %s the edge copy is still 5 min, never the off-hours 2 h stretch', (_, at) => {
            expect(cacheHeaders('own', { payload: fixture, now: Date.parse(at) })).toEqual({ 'cache-control': 'no-store', 'vercel-cdn-cache-control': 'max-age=300, stale-while-revalidate=360' });
        });
    const LG = '/tmp/lg-own.json';
    let saved = null;
    beforeAll(() => { if (fs.existsSync(LG)) saved = fs.readFileSync(LG); });
    afterAll(() => { if (saved) fs.writeFileSync(LG, saved); else if (fs.existsSync(LG)) fs.unlinkSync(LG); });
    const answer = (status, body) => { global.fetch = jest.fn(async () => ({ ok: status === 200, status, json: async () => body })); };
    const get = (q) => GET(new Request(`https://x.test/api/own${q}`, { headers: { 'user-agent': 'jest' } }));
    const call = async (q) => (await get(q)).json();
    const fresh = { ...fixture, made: new Date().toISOString() };

    it('relays a good feed from the split\'s gist', async () => {
        answer(200, fresh);
        const b = await call('?_fail=none,tmplg');
        expect(global.fetch.mock.calls[0][0]).toMatch(/^https:\/\/gist\.githubusercontent\.com\/.+\/own\.json\?t=\d+$/);
        expect(b).toMatchObject({ v: 1, asof: '2026-11-27', race: { day: 1 }, _meta: { source: 'gist', stale: false } });
        expect(b.alarms).toHaveLength(4);
    });
    it('junk fields in the gist never reach the site', async () => {
        answer(200, { ...fresh, sid: 'SECRET1', alarms: fresh.alarms.map((a) => ({ ...a, line: 'AAA RSI(10) < 30' })) });
        const b = await call('?_fail=none,tmplg');
        expect(JSON.stringify(b)).not.toMatch(/SECRET1|AAA|"sid"/);
        expect(JSON.stringify(b.alarms)).not.toMatch(/"line"/);   // charts.slide and charts.fall carry the watch's own tripwire under that name, as a number
    });
    it('an old feed is relayed flagged stale (the card reads it as unread)', async () => {
        answer(200, { ...fixture, made: '2026-01-02T06:25:00-05:00', asof: '2026-01-01' });
        const b = await call('?_fail=none,tmplg');
        expect(b._meta).toMatchObject({ stale: true, hasErrors: true });
        expect(ownRead(publicOwn(b))).toBeNull();
    });
    it.each([['v != 1', { ...fresh, v: 2 }], ['missing (404)', null]])('a feed %s is never relayed: the unread fallback', async (_, body) => {
        answer(body ? 200 : 404, body);
        const b = await call('?_fail=lastgood');
        expect(b).toMatchObject({ made: null, holds: null, near: null, alarms: [], race: null, _meta: { source: 'Unavailable', hasErrors: true } });
        expect(ownRead(publicOwn(b))).toBeNull();
    });
    it('gist down → the last good copy, flagged stale', async () => {
        saveLastGood('own', publicOwn(fresh));
        answer(500, {});
        expect(await call('?_fail=gist')).toMatchObject({ asof: '2026-11-27', _meta: { stale: true, hasErrors: true } });
    });
    it('a degraded answer (gist down: last good, or nothing) keeps a short edge copy, so an outage does not run the function on every load', async () => {
        const lg = fs.existsSync(LG) ? fs.readFileSync(LG) : null;
        if (lg) fs.unlinkSync(LG);
        answer(500, {});
        const none = await get('');
        expect(none.headers.get('vercel-cdn-cache-control')).toBe(`max-age=${DEGRADED_MAX_AGE}`);
        expect((await none.json())._meta.source).toBe('Unavailable');
        saveLastGood('own', publicOwn(fresh));
        const old = await get('');
        expect(old.headers.get('vercel-cdn-cache-control')).toBe(`max-age=${DEGRADED_MAX_AGE}`);
        expect((await old.json())._meta.stale).toBe(true);
        answer(200, fresh);
        expect((await get('')).headers.get('vercel-cdn-cache-control')).toMatch(/^max-age=\d+, stale-while-revalidate=\d+$/);
        expect((await get('?_fail=gist,lastgood')).headers.get('vercel-cdn-cache-control')).toBeNull();   // fault tests are never cached
    });
    it('gist down and no copy → unread, never a throw', async () => {
        answer(500, {});
        expect(await call('?_fail=gist,lastgood')).toMatchObject({ made: null, alarms: [] });
    });
});

describe('POST /api/own: the Mac\'s second way in (a gist outage or a broken gh login never leaves the card stale)', () => {
    const KEY = 'k'.repeat(40), env = { ...process.env };
    let kv, gist, readDown;
    const LG = '/tmp/lg-own.json', keptLG = fs.existsSync(LG) ? fs.readFileSync(LG, 'utf8') : null;
    afterAll(() => { if (keptLG) fs.writeFileSync(LG, keptLG); else if (fs.existsSync(LG)) fs.unlinkSync(LG); });
    beforeEach(() => {
        Object.assign(process.env, { OWN_PUSH_KEY: KEY, KV_REST_API_URL: 'https://kv.test', KV_REST_API_TOKEN: 't' });
        kv = new Map(); gist = { status: 500, body: {} }; readDown = false;
        if (fs.existsSync(LG)) fs.unlinkSync(LG);
        global.fetch = jest.fn(async (url, init = {}) => {
            const [, op, k] = String(url).match(/^https:\/\/kv\.test\/(get|set)\/(.+)$/) || [];
            if (op === 'get' && readDown) return { ok: false, status: 500, json: async () => ({}) };
            if (op === 'set') kv.set(decodeURIComponent(k), init.body);
            if (op) return { ok: true, json: async () => ({ result: op === 'get' ? kv.get(decodeURIComponent(k)) ?? null : 'OK' }) };
            return { ok: gist.status === 200, status: gist.status, json: async () => gist.body };
        });
    });
    afterEach(() => { process.env = { ...env }; });
    const ago = (h) => new Date(Date.now() - h * 3600e3).toISOString();
    const feed = (h, more = {}) => ({ ...fixture, made: ago(h), ...more });
    const post = (body, key = KEY) => POST(new Request('https://x.test/api/own', { method: 'POST', headers: key ? { 'x-own-key': key } : {}, body: typeof body === 'string' ? body : JSON.stringify(body) }));
    const get = async (q = '?_fail=none,tmplg') => (await GET(new Request(`https://x.test/api/own${q}`, { headers: { 'user-agent': 'jest' } }))).json();

    it.each([['no key', null, KEY], ['a wrong key', 'x'.repeat(40), KEY], ['the env var unset', KEY, undefined], ['the env var under 32 chars', 'k'.repeat(31), 'k'.repeat(31)]])(
        '%s → 401, no detail, nothing stored', async (_, key, envKey) => {
            if (envKey === undefined) delete process.env.OWN_PUSH_KEY; else process.env.OWN_PUSH_KEY = envKey;
            const r = await post(feed(0), key);
            expect(r.status).toBe(401);
            expect(r.headers.get('cache-control')).toBe('no-store');
            expect(await r.text()).toBe('');
            expect(kv.size).toBe(0);
            expect(global.fetch).not.toHaveBeenCalled();   // refused before the body, the store or anything billed
        });
    it('a body over 64 KB → 413', async () => {
        const r = await post(JSON.stringify(feed(0)).padEnd(65537, ' '));
        expect([r.status, r.headers.get('cache-control')]).toEqual([413, 'no-store']);
        expect(kv.size).toBe(0);
    });
    it.each([['fails the allow-list', feed(0, { v: 2 })], ['is no JSON', '{not json']])('a body that %s → 422', async (_, body) => {
        const r = await post(body);
        expect([r.status, r.headers.get('cache-control')]).toEqual([422, 'no-store']);
        expect(kv.size).toBe(0);
    });
    it('a good feed is stored, cleaned, under its own key → 200 { ok, made }', async () => {
        const f = feed(0, { src: 'backup' });
        const r = await post(f);
        expect(r.status).toBe(200);
        expect(await r.json()).toEqual({ ok: true, made: f.made });
        expect(JSON.parse(kv.get('ftb:lg:own-push')).data).toEqual(publicOwn(f));
    });
    it('an older push never replaces a newer one (409); the same one again is fine', async () => {
        const newer = feed(1), older = feed(2);
        expect((await post(newer)).status).toBe(200);
        expect((await post(older)).status).toBe(409);
        expect(JSON.parse(kv.get('ftb:lg:own-push')).data.made).toBe(newer.made);
        expect((await post(newer)).status).toBe(200);
    });
    it('the store down → 503, so the Mac knows', async () => {
        delete process.env.KV_REST_API_URL;
        expect((await post(feed(0))).status).toBe(503);
    });
    it('GET: gist down → the pushed copy, graded as a gist copy is', async () => {
        await post(feed(0, { src: 'backup' }));
        const b = await get();
        expect(b).toMatchObject({ src: 'backup', _meta: { source: 'push', stale: false } });
        expect(ownItem(b).servedAgeH).toBeLessThan(1);
    });
    // red team 29 Nov: with the gist down, a 60 h pushed copy was served as live over the 20 h copy the route had kept, and overwrote it
    it('GET, no fault switch: gist down + a stale pushed copy → the fresher last-good copy, which stays', async () => {
        const kept = publicOwn(feed(20));
        saveLastGood('own', kept);
        kv.set('ftb:lg:own-push', JSON.stringify({ data: publicOwn(feed(60)), savedAt: ago(60) }));
        const b = await get('');
        expect(b.made).toBe(kept.made);
        expect(b._meta.source).not.toBe('push');
        expect(loadLastGood('own').data.made).toBe(kept.made);
    });
    it('GET, no fault switch: gist down + yesterday\'s pushed copy (still inside 30 h) never beats today\'s last-good copy', async () => {
        const kept = publicOwn(feed(2));
        saveLastGood('own', kept);
        await post(feed(26));
        const b = await get('');
        expect(b.made).toBe(kept.made);
        expect(b._meta.source).not.toBe('push');
        expect(loadLastGood('own').data.made).toBe(kept.made);
    });
    it('GET, a cold instance (no /tmp copy): the durable last-good copy is compared the same way', async () => {
        const kept = publicOwn(feed(2));
        kv.set('ftb:lg:own', JSON.stringify({ data: kept, savedAt: ago(2) }));
        await post(feed(26));
        expect((await get('')).made).toBe(kept.made);
    });
    // red team r2 29 Nov: the newest valid copy the instance can read wins, and an older one never overwrites it
    it('GET: the store cannot be read and the gist copy is older than the /tmp copy → the /tmp copy, which stays', async () => {
        const kept = publicOwn(feed(2));
        saveLastGood('own', kept);
        gist = { status: 200, body: feed(10) };
        readDown = true;
        expect((await get('')).made).toBe(kept.made);
        expect(loadLastGood('own').data.made).toBe(kept.made);
    });
    it('GET: gist down → of the two last-good copies, the one made later (here the KV one), whatever the /tmp copy holds', async () => {
        saveLastGood('own', publicOwn(feed(26)));
        const kept = publicOwn(feed(2));
        kv.set('ftb:lg:own', JSON.stringify({ data: kept, savedAt: ago(2) }));
        expect((await get('')).made).toBe(kept.made);
    });
    it('GET: gist down → a last-good copy that fails the allow-list is never served', async () => {
        saveLastGood('own', { ...publicOwn(feed(2)), v: 2 });
        const kept = publicOwn(feed(5));
        kv.set('ftb:lg:own', JSON.stringify({ data: kept, savedAt: ago(5) }));
        expect((await get('')).made).toBe(kept.made);
        kv.delete('ftb:lg:own');
        expect(await get('')).toMatchObject({ made: null, alarms: [], _meta: { source: 'Unavailable' } });
    });
    it('GET: a gist body that is no JSON → a fixed message, never the parser\'s words or a piece of the body (those go to the server log)', async () => {
        const log = jest.spyOn(console, 'error').mockImplementation(() => {});
        gist = { status: 200, get body() { throw new SyntaxError('Unexpected token \'S\', ..."note":SECRET1-under"... is not valid JSON'); } };
        const none = await get('?_fail=lastgood');
        expect(none._meta.messages).toEqual(['feed unreadable']);
        saveLastGood('own', publicOwn(feed(2)));
        const lg = await get('');
        for (const b of [none, lg]) expect(JSON.stringify(b)).not.toMatch(/SECRET1|Unexpected|JSON/);
        expect(lg._meta.messages.join(' ')).toContain('feed unreadable');
        expect(JSON.stringify(log.mock.calls)).toMatch(/SECRET1/);
        log.mockRestore();
    });
    it('GET: gist down + the pushed copy is the same run as the last-good copy → the pushed copy, not flagged', async () => {
        const f = feed(2);
        saveLastGood('own', publicOwn(f));
        await post(f);
        expect(await get('')).toMatchObject({ made: f.made, _meta: { source: 'push', stale: false } });
    });
    it('GET: gist down + only a stale pushed copy → unread, never old alarms as live', async () => {
        kv.set('ftb:lg:own-push', JSON.stringify({ data: publicOwn(feed(40)), savedAt: ago(40) }));
        const old = await get();
        expect(old._meta.source).toBe('Unavailable');
        expect(ownRead(publicOwn(old))).toBeNull();
    });
    it('GET: a pushed copy newer than the gist wins; an older one does not', async () => {
        gist = { status: 200, body: feed(2) };
        await post(feed(1));
        expect((await get())._meta.source).toBe('push');
        kv.clear();
        await post(feed(3));
        expect((await get())._meta.source).toBe('gist');
    });
    // recheck 29 Nov: reading the pushed copy only once the gist copy was 23 h old hid this morning's push behind yesterday afternoon's gist copy
    it('GET: the gist write failed this morning, yesterday afternoon\'s gist copy is still there → this morning\'s pushed copy', async () => {
        gist = { status: 200, body: feed(15) };
        const today = feed(1);
        await post(today);
        expect(await get('')).toMatchObject({ made: today.made, _meta: { source: 'push', stale: false } });
    });
    it('GET: ?_fail=lastgood also switches off the look at the kept copy (the fault test gets the answer the switch implies)', async () => {
        saveLastGood('own', publicOwn(feed(2)));
        const pushed = feed(26);
        await post(pushed);
        expect(await get('?_fail=gist,lastgood')).toMatchObject({ made: pushed.made, _meta: { source: 'push' } });
        expect((await get('?_fail=gist,tmplg,kvlg'))._meta.source).toBe('push');
    });
    it('POST: the store cannot be read → 503, the stored copy stays (an outage is never "nothing stored")', async () => {
        const newer = feed(1);
        expect((await post(newer)).status).toBe(200);
        readDown = true;
        expect((await post(feed(2))).status).toBe(503);
        expect(JSON.parse(kv.get('ftb:lg:own-push')).data.made).toBe(newer.made);
    });
    it('POST: stamped more than 5 min ahead → 422 (it would outrank every later run); a clock a little fast is fine', async () => {
        expect((await post(feed(-0.5))).status).toBe(422);
        expect(kv.size).toBe(0);
        expect((await post(feed(-0.05))).status).toBe(200);
    });
    it('GET: a gist that fails the allow-list → the pushed copy', async () => {
        gist = { status: 200, body: feed(0, { v: 2 }) };
        await post(feed(1));
        expect((await get())._meta.source).toBe('push');
    });
    it('GET: junk in a pushed body never reaches the site', async () => {
        await post(feed(0, { sid: 'SECRET1', alarms: fixture.alarms.map((a) => ({ ...a, line: 'AAA RSI(10) < 30' })) }));
        const b = await get();
        expect(b._meta.source).toBe('push');
        expect(JSON.stringify(b)).not.toMatch(/SECRET1|AAA|"sid"/);
    });
    it('GET: ?_fail=push skips the pushed copy (fault tests reach the old path)', async () => {
        await post(feed(0));
        expect(await get('?_fail=gist,push,lastgood')).toMatchObject({ made: null, alarms: [], _meta: { source: 'Unavailable' } });
    });
});
