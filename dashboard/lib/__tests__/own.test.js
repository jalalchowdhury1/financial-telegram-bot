/**
 * @jest-environment node
 *
 * Own watch: the allow-list that rebuilds the public feed, its 30 h unread rule / freshness item, /api/own (good,
 * junk stripped, bad, gist down → last good, nothing at all → unread), and the Today card's verdict. Synthetic feeds only.
 */
import fs from 'fs';
import { publicOwn, validateOwn } from '../own';
import { ownItem, ownStale } from '../servedFreshness';
import { saveLastGood } from '../store';
import { todayVerdict, ownRead, nearText, holdsText } from '../../components/TodayCard';
import { GET } from '../../app/api/own/route';
import { CDN_POLICY, cacheHeaders, DEGRADED_MAX_AGE } from '../cdn';
import fixture from './own.fixture.json';

const NOW = Date.parse('2026-11-28T12:00:00Z');

describe('publicOwn: the allow-list', () => {
    it('keeps the contract fixture as is', () => expect(publicOwn(fixture, NOW)).toEqual(fixture));
    it('drops every field it does not know, at every level', () => {
        const junk = { ...fixture, sid: 'ABCDEF123', dollars: 123456, conditions: ['AAA RSI(10) < 30'],
            alarms: fixture.alarms.map((a) => ({ ...a, threshold: 30, ticker: 'AAA' })),
            race: { ...fixture.race, symphony: 'xyz', rows: fixture.race.rows.map((r) => ({ ...r, sid: 'abc', usd: 99 })) } };
        const out = publicOwn(junk, NOW);
        expect(out).toEqual(fixture);
        expect(JSON.stringify(out)).not.toMatch(/"sid"|dollars|conditions|threshold|ticker|symphony|usd|AAA|ABCDEF/);
    });
    it.each([
        ['v != 1', { ...fixture, v: 2 }],
        ['no made', { ...fixture, made: undefined }],
        ['made as free text', { ...fixture, made: 'yesterday' }],
        ['made far in the future', { ...fixture, made: '2026-12-30T06:25:00-05:00' }],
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
        for (const race of [null, { ...fixture.race, rows: [] }, { ...fixture.race, rows: [{ ...fixture.race.rows[0], vs: 'up' }] }, { ...fixture.race, day: -1 }]) {
            const out = publicOwn({ ...fixture, race }, NOW);
            expect(out.race).toBeNull();
            expect(out.alarms).toHaveLength(4);
        }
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
    it.each([['holds', 'Holds unread', 'holds'], ['near', 'Nearest unread', 'near'], ['race', 'Race unread', 'race']])('a read feed with %s null → never quiet: %s, in grey', (k, text, cell) => {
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
    it('the Nearest cell: points and side, "on" at 0, null when not read', () => {
        expect(nearText({ gap: 11.1, side: 'hot' })).toBe('11.1 pts · hot side');
        expect(nearText({ gap: 3, side: 'dip' })).toBe('3.0 pts · dip side');
        expect(nearText({ gap: 0, side: 'dip' })).toBe('on · dip side');
        expect(nearText(null)).toBeNull();
    });
    it('near off its line adds no verdict item', () => {
        for (const near of [{ gap: 0.1, side: 'hot' }, { gap: 0.1, side: 'dip' }]) expect(todayVerdict(calm, { ...fixture, near })).toEqual({ quiet: true, parts: [] });
    });
    it('Hot day: gap 0 on the hot side, amber like Dip day, tapping opens Nearest (the cell is amber too)', () => {
        expect(todayVerdict(calm, { ...fixture, near: { gap: 0, side: 'hot' } }).parts).toEqual([{ text: 'Hot day', cell: 'near', tone: 'warn' }]);
    });
    it('Dip day comes only from Main\'s own rule: gap 0 on the dip side, amber, tapping opens Nearest', () => {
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
        expect(JSON.stringify(b)).not.toMatch(/SECRET1|AAA|"line"|"sid"/);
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
