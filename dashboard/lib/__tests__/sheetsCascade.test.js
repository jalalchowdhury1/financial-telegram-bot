
describe('FrontRunner artifact digit', () => {
    const { frontRunnerText } = require('../sheetsCascade');
    test('strips the n8n digit after ")" but keeps real text', () => {
        expect(frontRunnerText('BIL (T-Bill ETF)1\n\n\nThis message was sent automatically with n8n')).toBe('BIL (T-Bill ETF)');
        expect(frontRunnerText('TQQQ (3x Nasdaq)')).toBe('TQQQ (3x Nasdaq)');
        expect(frontRunnerText('UVXY 2')).toBe('UVXY 2');
    });
});

describe('KV outage never wipes last-good (audit 19 Oct 2026)', () => {
    const { persistLiveFields, fillFromLastGood, readKvRecord, KV_KEY } = require('../sheetsCascade');
    const NOW = Date.parse('2026-10-19T15:00:00Z');
    const OLD = { NotSoBoring: { value: 'ON', savedAt: '2026-10-18T20:00:00.000Z', source: 'Computed' },
        FrontRunner: { value: 'TQQQ', savedAt: '2026-10-18T20:00:00.000Z', source: 'Computed' } };
    const memStore = () => { const m = new Map(); return { load: (k) => m.get(k) || null, save: (k, d) => m.set(k, { data: d }) }; };
    const liveVix = () => ({ vixCurrent: { value: '18.20', live: true, source: 'Google Sheets' } });
    // A client like defaultKv: read() reports outages; set() records what it would write.
    const kvClient = ({ readOk = true, value = JSON.stringify({ data: OLD, savedAt: 'x' }) } = {}) => ({
        read: jest.fn(async () => (readOk ? { ok: true, value } : { ok: false, value: null })),
        get: jest.fn(async () => (readOk ? value : null)),
        set: jest.fn(async () => true),
    });

    test('readKvRecord: outage = ok:false, empty key = ok:true + null, throw = ok:false', async () => {
        expect(await readKvRecord(kvClient({ readOk: false }))).toEqual({ ok: false, data: null });
        expect(await readKvRecord(kvClient({ value: null }))).toEqual({ ok: true, data: null });
        expect(await readKvRecord({ read: async () => { throw new Error('boom'); } })).toEqual({ ok: false, data: null });
        expect((await readKvRecord(kvClient())).data.FrontRunner.value).toBe('TQQQ');
    });

    test('persist: KV read fails -> no SET at all (old fields survive)', async () => {
        const kv = kvClient({ readOk: false });
        expect(await persistLiveFields(liveVix(), { store: memStore(), kv, now: NOW })).toBe(false);
        expect(kv.set).not.toHaveBeenCalled();
    });

    test('persist: KV read ok -> merge keeps the other fields', async () => {
        const kv = kvClient();
        expect(await persistLiveFields(liveVix(), { store: memStore(), kv, now: NOW })).toBe(true);
        const [key, env] = kv.set.mock.calls[0];
        expect(key).toBe(KV_KEY);
        expect(env.data.NotSoBoring.value).toBe('ON');
        expect(env.data.FrontRunner.value).toBe('TQQQ');
        expect(env.data.vixCurrent.value).toBe('18.20');
    });

    test('persist: empty KV (first write ever) still writes', async () => {
        const kv = kvClient({ value: null });
        expect(await persistLiveFields(liveVix(), { store: memStore(), kv, now: NOW })).toBe(true);
        expect(Object.keys(kv.set.mock.calls[0][1].data)).toEqual(['vixCurrent']);
    });

    test('fill -> persist chain: a failed read in fill hands persist "unknown", and persist skips', async () => {
        const kv = kvClient({ readOk: false });
        const store = memStore();
        const fields = liveVix();
        const filled = await fillFromLastGood(fields, { store, kv, now: NOW });
        expect(filled.kvRecord).toBeUndefined();
        expect(await persistLiveFields(fields, { store, kv, now: NOW, kvRecord: filled.kvRecord })).toBe(false);
        expect(kv.set).not.toHaveBeenCalled();
    });
});

describe('sheet VIX cross-checked against the CBOE close (audit B4)', () => {
    const { resolveLiveFields, CBOE_URLS } = require('../sheetsCascade');
    const { GOOGLE_SHEETS } = require('../constants');
    const cboe = 'DATE,OPEN,HIGH,LOW,CLOSE\n10/29/2026,17.00,18.00,16.50,17.40\n10/30/2026,18.00,21.00,17.90,20.78\n';
    const noCnbc = async () => { throw new Error('offline'); };
    const run = (vix, now, cnbc = noCnbc) => resolveLiveFields({
        faults: new Set(),
        now: new Date(now),
        cnbc,
        fetchJson: async () => { throw new Error('x'); },
        fetchText: async (u) => {
            if (u === CBOE_URLS.vixCurrent) return cboe;
            if (u.startsWith(GOOGLE_SHEETS.VIX)) return `VIX,VIX 3M\n${vix},22.10\n`;
            throw new Error('x');
        },
    });

    test('market closed (Sunday): a sheet frozen at 14.84 vs CBOE Friday close 20.78 → CBOE serves', async () => {
        const r = await run('14.84', '2026-11-01T21:00:00Z');
        expect(r.fields.vixCurrent).toMatchObject({ value: '20.78', tier: 'cboe' });
        expect(r.messages.join(' ')).toMatch(/sheet VIX 14\.84 is 29% off CBOE/);
    });

    test('market closed: a sheet within 15% of the close stays the live main tier', async () => {
        const r = await run('20.50', '2026-11-01T21:00:00Z');
        expect(r.fields.vixCurrent).toMatchObject({ value: '20.50', tier: 'main', live: true, stale: false });
    });

    test('intraday: CBOE holds Friday, so a normal move (+12%) stays live', async () => {
        const r = await run('23.30', '2026-11-02T15:00:00Z');
        expect(r.fields.vixCurrent).toMatchObject({ value: '23.30', tier: 'main', live: true });
    });

    test('intraday: 29% off the prior close → the sheet value is kept but flagged stale', async () => {
        const r = await run('14.84', '2026-11-02T15:00:00Z');
        expect(r.fields.vixCurrent).toMatchObject({ value: '14.84', stale: true, live: false });
    });

    test('Tuesday after a 3-day weekend: Friday\'s CBOE row is current, so a frozen sheet is still caught (red team 28 Nov #2)', async () => {
        const fetchText = async (u) => {
            if (u === CBOE_URLS.vixCurrent) return 'DATE,OPEN,HIGH,LOW,CLOSE\n01/15/2026,17.00,18.00,16.50,17.40\n01/16/2026,18.00,21.00,17.90,20.78\n';
            if (u.startsWith(GOOGLE_SHEETS.VIX)) return 'VIX,VIX 3M\n14.84,22.10\n';
            throw new Error('x');
        };
        const r = await resolveLiveFields({ faults: new Set(), now: new Date('2026-01-20T16:00:00Z'), cnbc: noCnbc, fetchJson: async () => { throw new Error('x'); }, fetchText });
        expect(r.fields.vixCurrent).toMatchObject({ value: '14.84', stale: true, live: false });
    });

    // 5 Nov 2026: VIX really spiked 16.61 → 25+ intraday; the right sheet value was flagged
    // stale and the dashboard row went red. Today's live range tells a spike from a frozen cell.
    const quote = (low, high, asOf = '2026-11-02') => async () => ({ '.VIX': { price: 27, low, high, asOf, lastTime: `${asOf}T10:00:00` } });
    test('intraday spike: 29% off the prior close but inside today\'s live range → sheet stays live', async () => {
        const r = await run('27.00', '2026-11-02T15:00:00Z', quote(20.5, 28.1));
        expect(r.fields.vixCurrent).toMatchObject({ value: '27.00', tier: 'main', live: true });
        expect(r.messages.join(' ')).toMatch(/inside today's live range 20\.5–28\.1/);
    });
    test('intraday: outside today\'s range, or the quote is not today\'s, or CNBC is down → still flagged stale', async () => {
        for (const cnbc of [quote(19, 23), quote(20.5, 28.1, '2026-10-30'), noCnbc]) {
            const r = await run('27.00', '2026-11-02T15:00:00Z', cnbc);
            expect(r.fields.vixCurrent).toMatchObject({ value: '27.00', stale: true, live: false });
        }
    });

    // 23 Nov 2026 replay: Friday close 35.89 (a spike), Monday 05:30 ET Cboe's overnight VIX
    // traded 29.88–31.48 and the sheet said 30.17. NYSE closed → the 15% rule threw the right
    // value away and the row went red all weekend-into-Monday.
    test('market closed, Cboe overnight session: 16% off Friday but inside today\'s range → sheet stays live', async () => {
        const cboe23 = 'DATE,OPEN,HIGH,LOW,CLOSE\n11/19/2026,22.06,29.13,21.84,28.44\n11/20/2026,28.63,40.03,26.94,35.89\n';
        const r = await resolveLiveFields({
            faults: new Set(), now: new Date('2026-11-23T10:30:00Z'),
            cnbc: async () => ({ '.VIX': { price: 29.89, low: 29.88, high: 31.48, asOf: '2026-11-23', lastTime: '2026-11-23T05:48:01.000-0500' } }),
            fetchJson: async () => { throw new Error('x'); },
            fetchText: async (u) => {
                if (u === CBOE_URLS.vixCurrent) return cboe23;
                if (u.startsWith(GOOGLE_SHEETS.VIX)) return 'VIX,VIX 3M\n30.17,30.94\n';
                throw new Error('x');
            },
        });
        expect(r.fields.vixCurrent).toMatchObject({ value: '30.17', tier: 'main', live: true });
        expect(r.messages.join(' ')).toMatch(/16% off CBOE close 35\.89.*inside today's live range 29\.88–31\.48/);
    });
    describe('the 3M cell gets the same check, and a frozen VIX takes it along (24 Dec 2026, FAKE)', () => {
        const both = (cells, now, cnbc = noCnbc) => resolveLiveFields({
            faults: new Set(), now: new Date(now), cnbc, fetchJson: async () => { throw new Error('x'); },
            fetchText: async (u) => {
                if (u === CBOE_URLS.vixCurrent) return 'DATE,OPEN,HIGH,LOW,CLOSE\n12/22/2026,17,17,17,17\n12/23/2026,22,22,22,22\n';
                if (u === CBOE_URLS.vixThreeMonth) return 'DATE,OPEN,HIGH,LOW,CLOSE\n12/22/2026,18,18,18,18\n12/23/2026,20,20,20,20\n';
                if (u.startsWith(GOOGLE_SHEETS.VIX)) return `VIX,VIX 3M\n${cells}\n`;
                throw new Error('x');
            },
        });
        const EVE = '2026-12-24T01:00:00Z', DAY = '2026-12-24T16:00:00Z';
        test('closed: a frozen 3M → CBOE; a good pair is left alone', async () => {
            const r = await both('22.00,25.00', EVE);
            expect(r.fields.vixCurrent).toMatchObject({ value: '22.00', tier: 'main', live: true });
            expect(r.fields.vixThreeMonth).toMatchObject({ value: '20.00', tier: 'cboe' });
            const ok = await both('22.10,20.10', EVE);
            for (const f of ['vixCurrent', 'vixThreeMonth']) expect(ok.fields[f]).toMatchObject({ tier: 'main', live: true });
        });
        test('a frozen VIX: its 3M neighbour is not used either, even inside the bar', async () => {
            const r = await both('14.00,21.00', EVE);
            expect([r.fields.vixCurrent.value, r.fields.vixThreeMonth.value]).toEqual(['22.00', '20.00']);
            const open = await both('14.00,21.00', DAY);
            for (const f of ['vixCurrent', 'vixThreeMonth']) expect(open.fields[f]).toMatchObject({ tier: 'main', live: false, stale: true });
        });
        test('a real spike day: a 3M inside its own live range stands', async () => {
            const q = async ([s]) => ({ [s]: { low: 18, high: 27, asOf: '2026-12-24', lastTime: 'x' } });
            expect((await both('22.00,26.00', DAY, q)).fields.vixThreeMonth).toMatchObject({ value: '26.00', live: true });
        });
    });

    test('market closed: a frozen sheet outside today\'s range, or a quote still on Friday → CBOE serves', async () => {
        for (const cnbc of [quote(20.5, 28.1), quote(13, 15, '2026-10-30')]) {
            const r = await run('14.84', '2026-11-01T21:00:00Z', cnbc);
            expect(r.fields.vixCurrent).toMatchObject({ value: '20.78', tier: 'cboe' });
        }
    });
});
