/**
 * proxyFetch error messages reach public `_meta.messages`, so a key in the URL
 * (e.g. FRED api_key in /api/fear-greed) must never appear in them.
 */
import { maskUrl, proxyFetch, fetchJson, fetchText } from '../fetcher';

describe('maskUrl', () => {
    test('masks api_key / apikey / token / key params, keeps the rest', () => {
        expect(maskUrl('https://x/obs?series_id=VIXCLS&api_key=SECRET1&file_type=json'))
            .toBe('https://x/obs?series_id=VIXCLS&api_key=***&file_type=json');
        expect(maskUrl('https://x/q?apiKey=SECRET2')).toBe('https://x/q?apiKey=***');
        expect(maskUrl('https://x/q?symbol=SPY&token=SECRET3')).toBe('https://x/q?symbol=SPY&token=***');
        expect(maskUrl('https://x/q?key=SECRET4&a=1')).toBe('https://x/q?key=***&a=1');
        expect(maskUrl('https://x/chart/SPY?range=1mo')).toBe('https://x/chart/SPY?range=1mo');
    });
});

describe('proxyFetch error messages', () => {
    const realFetch = global.fetch;
    afterEach(() => { global.fetch = realFetch; });

    test('HTTP error message never contains the key', async () => {
        global.fetch = jest.fn().mockResolvedValue({ ok: false, status: 429, statusText: 'Too Many Requests' });
        const err = await proxyFetch('https://api.stlouisfed.org/fred/series/observations?series_id=VIXCLS&api_key=SECRETKEY')
            .catch((e) => e);
        expect(err.message).toContain('429');
        expect(err.message).toContain('api_key=***');
        expect(err.message).not.toContain('SECRETKEY');
    });

    test('timeout message never contains the key', async () => {
        global.fetch = jest.fn().mockRejectedValue(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        const err = await proxyFetch('https://x/q?api_key=SECRETKEY', { timeout: 5 }).catch((e) => e);
        expect(err.message).toContain('timed out');
        expect(err.message).not.toContain('SECRETKEY');
    });

    test('the timeout still runs while the body is read: headers then a stall rejects (red team 28 Nov #9)', async () => {
        // A body that never ends, like undici's: it only settles when the request is aborted.
        global.fetch = jest.fn(async (u, { signal }) => ({
            ok: true,
            json: () => new Promise((_, reject) => signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })))),
        }));
        const err = await Promise.race([
            fetchJson('https://x/stall', { timeout: 50 }).catch((e) => e),
            new Promise((r) => setTimeout(() => r('still pending'), 1000)),
        ]);
        expect(err).toBeInstanceOf(Error);
    });
    test('a fetch that ignores the abort signal still times out (Next cached fetch piping a stalled body, 17 Dec 2026)', async () => {
        // Next's Data Cache reads the whole body before fetch() resolves and does not honour our signal:
        // /api/spy-daily-move hung ~2 min on Nasdaq's stalled body. The deadline must not need the signal.
        global.fetch = jest.fn(() => new Promise(() => {}));
        const t0 = Date.now();
        const err = await Promise.race([
            fetchJson('https://x/stall?key=SECRETKEY', { timeout: 50 }).catch((e) => e),
            new Promise((r) => setTimeout(() => r('still pending'), 1000)),
        ]);
        expect(err).toBeInstanceOf(Error);
        expect(err.message).toContain('timed out');
        expect(err.message).not.toContain('SECRETKEY');
        expect(Date.now() - t0).toBeLessThan(500);
    });

    test('a body that ignores the abort signal still times out', async () => {
        global.fetch = jest.fn(async () => ({ ok: true, json: () => new Promise(() => {}), text: () => new Promise(() => {}) }));
        for (const f of [fetchJson, fetchText]) {
            const err = await Promise.race([
                f('https://x/stall', { timeout: 50 }).catch((e) => e),
                new Promise((r) => setTimeout(() => r('still pending'), 1000)),
            ]);
            expect(err).toBeInstanceOf(Error);
        }
    });
});
