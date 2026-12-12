/** @jest-environment node */
// FAKE envelopes only; kvCall is mocked, so nothing reaches the real KV.
jest.mock('../../../../lib/kv', () => ({ kvCall: jest.fn() }));
import { kvCall } from '../../../../lib/kv';
import { GET, POST } from '../route';

const ENV = { enc: 'aes-256-gcm', v: 1, kdf: 'pbkdf2-sha256', iter: 600000, salt: 'A'.repeat(22) + '==', iv: 'B'.repeat(16), ct: 'Q0FGRQ==' };
const post = (body) => POST(new Request('http://x/api/ask', { method: 'POST', body: JSON.stringify(body) }));
const get = (id) => GET(new Request(`http://x/api/ask?id=${id}`));
let count;
beforeEach(() => {
    count = 0;
    kvCall.mockReset();
    kvCall.mockImplementation(async (path) => (path.startsWith('/incr/') ? { result: ++count } : { result: 1 }));
});

test('a good envelope is queued as {id, at, env} with the agreed KV commands', async () => {
    const r = await post({ env: ENV });
    expect(r.status).toBe(200);
    expect(r.headers.get('cache-control')).toBe('no-store');
    const { id } = await r.json();
    expect(id).toMatch(/^[0-9a-f]{16}$/);
    const paths = kvCall.mock.calls.map((c) => c[0]);
    expect(paths[0]).toMatch(/^\/incr\/fin%3Aask%3An%3A\d{4}-\d{2}-\d{2}$/);
    expect(paths.slice(1)).toEqual([paths[0].replace('/incr/', '/expire/') + '/172800', '/rpush/algos%3Aask%3Aq', '/expire/algos%3Aask%3Aq/900']);
    const pushed = JSON.parse(kvCall.mock.calls[2][1].body);
    expect(pushed).toEqual({ id, at: expect.any(Number), env: ENV, site: 'fin' });
});

test('bad shape, oversize or wrong iter is refused before KV', async () => {
    for (const env of [null, { ...ENV, iter: 100000 }, { ...ENV, ct: 'A'.repeat(8004) }, { ...ENV, enc: 'none' }, { ...ENV, salt: 'short' }]) {
        expect((await post({ env })).status).toBe(400);
    }
    expect((await POST(new Request('http://x/api/ask', { method: 'POST', body: 'not json' }))).status).toBe(400);
    expect(kvCall).not.toHaveBeenCalled();
});

test('a plaintext q beside or inside the envelope is never stored', async () => {
    await post({ env: { ...ENV, q: 'FAKE words' }, q: 'FAKE words' });
    const body = kvCall.mock.calls.find((c) => c[0].startsWith('/rpush/'))[1].body;
    expect(body).not.toContain('FAKE words');
    expect(JSON.parse(body).env).toEqual(ENV);
});

test('the 81st question of the day is 429 limit and is not queued', async () => {
    count = 80;
    const r = await post({ env: ENV });
    expect(r.status).toBe(429);
    expect(await r.json()).toEqual({ error: 'limit' });
    expect(kvCall.mock.calls.some((c) => c[0].startsWith('/rpush/'))).toBe(false);
});

test('KV missing or down is 503 store', async () => {
    kvCall.mockResolvedValue(null);
    const r = await post({ env: ENV });
    expect(r.status).toBe(503);
    expect(await r.json()).toEqual({ error: 'store' });
    expect((await get('0123456789abcdef')).status).toBe(503);
});

test('GET: queued when absent, the stored JSON when present, 400 on a bad id', async () => {
    kvCall.mockResolvedValue({ result: null });
    const q = await get('0123456789abcdef');
    expect(await q.json()).toEqual({ state: 'queued' });
    expect(q.headers.get('cache-control')).toBe('no-store');
    expect(kvCall).toHaveBeenCalledWith('/get/algos%3Aask%3Aa%3A0123456789abcdef');
    kvCall.mockResolvedValue({ result: JSON.stringify({ state: 'done', env: ENV }) });
    expect(await (await get('0123456789abcdef')).json()).toEqual({ state: 'done', env: ENV });
    expect((await get('../etc')).status).toBe(400);
});
