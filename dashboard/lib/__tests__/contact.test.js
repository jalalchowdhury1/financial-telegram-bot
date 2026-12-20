/** @jest-environment node */
import { okEmail, contact } from '../contact';

const env = { ...process.env };
let calls;
const kv = (counts = [1, 1]) => { let n = 0; return jest.fn(async (url, init) => { calls.push([String(url), init]); if (String(url).includes('/incr/')) return { ok: true, json: async () => ({ result: counts[n++] }) }; return { ok: true, json: async () => ({ result: 1 }) }; }); };
beforeEach(() => { calls = []; process.env = { ...env, KV_REST_API_URL: 'https://kv.test', KV_REST_API_TOKEN: 't' }; delete process.env.RESEND_API_KEY; delete process.env.OWNER_EMAIL; });
afterAll(() => { process.env = env; });

test('okEmail takes an address and nothing else', () => {
    expect(okEmail('a@b.co')).toBe(true);
    for (const bad of ['', 'a@b', 'a b@c.com', 'a@b.com, c@d.com', `${'x'.repeat(120)}@b.com`, null, 5]) expect(okEmail(bad)).toBe(false);
});

test('a request is kept; the hidden box and a bad address keep nothing', async () => {
    global.fetch = kv();
    expect(await contact({ email: 'a@b.co', trap: 'x', ip: '1', site: 'S' })).toBe(200);
    expect(await contact({ email: 'nope', ip: '1', site: 'S' })).toBe(400);
    expect(calls).toEqual([]);
    expect(await contact({ email: 'a@b.co', ip: '1', site: 'S', now: new Date('2026-12-19T12:00:00Z') })).toBe(200);
    const push = calls.find(([u]) => u.includes('/lpush/'));
    expect(JSON.parse(push[1].body)).toEqual({ email: 'a@b.co', site: 'S', at: '2026-12-19T12:00:00.000Z' });
    expect(calls.some(([u]) => u.includes('resend'))).toBe(false);   // no key: no mail
});

test('the fourth from one visitor in a day is refused, and KV down is not "kept"', async () => {
    global.fetch = kv([5, 4]);
    expect(await contact({ email: 'a@b.co', ip: '1', site: 'S' })).toBe(429);
    expect(calls.some(([u]) => u.includes('/lpush/'))).toBe(false);
    global.fetch = jest.fn(async () => ({ ok: false, json: async () => ({}) }));
    expect(await contact({ email: 'a@b.co', ip: '1', site: 'S' })).toBe(503);
});

test('with a mail key the owner is mailed, reply-to the visitor', async () => {
    process.env.RESEND_API_KEY = 'k'; process.env.OWNER_EMAIL = 'owner@test.example';
    global.fetch = kv();
    expect(await contact({ email: 'a@b.co', ip: '1', site: 'S' })).toBe(200);
    const mail = JSON.parse(calls.find(([u]) => u.includes('api.resend.com'))[1].body);
    expect(mail).toMatchObject({ to: ['owner@test.example'], reply_to: 'a@b.co', subject: 'Contact request · S' });
});
