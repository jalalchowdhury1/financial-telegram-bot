/** @jest-environment node */
import { okEmail, contact, ipKey } from '../contact';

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

// Red team 19 Dec 2026: one IP sending 40 posts used up the shared day cap and shut the box for everyone.
test('a refused visitor never touches the shared day count; the day cap itself still refuses', async () => {
    global.fetch = kv([4]);                                   // this visitor's 4th today
    expect(await contact({ email: 'a@b.co', ip: '1.2.3.4', site: 'S' })).toBe(429);
    expect(calls.filter(([u]) => u.includes('/incr/')).map(([u]) => decodeURIComponent(u))).toEqual([expect.stringContaining('contact:ip:')]);
    calls = []; global.fetch = kv([1, 41]);                   // a fresh visitor, the day's 41st
    expect(await contact({ email: 'a@b.co', ip: '5.6.7.8', site: 'S' })).toBe(429);
    expect(calls.some(([u]) => u.includes('/lpush/'))).toBe(false);
});

test('every count refreshes its TTL, the list is trimmed, and an IPv6 visitor is one /64', async () => {
    global.fetch = kv([2, 7]);
    expect(await contact({ email: 'a@b.co', ip: '2001:db8:1:2:aaaa:bbbb:cccc:dddd', site: 'S' })).toBe(200);
    const urls = calls.map(([u]) => decodeURIComponent(u));
    expect(urls.filter((u) => u.includes('/expire/')).length).toBe(2);
    expect(urls.some((u) => u.includes('/ltrim/contact:requests/0/999'))).toBe(true);
    expect(urls.some((u) => u.includes('contact:ip:') && u.includes(':2001:db8:1:2') && !u.includes('aaaa'))).toBe(true);
    expect(ipKey('1.2.3.4')).toBe('1.2.3.4');
});

test('okEmail refuses control and invisible characters, and takes a punycode domain', () => {
    for (const bad of ['a\u0000b@c.com', 'a\u0007@b.com', '\u202eabc@b.com', 'x\u200b@b.com', 'a@b.com\nBcc: x@y.com']) expect(okEmail(bad)).toBe(false);
    expect(okEmail('a@x.xn--p1ai')).toBe(true);
});
