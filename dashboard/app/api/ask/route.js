/**
 * Ask: POST { env } queues a sealed question for the Claude Code session on his Mac; GET ?id= reads its answer.
 * Only envelopes pass through here (lib/ask.js); the passphrase and the words never do. This site is PUBLIC: anyone may POST, but only an
 * envelope sealed with his passphrase opens on the Mac; the 80-a-day cap is what stops passphrase guessing.
 * The store and the queue are the Algos site's (one Upstash for both): the item says site 'fin', and this site counts its own 80 a day.
 */
import { kvCall } from '../../../lib/kv';
import { LIMIT, cleanEnv } from '../../../lib/ask';

export const dynamic = 'force-dynamic';
const out = (body, status = 200) => Response.json(body, { status, headers: { 'cache-control': 'no-store' } });
const Q = 'algos:ask:q';

export async function POST(request) {
    let body = null;
    try { body = await request.json(); } catch { /* not JSON: refused below */ }
    const env = cleanEnv(body?.env);
    if (!env) return out({ error: 'shape' }, 400);
    const day = `fin:ask:n:${new Date().toISOString().slice(0, 10)}`;
    const n = await kvCall(`/incr/${encodeURIComponent(day)}`);
    if (!n) return out({ error: 'store' }, 503);
    await kvCall(`/expire/${encodeURIComponent(day)}/172800`);
    if (n.result > LIMIT) return out({ error: 'limit' }, 429);
    const id = Array.from(globalThis.crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, '0')).join('');
    const pushed = await kvCall(`/rpush/${encodeURIComponent(Q)}`, { method: 'POST', body: JSON.stringify({ id, at: Date.now(), env, site: 'fin' }) });
    if (!pushed) return out({ error: 'store' }, 503);
    await kvCall(`/expire/${encodeURIComponent(Q)}/900`);
    return out({ id });
}

export async function GET(request) {
    const id = new URL(request.url).searchParams.get('id') || '';
    if (!/^[0-9a-f]{16}$/.test(id)) return out({ error: 'id' }, 400);
    const d = await kvCall(`/get/${encodeURIComponent(`algos:ask:a:${id}`)}`);
    if (!d) return out({ error: 'store' }, 503);
    if (d.result == null) return out({ state: 'queued' });
    try { return out(typeof d.result === 'string' ? JSON.parse(d.result) : d.result); } catch { return out({ state: 'failed' }); }
}
