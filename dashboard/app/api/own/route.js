import { EXTERNAL_URLS } from '../../../lib/constants';
import crypto from 'crypto';
import { serve, kvKeyFor, loadLastGood, loadLastGoodKV } from '../../../lib/store';
import { defaultKv, parseEnvelope } from '../../../lib/kv';
import { faultsFrom, trip } from '../../../lib/faults';
import { publicOwn, validateOwn } from '../../../lib/own';
import { ownStale } from '../../../lib/servedFreshness';
import { cacheHeaders } from '../../../lib/cdn';

export const dynamic = 'force-dynamic';

/**
 * /api/own — the morning own-watch (alarms on what he owns + the race), published by the Mac mini to the split's
 * secret gist; this route relays it, as /api/centred, rebuilt from an allow-list (lib/own.js). The Mac also POSTs it here
 * (key OWN_PUSH_KEY): that copy is served when it is the newer one (one KV read per run; the edge keeps the answer about 5 min).
 * With no gist, a pushed copy past the 30 h rule, or older than the copy this route last served, is never served as live:
 * serve()'s last-good copy answers instead.
 */
const PUSH = kvKeyFor('own-push');
const at = (x) => Date.parse(x.made);
export async function GET(request) {
    request.headers.get('user-agent');
    const faults = faultsFrom(request);
    const res = await serve('own', async () => {
        const off = (...f) => f.some((x) => faults.has(x));
        const pushed = off('push') ? null : loadLastGoodKV('own-push').then((x) => publicOwn(x?.data));
        let snap = null, source = 'gist', err = null;
        try {
            trip('gist', faults);
            const res = await fetch(`${EXTERNAL_URLS.OWN_GIST}?t=${Date.now()}`, { cache: 'no-store', next: { revalidate: 0 }, signal: AbortSignal.timeout(8000) });
            if (!res.ok) throw new Error(`gist returned ${res.status}`);
            snap = publicOwn(await res.json());
            if (!snap) throw new Error('snapshot failed validation');
        } catch (e) { err = e; }
        const p = await pushed;
        if (p && snap ? at(p) > at(snap) : p && !ownStale(p)) {
            // no gist: the copy serve() kept (/tmp, then KV) may be newer than the pushed one; the fault switches hide it here as they do there
            const kept = snap ? null : (!off('lastgood', 'tmplg') && publicOwn(loadLastGood('own')?.data)) || (!off('lastgood', 'kvlg') && publicOwn((await loadLastGoodKV('own'))?.data));
            if (!kept || at(kept) <= at(p)) { snap = p; source = 'push'; }
        }
        if (!snap) throw err;
        const stale = ownStale(snap);
        return { ...snap, _meta: { source, hasErrors: stale, stale, messages: stale ? [`own is as of ${snap.made}: the morning run may have missed`] : [] } };
    }, {
        isGood: (x) => validateOwn(x),
        fallback: { v: 1, made: null, asof: null, holds: null, near: null, alarms: [], race: null },
        faults,
    });
    // serve() sends its last-good and fallback answers with no edge copy, so a gist outage ran the function on every load:
    // those get the short degraded copy (lib/cdn.js DEGRADED_MAX_AGE), as /api/sheets' fallback does. Never in fault-test mode.
    if (!faults.size && !res.headers.has('vercel-cdn-cache-control')) res.headers.set('vercel-cdn-cache-control', cacheHeaders('own', { degraded: true })['vercel-cdn-cache-control']);
    return res;
}

const same = (a, b) => crypto.timingSafeEqual(crypto.createHash('sha256').update(a).digest(), crypto.createHash('sha256').update(b).digest());
const say = (body, status) => Response.json(body, { status, headers: { 'cache-control': 'no-store' } });

/** POST /api/own — the Mac's second way in: the same feed, header x-own-key. Stored cleaned; an older one never replaces a newer one. */
export async function POST(request) {
    const key = process.env.OWN_PUSH_KEY || '';
    if (key.length < 32 || !same(request.headers.get('x-own-key') || '', key)) return new Response(null, { status: 401 });
    const text = await request.text();
    if (Buffer.byteLength(text) > 65536) return new Response(null, { status: 413 });
    let snap = null;
    try { snap = publicOwn(JSON.parse(text)); } catch { /* not JSON: 422 below */ }
    if (!snap || Date.parse(snap.made) > Date.now() + 5 * 60e3) return new Response(null, { status: 422 });   // a future stamp would outrank every later run
    const r = await defaultKv.read(PUSH);
    if (!r.ok) return say({ ok: false }, 503);              // unreadable is not empty: never let an older feed in on an outage
    const had = publicOwn(parseEnvelope(r.value)?.data);
    if (had && Date.parse(had.made) > Date.parse(snap.made)) return say({ ok: false, made: had.made }, 409);
    if (!(await defaultKv.set(PUSH, { data: snap, savedAt: new Date().toISOString() }))) return say({ ok: false }, 503);
    return say({ ok: true, made: snap.made }, 200);
}
