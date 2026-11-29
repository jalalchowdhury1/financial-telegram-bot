import { EXTERNAL_URLS } from '../../../lib/constants';
import { serve } from '../../../lib/store';
import { faultsFrom, trip } from '../../../lib/faults';
import { publicOwn, validateOwn } from '../../../lib/own';
import { ownStale } from '../../../lib/servedFreshness';
import { cacheHeaders } from '../../../lib/cdn';

export const dynamic = 'force-dynamic';

/**
 * /api/own — the morning own-watch (alarms on what he owns + the race), published by the Mac mini to the split's
 * secret gist; this route relays it, as /api/centred, rebuilt from an allow-list (lib/own.js).
 */
export async function GET(request) {
    request.headers.get('user-agent');
    const faults = faultsFrom(request);
    const res = await serve('own', async () => {
        trip('gist', faults);
        const res = await fetch(`${EXTERNAL_URLS.OWN_GIST}?t=${Date.now()}`, { cache: 'no-store', next: { revalidate: 0 }, signal: AbortSignal.timeout(8000) });
        if (!res.ok) throw new Error(`gist returned ${res.status}`);
        const snap = publicOwn(await res.json());
        if (!snap) throw new Error('snapshot failed validation');
        const stale = ownStale(snap);
        return { ...snap, _meta: { source: 'gist', hasErrors: stale, stale, messages: stale ? [`own is as of ${snap.made}: the morning run may have missed`] : [] } };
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
