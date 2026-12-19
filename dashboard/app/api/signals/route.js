import { serve } from '../../../lib/store';
import { faultsFrom } from '../../../lib/faults';
import { signalFeed, signalUntil } from '../../../lib/signalFeed';

export const dynamic = 'force-dynamic';

const good = (x) => Array.isArray(x?.signals) && x.signals.length > 0;

/**
 * /api/signals — every /v2 signal's last fire, the day it stops speaking (`until`, as /v2's "Bullish to"), how close
 * it is to its line today (`share`) and SPY's record after (lib/signalFeed.js, the code the Mac's signal ping runs).
 * Read by the phone widget. A signal whose newest reading is over 5 days old marks the answer stale.
 */
export async function GET(request) {
    const faults = faultsFrom(request);
    return serve('signals', async () => {
        const signals = signalUntil(await signalFeed(new URL(request.url).origin), new Date().toLocaleDateString('en-CA', { timeZone: 'America/New_York' }));
        const old = new Date(Date.now() - 5 * 864e5).toISOString().slice(0, 10);
        const late = signals.filter((g) => !(g.asOf >= old)).map((g) => g.id);
        return { signals, _meta: { stale: late.length > 0, hasErrors: late.length > 0, messages: late.length ? [`no fresh reading: ${late.join(', ')}`] : [] } };
    }, { isGood: good, fallback: { signals: [] }, faults });
}
