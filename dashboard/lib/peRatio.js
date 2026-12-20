/**
 * S&P 500 P/E — the three-layer cascade behind the "Market Valuation" tile.
 *
 *   1. multpl  (`pe_multpl`) — scrape of "Current S&P 500 PE Ratio" (TTM, as-reported)
 *   2. computed (`pe_computed`) — S&P 500 close ÷ trailing-12M EPS (the same sum multpl
 *                              does), price and EPS from the route's own sources.
 *                              `peSource: 'computed'`; the tile says so. Only while its
 *                              EPS is current (≤ 200 days); else it drops below Yahoo.
 *   3. yahoo   (`pe_yahoo`)  — SPY key-statistics "PE Ratio (TTM)" × 1.07, an estimate
 *                              (the tile says "est."), dated to the last close. A PHANTOM
 *                              from Vercel (JS-walled); kept as a best-effort attempt.
 *   (A FRED `PE10` "CAPE" tier sat here until 2026-10-09 — FRED has no such series,
 *   it 400'd on every call. Removed; `peIsCape` stays false.)
 *
 * Every layer sits behind gate(): `?_fail=pe_multpl,pe_yahoo` proves the computed
 * tier, `?_fail=pe_multpl,pe_yahoo,pe_computed` proves the tile goes N/A rather than
 * inventing a number. Pure given injected fetchers;
 * never throws.
 */
import { gate } from './faults';
import { etParts } from './marketClock';
import { latestCloseMs, SERVED_COPY_GRACE_H } from './servedFreshness';

// multpl's page dated before the newest NYSE close that is ≥ 6 h old = behind: the next tiers
// get a go. Same rule as /api/freshness's `pe` item. A 5-day leeway let a site-wide multpl
// freeze (Fri Oct 30 all Mon 2 Nov night) beat a computed tier holding Monday's close.
const EPS_CURRENT_DAYS = 200;

function multplBehind(asOf, now) {
    const c = latestCloseMs(now.getTime() - SERVED_COPY_GRACE_H * 3600e3);
    return c != null && asOf < etParts(c).date;
}

// "Current S&P 500 PE Ratio: 26.66" — the number must follow the label.
export function parseMultplPe(html) {
    const m = typeof html === 'string' ? html.match(/Current S&P 500 PE Ratio[^\d]*(\d+\.\d+)/) : null;
    const v = m ? parseFloat(m[1]) : NaN;
    return Number.isFinite(v) && v > 0 ? v : null;
}

// multpl's own as-of: `<div id="timestamp">4:00 PM EDT, Fri Oct 30` (no year) → '2026-10-30'.
// The as-of used to be the fetch time, so a Sunday load said Sunday (audit B6).
export function parseMultplAsOf(html, now = new Date()) {
    const m = typeof html === 'string' ? html.match(/id="timestamp">[^<]*?\w{3}\s+([A-Z][a-z]{2})\s+(\d{1,2})\s*</) : null;
    const mon = m ? 'JanFebMarAprMayJunJulAugSepOctNovDec'.indexOf(m[1]) : -1;
    if (mon < 0 || mon % 3) return null;
    let y = now.getUTCFullYear();
    if (Date.UTC(y, mon / 3, +m[2]) > now.getTime() + 2 * 864e5) y -= 1;   // a Dec 31 stamp read in January
    return new Date(Date.UTC(y, mon / 3, +m[2])).toISOString().slice(0, 10);
}

// Yahoo's SPY P/E runs below the index's; ×1.07 is the long-standing bridge.
export function parseYahooPe(html) {
    const m = typeof html === 'string' ? html.match(/PE Ratio \(TTM\)[\s\S]*?(\d+\.\d+)/i) : null;
    const v = m ? parseFloat(m[1]) * 1.07 : NaN;
    return Number.isFinite(v) && v > 0 ? v : null;
}

/**
 * @param {{ multplHtml: () => Promise<string>, yahooHtml: () => Promise<string>,
 *           computed: () => Promise<{ spx:number, spxDate:string, eps:number, epsDate:string }> }} fetchers
 * @param {Set<string>} faults
 * @returns {Promise<{ peRatio: number|null, peSource: 'multpl'|'yahoo'|'computed'|null,
 *                     peIsCape: boolean, peAsOf: string|null, messages: string[] }>}
 */
export async function resolvePeRatio(fetchers, faults, { maskKey = (s) => s, now = new Date() } = {}) {
    const messages = [];
    const err = (e) => maskKey(e?.message || String(e));

    // A page whose own date is old is demoted (the next tiers get a go) and served last,
    // stale:true with its real date, only if nothing else answers.
    let staleMultpl = null;
    try {
        const html = await gate('pe_multpl', faults, () => fetchers.multplHtml());
        const v = parseMultplPe(html);
        const asOf = parseMultplAsOf(html, now);
        if (v && asOf && multplBehind(asOf, now)) {
            staleMultpl = { peRatio: v, peSource: 'multpl', peIsCape: false, peAsOf: asOf, stale: true, messages };
            messages.push(`P/E multpl stale (${asOf})`);
        } else if (v) return { peRatio: v, peSource: 'multpl', peIsCape: false, peAsOf: asOf, messages };
        else messages.push('P/E multpl failed: no match');
    } catch (e) { messages.push(`P/E multpl failed: ${err(e)}`); }

    // Computed before Yahoo while its EPS is current: the latest reported quarter-end, published ~2-3 months after it,
    // is up to ~6 months old by the next report (200 days, the route's own spEps window). Yahoo's SPY P/E × 1.07 is
    // a made-up bridge, so it is served as an estimate, dated to the last close, never as fresh (audit 20 Dec 2026).
    let computed = null, epsCurrent = false;
    try {
        const c = await gate('pe_computed', faults, () => fetchers.computed());
        const v = c && c.eps > 0 ? c.spx / c.eps : NaN;
        // sanity band: the TTM P/E has lived between ~5 and ~125 (2009); outside 5–80 means a bad leg
        if (Number.isFinite(v) && v >= 5 && v <= 80) {
            messages.push(`P/E computed: S&P ${c.spx} (${c.spxDate}) ÷ EPS ${c.eps} (${c.epsDate})`);
            computed = { peRatio: Math.round(v * 100) / 100, peSource: 'computed', peIsCape: false, peAsOf: c.spxDate || null, messages };
            epsCurrent = now.getTime() - Date.parse(c.epsDate) <= EPS_CURRENT_DAYS * 864e5;
        } else messages.push(`P/E computed failed: implausible ${v}`);
    } catch (e) { messages.push(`P/E computed failed: ${err(e)}`); }
    if (computed && epsCurrent) return computed;

    try {
        const v = await gate('pe_yahoo', faults, async () => parseYahooPe(await fetchers.yahooHtml()));
        const close = latestCloseMs(now.getTime());
        if (v) return { peRatio: v, peSource: 'yahoo', peIsCape: false, peAsOf: close != null ? etParts(close).date : null, messages };
        messages.push('P/E Yahoo failed: no match');
    } catch (e) { messages.push(`P/E Yahoo failed: ${err(e)}`); }

    if (computed) return computed;
    if (staleMultpl) return staleMultpl;
    messages.push('P/E unavailable — all layers failed');
    return { peRatio: null, peSource: null, peIsCape: false, peAsOf: null, messages };
}
