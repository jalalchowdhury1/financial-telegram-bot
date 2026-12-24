/**
 * spyTiers.js — the DIRECT-source tiers beneath the Lambda for /api/spy and
 * /api/spy-daily-move. Pure of routing: each function takes the env keys, the
 * fault set and a `now`, and returns a payload or throws. The routes wrap them in
 * serve() (never-throws + last-known-good).
 *
 *   /api/spy:            Polygon bars → Nasdaq bars → CNBC bars → Yahoo, each with a live spot
 *                        overlay (Finnhub → CNBC). A tier whose newest bar is NOT the
 *                        latest session and that has no fresh spot is held back as a
 *                        flagged-stale candidate, served only if every tier fails.
 *   /api/spy-daily-move: Finnhub → CNBC → Polygon → Yahoo. Polygon/Yahoo are SKIPPED
 *                        when their newest bar is not the latest session — Polygon's
 *                        free tier has no bar for today, so it used to report
 *                        YESTERDAY's move as today's (-0.42% vs the real +0.60%, Oct 2026).
 *
 * Fault names (`?_fail=`): polygon, finnhub, cnbc, nasdaq, yahoo.
 * Nasdaq closes are unadjusted (price return), like the Lambda's sheet tier; SPY has
 * no splits, so they line up with Polygon's split-adjusted bars to the cent.
 */

import { yahooChart, polygonDaily, finnhubQuote, cnbcQuotes, cnbcBars, nasdaqHistory, nasdaqQuote, dailyChange } from './sources';
import { calculateRSI } from './finance';
import { gate } from './faults';
import { etParts, sessionOf } from './marketClock';

const r2 = (x) => (x == null ? null : Math.round(x * 100) / 100);
const sma = (arr, i, p) => (i >= p - 1 ? arr.slice(i - p + 1, i + 1).reduce((s, v) => s + v, 0) / p : null);
const addDays = (date, n) => new Date(Date.parse(`${date}T12:00:00Z`) + n * 864e5).toISOString().slice(0, 10);
// A spot more than 15% off the newest bar is a vendor glitch, not a SPY move.
const plausible = (spot, ref) => Number.isFinite(spot) && spot > 0 && (!ref || Math.abs(spot / ref - 1) < 0.15);
const fmtPct = (p) => `${p >= 0 ? '+' : ''}${p.toFixed(2)}%`;
// revalidate 0 (was 3600, 17 Dec 2026): Next's Data Cache fills a cached fetch with no abort signal under a
// per-URL lock, so one Nasdaq body that stalled held that URL for every later request on the instance
// (prod: 'timed out after 6000ms' for hours while a fresh preview read it in 1 s). Only hit when the Lambda fails.
const NASDAQ_OPTS = { years: 4, revalidate: 0, timeout: 6000 };
// ~4y daily bars: Nasdaq, then CNBC's date-range bars (gate 'cnbc'). 18 Dec 2026: Vercel's Nasdaq reads timed
// out every night (the Mac's Node read the same URL in 0.6 s) and with nothing behind Nasdaq the 3Y top-up and
// the Polygon-down tier went to a saved copy. A tier's own reason is kept per source in the messages.
const LONG_BARS = [
    ['Nasdaq', 'nasdaq', () => nasdaqHistory('SPY', NASDAQ_OPTS)],
    ['CNBC bars', 'cnbc', () => cnbcBars('SPY', { years: 4, revalidate: 0, timeout: 6000 })],
];

/**
 * The newest NYSE session whose regular open has passed (ET): today from 9:30 on a
 * trading day, otherwise the previous trading day. A daily bar dated earlier than
 * this is a stale day.
 */
export function latestSessionDate(now = Date.now()) {
    const { date, min } = etParts(now);
    const today = sessionOf(date);
    if (today && min >= today.open) return date;
    return sessionBefore(date);
}

/** The NYSE session before `date` (YYYY-MM-DD). */
export function sessionBefore(date) {
    let d = date;
    for (let i = 1; i <= 10; i++) { d = addDays(date, -i); if (sessionOf(d)) break; }
    return d;
}

/**
 * A flagged-stale build (`_meta.asOf` = its last close, YYYY-MM-DD) beats a last-good
 * copy saved on the same or an EARLIER New York day: e.g. the build holds yesterday's
 * close while the KV copy is 5 days old (or was saved intraday on that same day, before
 * the close). A copy saved on a LATER day is newer and keeps winning. The build stays
 * flagged stale either way (serve() opts.preferNewer).
 */
export function spyPreferNewer(payload, savedAt) {
    const asOf = payload?._meta?.stale ? payload._meta.asOf : null;
    const t = Date.parse(savedAt);
    if (!payload || payload.current == null || !asOf || !Number.isFinite(t)) return false;
    return asOf >= etParts(t).date;
}

/** 3Y price return from oldest->newest bars, or null when they span < 3 years (never a shorter window labelled 3Y). */
/** Same calendar date 3 years before `date` (Feb 29 → Feb 28). Owner's pick 2026-10-09. */
export function threeYearsBefore(date) {
    const [y, m, d] = date.split('-');
    const day = m === '02' && d === '29' ? '28' : d;
    return `${Number(y) - 3}-${m}-${day}`;
}

export function return3yFrom(history, current, asOf) {
    // Base = last close on/before the same date 3 years earlier (the usual fund-site
    // convention; owner chose it over "1095 days back" on 2026-10-09). asOf = the date
    // `current` is for (a live spot is today's, not the last bar's). Null unless the
    // bars reach back that far, so a 2-year history never passes as a 3Y return.
    const n = history.length;
    if (!n) return null;
    const target = threeYearsBefore(asOf || history[n - 1].date);
    if (!(history[0].date <= target)) return null;
    let base = null;
    for (const b of history) { if (b.date <= target) base = b; else break; }
    const px3y = base?.price;
    return px3y ? ((current - px3y) / px3y) * 100 : null;
}

/** Build the exact /api/spy shape from an oldest->newest [{date,price}] history.
 *  Requires enough history (>=220 trading days) so MA200/52w/RSI are real —
 *  otherwise throws, so the card never receives a broken partial object.
 *  `extra.return3y` fills the 3Y only when these bars are too short for it;
 *  `extra.meta` merges into _meta (stale flags). */
export function buildSpy(history, current, prevClose, source, extra = {}) {
    // The spot's session counts as a bar: Polygon's free bars end yesterday, and an RSI
    // without today's price was yesterday's (57.26 for Oct 8 vs 63.14 for Oct 9, 2026-10-09).
    const lastBar = history[history.length - 1];
    if (extra.asOf3y && lastBar && Number.isFinite(current)) {
        if (extra.asOf3y > lastBar.date) history = [...history, { date: extra.asOf3y, price: current }];
        else if (extra.asOf3y === lastBar.date) history = [...history.slice(0, -1), { date: lastBar.date, price: current }];
    }
    const prices = history.map((h) => h.price);
    const n = prices.length;
    if (n < 220) throw new Error(`${source}: insufficient history (${n} rows)`);
    const ma200v = sma(prices, n - 1, 200);
    const dc = dailyChange(current, prevClose);
    const last252 = prices.slice(-252);
    const wkHigh = Math.max(...last252);
    // A 3Y return needs 3Y of bars. Polygon's free tier serves ~2y, and clamping the
    // index to 0 used to show that 2-YEAR return as "3Y" (2026-09-26). null = N/A.
    const return3y = return3yFrom(history, current, extra.asOf3y) ?? extra.return3y ?? null;
    const rsi = calculateRSI(history, 9);

    const chartHistory = [];
    for (let i = Math.max(0, n - 302); i < n; i++) {
        chartHistory.push({ date: history[i].date, price: r2(prices[i]), ma50: r2(sma(prices, i, 50)), ma200: r2(sma(prices, i, 200)) });
    }

    return {
        current: r2(current),
        dailyChange: { value: dc.value, pct: dc.pct },
        ma200: { value: r2(ma200v), pct: ma200v ? ((current - ma200v) / ma200v) * 100 : 0 },
        week52High: { value: r2(wkHigh), pct: wkHigh ? ((current - wkHigh) / wkHigh) * 100 : 0 },
        rsi,
        return3y,
        chartHistory,
        // Reaching this return means a full, validated build (n>=220, all stats
        // computed) — that is healthy data, not an error. A degraded *source*
        // is conveyed by the source label; stale builds carry extra.meta.stale.
        _meta: { source, hasErrors: false, messages: [`Served from ${source}`], ...(extra.meta || {}) },
    };
}

/** CNBC SPY quote, rejected unless it belongs to the latest session. -> {current, prevClose, changePct, asOf} */
export async function cnbcSpy(expected, { revalidate = 120 } = {}) {
    const q = (await cnbcQuotes(['SPY'], { revalidate, timeout: 5000 })).SPY;
    if (!q) throw new Error('CNBC: no SPY quote');
    if (!q.asOf || q.asOf < expected) throw new Error(`CNBC quote dated ${q.asOf || '?'}, latest session ${expected}`);
    if (!Number.isFinite(q.change)) throw new Error('CNBC: no change field');
    return { current: q.price, prevClose: q.price - q.change, changePct: q.changePct, asOf: q.asOf };
}

/** Finnhub SPY quote, rejected unless its last trade (`t`) is in the latest session (like cnbcSpy). */
async function finnhubSpy(key, expected) {
    const q = await finnhubQuote('SPY', key);
    const asOf = q.t ? etParts(q.t * 1000).date : null;
    if (!asOf || asOf < expected) throw new Error(`Finnhub quote dated ${asOf || '?'}, latest session ${expected}`);
    return q;
}

/** Live spot for the overlay: Finnhub, then CNBC. Fetched once per request (memoized on ctx). */
function spotOnce(ctx) {
    if (!ctx.spotP) {
        ctx.spotP = (async () => {
            const { finnhubKey, faults, messages, expected } = ctx;
            if (finnhubKey) {
                try { return { ...(await gate('finnhub', faults, () => finnhubSpy(finnhubKey, expected))), label: 'Finnhub' }; }
                catch (e) { messages.push(`Finnhub spot failed: ${e.message}`); }
            }
            try { return { ...(await gate('cnbc', faults, () => cnbcSpy(expected))), label: 'CNBC' }; }
            catch (e) { messages.push(`CNBC spot failed: ${e.message}`); }
            return null;
        })();
    }
    return ctx.spotP;
}

/** The close of the session just before `day`; throws when the source lacks it (its move would span two days; 24 Dec 2026). */
const closeBefore = (history, day) => {
    const b = history.findLast((x) => x.date < day);
    if (b?.date !== sessionBefore(day)) throw new Error(`no close for ${sessionBefore(day)}, the session before ${day}`);
    return b.price;
};

/**
 * Bars -> payload. With a plausible live spot: bars + spot. Without one, the bars'
 * own last close is live ONLY if dated the latest session; otherwise the build is
 * returned as `stale` (relabelled + _meta.stale) for use as a last resort.
 */
async function fromBars(label, history, ctx, extra = {}) {
    const n = history.length;
    const last = history[n - 1];
    const spot = await spotOnce(ctx);
    // The spot is today's bar: it stands in for ONE missing session, never a gap (bars a week
    // behind + a spot missed those closes in the RSI and 52w high; audit 1 Nov 2026).
    const reach = last.date >= sessionBefore(ctx.expected);
    if (spot && plausible(spot.current, last.price) && reach) {
        return { payload: buildSpy(history, spot.current, spot.prevClose, `${label} + ${spot.label} (fallback)`, { ...extra, asOf3y: ctx.expected }) };
    }
    if (spot) ctx.messages.push(reach ? `${spot.label} spot ${spot.current} implausible vs ${label} close ${last.price}; ignored` : `${label} newest bar ${last.date} is more than one session behind the ${spot.label} spot; not joined`);
    const prev = closeBefore(history, last.date);
    if (last.date >= ctx.expected) return { payload: buildSpy(history, last.price, prev, `${label} (fallback)`, extra) };
    ctx.messages.push(`${label} newest bar ${last.date} is not the latest session ${ctx.expected}`);
    return {
        stale: buildSpy(history, last.price, prev, `${label} (fallback, last close ${last.date})`, {
            ...extra,
            meta: { stale: true, hasErrors: true, asOf: last.date },
        }),
    };
}

/** 3Y return for a short (Polygon ~2y) series, from long bars (Nasdaq, then CNBC) that line up with it. null if none do. */
async function long3y(current, history, ctx, asOf) {
    const lastBar = history[history.length - 1];
    for (const [name, fault, read] of LONG_BARS) {
        try {
            const h = await gate(fault, ctx.faults, read);
            const upto = h.filter((b) => b.date <= lastBar.date);
            const tail = upto[upto.length - 1];
            // Nasdaq's daily table lags a session in the evening (17 Nov 2026, 21:50 ET: newest 11/16 while
            // Polygon had 11/17), so line up on Nasdaq's newest bar against Polygon's bar of that same date.
            const twin = tail && history.slice(-2).find((b) => b.date === tail.date);
            if (!twin || Math.abs(tail.price / twin.price - 1) > 0.005) {
                throw new Error(`bars do not line up (${tail?.date} ${tail?.price} vs ${lastBar.date} ${lastBar.price})`);
            }
            const r = return3yFrom(upto, current, asOf);
            if (r == null) throw new Error(`only ${upto.length} bars`);
            return r;
        } catch (e) { ctx.messages.push(`3Y from ${name} unavailable: ${e.message}`); }
    }
    return null;
}

/** Yahoo prevClose from bars: chartPreviousClose is the close BEFORE THE RANGE (5 years ago on range=5y). Yahoo also leaves
 *  a session out at times (15 and 22 Dec 2026): then it throws, never a two-day move. */
function yahooPrev(y) {
    const h = y.history, mt = y.meta?.regularMarketTime;
    return closeBefore(h, mt ? etParts(mt * 1000).date : h[h.length - 1].date);
}

/**
 * /api/spy direct tiers: Polygon(+spot) → Nasdaq(+spot) → CNBC bars(+spot) → Yahoo → stale candidate → throw.
 * `messages` collects the reasons each tier was passed over.
 */
export async function fallbackSpy(messages, faults = new Set(), { env = process.env, now = Date.now() } = {}) {
    const ctx = { faults, messages, expected: latestSessionDate(now), finnhubKey: env.FINNHUB_KEY || '' };
    let stale = null;
    const keep = (r) => { if (r.payload) return r.payload; stale = stale || r.stale; return null; };

    // 1) Polygon (server-friendly; free tier ≈ 2y, so the 3Y comes from Nasdaq bars).
    if (env.POLYGON_KEY) {
        try {
            const p = await gate('polygon', faults, () => polygonDaily('SPY', env.POLYGON_KEY, { years: 5, revalidate: 1800 }));
            const lastBar = p.history[p.history.length - 1];
            const extra = {};
            if (return3yFrom(p.history, lastBar.price) == null) {
                const spot = await spotOnce(ctx);
                const live = spot && plausible(spot.current, lastBar.price);
                extra.return3y = await long3y(live ? spot.current : lastBar.price, p.history, ctx, live ? ctx.expected : lastBar.date);
            }
            const out = keep(await fromBars('Polygon', p.history, ctx, extra));
            if (out) return out;
        } catch (e) { messages.push(`Polygon fallback failed: ${e.message}`); }
    } else {
        messages.push('POLYGON_KEY not configured');
    }

    // 2) Nasdaq, then CNBC bars (KEYLESS; ~4y of daily closes → full 3Y).
    for (const [name, fault, read] of LONG_BARS) {
        try {
            const out = keep(await fromBars(name, await gate(fault, faults, read), ctx));
            if (out) return out;
        } catch (e) { messages.push(`${name} fallback failed: ${e.message}`); }
    }

    // 3) Yahoo 5y — best effort (429s from Vercel/cloud IPs; fine locally). Raw closes: adjusted
    //    ones fold dividends into old prices (3Y 86.75% vs 80.10%, 2026-10-10).
    try {
        const y = await gate('yahoo', faults, () => yahooChart('SPY', { range: '5y', interval: '1d', revalidate: 300, adjusted: false }));
        const last = y.history[y.history.length - 1];
        const quoteDay = y.meta?.regularMarketTime ? etParts(y.meta.regularMarketTime * 1000).date : last.date;
        if (quoteDay >= ctx.expected) return buildSpy(y.history, y.current, yahooPrev(y), 'Yahoo Finance (fallback)', { asOf3y: quoteDay });
        messages.push(`Yahoo quote dated ${quoteDay} is not the latest session ${ctx.expected}`);
        stale = stale || buildSpy(y.history, y.current, yahooPrev(y), `Yahoo Finance (fallback, last close ${quoteDay})`, { meta: { stale: true, hasErrors: true, asOf: quoteDay } });
    } catch (e) { messages.push(`Yahoo fallback failed: ${e.message}`); }

    // 4) Every tier failed to give the latest session: an honest, flagged older close
    //    beats a blank card. Never stored as last-known-good (see the route's shouldStore).
    if (stale) return stale;
    throw new Error(`all SPY tiers failed: ${messages.slice(-3).join(' | ')}`);
}

/**
 * /api/spy-daily-move direct tiers: Finnhub → CNBC → Nasdaq quote → Polygon → Yahoo. A bar-based tier
 * whose newest bar is not the latest session is skipped (it would show an old day's move).
 */
export async function fallbackMove(messages, faults = new Set(), { env = process.env, now = Date.now() } = {}) {
    const expected = latestSessionDate(now);
    if (env.FINNHUB_KEY) {
        try {
            const q = await gate('finnhub', faults, () => finnhubSpy(env.FINNHUB_KEY, expected));
            return { value: fmtPct(dailyChange(q.current, q.prevClose).pct), source: 'Finnhub (fallback)' };
        } catch (e) { messages.push(`Finnhub failed: ${e.message}`); }
    }
    try {
        const q = await gate('cnbc', faults, () => cnbcSpy(expected));
        const pct = Number.isFinite(q.changePct) ? q.changePct : dailyChange(q.current, q.prevClose).pct;
        return { value: fmtPct(pct), source: 'CNBC (fallback)', asOf: q.asOf };
    } catch (e) { messages.push(`CNBC failed: ${e.message}`); }
    // Nasdaq quote (keyless, dated). Added 2026-10-09: Polygon's free tier never has
    // today's bar and Yahoo 429s Vercel, so behind CNBC there was no live tier at all.
    try {
        // revalidate 0, like NASDAQ_OPTS: cached, a stalled Nasdaq body held this route ~2 min (17 Dec 2026).
        const q = await gate('nasdaq', faults, () => nasdaqQuote('SPY', { revalidate: 0 }));
        if (q.asOf < expected) throw new Error(`quote dated ${q.asOf} is not the latest session ${expected}; skipped`);
        return { value: fmtPct(q.changePct), source: 'Nasdaq (fallback)', asOf: q.asOf };
    } catch (e) { messages.push(`Nasdaq failed: ${e.message}`); }
    if (env.POLYGON_KEY) {
        try {
            const p = await gate('polygon', faults, () => polygonDaily('SPY', env.POLYGON_KEY, { years: 1, revalidate: 600 }));
            const last = p.history[p.history.length - 1];
            if (last.date < expected) throw new Error(`newest bar ${last.date} is not the latest session ${expected}; skipped`);
            return { value: fmtPct(dailyChange(p.current, closeBefore(p.history, last.date)).pct), source: 'Polygon (fallback)', asOf: last.date };
        } catch (e) { messages.push(`Polygon failed: ${e.message}`); }
    }
    try {
        const y = await gate('yahoo', faults, () => yahooChart('SPY', { range: '5d', interval: '1d', revalidate: 300, adjusted: false }));
        const last = y.history[y.history.length - 1];
        const quoteDay = y.meta?.regularMarketTime ? etParts(y.meta.regularMarketTime * 1000).date : last.date;
        if (quoteDay < expected) throw new Error(`quote dated ${quoteDay} is not the latest session ${expected}; skipped`);
        return { value: fmtPct(dailyChange(y.current, yahooPrev(y)).pct), source: 'Yahoo Finance (fallback)', asOf: quoteDay };
    } catch (e) { messages.push(`Yahoo failed: ${e.message}`); }
    // Every tier's reason, not the last two: on 4 Nov 2026 the copy said only "Polygon | Yahoo"
    // and nobody could tell why Finnhub, CNBC and Nasdaq had failed first.
    throw new Error(`all SPY move tiers failed: ${messages.join(' | ')}`);
}
