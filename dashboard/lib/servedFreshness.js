/**
 * servedFreshness.js — fleet contract v1 for GET /api/freshness.
 *
 * Measures what the dashboard SERVES, not whether a writer ran. Each item reports ages in
 * hours only (no dates, values or content):
 *   inputAgeH   hours since the newest input the served thing should reflect (null = none)
 *   servedAgeH  hours since the input the CURRENTLY served thing reflects (null = unknown)
 *   graceH      allowed producer lag
 *   maxAgeH     optional absolute cap for feeds with no separate input
 * The fleet monitor (not this app) judges red/green; see AGENTS.md "Freshness endpoint".
 *
 * Pipelines (producer -> screen):
 *   rubber-band    Mac mini launchd (weekdays 18:30 ET) -> secret gist -> /api/rubber-band
 *                  -> Rubber Band card + the 🪢 Telegram line. Input = the newest NYSE close.
 *   history-sheet  financial-dashboard-history scraper (GHA cron 02:00 + 14:00 UTC) -> Sheet1
 *                  -> /api/history -> print marks, "What moved" σ, 90-day tap charts.
 */
import { sessionOf, etParts, etWallToMs } from './marketClock';

const H = 3600e3;
const round1 = (x) => Math.round(x * 10) / 10;
const addDays = (date, n) => new Date(Date.parse(`${date}T12:00:00Z`) + n * 864e5).toISOString().slice(0, 10);
const isDate = (s) => typeof s === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(s) && !Number.isNaN(Date.parse(`${s}T00:00:00Z`));

// Close is 16:00 ET (13:00 on early-close days); the Mac runs at 18:30 ET, so an early
// close legitimately waits 5.5 h. +2 h edge cache (lib/cdn.js rubber-band ≤ 2 h).
export const RUBBER_BAND_GRACE_H = 8;
// Scraper runs every 12 h; one dropped GHA run (seen ~1×/fortnight in Sheet1) + GHA queue
// delay must stay green, two in a row must not.
export const HISTORY_GRACE_H = 12;
export const HISTORY_MAX_AGE_H = 30;
// Scraper cron hours (UTC) — the Date column is the runner's UTC date.
const HISTORY_RUN_HOURS_UTC = [2, 14];

/** Epoch ms of a trading day's close (16:00 ET, or 13:00 on early closes); null if not a session. */
export function closeMsOf(date) {
    const s = sessionOf(date);
    return s ? etWallToMs(date, s.close) : null;
}

/** Epoch ms of the newest NYSE close at or before `now`. */
export function latestCloseMs(now = Date.now()) {
    let d = etParts(now).date;
    for (let i = 0; i < 15; i++, d = addDays(d, -1)) {
        const c = closeMsOf(d);
        if (c != null && c <= now) return c;
    }
    return null;
}

/**
 * A once-a-close snapshot ({asOf}) against the newest close whose grace is already up, not the newest
 * close: counted from the newest one, every 16:00 reset the clock and a snapshot days behind read as
 * fine until the grace ran out again (red team 14 Nov 2026). Red whenever the served day is older
 * than a close that is due.
 */
function closeItem(name, payload, graceH, now) {
    const due = latestCloseMs(now - graceH * H);
    const asOf = payload && payload.asOf;
    let served = null;
    if (isDate(asOf)) served = closeMsOf(asOf) ?? etWallToMs(asOf, 16 * 60);
    return {
        name,
        inputAgeH: due == null ? null : round1((now - due) / H),
        servedAgeH: served == null ? null : round1((now - served) / H),
        graceH,
    };
}

/** Rubber band: payload = the /api/rubber-band JSON (producer: scripts/rubber_band.py build_snapshot). */
export const rubberBandItem = (payload, now = Date.now()) => closeItem('rubber-band', payload, RUBBER_BAND_GRACE_H, now);

// Split: the night shift replays the close at 01:30 ET, scripts/split.py publishes at 04:00 ET and
// again at 09:00. Only the 09:00 run has the new close (24 Dec 2026): 17 h after a 16:00 close, 20 h after a 13:00
// half day. 20.5 h covers both and still says Old at 12:30, before the 12:50 trade on a half day.
export const SPLIT_GRACE_H = 20.5;
/** Main / Shartino split: payload = the /api/split JSON (producer: scripts/split.py). */
export const splitItem = (payload, now = Date.now()) => closeItem('split', payload, SPLIT_GRACE_H, now);
/** True when the split is not the newest close's any more (the tile says so). */
export const splitStale = (payload, now = Date.now()) => isRed(splitItem(payload, now));

// Centred: the Mac publishes once a night (~04:10 ET); 30 h = one missed night + slack. Nothing served = red.
export const CENTRED_GRACE_H = 30;
/** Centred: payload = the /api/centred JSON (producer: ~/.local/bin/centred-publish.py). */
export function centredItem(payload, now = Date.now()) {
    const ms = Date.parse(payload?.generated_at ?? '');
    return { name: 'centred', inputAgeH: null, servedAgeH: Number.isFinite(ms) ? round1((now - ms) / H) : null, graceH: CENTRED_GRACE_H, maxAgeH: CENTRED_GRACE_H };
}
/** True when the feed is older than 30 h (the tile says "Old"). */
export const centredStale = (payload, now = Date.now()) => isRed(centredItem(payload, now));

// Own watch: the Mac publishes once a morning (06:25 ET); 30 h = one missed morning + slack, as centred. Nothing served = red.
export const OWN_GRACE_H = 30;
/** Own watch: payload = the /api/own JSON (producer: ~/.local/bin/own-watch.py); the Today card reads it the same way. */
export function ownItem(payload, now = Date.now()) {
    const ms = Date.parse(payload?.made ?? '');
    return { name: 'own', inputAgeH: null, servedAgeH: Number.isFinite(ms) ? round1((now - ms) / H) : null, graceH: OWN_GRACE_H, maxAgeH: OWN_GRACE_H };
}
/** True when the feed is older than 30 h or missing (the Today card says "Alarms unread"). */
export const ownStale = (payload, now = Date.now()) => { const i = ownItem(payload, now); return i.servedAgeH == null || isRed(i); };

/**
 * Newest Sheet1 row: its UTC date and how many rows carry it (1 = only the 02:00 run so
 * far, ≥2 = the 14:00 run too). Rows are raw CSV cells; non-date first cells are skipped.
 */
export function newestRowOf(rows) {
    let date = null;
    let count = 0;
    for (const r of rows || []) {
        const d = r && typeof r[0] === 'string' ? r[0].trim() : '';
        if (!isDate(d)) continue;
        if (date == null || d > date) { date = d; count = 1; } else if (d === date) count++;
    }
    return date ? { date, rows: count } : null;
}

/** History sheet: payload = the /api/history JSON; reads `_meta.newestRow`. */
export function historyItem(payload, now = Date.now()) {
    const nr = payload && payload._meta && payload._meta.newestRow;
    let served = null;
    if (nr && isDate(nr.date)) {
        const hour = nr.rows >= 2 ? HISTORY_RUN_HOURS_UTC[1] : HISTORY_RUN_HOURS_UTC[0];
        served = Date.parse(`${nr.date}T${String(hour).padStart(2, '0')}:00:00Z`);
    }
    return {
        name: 'history-sheet',
        inputAgeH: null,
        servedAgeH: served == null ? null : round1(Math.max(0, now - served) / H),
        graceH: HISTORY_GRACE_H,
        maxAgeH: HISTORY_MAX_AGE_H,
    };
}

/** Same rule the fleet monitor applies — exported so tests prove fresh=green / stale=red. */
// FactSet's forward P/E report (/api/fwd-pe) lands Fridays ~1:30 pm ET and skips up to 3 weeks around
// holidays and in late August. A report found but not read for 6 h = the parser broke; nothing new for
// 30 days = the url moved or the route is down. No answer at all = the item is missing (fleet: red).
// The newest report read without its growth number (g, the Bands view's projection) counts as not read: FactSet
// reworded the "For CY 20XX, analysts are projecting…" sentence and lib/fwdPe.js CY_RE needs the new wording.
export const FWD_PE_GRACE_H = 6;
export const FWD_PE_MAX_AGE_H = 30 * 24;
export function fwdPeItem(payload, now = Date.now()) {
    if (!payload) return null;
    const age = (date) => (isDate(date) ? round1((now - etWallToMs(date, 13 * 60 + 30)) / H) : null);
    return { name: 'fwd-pe', inputAgeH: age(payload.seen), servedAgeH: payload.latest?.g == null ? null : age(payload.latest.date), graceH: FWD_PE_GRACE_H, maxAgeH: FWD_PE_MAX_AGE_H };
}

export function isRed(item) {
    const { inputAgeH, servedAgeH, graceH, maxAgeH } = item;
    if (inputAgeH != null && inputAgeH > graceH && (servedAgeH == null || servedAgeH > inputAgeH + 0.25)) return true;
    if (maxAgeH != null && servedAgeH != null && servedAgeH > maxAgeH) return true;
    return false;
}

// Market stats behind serve()/route tiers (added 2026-10-09 with the KV last-good tier):
// a route can now quietly serve a saved copy for days. Live payload → reflects the
// newest close (servedAgeH = inputAgeH). Saved copy → servedAgeH = hours since it was
// saved (a copy saved after the close still reflects it; one saved before goes red
// once the input is > grace old). Nothing served (Unavailable / error) → null → red.
export const SERVED_COPY_GRACE_H = 6;
export const SERVED_ROUTES = ['spy', 'spy-daily-move', 'market-extra', 'fred', 'sheets', 'fear-greed', 'vol', 'breadth', 'factors', 'jev-pills'];
const ISO_RE = /(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)/;

/** null = nothing usable served; { copy:false } = live; { copy:true, savedMs } = a saved copy. */
export function servedCopyOf(payload) {
    if (!payload || typeof payload !== 'object' || payload.error) return null;
    const m = payload._meta || {};
    const src = String(m.source || payload.source || '');
    if (/^(Unavailable|Failed|Static Defaults|none)$/i.test(src)) return null;
    const copy = !!m.lastGoodAt || /last-good|last-known-good|^Stale/i.test(src);
    // A flagged-stale build (lib/spyTiers: `_meta.stale` + `asOf` = its last close) shows that
    // older close, so it is as old as that session, not live (audit 25 Oct 2026).
    if (!copy && m.stale && isDate(m.asOf)) return { copy: true, savedMs: closeMsOf(m.asOf) ?? etWallToMs(m.asOf, 16 * 60) };
    if (!copy) return { copy: false };
    const t = Date.parse(m.lastGoodAt || (ISO_RE.exec(src) || [])[1] || '');
    return { copy: true, savedMs: Number.isFinite(t) ? t : null };
}

// A LIVE payload is as old as its own newest market date when it carries one (audit 25 Oct
// 2026): a feed that still answers but stopped moving must not grade green. market-extra =
// the oldest of the 10Y, 2Y, oil, gold, BTC and the dated FX pairs (audit A3: a dated quote
// beats an older bar, so each carries the day it was priced); fear-greed = its asOf; vol =
// its oldest ticker asOf; breadth = its oldest pair asOf. No date → the input age.
// factors = the oldest of its benchmark and factor asOf; jev-pills = the oldest of its daily inputs
// (SPY, breadth, vol; FRED + credit are monthly/weekly) (27 Dec 2026: neither row had a grade).
const dayMs = (d) => (isDate(d) ? closeMsOf(d) ?? etWallToMs(d, 16 * 60) : null);
// Bond-market holidays with NYSE open (Columbus Day, Veterans Day on a weekday or observed
// Monday 12th after a Sunday): Treasury publishes no yields (no 10/12/2026, 11/11/2025 or
// 11/12/2018 CSV row), so the prior day's still stands.
const bondClosed = (d) => {
    const [, m, day] = d.split('-').map(Number);
    const wd = new Date(`${d}T12:00:00Z`).getUTCDay();
    return (m === 10 && wd === 1 && day >= 8 && day <= 14) || (m === 11 && day === 11 && wd >= 1 && wd <= 5)
        || (m === 11 && day === 12 && wd === 1);
};
function yieldThroughMs(date) {
    let ms = dayMs(date);
    if (ms == null) return null;
    for (let i = 1, d = date; i <= 5; i++) {
        d = addDays(d, 1);
        if (!sessionOf(d)) continue;
        if (!bondClosed(d)) break;
        ms = closeMsOf(d);
    }
    return ms;
}
export function liveAsOfMs(name, payload) {
    if (name === 'fear-greed') {
        const a = payload.asOf;
        if (isDate(a)) return dayMs(a);
        const ms = Date.parse(a ?? '');
        return Number.isFinite(ms) ? ms : null;
    }
    const oldest = (ms) => { const v = ms.filter((x) => x != null); return v.length ? Math.min(...v) : null; };
    if (name === 'market-extra') {
        const r = payload.rates || {}, c = payload.commodities || {}, fx = payload.fx || {};
        return oldest([yieldThroughMs(r.tnx?.lastDate), yieldThroughMs(r.t2y?.lastDate),
            ...[c.cl, c.gc, c.btc, fx.usdcad, fx.usdinr].map((m) => dayMs(m?.lastDate))]);
    }
    if (name === 'vol') return oldest((payload.tickers || []).map((x) => dayMs(x?.asOf)));
    if (name === 'breadth') return oldest(Object.values(payload.pairs || {}).map((x) => dayMs(x?.asOf)));
    if (name === 'factors') return oldest([payload.asOf, ...(payload.factors || []).map((f) => f?.asOf)].map(dayMs));
    if (name === 'jev-pills') { const d = payload._meta?.dataAsOf || {}; return oldest([d.spy, d.breadth, d.vol].map(dayMs)); }
    return null;
}

// fred / sheets / fear-greed carry no single market date: a live answer that flags itself
// (`_meta.hasErrors` / `stale`: a partial FRED load, a stale AAII, a VIX proxy standing in
// for CNN's index) is not the newest data, so it grades as nothing served.
const FLAGGED_IS_UNSERVED = new Set(['fred', 'sheets', 'fear-greed']);

export function servedCopyItem(name, payload, now = Date.now()) {
    const newest = latestCloseMs(now);
    const inputAgeH = newest == null ? null : round1((now - newest) / H);
    let s = servedCopyOf(payload);
    // The probe's own fetch failed (app/api/freshness servedSibling): name it, never a bare "(none)".
    let why = typeof payload?.error === 'string' ? payload.error.slice(0, 240) : undefined;
    if (s && !s.copy && FLAGGED_IS_UNSERVED.has(name) && (payload._meta?.hasErrors || payload._meta?.stale)) {
        s = null;
        // Carry the route's own reason up to the fleet row (5 Nov 2026: a bare "(none)" hid a sheet VIX check).
        why = (payload._meta.messages || []).filter((m) => /stale|fail|off |last-good|error/i.test(m)).join('; ').slice(0, 240) || undefined;
    }
    let servedAgeH = null;
    const own = s && !s.copy ? liveAsOfMs(name, payload) : null;
    if (own != null) servedAgeH = round1(Math.max(0, now - own) / H);
    else if (s && !s.copy) servedAgeH = inputAgeH;
    else if (s && s.savedMs != null) servedAgeH = round1((now - s.savedMs) / H);
    return { name: `served:${name}`, inputAgeH, servedAgeH, graceH: SERVED_COPY_GRACE_H, ...(why ? { why } : {}) };
}

// The Market Valuation tile's trailing P/E rides inside /api/fred, whose served:fred grade counts
// only the FRED series: it stays green while the P/E freezes or CAPE stands in (1 Nov 2026).
// Its own as-of (lib/peRatio.js): multpl's page stamp (moves intraday, cached 30 min), the
// computed tier's S&P close, Yahoo's fetch time. CAPE or no P/E = nothing served → red past grace.
export function peItem(fred, now = Date.now()) {
    const newest = latestCloseMs(now);
    const a = fred?.peRatio != null && !fred.peIsCape ? fred.peRatioAsOf : null;
    const ms = isDate(a) ? dayMs(a) : Date.parse(a ?? '');
    return {
        name: 'pe',
        inputAgeH: newest == null ? null : round1((now - newest) / H),
        servedAgeH: Number.isFinite(ms) ? round1(Math.max(0, now - ms) / H) : null,
        graceH: SERVED_COPY_GRACE_H,
    };
}

// Polymarket trades 24/7, so no close to grade against: the board's own fetch `timestamp` (a
// last-good copy keeps the original) against a 6 h cap. Nothing usable served → no item
// (the fleet's expect_items reads a missing item as red).
export const POLYMARKET_MAX_AGE_H = 6;
export function polymarketItem(payload, now = Date.now()) {
    const ms = servedCopyOf(payload) ? Date.parse(payload.timestamp ?? '') : NaN;
    if (!Number.isFinite(ms)) return null;
    return { name: 'served:polymarket', inputAgeH: null, servedAgeH: round1(Math.max(0, now - ms) / H), graceH: POLYMARKET_MAX_AGE_H, maxAgeH: POLYMARKET_MAX_AGE_H };
}

export function buildFreshness(raw, now = Date.now()) {
    return {
        app: 'financial-telegram-bot',
        v: 1,
        items: [
            rubberBandItem(raw.rubberBand, now), splitItem(raw.split, now), centredItem(raw.centred, now), ownItem(raw.own, now), historyItem(raw.history, now),
            ...SERVED_ROUTES.map((r) => servedCopyItem(r, raw.served?.[r], now)), peItem(raw.served?.fred, now),
            fwdPeItem(raw.fwdPe, now), polymarketItem(raw.polymarket, now),
        ].filter(Boolean),
    };
}
