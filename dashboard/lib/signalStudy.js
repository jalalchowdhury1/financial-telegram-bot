/**
 * A signal at or past its line (AAII bears − bulls 20+, VIX ÷ VIX 3M 1+): what SPY did next. Pure,
 * so the v2 drill-in (components/SignalStudy.js) and its test share it.
 *
 * An episode starts at the first reading at/past the line after 3 quiet months (none in the 91 days
 * before), so a long fearful run counts once. Its path is SPY's close (price only, no dividends)
 * from the first trading day on/after the reading to `months` later. The base rate is the same
 * window started on every trading day the signal has data for, so "after a signal" has something honest to beat.
 */
import { todayET } from './marks.js'; // with its extension: scripts/signal-states.mjs loads this file in plain Node

const DAY = 86400000;
const ms = (iso) => Date.parse(`${iso}T00:00:00Z`);
const QUIET = 91 * DAY;
const GRID = 60; // average-path resolution

export const plusMonthsIso = (iso, n) => {
    const [y, m, d] = iso.split('-').map(Number), last = new Date(Date.UTC(y, m - 1 + n + 1, 0)).getUTCDate(); // stops at month end: Aug 31 + 6 = Feb 28
    return new Date(Date.UTC(y, m - 1 + n, Math.min(d, last))).toISOString().slice(0, 10);
};

/**
 * AAII's outlook, one rule for v2, v1 and the ping. The latest 20+ run in the sheet's daily `days` (rows repeat each weekly
 * survey) fired on the run's first day and speaks for `months` after its last survey, so a later low week does not end it.
 * A 20+ `aaii` speaks for `months` from its survey day (`asOf`), so a stuck one runs out; undated, only a reading whose
 * days reach the last 5 counts (from today). Days are New York's, whatever the device's clock.
 * @returns {{ until: string|null, fired: {on: string, until: string}|null, read: boolean }} read = a reading from the last 5 days
 */
export function aaiiOutlook(days, aaii, asOf, { line = 20, months = 6, now = Date.now() } = {}) {
    const p = days || [];
    let fired = null, j = p.length - 1;
    while (j >= 0 && !(p[j].value >= line)) j--;
    if (j >= 0) {
        let i = j;
        while (i > 0 && p[i - 1].value >= line) i--;
        while (j > i && p[j - 1].value === p[j].value) j--;
        fired = { on: p[i].date, until: plusMonthsIso(p[j].date, months) };
    }
    const today = todayET(new Date(now)), recent = todayET(new Date(now - 5 * DAY));
    const read = Number.isFinite(aaii) && p.at(-1)?.date >= recent;
    const start = /^\d{4}-\d{2}-\d{2}$/.test(asOf || '') ? asOf : read ? today : null;
    const nowUntil = Number.isFinite(aaii) && aaii >= line && start ? plusMonthsIso(start, months) : null;
    const until = nowUntil && nowUntil >= today ? nowUntil : fired && fired.until >= today ? fired.until : null;
    return { until, fired, read };
}

/** First index with date ≥ iso (pts.length when none). */
function from(pts, iso) {
    let lo = 0, hi = pts.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (pts[m].date < iso) lo = m + 1; else hi = m; }
    return lo;
}

function stats(rets) {
    if (!rets.length) return null;
    const s = [...rets].sort((a, b) => a - b), n = s.length;
    return {
        n,
        avg: rets.reduce((a, b) => a + b, 0) / n,
        median: n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2,
        win: rets.filter((r) => r > 0).length / n,
    };
}

/** The readings that started an episode, from `points` [{date, value}]. */
export function signalEpisodes(points, line) {
    const eps = [];
    let last = -Infinity;
    for (const p of points) {
        if (!(p.value >= line)) continue;
        if (ms(p.date) - last > QUIET) eps.push({ ...p });
        last = ms(p.date);
    }
    return eps;
}

/**
 * Lead combos: two dashboard stats that, past their lines together, led to a good next 6 months. A
 * 2026-10-31 search of every baked stat (level, 3-month and 1-year change by date; ~160k pairs, lines from
 * pre-2010 data, then a 2010+ re-test, a time-shift placebo and the lines around each; notes in the commit)
 * kept these. `key` = the sheet metric and /history file; `days` = a change over that many days (`pct` = in %,
 * else in points), none = the level.
 * `young` = on the card before it passed that bar (Jalal's call, 1 Nov 2026): marked young, never pinged (not in
 * SIGNALS). `pf` = `pt` with FactSet's forward P/E (key `fwdPe`: made daily by LeadCombos, not a /history file),
 * 7 for 7 since 2011, too few to tell from luck.
 */
/** The day the search kept these pairs: a fire after it is out of sample (components/ComboRecord.js). */
export const COMBOS_PICKED = '2026-10-31';
export const COMBOS = [
    { id: 'fo', name: 'Fear + oil crash', tip: 'AAII 20+ while oil is down 15%+ on the year.',
        legs: [{ key: 'aaiiDiff', label: 'AAII', line: 20 }, { key: 'cl', label: 'Oil 1y', days: 365, pct: true, line: -15 }] },
    { id: 'cu', name: 'Jobs fine + CAD slump', tip: 'Jobless claims down 6%+ while USD/CAD is up 3%+, both in 3 months.',
        legs: [{ key: 'claims', label: 'Claims 3m', days: 91, pct: true, line: -6 }, { key: 'usdcad', label: 'USD/CAD 3m', days: 91, pct: true, line: 3 }] },
    { id: 'hv', name: 'Panic + housing boom', tip: 'VIX 25+ while housing starts are up 8%+ in 3 months.',
        legs: [{ key: 'vixCurrent', label: 'VIX', line: 25 }, { key: 'housing', label: 'Housing 3m', days: 91, pct: true, line: 8 }] },
    { id: 'pt', name: 'Selloff + falling rates', tip: 'P/E down 6.5%+ and the 10Y down 0.4+ pts, both in 3 months.',
        legs: [{ key: 'peRatio', label: 'P/E 3m', days: 91, pct: true, line: -6.5 }, { key: 'tnx', label: '10Y 3m', days: 91, line: -0.4 }] },
    { id: 'pf', name: 'Fwd selloff + rates', young: true, tip: 'Forward P/E down 6.5%+ and the 10Y down 0.4+ pts, both in 3 months.',
        legs: [{ key: 'fwdPe', label: 'Fwd P/E 3m', days: 91, pct: true, line: -6.5 }, { key: 'tnx', label: '10Y 3m', days: 91, line: -0.4 }] },
];
const STALE = 45 * DAY; // a reading still counts this long (monthly stats print about monthly)

/** A leg on its own dates: the reading, or its change vs the reading `days` earlier (by date, never by row). */
function legSeries(pts, { days, pct }) {
    if (!days) return pts.filter((p) => Number.isFinite(p.value));
    const out = [];
    let k = 0;
    for (const p of pts) {
        const ago = ms(p.date) - days * DAY;
        while (k < pts.length - 1 && ms(pts[k + 1].date) <= ago) k++;
        const b = pts[k];
        if (!(ms(b.date) <= ago && ago - ms(b.date) <= STALE && Number.isFinite(p.value) && Number.isFinite(b.value))) continue;
        out.push({ date: p.date, value: pct ? (p.value / b.value - 1) * 100 : p.value - b.value });
    }
    return out;
}

/**
 * One combo as one series for the study: on every date any leg has, `value` = the LESSER of each leg ÷ its
 * line (1+ = both past their lines; clamped −1..2 for the charts) and `legs` = each leg's reading.
 * `asOf` = the oldest leg's own date (a leg carried 45 days is that old, whatever the other's date).
 * `series` = each leg's points, in the combo's order.
 */
export function comboSeries(combo, ...series) {
    const L = combo.legs.map((l, i) => legSeries(series[i] || [], l));
    const dates = [...new Set(L.flatMap((s) => s.map((p) => p.date)))].sort();
    const at = L.map(() => 0), out = [];
    for (const d of dates) {
        const ps = L.map((s, i) => {
            while (at[i] < s.length - 1 && s[at[i] + 1].date <= d) at[i]++;
            const p = s[at[i]];
            return p && p.date <= d && ms(d) - ms(p.date) <= STALE ? p : null;
        });
        if (ps.includes(null)) continue;
        const legs = ps.map((p) => p.value), asOf = ps.reduce((m, p) => (p.date < m ? p.date : m), d);
        out.push({ date: d, asOf, value: Math.max(-1, Math.min(2, ...legs.map((v, i) => v / combo.legs[i].line))), legs });
    }
    return out;
}

/**
 * Every /v2 signal with a fire date: AAII, VIX over VIX 3M and the Lead combos but the young. `months` = the horizon its
 * proof opens on. scripts/signal-states.mjs prints their states for the Mac's daily ping (~/.local/bin/signal-ping).
 */
export const SIGNALS = [
    { id: 'aaii', name: 'AAII fear 20+', key: 'aaiiDiff', line: 20, months: 6 },
    { id: 'vix', name: 'VIX over VIX 3M', key: 'vix-ratio-daily', line: 1, months: 1 },
    ...COMBOS.filter((c) => !c.young).map((c) => ({ id: c.id, name: c.name, combo: c, line: 1, months: 6 })),
];

/**
 * Each signal's last fire (first reading past its line after 3 quiet months), its newest reading as a share
 * of its line, and SPY's record `months` after. `files` = {key: points}, `spy` = [{date, price}].
 */
export function signalStates(files, spy) {
    return SIGNALS.map((g) => {
        const pts = g.combo ? comboSeries(g.combo, ...g.combo.legs.map((l) => files[l.key])) : files[g.key] || [];
        const st = signalStudy(pts, spy, g.months, g.line)?.stats, now = pts[pts.length - 1];
        return { id: g.id, name: g.name, months: g.months, fired: signalEpisodes(pts, g.line).pop()?.date || null,
            asOf: now?.asOf || now?.date || null, share: now ? now.value / g.line : null, n: st?.n || 0, avg: st?.avg ?? null, win: st?.win ?? null };
    });
}

/**
 * `{ episodes, stats, base, avgPath }` for one horizon. Each episode: `{date, value, ret, low, live, p0, end,
 * path:[{x 0..1, r}]}`; `p0` = SPY at the start, `end` = the window's last day, `ret`/`low` are SPY's change at the end of the window (so far, when live)
 * and its worst point inside it. Live episodes stay out of `stats` and `avgPath`.
 */
export function signalStudy(points, spy, months, line) {
    if (!points?.length || !spy?.length) return null;
    const lastSpy = spy[spy.length - 1].date;
    const episodes = signalEpisodes(points, line).map((e) => {
        const i0 = from(spy, e.date);
        if (e.date < spy[0].date || i0 >= spy.length) return null; // SPY starts 1993
        const end = plusMonthsIso(e.date, months), t0 = ms(spy[i0].date), T = ms(end) - t0;
        const p0 = spy[i0].price, path = [];
        let low = 0;
        for (let i = i0; i < spy.length && spy[i].date <= end; i++) {
            const r = spy[i].price / p0 - 1;
            low = Math.min(low, r);
            path.push({ x: (ms(spy[i].date) - t0) / T, r });
        }
        if (!path.length) return null; // SPY's next day is past the window's end (a gap in the file)
        const step = Math.ceil(path.length / 90); // ≤ ~90 points a line
        return {
            ...e, live: lastSpy < end, ret: path[path.length - 1].r, low, p0, end,
            path: path.filter((_, k) => k % step === 0 || k === path.length - 1),
        };
    }).filter(Boolean);

    const done = episodes.filter((e) => !e.live);
    const base = [];
    for (let i = from(spy, points[0].date), j = i; i < spy.length; i++) { // the signal's own years
        const end = plusMonthsIso(spy[i].date, months);
        if (end > lastSpy) break;
        while (j < spy.length - 1 && spy[j + 1].date <= end) j++;
        base.push(spy[j].price / spy[i].price - 1);
    }
    const avgPath = done.length ? Array.from({ length: GRID + 1 }, (_, g) => {
        const x = g / GRID;
        const rs = done.map(({ path }) => {
            const k = path.findIndex((p) => p.x >= x);
            if (k <= 0) return k === 0 ? path[0].r : path[path.length - 1].r;
            const a = path[k - 1], b = path[k];
            return a.r + ((b.r - a.r) * (x - a.x)) / (b.x - a.x || 1);
        });
        return { x, r: rs.reduce((s, r) => s + r, 0) / rs.length };
    }) : [];
    return { episodes, stats: stats(done.map((e) => e.ret)), base: stats(base), avgPath };
}

export const SPIKE_MONTHS = [1, 3, 6, 12];

/**
 * VIX spikes, for the v2 Volatility card's "After spikes" (components/VixSpikes.js): each first close at/past
 * `line` after 3 quiet months, with SPY's move 1, 3, 6 and 12 months on (each exactly signalStudy's window),
 * the year's path and low, and the spike's peak (its highest reading in the 3 months after). Newest first;
 * `cols` = each horizon's stats over finished windows, and any day's.
 */
export function spikeStudy(points, spy, line) {
    const runs = SPIKE_MONTHS.map((m) => signalStudy(points, spy, m, line));
    const year = runs[runs.length - 1];
    if (!year?.episodes.length) return null;
    const rows = year.episodes.map((e) => {
        const end = plusMonthsIso(e.date, 3);
        let peak = e.value;
        for (let i = from(points, e.date); i < points.length && points[i].date <= end; i++) peak = Math.max(peak, points[i].value);
        return { date: e.date, value: e.value, peak, live: e.live, path: e.path, low: e.low, at: runs.map((r) => r.episodes.find((x) => x.date === e.date) || null) };
    });
    return { rows: rows.reverse(), cols: runs.map((r) => ({ stats: r.stats, base: r.base })) };
}
