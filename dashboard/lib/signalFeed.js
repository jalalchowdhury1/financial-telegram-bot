/**
 * Every /v2 signal's state (lib/signalStudy.js signalStates) from one site's baked files, with the sheet
 * series carrying each one up to today, the way the dashboard joins them. Read by scripts/signal-states.mjs
 * (the Mac's daily signal ping) and /api/signals (the phone widget). Throws on any failed read.
 */
import { SIGNALS, signalStates, plusMonthsIso } from './signalStudy.js';

const DAY = 86400000;
const iso = (ms) => new Date(ms).toISOString().slice(0, 10);
const decode = (b) => b.t.flatMap((d, i) => (Number.isFinite(b.v[i]) ? [{ date: iso(Date.parse(`${b.from}T00:00:00Z`) + d * DAY), value: b.v[i] }] : []));
const sheet = (s, key) => (s.v[key] || []).flatMap((x, i) => (Number.isFinite(x) ? [{ date: iso(Date.parse(`${s.from}T00:00:00Z`) + i * DAY), value: x }] : []));
const tail = (pts, more) => [...pts, ...more.filter((p) => !pts.length || p.date > pts[pts.length - 1].date)]; // an empty bake: the sheet alone

export async function signalFeed(base) {
    const get = async (path) => {
        const r = await fetch(base + path, { cache: 'no-store', signal: AbortSignal.timeout(20000) });
        if (!r.ok) throw new Error(`${path} → ${r.status}`);
        return r.json();
    };
    const keys = [...new Set(SIGNALS.flatMap((g) => (g.combo ? g.combo.legs.map((l) => l.key) : [g.key])))];
    const [series, spy, ...baked] = await Promise.all([get('/api/history').then((h) => h.series), get('/history/spy-daily.json'), ...keys.map((k) => get(`/history/${k}.json`))]);
    if (!series?.v) throw new Error('/api/history has no series');
    const v3 = new Map(sheet(series, 'vix3m').map((p) => [p.date, p.value]));
    const live = { 'vix-ratio-daily': sheet(series, 'vixCurrent').filter((p) => v3.get(p.date) > 0).map((p) => ({ date: p.date, value: p.value / v3.get(p.date) })) };
    const files = Object.fromEntries(keys.map((k, i) => [k, tail(decode(baked[i]), live[k] || sheet(series, k))]));
    return { files, states: signalStates(files, decode(spy).map((p) => ({ date: p.date, price: p.value }))) };
}

/**
 * The day each signal stops speaking, as /v2 shows it ("Bullish to May 12"), or null when it is quiet: AAII
 * 6 months after its newest 20+ survey; a combo 6 months after its last fire, or after today while both legs
 * are past their lines; VIX over VIX 3M has no window (it speaks only while it is over: `share` >= 1).
 */
export function signalUntil({ files, states }, today) {
    return states.map((g) => {
        let from = g.share >= 1 ? today : g.fired;
        if (g.id === 'vix') from = null;
        if (g.id === 'aaii') {
            const p = files.aaiiDiff;
            let j = p.length - 1;
            while (j >= 0 && !(p[j].value >= 20)) j--;
            while (j > 0 && p[j - 1].value === p[j].value) j--; // daily rows repeat each weekly survey: its first day
            from = j < 0 ? null : p[j].date;
        }
        const until = from && plusMonthsIso(from, g.months);
        return { ...g, until: until >= today ? until : null };
    });
}
