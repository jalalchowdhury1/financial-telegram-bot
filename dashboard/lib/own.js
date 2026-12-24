/**
 * Own watch: helper for /api/own and the /v2 Today card.
 *
 * Each morning (06:25) the Mac mini (~/.local/bin/own-watch.py) writes `own.json` to the split's secret gist: the
 * alarms on what he owns and a race of named runners against Main. This repo is public, so the relay rebuilds the
 * answer from an allow-list, field by field: nothing else in the gist file can ever reach the site.
 */
const STATES = ['ok', 'tripped', 'unread'];
const STAMP = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})$/;
const AHEAD_MS = 3600e3;                                 // a stamp further ahead than this is a broken clock: it would never go stale
const isDate = (s) => typeof s === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(s);
const isId = (s) => typeof s === 'string' && /^[a-z0-9_-]{1,16}$/.test(s);
// Plain words only: ASCII letters, digits, space and + − - % . (so no bracket, < >, $, € or comma), and never a ticker-like capital pair.
const isText = (s, max) => typeof s === 'string' && s.length > 0 && s.length <= max && /^[A-Za-z0-9 +\u2212%.-]+$/.test(s) && !/[A-Z]{2}/.test(s);
const pts = (n) => Number.isFinite(n) && Math.abs(n) < 1000;
// The only names and notes the morning job can write (− is U+2212); anything else fails the feed.
const ALARMS = { ballast1: 'Ballast slide', ballast2: 'Ballast in falls', ballast3: 'Book v old ballast', dip: 'Dip engine' };
const RUNNERS = { r1: 'Faster dip', r2: 'Guard off', r3: 'From scratch', r4: 'Simple' };
const NOTE = /^(?:[0-2] of 2 strikes|6 months [+\u2212]\d+%|last 40 dip days [+\u2212]\d+|low [+\u2212]\d+(?: market \d+% off high)?|numbers old|price pack behind|old ballast (?:not served|behind)|history short|not read|Main rules changed)$/;
const isRealDate = (s) => isDate(s) && new Date(Date.parse(`${s}T00:00:00Z`) || 0).toISOString().slice(0, 10) === s;   // 2026-02-30 rolls over, 9999-99-99 is NaN
const once = (xs) => new Set(xs).size === xs.length;

function alarm(a) {
    if (!a || !isId(a.id) || !isText(a.name, 28) || ALARMS[a.id] !== a.name || !STATES.includes(a.state) || !isText(a.note, 28) || !NOTE.test(a.note)) return null;
    return { id: a.id, name: a.name, state: a.state, note: a.note };
}

function race(r, asof) {
    if (!r || !isRealDate(r.start) || r.start > asof || !Number.isInteger(r.day) || r.day < 0 || r.day > 5000 || !Array.isArray(r.rows) || !r.rows.length || r.rows.length > 6) return null;
    const rows = r.rows.map((x) => (x && isId(x.id) && isText(x.name, 20) && pts(x.vs) && pts(x.fall)
        ? { id: x.id, name: x.name, vs: Math.round(x.vs * 10) / 10, fall: Math.round(x.fall * 10) / 10 } : null));
    return rows.every(Boolean) ? { start: r.start, day: r.day, rows } : null;
}

/** Main's nearest rule at the last close: points from its line (0 = on) and which side; anything else is null. */
function near(n) {
    if (!n || !Number.isFinite(n.gap) || n.gap < 0 || n.gap > 100 || !['dip', 'hot'].includes(n.side)) return null;
    return { gap: Math.max(n.gap > 0 ? 0.1 : 0, Math.round(n.gap * 10) / 10), side: n.side }; // above 0 never rounds to "on"
}

const KINDS = ['stocks', 'bonds', 'cash', 'fear', 'short', 'other'];
/** What Main held at the last close, as plain kinds (no tickers): 1 to 6 of { kind, pct } summing to 95..105; anything else is null. */
function holds(h) {
    if (!Array.isArray(h) || !h.length || h.length > 6) return null;
    const out = h.map((x) => (x && KINDS.includes(x.kind) && Number.isInteger(x.pct) && x.pct >= 0 && x.pct <= 100 ? { kind: x.kind, pct: x.pct } : null));
    const sum = out.every(Boolean) ? out.reduce((t, x) => t + x.pct, 0) : 0;
    return sum >= 95 && sum <= 105 ? out : null;
}

const arr = (a, lo, hi, ok) => Array.isArray(a) && a.length >= lo && a.length <= hi && a.every(ok);
const rises = (ds) => ds.every((d, i) => isRealDate(d) && (!i || d > ds[i - 1]));
const inR = (lo, hi) => (x) => Number.isFinite(x) && x >= lo && x <= hi;
const neg = (x) => pts(x) && x < 0;
const side = (o, day) => (o && (o.last === null || (isRealDate(o.last) && o.last <= day)) && Number.isInteger(o.year) && o.year >= 0 && o.year <= 252 ? { last: o.last, year: o.year } : null);

/**
 * The pop-ups' charts (contract "## charts"): each part rebuilt alone, null when it fails; a bad cal drops every part counted on it.
 * Kinds, points and percent only; the slide / fall lines are the watch's own tripwires, never one of Main's rules.
 */
function charts(c, asof, race, day) {   // day = the day the feed was made: the price pack can be a close ahead of asof, never ahead of that
    if (!c || typeof c !== 'object' || Array.isArray(c)) return null;
    const cal = arr(c.cal, 2, 120, isDate) && rises(c.cal) && c.cal[c.cal.length - 1] === asof ? [...c.cal] : null;
    const n = cal ? cal.length : -1, per = (a, ok) => arr(a, n, n, ok), { holds: h, rules: r, near: g, on: o, slide: s, fall: f, book: b, race: x } = c;
    const k = h && arr(h.kinds, 1, 6, (v) => KINDS.includes(v)) && once(h.kinds) ? h.kinds.length : 0;
    const row = (p) => arr(p, k, k, (v) => Number.isInteger(v) && v >= 0 && v <= 100) && inR(95, 105)(p.reduce((t, v) => t + v, 0));
    const ids = race ? race.rows.map((y) => y.id) : [];
    const lead = race && x?.lead && typeof x.lead === 'object' && Object.keys(x.lead).length === ids.length && arr(x.days, 1, 260, isDate) && rises(x.days) && x.days[x.days.length - 1] <= day
        && ids.every((id) => arr(x.lead[id], x.days.length, x.days.length, pts));
    return {
        cal,
        live: isRealDate(c.live) && c.live <= asof ? c.live : null,
        holds: k && per(h.pct, row) ? { kinds: [...h.kinds], pct: h.pct.map((p) => [...p]) } : null,
        rules: r && arr(r.dip, 1, 6, inR(0, 100)) && arr(r.hot, 1, 12, inR(0, 100)) && [r.dip, r.hot].every((a) => a.every((v, i) => !i || v >= a[i - 1])) ? { dip: [...r.dip], hot: [...r.hot] } : null,
        near: g && per(g.gap, (v) => v === null || inR(0, 100)(v)) && typeof g.side === 'string' && g.side.length === n && /^[dh-]*$/.test(g.side)
            && g.gap.every((v, i) => (v === null) === (g.side[i] === '-')) ? { gap: [...g.gap], side: g.side } : null,
        on: o && side(o.dip, day) && side(o.hot, day) ? { dip: side(o.dip, day), hot: side(o.hot, day) } : null,
        dips: arr(c.dips, 1, 40, (d) => Array.isArray(d) && pts(d[1])) && rises(c.dips.map((d) => d[0])) && c.dips[c.dips.length - 1][0] <= day ? c.dips.map((d) => [d[0], d[1]]) : null,
        slide: s && per(s.r6, (v) => v === null || pts(v)) && neg(s.line) && neg(s.line12) && (s.r12 === null || pts(s.r12)) ? { r6: [...s.r6], line: s.line, r12: s.r12, line12: s.line12 } : null,
        fall: f && per(f.main, inR(-100, 0)) && neg(f.line) ? { main: [...f.main], line: f.line } : null,
        book: b && per(b.vs, pts) ? { vs: [...b.vs] } : null,
        race: lead && isRealDate(x.check) && x.check > race.start ? { days: [...x.days], lead: Object.fromEntries(ids.map((id) => [id, [...x.lead[id]]])), check: x.check } : null,   // check is a day ahead: after the start, never held to asof
    };
}

/**
 * What /api/own relays, rebuilt from the allow-list (v, made, asof, holds[kind,pct], near{gap,side}, alarms[id,name,state,note], race{start,day,rows[id,name,vs,fall]}, charts, src),
 * or null when the feed is not one the card can trust. A race, holds or near that fails its checks is dropped alone (null); the feed fails on
 * anything the job cannot write: not exactly the four alarms, a name or note off the list, a race runner off the list or twice, a holds kind
 * twice, or an asof that is no calendar date or after the day it was made. src is 'backup' (Composer was not read: its saved curves, carried on by our own engine) or null.
 * slide_paused_until / slide_paused_why ride along only when sent.
 */
// The slide alarm's pause: the day it ends, and why in plain words (the same letters as isText, plus , : ; and brackets).
const isWhy = (t) => typeof t === 'string' && t.length <= 60 && isText(t.replace(/[,:;()]/g, ''), 60);
const paused = (s) => (isRealDate(s.slide_paused_until) ? { slide_paused_until: s.slide_paused_until, ...(isWhy(s.slide_paused_why) ? { slide_paused_why: s.slide_paused_why } : {}) } : {});
export function publicOwn(s, now = Date.now()) {
    if (!s || s.v !== 1 || typeof s.made !== 'string' || !STAMP.test(s.made) || !isRealDate(s.made.slice(0, 10)) || !(Date.parse(s.made) <= now + AHEAD_MS)) return null;
    if (!isRealDate(s.asof) || s.asof > s.made.slice(0, 10) || !Array.isArray(s.alarms) || s.alarms.length !== 4) return null;
    const alarms = s.alarms.map(alarm);
    if (!alarms.every(Boolean) || !once(alarms.map((a) => a.id))) return null;
    if (Array.isArray(s.holds) && !once(s.holds.map((x) => x?.kind))) return null;
    const rows = Array.isArray(s.race?.rows) ? s.race.rows : [];
    if (!once(rows.map((x) => x?.id)) || rows.some((x) => RUNNERS[x?.id] !== x?.name)) return null;
    const r = race(s.race, s.asof);
    return { v: 1, made: s.made, asof: s.asof, holds: holds(s.holds), near: near(s.near), alarms, race: r, charts: charts(s.charts, s.asof, r, s.made.slice(0, 10)), src: s.src === 'backup' ? 'backup' : null, ...paused(s) };
}

/** The four alarms as the card shows them: while the slide cannot trip (own-watch says so) it is paused, not quiet. */
export const alarmsNow = (own) => own.alarms.map((a) => (a.id === 'ballast1' && a.state === 'ok' && own.slide_paused_until >= own.asof ? { ...a, state: 'paused' } : a));

export const validateOwn = (s, now = Date.now()) => publicOwn(s, now) !== null;
