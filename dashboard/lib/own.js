/**
 * Own watch: helper for /api/own and the /v2 Today card.
 *
 * Each morning (06:25) the Mac mini (~/.local/bin/own-watch.py) writes `own.json` to the split's secret gist: the
 * alarms on what he owns and a race of named runners against Main. This repo is public, so the relay rebuilds the
 * answer from an allow-list, field by field: nothing else in the gist file can ever reach the site.
 */
const STATES = ['ok', 'tripped', 'unread'];
const STAMP = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;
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

function race(r) {
    if (!r || !isDate(r.start) || !Number.isInteger(r.day) || r.day < 0 || r.day > 5000 || !Array.isArray(r.rows) || !r.rows.length || r.rows.length > 6) return null;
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

/**
 * What /api/own relays, rebuilt from the allow-list (v, made, asof, holds[kind,pct], near{gap,side}, alarms[id,name,state,note], race{start,day,rows[id,name,vs,fall]}),
 * or null when the feed is not one the card can trust. A race, holds or near that fails its checks is dropped alone (null); the feed fails on
 * anything the job cannot write: not exactly the four alarms, a name or note off the list, a race runner off the list or twice, a holds kind
 * twice, or an asof that is no calendar date or after the day it was made.
 */
export function publicOwn(s, now = Date.now()) {
    if (!s || s.v !== 1 || typeof s.made !== 'string' || !STAMP.test(s.made) || !(Date.parse(s.made) <= now + AHEAD_MS)) return null;
    if (!isRealDate(s.asof) || s.asof > s.made.slice(0, 10) || !Array.isArray(s.alarms) || s.alarms.length !== 4) return null;
    const alarms = s.alarms.map(alarm);
    if (!alarms.every(Boolean) || !once(alarms.map((a) => a.id))) return null;
    if (Array.isArray(s.holds) && !once(s.holds.map((x) => x?.kind))) return null;
    const rows = Array.isArray(s.race?.rows) ? s.race.rows : [];
    if (!once(rows.map((x) => x?.id)) || rows.some((x) => RUNNERS[x?.id] !== x?.name)) return null;
    return { v: 1, made: s.made, asof: s.asof, holds: holds(s.holds), near: near(s.near), alarms, race: race(s.race) };
}

export const validateOwn = (s, now = Date.now()) => publicOwn(s, now) !== null;
