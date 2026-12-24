/**
 * 🔝 Glance bar (components/GlanceBar.js) — what it carries. Pure: it reads the payloads the
 * page already holds, so the bar can never show a number the cards below don't.
 */
import { savedLabel } from './snapshot';
import { NYSE_HOLIDAYS } from './marketClock';

const fin = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * {price: '769.64', move: {up, text: '▲0.74%', when: 'Fri' | null} | null, fg: 31 | null, fgScore}
 * — or null when SPY is missing, errored or has no price. F&G down only drops F&G: the bar's
 * ↻ is most wanted exactly when a feed has failed.
 * The move is spy-daily-move's %, else SPY's own daily change; neither = no move (never 0.00%).
 * `when` = the page's spyWhen (the SPY card's badge): shown unless it is "today", so a Friday
 * move never passes for a live one on Sunday.
 */
/** Is the last SPY session an ex-dividend day? SPY goes ex on the third Friday of Mar, Jun, Sep and Dec; that Friday's
 *  move is still the one on screen through Monday morning. When that Friday is an NYSE holiday (Juneteenth 2026, 2027)
 *  it goes ex on the Thursday before, so the window starts there. New York date. */
export function exDividendSession(now = new Date()) {
    const [y, m, d] = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(now).split('-').map(Number);
    const day = new Date(Date.UTC(y, m - 1, d, 12)), back = { 4: -1, 5: 0, 6: 1, 0: 2, 1: 3 }[day.getUTCDay()];
    if (back === undefined) return false;
    const fri = new Date(day - back * 864e5);
    if (back === -1 && !NYSE_HOLIDAYS[fri.toISOString().slice(0, 10)]) return false;
    return [2, 5, 8, 11].includes(fri.getUTCMonth()) && fri.getUTCDate() >= 15 && fri.getUTCDate() <= 21;
}

/**
 * The day move every screen shows beside SPY's price. The sheet's number comes from Google, which folds a dividend
 * into the move on the 4 ex-dividend days a year (18 Dec 2026: sheet +1.48%, SPY's own closes +1.15%, index +1.46%).
 * Around such a day (exDividendSession), when the sheet is 0.2 to 0.5 point above a live, healthy SPY card, the
 * card's own price move wins, so the move matches the price next to it. On any day the card also wins past half a point
 * either way: the sheet's cell has no date, so a frozen one would print yesterday's move (24 Dec 2026).
 * Otherwise, and whenever the card is a saved copy or a stale one, the move passes through untouched (red team 19 Dec: a
 * small gap alone also fires on a card a few minutes behind a rally, and on yesterday's saved card).
 */
export function priceMove(spy, move, { saved = false, now = new Date() } = {}) {
    const m = parseFloat(move?.value), p = spy?.dailyChange?.pct, gap = Math.round((m - p) * 100);
    if (!spy || spy.error || saved || staleOf(spy) || staleOf(move) || !fin(p) || !Number.isFinite(m) || (Math.abs(gap) <= 50 && (gap < 20 || !exDividendSession(now)))) return move;
    const v = Math.abs(p) < 0.005 ? 0 : p;
    return { ...move, value: `${v.toFixed(2)}%`, source: 'SPY price' };
}

export function glanceNumbers({ spy, spyDailyMove, fg, when } = {}) {
    if (!spy || spy.error || !fin(spy.current)) return null;
    const raw = spyDailyMove?.value;
    let pct = fin(raw) ? raw : typeof raw === 'string' ? parseFloat(raw) : NaN;
    if (!Number.isFinite(pct)) pct = fin(spy.dailyChange?.pct) ? spy.dailyChange.pct : NaN;
    const session = typeof when === 'string' && when && when !== 'today' ? when : null;
    const move = Number.isFinite(pct)
        ? { up: pct >= 0, text: `${pct >= 0 ? '▲' : '▼'}${Math.abs(pct).toFixed(2)}%`, when: session }
        : null;
    const score = fg && !fg.error ? fg.score : null;
    return { price: spy.current.toFixed(2), move, fg: fin(score) ? Math.round(score) : null, fgScore: score };
}

/**
 * The bar's age follows its OWN numbers, not the page's: SPY, its move or F&G served from
 * the server's stale copy → {stale: 'Thu 16:00'} (the oldest); SPY or F&G still this device's saved copy →
 * {saved: '10:42'} (even after other feeds landed live, so a 3-day-old price never reads
 * "just now"); else {at: ms}; else null.
 */
export function glanceAge({ updatedAt, saved, stale } = {}) {
    if (stale) return { stale };
    if (saved) return { saved };
    return fin(updatedAt) ? { at: updatedAt } : null;
}

/** Show once the anchor (Market Pulse) has scrolled wholly above the top of the screen. */
/**
 * A body the server flagged stale (a VIX proxy is a different gauge, not an old one):
 * {ms, label} — "Thu 16:00" from its last-good copy, "Wed close" from the close it carries
 * (lib/spyTiers.js's older-close build has asOf, no lastGoodAt), else "copy". Null = not stale.
 */
export function staleOf(body, now = Date.now()) {
    const m = body?._meta;
    if (!m?.stale || m.proxy) return null;
    const at = Date.parse(m.lastGoodAt);
    if (Number.isFinite(at)) return { ms: at, label: savedLabel(at, now) };
    const day = /^\d{4}-\d{2}-\d{2}/.exec(m.asOf || '')?.[0];
    if (!day) return { ms: -Infinity, label: 'copy' };
    const noon = Date.parse(`${day}T12:00:00Z`); // a calendar day: read at UTC noon so no device timezone moves it
    const name = new Date(noon).toLocaleDateString('en-US', now - noon > 6 * 864e5 ? { month: 'short', day: 'numeric', timeZone: 'UTC' } : { weekday: 'short', timeZone: 'UTC' });
    return { ms: noon, label: `${name} close` };
}

export const shouldShowGlance = (anchorBottom) => fin(anchorBottom) && anchorBottom < 0;
