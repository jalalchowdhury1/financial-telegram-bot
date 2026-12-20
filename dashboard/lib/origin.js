/**
 * Fresher prints from the ORIGIN publisher, laid over two FRED series (stale-stats audit, 19 Dec 2026):
 *  - consumer sentiment: FRED's UMCSENT is held back a month at UMich's request; UMich's own table has the current month.
 *  - 10Y real yield: FRED's DFII10 posts a day after Treasury's real yield curve.
 * FRED stays the base: an origin row is used only when it is NEWER than FRED's newest, so an outage or a moved file changes nothing.
 * Series shape = FRED's here: newest first, { date: 'YYYY-MM-DD', value }.
 */

const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];

/** UMich tbmics.csv ("Month,YYYY,ICS_ALL" / "December,2026,56.4") → newest first, dated the 1st like FRED. */
export function parseUmich(csv) {
    const out = [];
    for (const line of String(csv || '').split(/\r?\n/)) {
        const [mo, y, v] = line.split(',').map((s) => s.trim()), m = MONTHS.indexOf((mo || '').toLowerCase()), value = Number(v);
        if (m >= 0 && /^\d{4}$/.test(y) && v !== '' && Number.isFinite(value) && value > 0) out.push({ date: `${y}-${String(m + 1).padStart(2, '0')}-01`, value });
    }
    return out.sort((a, b) => (a.date < b.date ? 1 : -1));
}

/** Treasury real yield curve CSV (Date,"5 YR",…,"10 YR",…) → the 10-year, newest first. */
export function parseTreasuryReal(csv) {
    const lines = String(csv || '').trim().split(/\r?\n/), head = (lines[0] || '').split(',').map((h) => h.replace(/"/g, '').trim().toLowerCase());
    const d = head.indexOf('date'), t = head.indexOf('10 yr');
    if (d < 0 || t < 0) return [];
    const out = [];
    for (const line of lines.slice(1)) {
        const f = line.split(','), m = (f[d] || '').trim().match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})$/), value = Number(f[t]);
        if (m && (f[t] || '').trim() !== '' && Number.isFinite(value)) out.push({ date: `${m[3]}-${m[1].padStart(2, '0')}-${m[2].padStart(2, '0')}`, value });
    }
    return out.sort((a, b) => (a.date < b.date ? 1 : -1));
}

/** FRED's series with the origin's newer rows in front. FRED empty = the origin alone. */
export const fresher = (fred, origin) => [...(origin || []).filter((o) => !fred?.length || o.date > fred[0].date), ...(fred || [])];

/** The origin failed this once: keep the newer row the last good build served, so the card never steps back a month
 *  and lights a false "new print" (red team 19 Dec 2026). `lg` = that build's indicator ({ value, asOf }). */
export const carried = (series, lg) => (series?.length && lg && typeof lg.asOf === 'string' && Number.isFinite(lg.value) && lg.asOf > series[0].date
    ? [{ date: lg.asOf, value: lg.value }, ...series] : series);

export const UMICH_URL = 'https://www.sca.isr.umich.edu/files/tbmics.csv';
export const treasuryRealUrl = (year) => `https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/${year}/all?type=daily_treasury_real_yield_curve&field_tdr_date_value=${year}&page&_format=csv`;
/** The year files to read: New York's year, plus last year in the first week of January (the new file is empty until the first close). */
export function realYieldYears(now = new Date()) {
    const [y, m, d] = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(now).split('-').map(Number);
    return m === 1 && d <= 7 ? [y, y - 1] : [y];
}

/** A CNBC metals quote's day. Saturday, and Sunday before the 18:00 ET reopen, are Friday's settle (CNBC stamps them
 *  with the weekend date and Friday's change, so the "zero change" oil rule misses them: seen live 19 Dec 2026). A
 *  Sunday-evening futures price is a new price and keeps its own stamp (red team 19 Dec 2026). */
export const quoteDay = (cur, last) => {
    const d = cur?.asOf ?? last?.date;
    if (typeof d !== 'string' || !/^\d{4}-\d\d-\d\d$/.test(d)) return d;
    const wd = new Date(`${d}T12:00:00Z`).getUTCDay(), evening = wd === 0 && +(cur?.lastTime || '').slice(11, 13) >= 18;
    if ((wd !== 6 && wd !== 0) || evening) return d;
    return cur?.settleDate && cur.settleDate < d ? cur.settleDate : new Date(Date.parse(`${d}T12:00:00Z`) - (wd === 6 ? 1 : 2) * 864e5).toISOString().slice(0, 10);
};

/** A CNBC metals leg's current price: when quoteDay moves the quote back to a closed session and the daily bars hold
 *  that session's settle, the settle (CNBC's weekend quote is a pre-settlement print: copper 5.4665 v settle 5.4500,
 *  20 Dec 2026); otherwise the quote, else the last bar. */
export const quotePrice = (cur, last) => {
    const day = quoteDay(cur, last);
    return cur && day !== cur.asOf && last?.date === day ? last.price : cur?.price ?? last?.price;
};
