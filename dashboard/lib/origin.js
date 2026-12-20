/**
 * Fresher prints from the ORIGIN publisher, laid over two FRED series (stale-stats audit, 19 Dec 2026):
 *  - consumer sentiment: FRED's UMCSENT is held back a month at UMich's request; UMich's own table has the current month.
 *  - 10Y real yield: FRED's DFII10 posts a day after Treasury's real yield curve.
 * FRED stays the base: an origin row is used only when it is NEWER than FRED's newest, so an outage or a moved file changes nothing.
 * Series shape = FRED's here: newest first, { date: 'YYYY-MM-DD', value }.
 */
import { fetchText } from './fetcher';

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

export const umichSentiment = async () => parseUmich(await fetchText('https://www.sca.isr.umich.edu/files/tbmics.csv', { revalidate: 1800, timeout: 6000 }));
export const treasuryReal10y = async (year) => parseTreasuryReal(await fetchText(`https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/${year}/all?type=daily_treasury_real_yield_curve&field_tdr_date_value=${year}&page&_format=csv`, { revalidate: 1800, timeout: 6000 }));
