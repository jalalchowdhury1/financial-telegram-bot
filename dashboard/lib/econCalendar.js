/**
 * econCalendar.js — 🔔 the next market-moving US releases (jobs report, CPI, Fed decision),
 * as one quiet line under the market clock. Hand-copied from the official schedules, exactly
 * like lib/marketClock.js does for NYSE holidays: no network call, nothing to fail.
 *
 * Sources, read 2026-10-04:
 *  - FOMC  https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
 *          (page "Last Update: September 16, 2026"; lists 2026 and 2027). The date kept is the
 *          meeting's LAST day, when the statement comes out at 2:00 p.m. ET ("For release at
 *          2:00 p.m.", e.g. https://www.federalreserve.gov/newsevents/pressreleases/monetary20260729a.htm).
 *          The Fed: "Each meeting date is tentative until confirmed at the meeting immediately
 *          preceding it."
 *  - CPI   https://www.bls.gov/schedule/news_release/cpi.htm     (8:30 AM ET)
 *  - Jobs  https://www.bls.gov/schedule/news_release/empsit.htm  (Employment Situation, 8:30 AM ET)
 *          Both BLS pages list release dates through December 2027 (2027 copied 2026-12-17;
 *          the bls.ics feed still ended 2026-12-30). 2028 CPI and jobs dates are LEFT OUT,
 *          never guessed. BLS_THROUGH = the last day of BLS's own release schedule
 *          (2027-12-31). Each series stops at its own schedule's end
 *          (`through`): past BLS_THROUGH the known FOMC dates still show, but the line drops "Next",
 *          because a CPI or jobs release it has no date for may come first.
 *
 * Reminders (lib/__tests__/econCalendar.test.js): the Fed one fails 6 months before FED_THROUGH
 * (from 2027-07-01). The BLS one fails on the first day the 14-day window reaches past BLS_THROUGH
 * (from 2027-12-17) — an exception: an earlier warning would be red already, with nothing to copy.
 * Copy next year's dates from the pages above.
 *
 * All maths is in America/New_York via the marketClock helpers, whatever the device's zone.
 */
import { etParts, etWallToMs, weekdayOf, fmtCountdown } from './marketClock';

const AM_830 = 8 * 60 + 30;
const PM_200 = 14 * 60;

export const SERIES = {
    jobs: {
        name: 'Jobs', min: AM_830,
        dates: ['2026-01-09', '2026-02-11', '2026-03-06', '2026-04-03', '2026-05-08', '2026-06-05',
            '2026-07-02', '2026-08-07', '2026-09-04', '2026-10-02', '2026-11-06', '2026-12-04',
            '2027-01-08', '2027-02-05', '2027-03-05', '2027-04-02', '2027-05-07', '2027-06-04',
            '2027-07-02', '2027-08-06', '2027-09-03', '2027-10-08', '2027-11-05', '2027-12-03'],
    },
    cpi: {
        name: 'CPI', min: AM_830,
        dates: ['2026-01-13', '2026-02-13', '2026-03-11', '2026-04-10', '2026-05-12', '2026-06-10',
            '2026-07-14', '2026-08-12', '2026-09-11', '2026-10-14', '2026-11-10', '2026-12-10',
            '2027-01-13', '2027-02-11', '2027-03-10', '2027-04-13', '2027-05-12', '2027-06-10',
            '2027-07-14', '2027-08-11', '2027-09-14', '2027-10-14', '2027-11-10', '2027-12-10'],
    },
    fomc: {
        name: 'FOMC', min: PM_200,
        dates: ['2026-01-28', '2026-03-18', '2026-04-29', '2026-06-17', '2026-07-29', '2026-09-16', '2026-10-28', '2026-12-09',
            '2027-01-27', '2027-03-17', '2027-04-28', '2027-06-09', '2027-07-28', '2027-09-15', '2027-10-27', '2027-12-08'],
    },
};
/** Last day each copied schedule covers: the BLS CPI + jobs pages list all of 2027 (read 2026-12-17;
 *  bls.ics still ends 2026-12-30); the Fed page lists all of 2027. */
export const BLS_THROUGH = '2027-12-31';
export const FED_THROUGH = '2027-12-31';
SERIES.jobs.through = BLS_THROUGH;
SERIES.cpi.through = BLS_THROUGH;
SERIES.fomc.through = FED_THROUGH;
/** The Fed reminder test goes red this many days before FED_THROUGH. */
export const FED_REMINDER_DAYS = 183;

export const WINDOW_DAYS = 14;
export const MAX_EVENTS = 3;

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const dayMs = (date) => Date.parse(`${date}T12:00:00Z`);
const addDays = (date, n) => new Date(dayMs(date) + n * 864e5).toISOString().slice(0, 10);
/** 510 → "8:30", 840 → "2:00" (the line says ET once). */
const hm = (min) => `${((Math.floor(min / 60) + 11) % 12) + 1}:${String(min % 60).padStart(2, '0')}`;

/**
 * Releases from today (ET) through today + `days` — each series never past its own copied schedule
 * (`SERIES[k].through`; `through` caps them all, for tests) — in time order, at most `max`.
 * @returns {{key:string,name:string,date:string,min:number,at:number,today:boolean,out:boolean}[]}
 */
export function upcomingEvents(now, { days = WINDOW_DAYS, max = MAX_EVENTS, through = null } = {}) {
    if (!Number.isFinite(now)) return [];
    const today = etParts(now).date;
    const end = addDays(today, days);
    const out = [];
    for (const [key, s] of Object.entries(SERIES)) {
        let last = end < s.through ? end : s.through;
        if (through && through < last) last = through;
        for (const date of s.dates) {
            if (date < today || date > last) continue;
            const at = etWallToMs(date, s.min);
            out.push({ key, name: s.name, date, min: s.min, at, today: date === today, out: date === today && now >= at });
        }
    }
    out.sort((a, b) => a.at - b.at || a.name.localeCompare(b.name));
    return out.slice(0, max);
}

/** This week → weekday ("Fri"); further out → "Oct 28". */
function dayLabel(date, today) {
    const ahead = Math.round((dayMs(date) - dayMs(today)) / 864e5);
    if (ahead < 7) return weekdayOf(date);
    return `${MONTHS[Number(date.slice(5, 7)) - 1]} ${Number(date.slice(8, 10))}`;
}

/**
 * The line under the market clock, or null when nothing is due within the window.
 *   "Next · Jobs Fri 8:30 · CPI Wed 8:30 · FOMC Oct 28 2:00 ET"
 *   "🔔 CPI today 8:30 ET · in 1h 10m · Next · FOMC Oct 28 2:00 ET"   (amber piece, before the time on the day)
 *   "CPI out 8:30 · Next · …"            (after the time, the rest of that day)
 * `segments` is the same text, one piece per release (NextEvents keeps each piece on one line, so a
 * wrap can only fall between releases); only the `hot` (release-day countdown) piece is amber.
 * On a 🔔 day only the next later release follows the countdown, so the line stays one row at 390px.
 * When the window reaches past a series' copied dates (BLS after BLS_THROUGH), the rest still show but
 * without "Next": it cannot vouch that nothing comes first.
 */
export function econLine(now) {
    const evs = upcomingEvents(now);
    if (!evs.length) return null;
    const today = etParts(now).date;
    const end = addDays(today, WINDOW_DAYS);
    const next = Object.values(SERIES).every((s) => s.through >= end) ? 'Next · ' : '';
    const segments = [];
    const later = [];
    for (const e of evs) {
        if (e.out) segments.push({ text: `${e.name} out ${hm(e.min)}`, hot: false });
        else if (e.today) segments.push({ text: `🔔 ${e.name} today ${hm(e.min)} ET · in ${fmtCountdown(e.at - now)}`, hot: true });
        else later.push(e);
    }
    const shown = segments.some((g) => g.hot) ? later.slice(0, 1) : later;
    shown.forEach((e, i) => segments.push({
        text: `${i === 0 ? next : ''}${e.name} ${dayLabel(e.date, today)} ${hm(e.min)}${i === shown.length - 1 ? ' ET' : ''}`,
        hot: false,
    }));
    return { text: segments.map((g) => g.text).join(' · '), alert: segments.some((g) => g.hot), segments };
}
