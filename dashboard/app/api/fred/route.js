import { FRED_SERIES, FRED_FRESHNESS, EXTERNAL_URLS } from '../../../lib/constants';
import { fetchJson, proxyFetch } from '../../../lib/fetcher';
import { withFreshness } from '../../../lib/freshness';
import { serve, loadLastGood, loadLastGoodKV } from '../../../lib/store';
import { fetchSheetLkg } from '../../../lib/sheetLkg';
import { faultsFrom } from '../../../lib/faults';
import { makeBudget, TIMED_OUT } from '../../../lib/budget';
import { resolvePeRatio, parseMultplPe } from '../../../lib/peRatio';
import { resolveLeg, buildCopperGold, westmetallCopperLeg, LB_PER_TONNE } from '../../../lib/copperGold';
import { resolveSpEps, parseMultplEps, parseShillerCsv, toMonthlyHistory } from '../../../lib/spEps';
import { resolveBankruptcies } from '../../../lib/bankruptcies';
import { sahmFromHistory } from '../../../lib/jevInputs';
import bakedBankruptcies from '../../../lib/data/bankruptciesBaked.json';
import { cnbcQuotes, cnbcHistory, goldApiSpot, polygonDaily, fredObservations, yahooChart, treasuryYieldCurveCsv, blsSeries, fredGraphCsv, dolWeeklyClaimsXml, westmetallTable } from '../../../lib/sources';
import { fresher, carried, parseUmich, parseTreasuryReal, UMICH_URL, treasuryRealUrl, realYieldYears } from '../../../lib/origin';
import { sessionOf } from '../../../lib/marketClock';
import { resolveHorseman, buildHorseman, needsRepair, isUpgrade, mergeHorsemenOverBase, overlayLiveExtras, parseTreasuryCsv, parseBlsSeries, parseFredGraphCsv, parseDolClaimsXml } from '../../../lib/horsemen';

// In Next 13.5 the route's default fetchCache is 'only-no-store', which ERRORS
// on cached fetches. 'default-cache' permits caching (and never errors), so the
// FRED calls below can use the 30-min Data Cache. Reading the request in GET()
// keeps the handler running per request (fresh fetchedAt, no build-time bake).
export const fetchCache = 'default-cache';
// Hobby + Fluid compute defaults to 300 s, but without Fluid an undeclared route gets
// 10 s; pin 60 s (valid either way). The optional tiers below (P/E, Horsemen repair,
// copper/gold, S&P EPS, bankruptcies) share FRED_BUDGET_MS from request start, so the
// route degrades (that card N/A) long before 60 s instead of a 504 that skips serve().
export const maxDuration = 60;
const FRED_BUDGET_MS = 40000;
// The FRED series loop gets its own slice of that budget: a hung FRED (5 batches × 8 s
// timeouts) used to spend all 40 s and leave the Horsemen repair 1 s (audit B2).
const FRED_SERIES_CAP_MS = 15000;

const REVALIDATE_SECONDS = 1800; // 30 minutes
const RETRY_DELAYS_MS = [400, 900, 1800]; // back-off on 429

// Hide the API key if it ever ends up in an error message / URL.
const maskKey = (s) => (typeof s === 'string' ? s.replace(/api_key=[^&\s]+/g, 'api_key=***') : s);

// ─────────────────────────────────────────────────────────────────────────────
// FRED series fetch — 429 back-off, wrapped in a 30-min server cache.
//
// unstable_cache stores the *result* for 30 min regardless of force-dynamic, and
// serves it on a cache hit WITHOUT calling FRED again. That is both the fix for
// the 429 rate-limiting AND the "remember each number for 30 minutes" behavior:
// a throttled load reuses the cached copy instead of blanking out. A thrown error
// (final 429) is NOT cached, so the next load retries.
// ─────────────────────────────────────────────────────────────────────────────

async function fetchSeriesRaw(seriesId, apiKey, limit) {
    const url = `${EXTERNAL_URLS.FRED_BASE}?series_id=${seriesId}&api_key=${apiKey}&file_type=json&sort_order=desc&limit=${limit}`;
    let lastErr;
    for (let attempt = 0; attempt <= RETRY_DELAYS_MS.length; attempt++) {
        try {
            // Cached in the Data Cache for 30 min (fetchCache='default-cache').
            const data = await fetchJson(url, { revalidate: REVALIDATE_SECONDS });
            return data.observations
                .filter(o => o.value !== '.')
                .map(o => ({ date: o.date, value: parseFloat(o.value) }));
        } catch (e) {
            lastErr = e;
            const is429 = /\b429\b/.test(e?.message || '');
            if (!is429 || attempt === RETRY_DELAYS_MS.length) break;
            await new Promise(r => setTimeout(r, RETRY_DELAYS_MS[attempt]));
        }
    }
    // Re-throw with the key masked so it never leaks into _meta.messages.
    throw new Error(maskKey(lastErr?.message || `Failed to fetch ${seriesId}`));
}

function fetchSeries(seriesId, apiKey, limit = 15) {
    return fetchSeriesRaw(seriesId, apiKey, limit);
}

// Cache the slow HTML P/E scrapes the same way (30 min). The Data Cache keeps ANY 200,
// so a maintenance page sat there for 30 min: when `parses` rejects the cached text, one
// uncached refetch gets its chance (audit B11).
const cachedText = async (key, url, ms, parses) => {
    const text = await (await proxyFetch(url, { revalidate: REVALIDATE_SECONDS, timeout: ms })).text();
    if (!parses || parses(text)) return text;
    return (await proxyFetch(url, { revalidate: 0, timeout: ms })).text();
};
const multplEpsOk = (t) => parseMultplEps(t).length > 0;

// The point nearest `nMonths` before the newest — none if that is over 35 days off (a
// short history used to hand back its oldest point as "a year ago"; audit B10). 35, not
// 20: a month FRED skipped (Oct 2025 shutdown) must fall back to its neighbour, not N/A.
function findByMonthOffset(arr, nMonths) {
    if (!arr?.length) return undefined;
    const target = new Date(arr[0].date);
    target.setMonth(target.getMonth() - nMonths);
    const best = arr.reduce((best, obs) => {
        const d = Math.abs(new Date(obs.date) - target);
        return d < Math.abs(new Date(best.date) - target) ? obs : best;
    });
    return Math.abs(new Date(best.date) - target) <= 35 * 864e5 ? best : undefined;
}

const dateOf = (arr) => arr?.[0]?.date ?? null;

// ─────────────────────────────────────────────────────────────────────────────
// Copper/Gold ratio — replaces the discontinued LEI. A leading growth/rates gauge.
//
// This route runs on Vercel's serverless functions (datacenter IPs), where Yahoo
// and Stooq are blocked/JS-walled — which is why the old 2-source (Yahoo→Stooq)
// version went permanently N/A. Each leg now cascades through SEVERAL independent,
// datacenter-reachable sources, all normalized to the same unit (copper $/lb, gold
// $/oz) so the ratio (~1.4) is consistent regardless of which source answered:
//
//   COPPER $/lb : CNBC @HG.1 (keyless, daily history) → Westmetall LME cash
//                 (keyless, daily history, $/t÷2204.62) → FRED PCOPPUSDM (key)
//                 → gold-api.com HG (keyless spot) → Yahoo HG=F (self-heal)
//   GOLD   $/oz : CNBC @GC.1 (keyless, daily history) → Polygon C:XAUUSD (key)
//                 → gold-api.com XAU → Yahoo GC=F   (FRED's GOLDPMGBD228NLBM is discontinued)
//
// Each source can be fault-injected for testing the cascade end-to-end, e.g.
// `?_fail=cg_cnbc` forces both legs past CNBC; `?_fail=cg_cnbc,cg_westmetall,cg_fred,cg_polygon`
// forces them all the way down to the keyless gold-api spot tier.
//
// A STALE source is DEMOTED, never served: resolveLeg skips any leg whose newest
// point is past its freshnessDays (`cnbc:stale(2026-05-27)` in `tried`) and falls
// through — CNBC's @HG.1/@GC.1 quotes froze in mid-2026 while still answering 200.
//
// Sources that expose history give a real 1-month AND 3-month change (the "trend"
// the owner cares about, not just the level). Spot-only sources still give the
// current ratio. Never throws; a miss → unavailable (the daily health-check flags
// an unexpected N/A here).
// ─────────────────────────────────────────────────────────────────────────────
// LB_PER_TONNE (lib/copperGold): FRED PCOPPUSDM and Westmetall LME are USD per metric ton → ÷ this = $/lb

// Westmetall serves one calendar year per page (lib/copperGold westmetallCopperLeg
// adds the prior year early in January-March so the 3-month window still spans).
const westmetallCopper = (now) =>
    westmetallCopperLeg((year) => westmetallTable('LME_Cu_cash', year ? { year, revalidate: REVALIDATE_SECONDS } : { revalidate: REVALIDATE_SECONDS }), now);

// A "source" knows its fault name, how stale its newest point may be, and how to
// fetch { current, currentDate, historyAsc:[{date,price}] } in the canonical unit.
/** A CNBC quote's day, by the house rule (AGENTS "Weekend oil keeps Friday's move", lib/marketExtraTiers.js): a weekend
 *  stamp with a zero change is Friday's settle and takes its settle date; a Sunday-evening futures price is a new
 *  price and keeps its own stamp (red team 19 Dec 2026: a blanket "weekend = Friday" re-dated those too). */
const quoteDay = (cur, last) => (cur?.settleDate && cur.change === 0 && !sessionOf(cur.asOf) ? cur.settleDate : cur?.asOf ?? last?.date);

function copperSources(fredKey, now = new Date()) {
    return [
        { name: 'cnbc', freshnessDays: 7, fetch: async () => {
            // Quote is required (gives the current price); history is best-effort (gives the delta).
            const [q, hist] = await Promise.all([cnbcQuotes(['@HG.1']), cnbcHistory('@HG.1').catch((e) => { console.warn(`[CNBC history @HG.1] ${e.message}`); return []; })]);
            const cur = q['@HG.1'];
            const last = hist[hist.length - 1];
            return { current: cur?.price ?? last?.price, currentDate: quoteDay(cur, last), historyAsc: hist };
        } },
        // LME copper cash-settlement, daily, WITH history (so 1mo/3mo deltas survive a
        // dead CNBC feed — goldapi below is spot-only). $/tonne → $/lb in the parser.
        // CAUTION: LME cash is NOT COMEX HG — same unit ($/lb after conversion), but the two
        // markets can differ by several percent (e.g. a US tariff premium on COMEX), so a
        // ratio built on this leg is labelled LME (copperLabel / the card's "copper: LME").
        { name: 'westmetall', freshnessDays: 7, fetch: () => westmetallCopper(now) },
        { name: 'fred', freshnessDays: 80, fetch: async () => {  // monthly series, reported weeks late
            if (!fredKey) throw new Error('no FRED key');
            const obs = await fredObservations('PCOPPUSDM', fredKey, { limit: 60 }); // newest-first $/tonne
            const historyAsc = [...obs].reverse().map((o) => ({ date: o.date, price: o.value / LB_PER_TONNE }));
            const last = historyAsc[historyAsc.length - 1];
            if (!last) throw new Error('FRED PCOPPUSDM: no observations');
            return { current: last.price, currentDate: last.date, historyAsc };
        } },
        { name: 'goldapi', freshnessDays: 7, fetch: async () => {
            const s = await goldApiSpot('HG');               // copper, $/lb (spot, no history)
            return { current: s.current, currentDate: s.asOf, historyAsc: [] };
        } },
        { name: 'yahoo', freshnessDays: 7, fetch: async () => {
            const y = await yahooChart('HG=F', { range: '3mo', revalidate: REVALIDATE_SECONDS });
            return { current: y.current, currentDate: y.history[y.history.length - 1]?.date, historyAsc: y.history };
        } },
    ];
}

function goldSources(fredKey, polyKey) {
    return [
        { name: 'cnbc', freshnessDays: 7, fetch: async () => {
            const [q, hist] = await Promise.all([cnbcQuotes(['@GC.1']), cnbcHistory('@GC.1').catch((e) => { console.warn(`[CNBC history @GC.1] ${e.message}`); return []; })]);
            const cur = q['@GC.1'];
            const last = hist[hist.length - 1];
            return { current: cur?.price ?? last?.price, currentDate: quoteDay(cur, last), historyAsc: hist };
        } },
        { name: 'polygon', freshnessDays: 12, fetch: async () => {
            if (!polyKey) throw new Error('no Polygon key');
            const p = await polygonDaily('C:XAUUSD', polyKey, { years: 1, revalidate: REVALIDATE_SECONDS });
            const last = p.history[p.history.length - 1];
            if (!last) throw new Error('Polygon C:XAUUSD: no history');
            return { current: p.current, currentDate: last.date, historyAsc: p.history };
        } },
        { name: 'goldapi', freshnessDays: 7, fetch: async () => {
            const s = await goldApiSpot('XAU');              // gold, $/oz (spot, no history)
            return { current: s.current, currentDate: s.asOf, historyAsc: [] };
        } },
        { name: 'yahoo', freshnessDays: 7, fetch: async () => {
            const y = await yahooChart('GC=F', { range: '3mo', revalidate: REVALIDATE_SECONDS });
            return { current: y.current, currentDate: y.history[y.history.length - 1]?.date, historyAsc: y.history };
        } },
    ];
}

// ─────────────────────────────────────────────────────────────────────────────
// S&P 500 EPS (TTM, as-reported — the E in P/E). Three independent sources so
// the card always has a backup (same philosophy as copper/gold above):
//
//   1. multpl  — the by-month earnings table (level + monthly history to 1871,
//                inflation-adjusted to current dollars; lags ~2-3 quarters like
//                all as-reported TTM series, so its freshness window is 400d)
//   2. derived — FRED SP500 index level ÷ the live TTM P/E scraped above.
//                Spot-only but updates daily; skipped when the P/E fell back to
//                CAPE (10-yr smoothed earnings → dividing by it isn't TTM EPS)
//   3. datahub — GitHub-raw mirror of Shiller's dataset ('Real Earnings' column,
//                matching multpl's units). Ultra-reliable CDN, but its earnings
//                froze at 2023-06-01 — so it carries a 183-day HARD CEILING
//                (maxAgeDays): older than that it is rejected outright (level AND
//                chart), leaving the card N/A rather than a 3-year-old number.
//
// Fault gates for testing: ?_fail=eps_multpl / eps_derived / eps_datahub.
// resolveSpEps is pure (lib/spEps.js) and never throws.
// ─────────────────────────────────────────────────────────────────────────────
function spEpsSources({ fredKey, pe, peSource }) {
    return [
        { name: 'multpl', freshnessDays: 400, fetch: async () => {
            const html = await cachedText('multpl-eps', EXTERNAL_URLS.MULTPL_EPS, 8000, multplEpsOk);
            const hist = parseMultplEps(html);
            const last = hist[hist.length - 1];
            if (!last) throw new Error('multpl EPS: no rows parsed');
            return { current: last.value, currentDate: last.date, historyAsc: hist };
        } },
        { name: 'derived', freshnessDays: 7, fetch: async () => {
            if (!pe || peSource === 'cape' || peSource === 'computed') throw new Error('derived EPS: no independent TTM P/E to divide by');
            // S&P close: CNBC .SPX first, so this backup still works when FRED is down
            // (21 Oct 2026 outage: FRED-only made it fail exactly when needed) → FRED SP500.
            const q = (await cnbcQuotes(['.SPX'], { revalidate: 600 }).catch(() => ({})))['.SPX'];
            if (q?.price > 0) return { current: q.price / pe, currentDate: q.asOf, historyAsc: [] };
            if (!fredKey) throw new Error('derived EPS: no CNBC .SPX and no FRED key');
            const spx = await fredObservations('SP500', fredKey, { limit: 5 }); // newest-first daily closes
            return { current: spx[0].value / pe, currentDate: spx[0].date, historyAsc: [] };
        } },
        // maxAgeDays: past ~6 months the mirror is REJECTED, not served stale — it froze
        // at 2023-06-01 (181.77 vs 295.36 live), which would be a wrong headline.
        { name: 'datahub', freshnessDays: 400, maxAgeDays: 183, fetch: async () => {
            const csv = await cachedText('datahub-eps', EXTERNAL_URLS.DATAHUB_SHILLER, 8000, (t) => parseShillerCsv(t).length > 0);
            const hist = parseShillerCsv(csv);
            const last = hist[hist.length - 1];
            if (!last) throw new Error('datahub EPS: no rows parsed');
            return { current: last.value, currentDate: last.date, historyAsc: hist };
        } },
    ];
}

// Resolve both legs (each cascades through its sources via resolveLeg) and build
// the ratio + 1mo/3mo trend. resolveLeg + buildCopperGold live in lib/copperGold
// (pure, unit-tested); here we only wire the network-bound sources + keys.
async function fetchCopperGold(now, { fredKey, polyKey, faults }) {
    const [copper, gold] = await Promise.all([
        resolveLeg(copperSources(fredKey, now), faults, now),
        resolveLeg(goldSources(fredKey, polyKey), faults, now),
    ]);
    return buildCopperGold(copper, gold, undefined, now);
}

// ─────────────────────────────────────────────────────────────────────────────
// Four Horsemen — independent-provider cascades for the three FRED-fed lines.
//
// These fire ONLY when the primary FRED series came back empty, so a healthy
// load makes no extra network calls at all. See lib/horsemen.js for the full
// rationale; the short version is that claims/unemployment/spread previously had
// a single provider behind a single api key, on the one card that drives real
// decisions. BLS and Treasury are the ORIGIN publishers of two of the three, so
// they survive a total FRED outage, not merely a bad key.
//
// Fault gates: hm_treasury, hm_bls, hm_dol, hm_fredcsv (and `fred` kills the primary).
// ─────────────────────────────────────────────────────────────────────────────

// Treasury serves one calendar year per request. Two years is enough to draw a
// real line and fit the 12-month trend note; more requests aren't worth it in a
// path that only runs during an outage.
const TREASURY_YEARS_BACK = 1;
const BLS_YEARS = 10; // the keyless span cap — see blsSeries' gotcha note

async function treasurySpreadHistory(now) {
    const thisYear = now.getUTCFullYear();
    const years = [];
    for (let y = thisYear - TREASURY_YEARS_BACK; y <= thisYear; y++) years.push(y);
    // Early January the current year has almost no rows yet, and a year can 404;
    // tolerate per-year failures and use whatever came back.
    const csvs = await Promise.all(
        years.map((y) => treasuryYieldCurveCsv(y).catch((e) => {
            console.warn(`[Treasury ${y}] ${e.message}`);
            return '';
        })),
    );
    const merged = csvs.filter(Boolean).flatMap((csv) => parseTreasuryCsv(csv));
    if (!merged.length) throw new Error('Treasury: no rows across requested years');
    return merged.sort((a, b) => (a.date < b.date ? -1 : 1));
}

function spreadSources(now) {
    return [
        { name: 'treasury', freshnessDays: FRED_FRESHNESS.T10Y2Y, fetch: () => treasurySpreadHistory(now) },
        { name: 'fredcsv', freshnessDays: FRED_FRESHNESS.T10Y2Y, fetch: async () => parseFredGraphCsv(await fredGraphCsv('T10Y2Y')) },
    ];
}

// Quits ÷ layoffs on the months both series have, in `quits`' order.
function quitsRatio(quits, layoffs) {
    const lay = new Map(layoffs.map((p) => [p.date, p.value]));
    return quits.filter((p) => lay.get(p.date) > 0).map((p) => ({ date: p.date, value: p.value / lay.get(p.date) }));
}

// BLS publishes JOLTS (FRED republishes it): total nonfarm quits / layoffs & discharges, SA.
function quitsSources(now, blsKey) {
    const endYear = now.getUTCFullYear();
    const bls = (id) => blsSeries(id, { startYear: endYear - (BLS_YEARS - 1), endYear, key: blsKey }).then(parseBlsSeries);
    const csv = (id) => fredGraphCsv(id).then(parseFredGraphCsv);
    return [
        { name: 'bls', freshnessDays: FRED_FRESHNESS.JTSQUL, fetch: async () =>
            quitsRatio(...await Promise.all([bls('JTS000000000000000QUL'), bls('JTS000000000000000LDL')])) },
        { name: 'fredcsv', freshnessDays: FRED_FRESHNESS.JTSQUL, fetch: async () =>
            quitsRatio(...await Promise.all([csv('JTSQUL'), csv('JTSLDL')])) },
    ];
}

function unemploymentSources(now, blsKey) {
    const endYear = now.getUTCFullYear();
    return [
        { name: 'bls', freshnessDays: FRED_FRESHNESS.UNRATE, fetch: async () =>
            parseBlsSeries(await blsSeries('LNS14000000', { startYear: endYear - (BLS_YEARS - 1), endYear, key: blsKey })) },
        { name: 'fredcsv', freshnessDays: FRED_FRESHNESS.UNRATE, fetch: async () => parseFredGraphCsv(await fredGraphCsv('UNRATE')) },
    ];
}

// DOL lags FRED by ~2-4 weeks, so its ACCEPTANCE window is wider than ICSA's
// 14-day deadline. buildHorseman then stamps it against ICSA's 14 days, so a
// lagging DOL week is served with its own as-of date and stale:true (orange 🕐),
// never as this week's print.
const DOL_ACCEPT_DAYS = 35;
const DOL_YEARS_BACK = 2;

function claimsSources(now) {
    // Tier 2 is the ORIGIN publisher: DOL ETA's national weekly-claims report —
    // the SEASONALLY ADJUSTED initial claims FRED republishes as ICSA (matched
    // FRED on every overlapping week, verified 2026-10-09). The 13MB state-major
    // ar539.csv is NSA and still NOT a substitute. Below DOL, the keyless FRED
    // CSV (a phantom on Vercel) and the /tmp + Sheet last-known-good tiers.
    const endYear = now.getUTCFullYear();
    return [
        { name: 'dol', freshnessDays: DOL_ACCEPT_DAYS, fetch: async () =>
            parseDolClaimsXml(await dolWeeklyClaimsXml({ startYear: endYear - DOL_YEARS_BACK, endYear })) },
        { name: 'fredcsv', freshnessDays: FRED_FRESHNESS.ICSA, fetch: async () => parseFredGraphCsv(await fredGraphCsv('ICSA')) },
    ];
}

/**
 * Repair any horseman the primary FRED fetch left missing, empty or stale.
 * Mutates `responseData` in place and appends a message per attempt.
 *
 * Never throws, and never regresses: a fallback is only adopted when it is
 * genuinely NEWER than what the primary produced (see isUpgrade), so a lagging
 * BLS print can't overwrite a fresh FRED one. A failed repair leaves the line
 * exactly as the primary left it, which the daily health check then flags.
 */
async function repairHorsemen(responseData, { now, faults, blsKey, messages }) {
    const jobs = [];
    const repaired = {};   // label -> the live payload we produced, for the merge below

    const repair = (label, sources, incumbent, apply) => {
        if (!needsRepair(incumbent)) return;
        jobs.push(resolveHorseman(sources, faults, now).then((r) => {
            const adopted = r.source && isUpgrade(r, incumbent);
            if (adopted) repaired[label] = apply(r);
            messages.push(`Horseman ${label}: ${r.source ? (adopted ? r.source : `${r.source} (not newer, kept primary)`) : 'unavailable'} [${r.tried.join(' ')}]`);
        }));
    };

    repair('claims', claimsSources(now), responseData.horsemen.claims,
        (r) => (responseData.horsemen.claims = buildHorseman(r, FRED_FRESHNESS.ICSA, now)));

    repair('unemployment', unemploymentSources(now, blsKey), responseData.horsemen.unemployment,
        (r) => (responseData.horsemen.unemployment = buildHorseman(r, FRED_FRESHNESS.UNRATE, now)));

    // The spread powers BOTH the horsemen overlay and the standalone Yield Curve
    // card, which read `yieldCurve` — so it is repaired there, not under horsemen.
    repair('spread', spreadSources(now), responseData.yieldCurve, (r) => {
        // Spread the whole horseman (it already carries staleDays/unavailable from
        // withFreshness). A repaired-but-still-stale spread must stay visible to the
        // health check's N/A sweep exactly like an unrepaired one.
        const h = buildHorseman(r, FRED_FRESHNESS.T10Y2Y, now);
        responseData.yieldCurve = { ...h, value: h.current, date: h.asOf };
        return responseData.yieldCurve;
    });

    repair('quits', quitsSources(now, blsKey), responseData.quitsLayoffs, (r) => {
        const h = buildHorseman(r, FRED_FRESHNESS.JTSQUL, now);
        responseData.quitsLayoffs = { ...h, value: h.current, date: h.asOf };
        return responseData.quitsLayoffs;
    });

    if (jobs.length) await Promise.all(jobs);
    return repaired;
}

// Claims 4-wk average + Sahm rule from newest-first histories. Shared by buildResponse
// and GET's post-repair step: a line FRED failed but BLS/DOL repaired must still feed
// its indicator, else the card says N/A beside a live Horsemen line (audit B5).
function claimsIndicator(icsa, now) {
    const claims4wk = icsa.length >= 4 ? icsa.slice(0, 4).reduce((s, v) => s + v.value, 0) / 4 : undefined;
    return { ...withFreshness(claims4wk !== undefined ? claims4wk / 1000 : undefined, dateOf(icsa), FRED_FRESHNESS.ICSA, now), status: claims4wk < 250000 ? 'healthy' : claims4wk < 350000 ? 'elevated' : 'weak' };
}

function sahmIndicator(unrate, now) {
    // Standard Sahm rule (sahmFromHistory): current 3-mo average minus the lowest 3-mo
    // average of the prior 12 months. MUST slice: unrate (newest first) carries FULL
    // history for the Horsemen chart, and a min over all of it would break the rule.
    const sahmRule = sahmFromHistory([...unrate.slice(0, 15)].reverse()) ?? undefined;
    return { ...withFreshness(sahmRule, dateOf(unrate), FRED_FRESHNESS.UNRATE, now), status: sahmRule >= 0.5 ? 'danger' : 'safe' };
}

// Payload cards each FRED series feeds. A series that failed this load gets its cards
// from the last-good copy, stamped stale with their own asOf, instead of N/A (audit B5).
const CARDS_BY_SERIES = {
    T10Y2Y: ['yieldCurve'], UNRATE: ['indicators.sahmRule', 'horsemen.unemployment'],
    ICSA: ['indicators.claims', 'horsemen.claims'], UMCSENT: ['indicators.sentiment'],
    BAMLC0A4CBBB: ['indicators.creditSpread'], DFII10: ['indicators.realYields'],
    NFCI: ['checklist.nfci'], M2SL: ['checklist.m2'], RSXFS: ['checklist.retail'], HOUST: ['checklist.housing'],
    INDPRO: ['checklist.indpro'], JTSJOL: ['checklist.jolts'], DGORDER: ['checklist.durable'], PSAVERT: ['checklist.savings'],
    A053RC1Q027SBEA: ['profitMargin'], GDP: ['profitMargin'], USREC: ['recessions'],
    JTSQUL: ['quitsLayoffs'], JTSLDL: ['quitsLayoffs'],
};

function fillFromLastGood(target, lgData, failedIds) {
    const filled = [];
    const empty = (c) => (Array.isArray(c) ? !c.length : !c || c.unavailable);
    for (const path of new Set(failedIds.flatMap((id) => CARDS_BY_SERIES[id] || []))) {
        const [a, b] = path.split('.');
        const cur = b ? target[a]?.[b] : target[a];
        const old = b ? lgData?.[a]?.[b] : lgData?.[a];
        if (!empty(cur) || empty(old)) continue;
        const v = Array.isArray(old) ? old : { ...old, stale: true };
        if (b) target[a] = { ...target[a], [b]: v }; else target[a] = v;
        filled.push(path);
    }
    return filled;
}

// ─────────────────────────────────────────────────────────────────────────────
// Build the dashboard payload, stamping each metric with asOf + staleness.
// A value older than its series' freshness deadline (or missing) becomes null,
// so the UI shows N/A — never a misleadingly old number.
// ─────────────────────────────────────────────────────────────────────────────

function buildResponse(series, peRatio, now, peSource = null, peAsOf = null, peStale = false) {
    const {
        T10Y2Y: t10y2y, UNRATE: unrate, UMCSENT: umcsent, ICSA: icsa, BAMLC0A4CBBB: bbb,
        DFII10: dfii10, NFCI: nfci, M2SL: m2sl, RSXFS: rsxfs,
        HOUST: houst, INDPRO: indpro, JTSJOL: jtsjol, DGORDER: dgorder, PSAVERT: psavert,
        A053RC1Q027SBEA: corpProfits, GDP: gdpData, USREC: usrec, JTSQUL: quits, JTSLDL: layoffs,
    } = series;

    const F = (value, seriesId, asOf, extra = {}) => ({
        ...withFreshness(value, asOf, FRED_FRESHNESS[seriesId], now),
        ...extra,
    });

    // Recession shading
    const recessionPeriods = [];
    const recSorted = [...usrec].reverse();
    let recStart = null;
    for (let i = 0; i < recSorted.length; i++) {
        if (recSorted[i].value === 1 && recStart === null) recStart = recSorted[i].date;
        else if (recSorted[i].value === 0 && recStart !== null) {
            recessionPeriods.push({ start: recStart, end: recSorted[i].date });
            recStart = null;
        }
    }
    if (recStart !== null) recessionPeriods.push({ start: recStart, end: recSorted[recSorted.length - 1].date });

    // ── Top cards ──
    // SPREAD the whole withFreshness result — do NOT cherry-pick. `staleDays` and
    // `unavailable` are what the daily health check's N/A sweep reads
    // (health_check.py: fred_metrics_for_na_check / check_indicators_na), and this
    // card is the 10Y-2Y horseman. Dropping them left a frozen yield curve
    // permanently green while the two lines drawn beside it would have warned.
    const yc = withFreshness(t10y2y[0]?.value, dateOf(t10y2y), FRED_FRESHNESS.T10Y2Y, now);
    const yieldCurve = { ...yc, current: yc.value, date: t10y2y[0]?.date, history: [...t10y2y].reverse() };

    const gdpMap = new Map();
    for (const gd of gdpData) gdpMap.set(gd.date, gd.value);
    const profitMarginHistory = [];
    for (const cp of corpProfits) {
        const gdpValue = gdpMap.get(cp.date);
        if (gdpValue && gdpValue !== 0) profitMarginHistory.push({ date: cp.date, value: (cp.value / gdpValue) * 100 });
    }
    // Same rule as yieldCurve above: spread, never cherry-pick.
    const pm = withFreshness(profitMarginHistory[0]?.value, profitMarginHistory[0]?.date, FRED_FRESHNESS.A053RC1Q027SBEA, now);
    const profitMargin = { ...pm, current: pm.value, date: profitMarginHistory[0]?.date || '', history: [...profitMarginHistory].reverse() };

    // Quits ÷ layoffs (JOLTS): above 1 = more people leave by choice than get let go.
    const ql = quitsRatio(quits, layoffs);
    const qf = withFreshness(ql[0]?.value, ql[0]?.date, FRED_FRESHNESS.JTSQUL, now);
    const quitsLayoffs = { ...qf, current: qf.value, date: ql[0]?.date || '', history: [...ql].reverse() };

    // ── Economic indicators ──
    const sentimentCurrent = umcsent[0]?.value;
    const sentimentPrev = umcsent[1]?.value;
    const bbbCurrent = bbb[0]?.value;
    const tipsCurrent = dfii10[0]?.value;
    const tipsPrev = dfii10[1]?.value;
    // (LEI/USSLIND removed — discontinued since 2020. Replaced by the Copper/Gold ratio,
    //  fetched from multiple price sources and merged into `indicators` in GET().)

    // ── Bull checklist ──
    const nfciCurrent = nfci[0]?.value;
    const m2Current = m2sl[0]?.value;
    const m2YearAgo = findByMonthOffset(m2sl, 12)?.value;
    const m2Growth = m2YearAgo ? ((m2Current - m2YearAgo) / m2YearAgo) * 100 : undefined;
    const retailCurrent = rsxfs[0]?.value;
    const retail3mo = findByMonthOffset(rsxfs, 3)?.value;
    const retailGrowth = retail3mo ? ((retailCurrent - retail3mo) / retail3mo) * 100 : undefined;
    const housingCurrent = houst[0]?.value;
    // Under 6 points: no average. undefined (not 0, not null — both compare as 0) so
    // `housingCurrent > housing6moAvg` is false instead of always true (audit B10).
    const housing6moAvg = houst.length >= 6 ? houst.slice(0, 6).reduce((s, v) => s + v.value, 0) / 6 : undefined;
    const indproCurrent = indpro[0]?.value;
    const indpro6mo = findByMonthOffset(indpro, 6)?.value;
    const indproChange = indpro6mo ? ((indproCurrent - indpro6mo) / indpro6mo) * 100 : undefined;
    const joltsCurrent = jtsjol[0]?.value;
    const durableCurrent = dgorder[0]?.value;
    const durable3mo = findByMonthOffset(dgorder, 3)?.value;
    const durableChange = durable3mo ? ((durableCurrent - durable3mo) / durable3mo) * 100 : undefined;
    const savingsCurrent = psavert[0]?.value;

    // ── Four Horsemen (recession watch card) ──
    // Claims + unemployment ride along from the already-fetched FRED series with
    // full ascending histories; the yield-curve panel reuses `yieldCurve` above;
    // bankruptcies (non-FRED) is resolved in GET() and overwrites its placeholder,
    // exactly like copperGold.
    const claimsFresh = withFreshness(icsa[0]?.value, dateOf(icsa), FRED_FRESHNESS.ICSA, now);
    const unrateFresh = withFreshness(unrate[0]?.value, dateOf(unrate), FRED_FRESHNESS.UNRATE, now);
    const horsemen = {
        claims: { current: claimsFresh.value, asOf: claimsFresh.asOf, stale: claimsFresh.stale, staleDays: claimsFresh.staleDays, unavailable: claimsFresh.unavailable, history: [...icsa].reverse() },
        unemployment: { current: unrateFresh.value, asOf: unrateFresh.asOf, stale: unrateFresh.stale, staleDays: unrateFresh.staleDays, unavailable: unrateFresh.unavailable, history: [...unrate].reverse() },
        bankruptcies: { current: null, total: null, asOf: null, stale: false, staleDays: 0, unavailable: true, changePct: null, status: 'unknown', source: null, history: [], tried: [] },
    };

    return {
        yieldCurve,
        profitMargin,
        quitsLayoffs,
        horsemen,
        peRatio,
        // Scraped live each cache cycle — except CAPE, a MONTHLY FRED series whose own
        // observation date is the honest as-of (never `now`).
        peRatioAsOf: peAsOf || now.toISOString(),
        // WHICH layer won. Must be exposed: the last tier is FRED `PE10`, i.e.
        // Shiller CAPE — a 10-yr smoothed ratio, NOT the trailing-twelve-month P/E
        // the tile claims to show (CAPE runs ~40 vs TTM ~30). Tier 2 (Yahoo) is
        // dead from Vercel, so a multpl HTML change drops straight to CAPE and
        // silently overstates the tile by ~40% with `asOf = now`. Never drop this
        // field: it is the only signal that a different metric is on screen.
        peSource,
        peIsCape: peSource === 'cape',
        peStale, // a frozen multpl page served last (lib/peRatio): the tile shows its 🕐
        recessions: recessionPeriods,
        indicators: {
            sahmRule: sahmIndicator(unrate, now),
            sentiment: F(sentimentCurrent, 'UMCSENT', dateOf(umcsent), { change: sentimentCurrent - sentimentPrev, status: sentimentCurrent > 80 ? 'strong' : sentimentCurrent > 60 ? 'neutral' : 'weak' }),
            claims: claimsIndicator(icsa, now),
            creditSpread: F(bbbCurrent, 'BAMLC0A4CBBB', dateOf(bbb), { status: bbbCurrent < 1.5 ? 'tight' : bbbCurrent < 2.5 ? 'normal' : 'stressed' }),
            realYields: F(tipsCurrent, 'DFII10', dateOf(dfii10), { change: tipsCurrent - tipsPrev, status: tipsCurrent > 2.0 ? 'restrictive' : tipsCurrent > 0 ? 'neutral' : 'easy' }),
            // copperGold is added in GET() after buildResponse (it's fetched from price
            // sources, not FRED). Placeholder keeps the key order stable; GET overwrites it.
            copperGold: { value: null, asOf: null, stale: false, unavailable: true, status: 'unknown', change: null, changePct: null, change3mo: null, changePct3mo: null, copper: null, gold: null, source: null },
        },
        checklist: {
            nfci: F(nfciCurrent, 'NFCI', dateOf(nfci), { bullish: nfciCurrent < 0, status: nfciCurrent < -0.5 ? 'strong' : nfciCurrent < 0 ? 'good' : 'weak', label: 'Financial Conditions' }),
            m2: F(m2Growth, 'M2SL', dateOf(m2sl), { bullish: m2Growth > 2.0, status: m2Growth > 4.0 ? 'strong' : m2Growth > 2.0 ? 'good' : 'weak', label: 'M2 Money Supply' }),
            retail: F(retailGrowth, 'RSXFS', dateOf(rsxfs), { bullish: retailGrowth > 0, status: retailGrowth > 1.0 ? 'strong' : retailGrowth > 0 ? 'good' : 'weak', label: 'Retail Sales (3mo)' }),
            housing: F(housingCurrent, 'HOUST', dateOf(houst), { bullish: housingCurrent > housing6moAvg && housingCurrent > 1300, status: housingCurrent > 1400 ? 'strong' : (housingCurrent > housing6moAvg && housingCurrent > 1300) ? 'good' : 'weak', label: 'Housing Starts' }),
            indpro: F(indproChange, 'INDPRO', dateOf(indpro), { bullish: indproChange > 0, status: indproChange > 1.0 ? 'strong' : indproChange > 0 ? 'good' : 'weak', label: 'Industrial Production' }),
            jolts: F(joltsCurrent, 'JTSJOL', dateOf(jtsjol), { bullish: joltsCurrent > 6000, status: joltsCurrent > 7000 ? 'strong' : joltsCurrent > 6000 ? 'good' : 'weak', label: 'Job Openings (JOLTS)' }),
            durable: F(durableChange, 'DGORDER', dateOf(dgorder), { bullish: durableChange > 0, status: durableChange > 2.0 ? 'strong' : durableChange > 0 ? 'good' : 'weak', label: 'Durable Goods Orders' }),
            savings: F(savingsCurrent, 'PSAVERT', dateOf(psavert), { bullish: savingsCurrent >= 3.5, status: savingsCurrent >= 5.0 ? 'strong' : savingsCurrent >= 3.5 ? 'good' : 'weak', label: 'Savings Rate' }),
        },
    };
}

// ─────────────────────────────────────────────────────────────────────────────

const FRED_REQUESTS = [
    [FRED_SERIES.YIELD_CURVE, 100000],
    // UNRATE + ICSA fetch FULL history (not just the newest points) because the
    // Four Horsemen card charts them; the Sahm/4-wk math below slices what it needs.
    [FRED_SERIES.UNEMPLOYMENT, 100000],
    [FRED_SERIES.SENTIMENT, 5],
    [FRED_SERIES.CLAIMS, 100000],
    [FRED_SERIES.CREDIT_SPREAD, 252],
    [FRED_SERIES.REAL_YIELDS, 5],
    [FRED_SERIES.NFCI, 5],
    [FRED_SERIES.M2_MONEY, 15],
    [FRED_SERIES.RETAIL_SALES, 5],
    [FRED_SERIES.HOUSING_STARTS, 10],
    [FRED_SERIES.INDUSTRIAL_PROD, 10],
    [FRED_SERIES.JOLTS, 5],
    [FRED_SERIES.DURABLE_GOODS, 5],
    [FRED_SERIES.SAVINGS_RATE, 5],
    [FRED_SERIES.CORP_PROFITS, 100000],
    [FRED_SERIES.GDP, 100000],
    [FRED_SERIES.RECESSIONS, 100000],
    [FRED_SERIES.QUITS, 100000],
    [FRED_SERIES.LAYOFFS, 100000],
];

export async function GET(request) {
    // Touch the request so Next renders this handler dynamically (per request),
    // while individual FRED fetches still come from the 30-min Data Cache.
    request.headers.get('user-agent');

    const faults = faultsFrom(request);
    const apiKey = process.env.FRED_API_KEY;
    // `?_fail=fred` forces a bad key so every series fails (tests last-good path).
    const liveKey = faults.has('fred') ? 'INVALID_INJECTED' : apiKey;

    // EVERYTHING runs inside serve(): any throw (missing key, all series failing,
    // buildResponse error, etc.) is caught -> last-known-good -> safe default.
    // The route can never 500 or return an empty body.
    const budget = makeBudget(FRED_BUDGET_MS);
    return serve('fred', async () => {
        const now = new Date();
        // A missing key used to throw here. It no longer does: "FRED_API_KEY not
        // configured" (lost env var on a redeploy, revoked key) is precisely the
        // outage the Four Horsemen fallbacks exist for, and Treasury/BLS need no
        // key at all. We continue with every series marked failed, let the
        // horsemen resolve independently, and merge over the cache at the end.
        const keyMissing = !apiKey;

        // Fetch in small batches with a short stagger to be polite to FRED on a
        // cold cache. Cache hits resolve instantly.
        const BATCH_SIZE = 4;
        const STAGGER_MS = 150;
        // Started now, read after the FRED loop: the two origin files load beside FRED and never hold the later tiers
        // back. Each has its own 6 s deadline, a parse check (a 200 junk page gets one uncached retry) and a fault switch.
        const originRead = (name, key, url, parse) => (faults.has(name) ? Promise.resolve([]) : cachedText(key, url, 6000, (t) => parse(t).length > 0).then(parse).catch(() => []));
        const originCap = makeBudget(7000, { minMs: 0 });   // its own cap: a hung origin never eats the route's shared budget
        const originP = keyMissing || faults.has('fred') ? Promise.resolve([[], []]) : Promise.all([
            originRead('umich', 'umich-ics', UMICH_URL, parseUmich),
            Promise.all(realYieldYears(now).map((y) => originRead('treasury_real', `treasury-real-${y}`, treasuryRealUrl(y), parseTreasuryReal))).then((a) => a.flat()),
        ]);
        const settled = [];
        const seriesBudget = makeBudget(FRED_SERIES_CAP_MS, { minMs: 0 });
        // No key → don't fire 17 doomed requests; mark them all failed and go
        // straight to the independent providers.
        for (let i = 0; !keyMissing && i < FRED_REQUESTS.length; i += BATCH_SIZE) {
            const batch = FRED_REQUESTS.slice(i, i + BATCH_SIZE).map(([id, limit]) =>
                seriesBudget.race(fetchSeries(id, liveKey, limit)
                    .then(value => ({ id, status: 'fulfilled', value }))
                    .catch(e => ({ id, status: 'rejected', reason: e })),
                { id, status: 'rejected', reason: new Error(`${id}: FRED series cap (${FRED_SERIES_CAP_MS / 1000} s) spent`) }),
            );
            settled.push(...(await Promise.all(batch)));
            if (i + BATCH_SIZE < FRED_REQUESTS.length) await new Promise(r => setTimeout(r, STAGGER_MS));
        }

        const series = {};
        const failed = [];
        for (const [id] of FRED_REQUESTS) series[id] = [];
        for (const s of settled) {
            series[s.id] = s.status === 'fulfilled' && s.value?.length ? s.value : [];
            if (s.status === 'rejected' || !s.value?.length) failed.push(s.id);
        }
        if (keyMissing) failed.push(...FRED_REQUESTS.map(([id]) => id));

        // The origin publishers post before FRED does (lib/origin.js): UMich's current month, Treasury's last close.
        // Only over a FRED series that loaded, only rows newer than its newest. A failed origin read keeps the row the
        // last good build served, so the card never steps back; FRED alone is the floor.
        const [um, tr] = await originCap.race(originP, [[], []]);
        const lgInd = (um.length && tr.length) || faults.size ? null : loadLastGood('fred', 7 * 864e5)?.data?.indicators;
        const before = [series.UMCSENT[0]?.date, series.DFII10[0]?.date];
        if (series.UMCSENT.length) series.UMCSENT = um.length ? fresher(series.UMCSENT, um) : carried(series.UMCSENT, lgInd?.sentiment);
        if (series.DFII10.length) series.DFII10 = tr.length ? fresher(series.DFII10, tr) : carried(series.DFII10, lgInd?.realYields);
        const originNotes = [
            series.UMCSENT[0]?.date !== before[0] && `Sentiment: ${um.length ? 'UMich' : 'last good build'} ${series.UMCSENT[0].date} (ahead of FRED)`,
            series.DFII10[0]?.date !== before[1] && `Real yield: ${tr.length ? 'Treasury' : 'last good build'} ${series.DFII10[0].date} (ahead of FRED)`,
        ].filter(Boolean);

        const messages = [`Loaded ${FRED_REQUESTS.length - failed.length}/${FRED_REQUESTS.length} series`];
        messages.push(...originNotes);
        if (keyMissing) messages.push('FRED_API_KEY not configured — using independent Horsemen sources only');
        for (const s of settled) {
            if (s.status === 'rejected') messages.push(`Series failed: ${maskKey(s.reason?.message || s.id)}`);
        }
        if (failed.length) console.warn(`[FRED] ${failed.length} series unavailable this load:`, failed.join(', '));

        // P/E ratio — layered, cached scrapes (lib/peRatio.js; gates pe_multpl /
        // pe_yahoo / pe_fred). peSource records which layer won so the derived-EPS
        // leg below can refuse CAPE (a 10-yr smoothed P/E) and the tile can label it.
        const overBudget = (what) => `${what} skipped: request time budget (${FRED_BUDGET_MS / 1000} s) spent`;
        let pe = await budget.race(resolvePeRatio({
            multplHtml: () => cachedText('multpl', EXTERNAL_URLS.MULTPL_PE, 8000, parseMultplPe),
            yahooHtml: () => cachedText('yahoo-pe', EXTERNAL_URLS.YAHOO_PE, 8000),
            // S&P close: CNBC .SPX (same-day) → FRED SP500. EPS: multpl's EPS table (a
            // different page from its P/E) → this route's own saved spEps (EPS moves quarterly).
            computed: async () => {
                let spx = null;
                try {
                    const q = (await cnbcQuotes(['.SPX'], { revalidate: 600 }))['.SPX'];
                    if (q?.price > 0) spx = { v: q.price, d: q.asOf };
                } catch (e) { messages.push(`P/E computed: CNBC .SPX failed: ${maskKey(e.message)}`); }
                if (!spx) {
                    const o = await fredObservations('SP500', liveKey, { limit: 5 });
                    spx = { v: o[0].value, d: o[0].date };
                }
                let eps = null;
                try {
                    const hist = parseMultplEps(await cachedText('multpl-eps', EXTERNAL_URLS.MULTPL_EPS, 8000, multplEpsOk));
                    const last = hist[hist.length - 1];
                    if (last?.value > 0) eps = { v: last.value, d: last.date };
                } catch (e) { messages.push(`P/E computed: multpl EPS failed: ${maskKey(e.message)}`); }
                if (!eps) {
                    const lg = loadLastGood('fred', 200 * 864e5)?.data?.spEps;
                    if (lg?.current > 0) eps = { v: lg.current, d: lg.asOf };
                }
                if (!eps) throw new Error('no EPS leg');
                return { spx: spx.v, spxDate: spx.d, eps: eps.v, epsDate: eps.d };
            },
        }, faults, { maskKey }));
        if (pe === TIMED_OUT) pe = { peRatio: null, peSource: null, peAsOf: null, messages: [overBudget('P/E')] };
        const peRatio = pe.peRatio;
        const peSource = pe.peSource;
        messages.push(...pe.messages);

        const responseData = buildResponse(series, peRatio, now, peSource, pe.peAsOf, !!pe.stale);

        // Four Horsemen: back the three FRED-fed lines with independent providers
        // (Treasury / BLS / keyless FRED CSV) whenever the primary left one empty
        // or stale. No-ops — and costs nothing — on a healthy load. Guarded so a
        // fallback provider being down can never break the FRED payload.
        //
        // Copper/Gold and Bankruptcies are independent of it, so all three start now and
        // run in parallel under the request budget. Copper/Gold comes from price sources
        // (not FRED series) — a failure just leaves it unavailable (which the daily
        // health-check then flags as an unexpected N/A). The leg cascade gates Polygon on
        // `cg_polygon` internally, so pass the real key here.
        // Horsemen repair works on a COPY and is merged only if it finished in budget, so
        // a late repair can never mutate an already-served payload.
        const polyKey = process.env.POLYGON_KEY || '';
        const horsemenWork = { ...responseData, horsemen: { ...(responseData.horsemen || {}) }, yieldCurve: responseData.yieldCurve, quitsLayoffs: responseData.quitsLayoffs };
        const horsemenMsgs = [];
        const horsemenP = budget.race(
            repairHorsemen(horsemenWork, { now, faults, blsKey: process.env.BLS_API_KEY || '', messages: horsemenMsgs })
                .then((r) => ({ r: r || {} }), (e) => ({ err: e })),
        );
        const cgP = budget.race(fetchCopperGold(now, { fredKey: apiKey, polyKey, faults }).then((cg) => ({ cg }), (e) => ({ err: e })));
        const bkP = budget.race(resolveBankruptcies({
            now,
            faults,
            fetchBuffer: async (url) => Buffer.from(await (await proxyFetch(url, { revalidate: REVALIDATE_SECONDS, timeout: 7000 })).arrayBuffer()),
            fetchText: (url) => cachedText(`uscourts-${url.slice(-24)}`, url, 7000),
            baked: bakedBankruptcies,
        }).then((bk) => ({ bk }), (e) => ({ err: e })));

        let repairedHorsemen = {};
        const hz = await horsemenP;
        if (hz === TIMED_OUT) messages.push(overBudget('Horsemen repair'));
        else if (hz.err) messages.push(`Horsemen repair failed: ${maskKey(hz.err.message)}`);
        else {
            repairedHorsemen = hz.r;
            responseData.horsemen = horsemenWork.horsemen;
            responseData.yieldCurve = horsemenWork.yieldCurve;
            responseData.quitsLayoffs = horsemenWork.quitsLayoffs;
            messages.push(...horsemenMsgs);
        }
        const horsemenLive = Object.keys(repairedHorsemen).length;
        // Repaired lines are oldest-first; the indicators read newest-first.
        if (repairedHorsemen.claims) responseData.indicators.claims = claimsIndicator([...repairedHorsemen.claims.history].reverse(), now);
        if (repairedHorsemen.unemployment) responseData.indicators.sahmRule = sahmIndicator([...repairedHorsemen.unemployment.history].reverse(), now);
        // A partial load: each failed series' still-empty cards come from /tmp → KV last-good.
        if (failed.length && failed.length < FRED_REQUESTS.length && !faults.has('lastgood')) {
            const lg = (!faults.has('tmplg') && loadLastGood('fred', 7 * 864e5)) || (!faults.has('kvlg') && await loadLastGoodKV('fred', 7 * 864e5)) || null;
            const filled = lg ? fillFromLastGood(responseData, lg.data, failed) : [];
            if (filled.length) messages.push(`Filled from last-good ${lg.savedAt} (stale): ${filled.join(', ')}`);
        }

        const cgr = await cgP;
        if (cgr === TIMED_OUT) messages.push(overBudget('Copper/Gold'));
        else if (cgr.err) messages.push(`Copper/Gold failed: ${maskKey(cgr.err.message)}`);
        else {
            responseData.indicators.copperGold = cgr.cg;
            messages.push(`Copper/Gold: ${cgr.cg.source || 'unavailable'}`);
        }

        // S&P 500 EPS (TTM) — guarded the same way: a failure leaves the card N/A
        // but can never break the FRED data. resolveSpEps itself never throws; the
        // try/catch is belt-and-braces around the source construction.
        responseData.spEps = { current: null, asOf: null, stale: false, unavailable: true, source: null, historySource: null, history: [], tried: [] };
        try {
            const eps = await budget.race(resolveSpEps(spEpsSources({ fredKey: apiKey, pe: peRatio, peSource }), faults, now));
            if (eps === TIMED_OUT) messages.push(overBudget('S&P EPS'));
            else {
                responseData.spEps = { ...eps, history: toMonthlyHistory(eps.history) };
                messages.push(`S&P EPS: ${eps.source || 'unavailable'}`);
            }
        } catch (e) {
            messages.push(`S&P EPS failed: ${maskKey(e.message)}`);
        }

        // US Bankruptcies (Four Horsemen card) — AOUSC F-2, not a FRED series.
        // Guarded like copperGold/spEps: live uscourts XLSX → baked history JSON
        // (lib/data/bankruptciesBaked.json); a total failure leaves the placeholder
        // (N/A panel) and can never break the FRED payload. Gates: bk_uscourts, bk_baked.
        const bkr = await bkP;
        if (bkr === TIMED_OUT) messages.push(overBudget('Bankruptcies'));
        else if (bkr.err) messages.push(`Bankruptcies failed: ${maskKey(bkr.err.message)}`);
        else {
            responseData.horsemen.bankruptcies = bkr.bk;
            messages.push(`Bankruptcies: ${bkr.bk.source || 'unavailable'}`);
        }

        const live = {
            ...responseData,
            _meta: {
                source: 'St. Louis Fed',
                hasErrors: failed.length > 0,
                fetchedAt: now.toISOString(),
                messages,
                loadedCount: FRED_REQUESTS.length - failed.length,
                horsemenLive,
            },
        };

        // TOTAL FRED OUTAGE, but the Four Horsemen resolved from Treasury/BLS.
        // Serving `live` as-is would blank every other card; serving the cache
        // as-is would throw away the live recession data. So overlay the live
        // lines onto the best cached base we have (/tmp last-good, else the
        // Google-Sheet tier) and serve the union. Marked stale + never stored.
        if (failed.length === FRED_REQUESTS.length && horsemenLive > 0) {
            // Honour `?_fail=lastgood` here too. This path reads the /tmp cache
            // DIRECTLY rather than through serve()'s guarded reader, so without
            // this check the fault silently did nothing and the Sheet tier could
            // not be reached in combination with live Horsemen (found on prod:
            // `?_fail=fred,lastgood` still served the /tmp snapshot).
            // /tmp → KV (`ftb:lg:fred`, survives a cold start; `?_fail=kvlg` skips it like
            // serve() does) → Sheet. A cold instance used to skip KV and, with the Sheet also
            // down, merged over NOTHING: every non-Horsemen card vanished (audit B1).
            const lg = faults.has('lastgood') ? null : loadLastGood('fred', 7 * 864e5);
            const kvlg = (lg || faults.has('lastgood') || faults.has('kvlg')) ? null : await loadLastGoodKV('fred', 7 * 864e5);
            const base = lg?.data ?? kvlg?.data ?? await fetchSheetLkg(now).catch(() => null);
            const baseLabel = lg ? `cache (last-known-good ${lg.savedAt})`
                : kvlg ? `KV last-good (${kvlg.savedAt})`
                : (base?._meta?.source || 'no cached base');
            // No base at all → skip the merge and serve `live` below: the full shape, every
            // FRED card honestly unavailable, the live Horsemen kept, hasErrors set.
            const merged = base && mergeHorsemenOverBase(base, {
                baseLabel,
                horsemen: Object.fromEntries(Object.entries(repairedHorsemen).filter(([k]) => k !== 'spread' && k !== 'quits')),
                yieldCurve: repairedHorsemen.spread || null,
                // Keep WHY FRED failed (e.g. its maintenance page: "Unexpected token '<'"),
                // else a FRED outage looks identical to a code regression (21 Oct 2026).
                messages: messages.filter((m) => /^(Horseman|FRED_API_KEY|Loaded |Series failed)/.test(m)),
            });
            if (merged) {
                overlayLiveExtras(merged, responseData);
                if (repairedHorsemen.quits) merged.quitsLayoffs = repairedHorsemen.quits;
                // The live lines' indicators too, not the cached base's (audit B5).
                for (const [line, card] of [['claims', 'claims'], ['unemployment', 'sahmRule']]) {
                    if (repairedHorsemen[line]) merged.indicators = { ...(merged.indicators || {}), [card]: responseData.indicators[card] };
                }
                merged._meta = { ...merged._meta, horsemenLive, loadedCount: 0, fetchedAt: now.toISOString() };
                return merged;
            }
        }

        return live;
    }, {
        // Servable when at least one series loaded, OR when live Horsemen were
        // merged over the cache above (loadedCount 0 but real recession data).
        // A total outage with no live Horsemen still falls through to the
        // last-known-good tiers rather than showing N/A everywhere.
        isGood: (p) => p && p._meta && (p._meta.loadedCount > 0 || p._meta.horsemenLive > 0),
        // But only a genuinely live FRED payload becomes the new last-known-good.
        // A merged payload is mostly cached content; storing it would refresh
        // `savedAt` and let stale data survive past the 7-day window forever.
        // And only a COMPLETE one: a partial load (some series failed → N/A tiles)
        // must not overwrite a complete copy that a later full outage would serve.
        shouldStore: (p) => p && p._meta && p._meta.loadedCount === FRED_REQUESTS.length,
        fallback: { error: 'FRED temporarily unavailable' },
        // Last resort (only if live FRED AND the /tmp last-good are both gone): the
        // financial-dashboard-history sheet's `dashboard_lkg` helper tab. See lib/sheetLkg.js.
        lastResort: () => fetchSheetLkg(new Date()),
        faults,
    });
}
