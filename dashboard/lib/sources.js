/**
 * Direct market-data sources used as FALLBACKS beneath the primary feeds
 * (AWS Lambda / FRED). Each returns normalized data and is independently
 * cacheable. These exist so no dashboard number ever goes blank.
 *
 * Conventions:
 *   - history is oldest -> newest: [{ date: 'YYYY-MM-DD', price: Number }]
 *   - revalidate is the Data Cache TTL in seconds.
 *   - Network calls retry with backoff on transient errors (429/5xx/timeouts),
 *     since free sources (esp. Yahoo) intermittently rate-limit cloud IPs.
 */

import { fetchJson, fetchText } from './fetcher';

const day = (epochSec) => new Date(epochSec * 1000).toISOString().slice(0, 10);

async function withRetry(fn, { tries = 3, base = 400 } = {}) {
    let last;
    for (let i = 0; i < tries; i++) {
        try { return await fn(); }
        catch (e) {
            last = e;
            const transient = /\b(429|50\d)\b|timed out|ECONNRESET|fetch failed|network/i.test(e?.message || '');
            if (!transient || i === tries - 1) break;
            await new Promise((r) => setTimeout(r, base * 2 ** i));
        }
    }
    throw last;
}

/**
 * Yahoo Finance chart -> { current, prevClose, history, meta }.
 * Works for equities (SPY), FX (CAD=X), futures (GC=F, CL=F), crypto (BTC-USD),
 * indices (DX-Y.NYB, ^TNX). Tries query1 then query2; uses adjusted close.
 */
export async function yahooChart(ticker, { range = '1mo', interval = '1d', revalidate = 300, adjusted = true, tries = 3, timeout } = {}) {
    const path = `/v8/finance/chart/${encodeURIComponent(ticker)}?range=${range}&interval=${interval}`;
    const opts = timeout ? { revalidate, timeout } : { revalidate };
    const data = await withRetry(async () => {
        try { return await fetchJson(`https://query1.finance.yahoo.com${path}`, opts); }
        catch { return await fetchJson(`https://query2.finance.yahoo.com${path}`, opts); }
    }, { tries });
    const r = data?.chart?.result?.[0];
    if (!r) throw new Error(`Yahoo: no result for ${ticker}`);
    const ts = r.timestamp || [];
    const closes = r.indicators?.quote?.[0]?.close || [];
    const opens = r.indicators?.quote?.[0]?.open || [];
    const adj = r.indicators?.adjclose?.[0]?.adjclose;
    const history = [];
    for (let i = 0; i < ts.length; i++) {
        // adjusted=false keeps RAW closes — needed wherever the series is mixed with
        // other vendors' unadjusted closes (the factor ratios), or dividends would
        // silently change the basis mid-series.
        const px = adjusted && adj && adj[i] != null ? adj[i] : closes[i];
        if (px != null && !Number.isNaN(px)) history.push({ date: day(ts[i]), price: px, ...(opens[i] > 0 ? { open: opens[i] } : {}) });
    }
    if (!history.length) throw new Error(`Yahoo: empty history for ${ticker}`);
    const meta = r.meta || {};
    const current = meta.regularMarketPrice ?? history[history.length - 1].price;
    const prevClose = meta.chartPreviousClose ?? meta.previousClose ?? history[history.length - 2]?.price ?? current;
    return { current, prevClose, history, meta };
}

/** CoinGecko simple price (keyless) -> { current, prevClose }. */
export async function coingeckoPrice(id = 'bitcoin', { revalidate = 300 } = {}) {
    const data = await withRetry(() => fetchJson(`https://api.coingecko.com/api/v3/simple/price?ids=${id}&vs_currencies=usd&include_24hr_change=true`, { revalidate }));
    const px = data?.[id]?.usd;
    if (px == null) throw new Error('CoinGecko: no price');
    const pct = data[id].usd_24h_change ?? 0;
    return { current: px, prevClose: pct ? px / (1 + pct / 100) : px };
}

/** Coinbase spot (keyless) -> { current }. */
export async function coinbaseSpot(pair = 'BTC-USD', { revalidate = 300 } = {}) {
    const data = await withRetry(() => fetchJson(`https://api.coinbase.com/v2/prices/${pair}/spot`, { revalidate }));
    const px = parseFloat(data?.data?.amount);
    if (Number.isNaN(px)) throw new Error('Coinbase: no amount');
    return { current: px };
}

/** ExchangeRate-API open endpoint (keyless) -> rates map for a base currency. */
export async function erApiRates(base = 'USD', { revalidate = 300 } = {}) {
    const data = await withRetry(() => fetchJson(`https://open.er-api.com/v6/latest/${base}`, { revalidate }));
    if (data?.result !== 'success' || !data.rates) throw new Error('ER-API: bad response');
    return data.rates;
}

/** Fawaz currency-api (keyless, CDN-hosted, very reliable) -> rates map (UPPERCASE). */
export async function fawazRates(base = 'usd', { revalidate = 600 } = {}) {
    const b = base.toLowerCase();
    const urls = [
        `https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/${b}.json`,
        // the mirror is `latest.`, not `<base>.` (that host 404s with an HTML page — verified 2026-10-09)
        `https://latest.currency-api.pages.dev/v1/currencies/${b}.json`,
    ];
    let last;
    for (const u of urls) {
        try {
            const data = await withRetry(() => fetchJson(u, { revalidate }));
            const m = data?.[b];
            if (m) { const out = {}; for (const k in m) out[k.toUpperCase()] = m[k]; return out; }
        } catch (e) { last = e; }
    }
    throw new Error(`Fawaz FX: ${last?.message || 'unavailable'}`);
}

/** Kraken public ticker (keyless) -> { current } last-trade price for a pair. */
export async function krakenSpot(pair = 'XBTUSD', { revalidate = 120 } = {}) {
    const data = await withRetry(() => fetchJson(`https://api.kraken.com/0/public/Ticker?pair=${pair}`, { revalidate }));
    const res = data?.result;
    const k = res && Object.keys(res)[0];
    const px = k && parseFloat(res[k]?.c?.[0]);
    if (!px || Number.isNaN(px)) throw new Error('Kraken: no price');
    return { current: px };
}

/** Frankfurter (ECB, keyless) -> rates map for a base currency. */
export async function frankfurterRates(base = 'USD', symbols = '', { revalidate = 300 } = {}) {
    const q = symbols ? `&symbols=${symbols}` : '';
    const data = await withRetry(() => fetchJson(`https://api.frankfurter.app/latest?from=${base}${q}`, { revalidate }));
    if (!data?.rates) throw new Error('Frankfurter: bad response');
    return data.rates;
}

/** DBnomics mirror of a FRED series (keyless) -> [{date,value}] newest-first. */
export async function dbnomicsFred(seriesId, { revalidate = 1800 } = {}) {
    // DBnomics indexes FRED series as FRED/<series>/<series>.
    const url = `https://api.db.nomics.world/v22/series/FRED/${seriesId}/${seriesId}?observations=1`;
    const data = await withRetry(() => fetchJson(url, { revalidate }));
    const doc = data?.series?.docs?.[0];
    if (!doc?.period || !doc?.value) throw new Error(`DBnomics: no series ${seriesId}`);
    const out = [];
    for (let i = 0; i < doc.period.length; i++) {
        const v = doc.value[i];
        if (v != null && v !== 'NA' && !Number.isNaN(Number(v))) out.push({ date: doc.period[i], value: Number(v) });
    }
    out.reverse();
    if (!out.length) throw new Error(`DBnomics: empty ${seriesId}`);
    return out;
}

/**
 * Polygon daily aggregates (server-friendly, the same vendor the Lambda uses) ->
 * { current, prevClose, history }. ticker examples: 'SPY', 'C:XAUUSD' (gold),
 * 'C:USDCAD' (fx), 'X:BTCUSD' (crypto). Requires a Polygon API key.
 */
export async function polygonDaily(ticker, key, { years = 2, revalidate = 1800, tries = 3, timeout } = {}) {
    if (!key) throw new Error('Polygon: no API key');
    const to = new Date().toISOString().slice(0, 10);
    const from = new Date(Date.now() - years * 365 * 864e5).toISOString().slice(0, 10);
    const url = `https://api.polygon.io/v2/aggs/ticker/${encodeURIComponent(ticker)}/range/1/day/${from}/${to}?adjusted=true&sort=asc&limit=50000&apiKey=${key}`;
    const data = await withRetry(() => fetchJson(url, timeout ? { revalidate, timeout } : { revalidate }), { tries });
    if (data?.status === 'ERROR' || !Array.isArray(data?.results)) throw new Error(`Polygon: ${data?.error || data?.message || 'no results'} for ${ticker}`);
    const history = data.results.map((r) => ({ date: new Date(r.t).toISOString().slice(0, 10), price: r.c })).filter((h) => h.price != null);
    if (!history.length) throw new Error(`Polygon: empty ${ticker}`);
    return { current: history[history.length - 1].price, prevClose: history[history.length - 2]?.price ?? history[history.length - 1].price, history };
}

/**
 * CNBC quote service (KEYLESS, datacenter-friendly JSON) -> map symbol -> {price,
 * change, changePct, open, asOf, lastTime}. Pass continuous front-month future symbols, e.g.
 * '@HG.1' (Copper, USD/lb) and '@GC.1' (Gold, USD/oz). Multiple symbols MUST be
 * pipe-delimited in ONE request (repeated symbols= params error). last/change/
 * change_pct come back as STRINGS.
 */
export async function cnbcQuotes(symbols, { revalidate = 1800, timeout = 6000, tries = 2 } = {}) {
    const q = symbols.map((s) => encodeURIComponent(s)).join('%7C'); // %7C = '|'
    const url = `https://quote.cnbc.com/quote-html-webservice/quote.htm?symbols=${q}&output=json`;
    const data = await withRetry(() => fetchJson(url, { revalidate, timeout }), { tries });
    const raw = data?.QuickQuoteResult?.QuickQuote;
    const list = Array.isArray(raw) ? raw : raw ? [raw] : [];
    const out = {};
    for (const it of list) {
        const price = parseFloat(it.last);
        if (!Number.isFinite(price)) continue;
        out[it.symbol] = {
            price,
            change: parseFloat(it.change),
            changePct: parseFloat(it.change_pct),
            open: parseFloat(it.open),
            high: parseFloat(it.high),
            low: parseFloat(it.low),
            asOf: typeof it.last_time === 'string' ? it.last_time.slice(0, 10) : null,
            lastTime: typeof it.last_time === 'string' ? it.last_time : null,
            settleDate: /^\d{4}-\d{2}-\d{2}/.test(it.settleDate || '') ? it.settleDate.slice(0, 10) : null,
        };
    }
    if (!Object.keys(out).length) throw new Error(`CNBC: no quotes for ${symbols.join(',')}`);
    return out;
}

/**
 * CNBC daily price history (KEYLESS) -> ascending [{date, price, open}] of RAW closes (equal
 * to Nasdaq's: TMF/VIXY 500/500 bars, checked 2026-10-10). The '3M.json'
 * range actually returns ~500 DAILY bars (~2yr) — plenty for 1mo/3mo deltas.
 * tradeTime is 'YYYYMMDDhhmmss'; close is a string.
 *
 * CNBC's chart cache breaks per (symbol, range): on 2026-10-11 '3M' answered
 * "503 Backend fetch failed" for XLP and XLF while '1Y' served the same 499 daily bars,
 * and '1Y' failed for SPY while '3M' worked. So a fast empty/ERROR answer tries the next
 * daily range ('1Y' = same 499 bars, '6M' = ~750) before giving up. A thrown fetch error
 * (timeout, network) still propagates at once so the caller's time budget holds.
 * CNBC replays an error per exact URL for hours, and Next's Data Cache keeps any 200 for
 * `revalidate` s, so each fallback range goes out with a fresh `&_=` and no Data Cache.
 */
const CNBC_DAILY_RANGES = ['3M', '1Y', '6M'];

export async function cnbcHistory(symbol, { range = '3M', revalidate = 1800, timeout = 6000, tries = 2, bust = false } = {}) {
    const ranges = [range, ...CNBC_DAILY_RANGES.filter((r) => r !== range)];
    let why = 'empty history';
    for (const [i, r] of ranges.entries()) {
        const fresh = bust || i > 0; // bust: skip the Data Cache and CNBC's CDN copy on every try
        const url = `https://ts-api.cnbc.com/harmony/app/charts/${r}.json?symbol=${encodeURIComponent(symbol)}${fresh ? `&_=${Date.now()}${i}` : ''}`;
        const data = await withRetry(() => fetchJson(url, { revalidate: fresh ? 0 : revalidate, timeout }), { tries });
        // CNBC's daily feeds can carry several bars for one date: keep one, the latest tradeTime.
        const byDate = new Map();
        for (const b of data?.barData?.priceBars || []) {
            const price = parseFloat(b.close);
            const tt = String(b.tradeTime || '');
            if (!Number.isFinite(price) || tt.length < 8) continue;
            const date = `${tt.slice(0, 4)}-${tt.slice(4, 6)}-${tt.slice(6, 8)}`;
            if (byDate.has(date) && byDate.get(date).tt > tt) continue;
            const open = parseFloat(b.open);
            byDate.set(date, { tt, bar: { date, price, ...(Number.isFinite(open) && open > 0 ? { open } : {}) } });
        }
        const history = [...byDate.values()].map((x) => x.bar);
        if (history.length) {
            history.sort((a, b) => (a.date < b.date ? -1 : 1)); // ISO 'YYYY-MM-DD' sorts chronologically as strings → oldest -> newest
            return history;
        }
        if (data?.statusMessage) why = String(data.statusMessage).replace(/\s+/g, ' ').slice(0, 90);
    }
    throw new Error(`CNBC: ${why} (${symbol}; tried ${ranges.join('/')})`);
}

/**
 * CNBC daily bars by DATE RANGE (KEYLESS) -> ascending [{date, price, open}] of RAW closes, ~4y in one
 * call (SPY: 1,014 bars in 0.5 s; 2022-12-01 407.38 and 2023-12-18 471.97 = Nasdaq's raw closes,
 * checked 18 Dec 2026). The charts/*.json ranges above stop at ~3y daily, one session short of a 3Y base.
 * Nasdaq's long-history backup: Vercel's reads of Nasdaq timed out every night from 17 Dec 2026.
 */
export async function cnbcBars(symbol, { years = 4, revalidate = 0, timeout = 6000, now = new Date() } = {}) {
    const ymd = (t) => new Date(t).toISOString().slice(0, 10).replace(/-/g, '');
    const from = ymd(now.getTime() - (years * 365.25 + 14) * 864e5);
    const url = `https://ts-api.cnbc.com/harmony/app/bars/${encodeURIComponent(symbol)}/1D/${from}000000/${ymd(now.getTime() + 864e5)}000000/unadjusted/EST5EDT.json`;
    const data = await fetchJson(url, { revalidate, timeout });
    const byDate = new Map(); // a date can carry several bars: keep the latest tradeTime
    for (const b of data?.barData?.priceBars || []) {
        const price = parseFloat(b.close), tt = String(b.tradeTime || '');
        if (!Number.isFinite(price) || price <= 0 || tt.length < 8) continue;
        const date = `${tt.slice(0, 4)}-${tt.slice(4, 6)}-${tt.slice(6, 8)}`;
        if (byDate.has(date) && byDate.get(date).tt > tt) continue;
        const open = parseFloat(b.open);
        byDate.set(date, { tt, bar: { date, price, ...(Number.isFinite(open) && open > 0 ? { open } : {}) } });
    }
    if (!byDate.size) throw new Error(`CNBC bars: none for ${symbol}${data?.statusMessage ? ` (${String(data.statusMessage).slice(0, 90)})` : ''}`);
    return [...byDate.values()].map((x) => x.bar).sort((a, b) => (a.date < b.date ? -1 : 1));
}

/**
 * Nasdaq.com historical quotes (KEYLESS JSON) -> ascending [{date, price, open}] of DAILY
 * closes. One call returns up to ~10y (2,500+ rows) — so it can stand in for both
 * the recent-daily and the long-history tier. Rows are newest-first with
 * 'MM/DD/YYYY' dates and string closes (stocks may carry '$'/','). Closes match
 * CNBC's to the cent (VLUE 201.63 on 2026-09-25, both vendors).
 */
export async function nasdaqHistory(symbol, { years = 10, assetclass = 'etf', revalidate = 3600, timeout = 8000, tries = 1, now = new Date() } = {}) {
    const to = now.toISOString().slice(0, 10);
    const from = new Date(now.getTime() - (years * 365.25 + 14) * 864e5).toISOString().slice(0, 10);
    const url = `https://api.nasdaq.com/api/quote/${encodeURIComponent(symbol)}/historical?assetclass=${assetclass}&fromdate=${from}&todate=${to}&limit=9999`;
    const data = await withRetry(() => fetchJson(url, { revalidate, timeout }), { tries });
    const rows = data?.data?.tradesTable?.rows;
    if (!Array.isArray(rows) || !rows.length) throw new Error(`Nasdaq: no rows for ${symbol}`);
    const history = [];
    for (const r of rows) {
        const m = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(String(r?.date || ''));
        const price = parseFloat(String(r?.close ?? '').replace(/[$,]/g, ''));
        if (!m || !Number.isFinite(price) || price <= 0) continue;
        const open = parseFloat(String(r?.open ?? '').replace(/[$,]/g, ''));
        history.push({ date: `${m[3]}-${m[1]}-${m[2]}`, price, ...(Number.isFinite(open) && open > 0 ? { open } : {}) });
    }
    if (!history.length) throw new Error(`Nasdaq: empty history ${symbol}`);
    history.sort((a, b) => (a.date < b.date ? -1 : 1));
    return history;
}

const MONTHS = { Jan: '01', Feb: '02', Mar: '03', Apr: '04', May: '05', Jun: '06', Jul: '07', Aug: '08', Sep: '09', Oct: '10', Nov: '11', Dec: '12' };
/**
 * Nasdaq.com quote (KEYLESS) -> { current, changePct, asOf }. `asOf` comes from
 * primaryData.lastTradeTimestamp ("Oct 9, 2026" or "Oct 9, 2026 10:32 AM ET"), so a
 * caller can refuse a quote that is not today's session.
 */
export async function nasdaqQuote(symbol, { assetclass = 'etf', revalidate = 120, timeout = 6000, tries = 1 } = {}) {
    const url = `https://api.nasdaq.com/api/quote/${encodeURIComponent(symbol)}/info?assetclass=${assetclass}`;
    const data = await withRetry(() => fetchJson(url, { revalidate, timeout }), { tries });
    const p = data?.data?.primaryData || {};
    const num = (v) => parseFloat(String(v ?? '').replace(/[$,%+]/g, ''));
    const current = num(p.lastSalePrice);
    const changePct = num(p.percentageChange);
    const m = /([A-Z][a-z]{2})\w*\.? (\d{1,2}), (\d{4})/.exec(String(p.lastTradeTimestamp || ''));
    if (!Number.isFinite(current) || !Number.isFinite(changePct) || !m || !MONTHS[m[1]]) {
        throw new Error(`Nasdaq quote: unusable ${symbol} (${p.lastSalePrice}, ${p.percentageChange}, ${p.lastTradeTimestamp})`);
    }
    return { current, changePct, asOf: `${m[3]}-${MONTHS[m[1]]}-${m[2].padStart(2, '0')}` };
}

/** gold-api.com spot (KEYLESS) -> { current, asOf }. symbol 'XAU' (gold $/oz) or 'HG' (copper $/lb). */
export async function goldApiSpot(symbol, { revalidate = 600, timeout = 6000, tries = 2 } = {}) {
    const data = await withRetry(() => fetchJson(`https://api.gold-api.com/price/${encodeURIComponent(symbol)}`, { revalidate, timeout }), { tries });
    const px = Number(data?.price);
    if (!Number.isFinite(px)) throw new Error(`gold-api: no price ${symbol}`);
    return { current: px, asOf: typeof data.updatedAt === 'string' ? data.updatedAt.slice(0, 10) : null };
}

/** Finnhub real-time quote (stocks) -> { current, prevClose }. Requires a key. */
export async function finnhubQuote(symbol, key, { revalidate = 120 } = {}) {
    if (!key) throw new Error('Finnhub: no API key');
    const data = await withRetry(() => fetchJson(`https://finnhub.io/api/v1/quote?symbol=${symbol}&token=${key}`, { revalidate }));
    if (data?.c == null || data.c === 0) throw new Error('Finnhub: no quote');
    return { current: data.c, prevClose: data.pc ?? data.c, t: data.t };
}

/** Compute the US Dollar Index (DXY) from USD-base rates (ICE formula). */
export function dxyFromUsdRates(r) {
    const need = ['EUR', 'JPY', 'GBP', 'CAD', 'SEK', 'CHF'];
    if (!r || need.some((k) => !(typeof r[k] === 'number'))) return null;
    const EURUSD = 1 / r.EUR, USDJPY = r.JPY, GBPUSD = 1 / r.GBP, USDCAD = r.CAD, USDSEK = r.SEK, USDCHF = r.CHF;
    return 50.14348112 * EURUSD ** -0.576 * USDJPY ** 0.136 * GBPUSD ** -0.119 * USDCAD ** 0.091 * USDSEK ** 0.042 * USDCHF ** 0.036;
}

/** FRED observations (newest-first [{date,value}]) with retry. */
export async function fredObservations(seriesId, apiKey, { limit = 400, revalidate = 1800 } = {}) {
    const url = `https://api.stlouisfed.org/fred/series/observations?series_id=${seriesId}&api_key=${apiKey}&file_type=json&sort_order=desc&limit=${limit}`;
    const data = await withRetry(() => fetchJson(url, { revalidate }));
    const obs = (data.observations || []).filter((o) => o.value !== '.').map((o) => ({ date: o.date, value: parseFloat(o.value) }));
    if (!obs.length) throw new Error(`FRED: empty ${seriesId}`);
    return obs;
}

// ── Four Horsemen fallback providers (see lib/horsemen.js for the cascades) ──
// These are ORIGIN sources for the FRED series they back up: BLS publishes the
// unemployment rate, Treasury publishes the yield curve. They return RAW text /
// JSON; parsing lives in lib/horsemen.js so it stays pure and unit-testable.

/**
 * One calendar year of the US Treasury daily yield curve, as CSV.
 * Keyless and unthrottled, but strictly one year per request — callers that want
 * a multi-year history fetch several years and concatenate.
 */
// Treasury's site rebuild (by 1 Dec 2026) 404s the old `daily-treasury-rates.csv/<year>/all`
// URL: 10Y/2Y sat on FRED, a session late, and market-extra went red each evening. These are
// the files Treasury's own TextView page reads now; the current-month file is the second path.
const TREASURY_RATES = 'https://home.treasury.gov/resource-center/data-chart-center/interest-rates';
export async function treasuryYieldCurveCsv(year, { revalidate = 1800, timeout = 8000 } = {}) {
    const urls = [`${TREASURY_RATES}/daily-treasury-rate-archives/par-yield-curve-rates-${year}.csv`];
    if (Number(year) === new Date().getUTCFullYear()) urls.push(`${TREASURY_RATES}/current-month/par-yield-curve/csv/current-month.csv`);
    let err;
    for (const url of urls) {
        try {
            const text = await withRetry(() => fetchText(url, { revalidate, timeout }), { tries: 2 });
            // A moved file can answer 200 with an HTML page: name it, never parse it as "no rows".
            if (!/^﻿?\s*"?Date"?,/.test(text)) throw new Error(`Treasury yield CSV is not a CSV at ${url} (moved again?)`);
            return text;
        } catch (e) { err = e; }
    }
    throw err;
}

/**
 * BLS Public Data API v2 timeseries.
 *
 * GOTCHA: the keyless tier caps a request at 10 years and, when you ask for
 * more, silently returns the OLDEST 10 years of the span rather than erroring —
 * so a naive startYear=1948 request yields 1948-1957 and the series looks dead.
 * Callers must anchor the span to the CURRENT year. A free registered key
 * (BLS_API_KEY) raises the daily quota from 25 to 500 requests but not the span.
 */
// revalidate defaults to 0: Next never caches a non-GET fetch, and passing a
// revalidate on a POST is a runtime complaint in some Next versions.
export async function blsSeries(seriesId, { startYear, endYear, key = '', revalidate = 0, timeout = 8000 } = {}) {
    const body = { seriesid: [seriesId], startyear: String(startYear), endyear: String(endYear) };
    if (key) body.registrationkey = key;
    return withRetry(() => fetchJson('https://api.bls.gov/publicAPI/v2/timeseries/data/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        revalidate,
        timeout,
    }), { tries: 2 });
}

/**
 * DOL ETA weekly unemployment-insurance claims report, NATIONAL level, as XML
 * (KEYLESS). The ORIGIN publisher of the series FRED republishes as ICSA. One POST
 * returns every week in [startYear, endYear] (~19KB per year), each week carrying
 * NSA, the seasonal factor, and the SA value. Parsing: lib/horsemen.js
 * parseDolClaimsXml. revalidate 0 for the same reason as blsSeries (POST).
 */
export async function dolWeeklyClaimsXml({ startYear, endYear, revalidate = 0, timeout = 8000 } = {}) {
    const body = `level=nation&strtdate=${encodeURIComponent(startYear)}&enddate=${encodeURIComponent(endYear)}&filetype=xml`;
    return withRetry(() => fetchText('https://oui.doleta.gov/unemploy/wkclaims/report.asp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded', Accept: 'text/xml, application/xml, */*' },
        body,
        revalidate,
        timeout,
    }), { tries: 2 });
}

/**
 * Westmetall market-data table (KEYLESS HTML), e.g. field 'LME_Cu_cash' = LME
 * copper cash-settlement in USD per METRIC TONNE, one row per LME trading day,
 * newest first. One calendar year per page (`&year=YYYY`; omitted = current year).
 * Parsing lives in lib/copperGold.js parseWestmetallTable.
 */
export async function westmetallTable(field, { year, revalidate = 1800, timeout = 7000, tries = 2 } = {}) {
    const url = `https://www.westmetall.com/en/markdaten.php?action=table&field=${encodeURIComponent(field)}${year ? `&year=${year}` : ''}`;
    return withRetry(() => fetchText(url, { revalidate, timeout, headers: { Accept: 'text/html,application/xhtml+xml,*/*' } }), { tries });
}

/**
 * FRED's keyless graph CSV for a series (full history, no api key, no quota).
 * Same servers as the JSON API, so it does NOT survive a FRED outage — but it
 * DOES survive a revoked/exhausted/misconfigured api key, which is the far more
 * likely failure. Hence its position as the last tier in every cascade.
 */
export async function fredGraphCsv(seriesId, { revalidate = 1800, timeout = 5000, tries = 1 } = {}) {
    // PHANTOM on Vercel (see AGENTS.md): works from a browser / local dev, hangs
    // from a server until the timeout. One short attempt, so an outage path that
    // reaches this tier costs ~5 s, not ~17 s (2 tries × 8 s + backoff) — which
    // used to push /api/fred past the 10 s the pills route waits for a sibling.
    const url = `https://fred.stlouisfed.org/graph/fredgraph.csv?id=${encodeURIComponent(seriesId)}`;
    return withRetry(() => fetchText(url, { revalidate, timeout }), { tries });
}

/** Build a {value,pct} daily-change object from current + previous close. */
export function dailyChange(current, prevClose) {
    const value = current - prevClose;
    return { value, pct: prevClose ? (value / prevClose) * 100 : 0 };
}
