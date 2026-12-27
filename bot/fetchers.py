"""
Data fetching logic for the financial-telegram-bot.
Handles FRED API, the SPY/market waterfalls, and Google Sheets integration.
"""

import csv
import json
import logging
import math
import re
import requests
import time
from io import StringIO
from typing import Dict, Any, List, Optional, Tuple
from bot.config import URLS, RSI_PERIOD
from datetime import datetime, timedelta, timezone

# Optional heavy dependencies (for fetchers that need them)
try:
    import pandas as pd
    import numpy as np
except ImportError:
    pd = None
    np = None

def _vix_from_sheet() -> tuple:
    """The old path: read the VIX tab's A2/B2 straight off the Google Sheet.

    C2 (the fear/greed tag) is NOT read any more: its writer, the vix-fear-greed
    repo, is retired, so the cell is frozen (it said GREED13 on 2026-10-09 while
    the real tag was GREED04). N/A beats a frozen value that looks live."""
    r = requests.get(URLS['VIX'], timeout=10)
    rows = list(csv.reader(StringIO(r.text)))
    return rows[1][0].strip(), rows[1][1].strip(), 'N/A'


def fetch_vix_row() -> tuple:
    """
    Return (current, 3-month, fear/greed tag) for the brief's VIX line.

    PRIMARY is the dashboard's /api/sheets. The dashboard computes the
    fear/greed tag itself (CBOE same-day -> FRED cascade; see
    dashboard/lib/vixFearGreed.js), so the formula lives in exactly ONE place
    and the site and this brief can never disagree.

    This deliberately does NOT read the sheet's cell C2 first. C2 was written
    once a day by the separate vix-fear-greed repo; the moment that repo is
    deleted nothing writes it, and the cell keeps serving its last value
    forever — a frozen tag with no error and no alert. A fallback that
    silently satisfies the caller is a false negative (AGENTS.md §7).

    FALLBACK is the sheet's A2/B2 for a dashboard outage; the tag is then N/A
    (C2 is frozen — see _vix_from_sheet). A dashboard answer with usable levels
    but no tag keeps the levels and says N/A, rather than reaching for the sheet.
    """
    def _usable(v):
        return bool(v) and str(v).strip().upper() not in ('', 'N/A', 'NONE')

    try:
        r = requests.get(URLS['DASHBOARD_SHEETS'], timeout=15)
        r.raise_for_status()
        body = r.json() or {}
        vix = body.get('VIX') or {}
        current, three_m, tag = vix.get('current'), vix.get('threeMonth'), vix.get('fearGreed')
        if _usable(current) and _usable(three_m):
            # The dashboard serves each VIX field on its own and lists any that came
            # from its last-known-good copy in _meta.staleFields — say so in the brief
            # rather than print a cached number as today's.
            stale = set((body.get('_meta') or {}).get('staleFields') or [])
            tag = str(tag).strip() if _usable(tag) else 'N/A'
            if stale & {'vixCurrent', 'vixThreeMonth', 'vixFearGreed'}:
                tag = f"{tag} (cached)"
            return str(current).strip(), str(three_m).strip(), tag
        logging.warning("VIX: dashboard returned unusable values %r — falling back to the sheet", vix)
    except Exception as e:
        logging.warning("VIX: dashboard fetch failed (%s) — falling back to the sheet", e)

    return _vix_from_sheet()


AAII_LEGEND = "(G | >20% | 6mths out)"
AAII_MAX_AGE_DAYS = 10   # AAII publishes weekly; older than this is stale no matter what the API says


def fetch_aaii(retries: int = 2, timeout: int = 10, backoff: float = 2.0) -> Optional[Dict[str, Any]]:
    """
    Read the AAII bull-bear spread from the dashboard's /api/aaii.

    Returns {"diff": str, "as_of": str, "stale": bool, "source": str} or None when
    the value cannot be obtained (503, timeout, bad payload). Retries network
    errors and 5xx `retries` times; a malformed 200 is not retried.
    Never raises — the brief must survive an AAII outage.

    stale is True if the API says so, if the flag is missing/non-bool, or if
    as_of is older than AAII_MAX_AGE_DAYS (belt and braces: old data must never
    be shown as fresh).
    """
    from datetime import date, datetime

    url = URLS['DASHBOARD_AAII']
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            j = r.json()
            if not isinstance(j, dict):
                logging.warning("AAII: payload is not an object")
                return None
            diff = j.get('diff')
            if not isinstance(diff, str) or not diff.strip():
                logging.warning("AAII: payload has no usable diff")
                return None
            as_of = j.get('as_of') if isinstance(j.get('as_of'), str) else ""
            stale = j.get('stale') is not False
            try:
                age = (date.today() - datetime.strptime(as_of, "%Y-%m-%d").date()).days
                if age > AAII_MAX_AGE_DAYS:
                    stale = True
            except ValueError:
                stale = True
            return {"diff": diff.strip(), "as_of": as_of, "stale": stale,
                    "source": str(j.get('source') or "")}
        except Exception as e:
            logging.warning("AAII: fetch attempt %d/%d failed (%s)", attempt + 1, retries + 1, e)
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
    return None


def format_aaii_line(aaii: Optional[Dict[str, Any]], clean=lambda v: v) -> str:
    """The brief's AAII line. Identical to the old sheet line when fresh."""
    if not aaii:
        return f"🔸 AAII Diff : ⚠️ AAII unavailable {AAII_LEGEND}"
    val = clean(aaii["diff"])
    if aaii.get("stale"):
        as_of = aaii.get("as_of") or "unknown date"
        return f"🔸 AAII Diff : {val} ⚠️ STALE (as of {as_of}) {AAII_LEGEND}"
    return f"🔸 AAII Diff : {val} {AAII_LEGEND}"


FR_SHEET_NOTE = "⚠️ frozen sheet"


def fetch_signal_pills() -> tuple:
    """
    Return (NotSoBoring, FrontRunner) for the brief.

    PRIMARY is the dashboard's /api/sheets, which computes both from daily prices
    (dashboard/lib/signals.js: exact ports of the two sheets, proven against them on
    2026-10-10) and keeps the sheets as its own backups — one formula, one place, like
    the VIX tag. A value the dashboard lists in _meta.staleFields is marked STALE.

    FALLBACK (dashboard unreachable or N/A) is the sheet CSVs. The FrontRunner sheet is
    frozen — its RSI inputs were typed in by an n8n job that stopped on 2026-08-24 — so
    it is marked FR_SHEET_NOTE. Each value fails on its own; never raises.
    """
    import re

    def _usable(v):
        return bool(v) and str(v).strip().upper() not in ('', 'N/A', 'NONE')

    got = {}
    try:
        r = requests.get(URLS['DASHBOARD_SHEETS'], timeout=20)
        r.raise_for_status()
        body = r.json() or {}
        stale = set((body.get('_meta') or {}).get('staleFields') or [])
        for key in ('NotSoBoring', 'FrontRunner'):
            if _usable(body.get(key)):
                got[key] = str(body[key]).strip() + (' ⚠️ STALE' if key in stale else '')
    except Exception as e:
        logging.warning("signals: dashboard /api/sheets failed (%s); using the sheets", e)

    if 'NotSoBoring' not in got:
        try:
            rows = list(csv.reader(StringIO(requests.get(URLS['NOT_SO_BORING'], timeout=10).text)))
            got['NotSoBoring'] = rows[2][1].strip() if _usable(rows[2][1]) else 'N/A'
        except Exception as e:
            logging.warning("signals: NotSoBoring sheet failed (%s)", e)
            got['NotSoBoring'] = 'N/A'
    if 'FrontRunner' not in got:
        try:
            rows = list(csv.reader(StringIO(requests.get(URLS['FRONT_RUNNER'], timeout=10).text)))
            cell = re.sub(r'\)\d+$', ')', rows[1][0].strip().split('\n')[0].strip())
            got['FrontRunner'] = f"{cell} {FR_SHEET_NOTE}" if _usable(cell) else 'N/A'
        except Exception as e:
            logging.warning("signals: FrontRunner sheet failed (%s)", e)
            got['FrontRunner'] = 'N/A'
    return got['NotSoBoring'], got['FrontRunner']


def fetch_google_sheet_indicators() -> str:
    """
    Fetch custom indicator values from assigned Google Sheets via CSV export.
    Returns a rigidly formatted string to be prepended to the Telegram report.
    """
    print("Fetching Google Sheet custom indicators...")
    try:
        # 1-2. NotSoBoring + FrontRunner — computed by the dashboard, sheets as fallback.
        not_so_boring_val, front_runner_val = fetch_signal_pills()

        # 3. AAII Diff — from the dashboard's /api/aaii. Isolated: an AAII
        #    failure only degrades its own line, never the whole block.
        aaii = fetch_aaii()

        # 4. VIX — from the dashboard (single source of truth for the
        #    fear/greed tag), sheet as graceful fallback. See fetch_vix_row.
        vix_current, vix_3m, fear_greed_status = fetch_vix_row()

        # 5. Rubber Band Radar — optional, never fails the brief (empty on any problem).
        rubber_band_line = fetch_rubber_band_line()

        # Helper to strip trailing non-text/non-special characters (like the weird numbers in the screenshot)
        import re
        def clean_val(v):
            if not v: return v
            v_stripped = v.strip()
            # If the value is a pure number or decimal (e.g. "17.5", "20"), don't strip digits
            try:
                float(v_stripped)
                return v_stripped
            except ValueError:
                # If it's a string with trailing digits (e.g. "BIL (T-Bill ETF)1"), strip them
                return re.sub(r'\d+$', '', v_stripped)

        output = (
            f"🛡️ NotSoBoring : {clean_val(not_so_boring_val)}\n\n"
            f"🔑 FrontRunner : {clean_val(front_runner_val)}\n\n"
            f"{format_aaii_line(aaii, clean_val)}\n\n"
            # fear_greed_status is NOT passed through clean_val: the tag's
            # trailing digits are its score (GREED13 = VIX ~13% under its
            # 50-day mean), not the spreadsheet artifact clean_val exists to
            # strip off FrontRunner's "BIL (T-Bill ETF)1". It arrives already
            # clean from /api/sheets (and from C2 on the fallback path).
            f"🎢 VIX: (Current | 3M) : {clean_val(vix_current)} | {clean_val(vix_3m)} | {fear_greed_status}\n"
            + (f"\n{rubber_band_line}\n" if rubber_band_line else "") +
            f"\n[Financial Dashboard History](https://docs.google.com/spreadsheets/d/1lA-_yjLMc3qDTt9sogSPQrCohNULIk5wwJYfb5wIHfc/edit?gid=0#gid=0)"
        )
        print("✓ Successfully fetched and parsed Google Sheet indicators")
        return output

    except Exception as e:
        print(f"WARNING: Failed to fetch Google Sheet indicators: {e}")
        return ""

_RB_EMOJI = {"green": "🟢", "amber": "🟡", "red": "🔴", "grey": "⚪"}


def fetch_rubber_band_line() -> str:
    """
    One line for the brief from the dashboard's /api/rubber-band: five coloured dots
    (dip-slow, dip-fast, evidence-age, rip, machines) + the plain-English verdict.
    Returns "" on ANY problem — the brief must never depend on this line.
    """
    try:
        r = requests.get(URLS['DASHBOARD_RUBBER_BAND'], timeout=10)
        r.raise_for_status()
        j = r.json()
        dials = j.get('dials') if isinstance(j, dict) else None
        verdict = j.get('verdict') if isinstance(j, dict) else None
        if not isinstance(dials, dict) or not isinstance(verdict, dict):
            return ""
        keys = ('slow', 'fast', 'age', 'rip', 'machines')
        if any(not isinstance(dials.get(k), dict) or dials[k].get('colour') not in _RB_EMOJI for k in keys):
            return ""
        dots = "".join(_RB_EMOJI[dials[k]['colour']] for k in keys)
        text = str(verdict.get('text') or '').strip()
        meta = j.get('_meta') or {}
        stale = ""
        if meta.get('stale'):
            age = meta.get('ageDays')
            stale = f" ⚠️ STALE ({age} days old)" if age is not None else " ⚠️ STALE"
        return f"🪢 Rubber band {dots}{stale} — {text} (as of {j.get('asOf')})"
    except Exception as e:
        print(f"WARNING: rubber band line skipped: {e}")
        return ""


def calculate_rsi(prices: Any, period: int = RSI_PERIOD) -> float:
    """
    Calculate Relative Strength Index (RSI) using Wilder's Smoothing.

    Implements the traditional two-phase approach:
    1. Seed: SMA of first `period` bars
    2. Wilder's smoothing: exponential smoothing for subsequent bars

    Formula: RSI = 100 - (100 / (1 + RS)) where RS = avg_up / avg_down

    Must have at least `period + 1` prices to compute one diff and seed.
    """
    prices_array = prices.values.astype(float)

    # Step 1: Compute price differences
    diffs = np.diff(prices_array)
    ups = np.where(diffs > 0, diffs, 0.0)
    downs = np.where(diffs < 0, np.abs(diffs), 0.0)

    # Step 2: Seed with SMA of first `period` periods
    avg_up = np.mean(ups[:period])
    avg_down = np.mean(downs[:period])

    # Step 3: Apply Wilder's smoothing for all subsequent bars
    for i in range(period, len(diffs)):
        avg_up = (avg_up * (period - 1) + ups[i]) / period
        avg_down = (avg_down * (period - 1) + downs[i]) / period

    # Step 4: Calculate RS and RSI
    # Edge case: if avg_down == 0, RSI = 100
    if avg_down == 0:
        return 100.0

    rs = avg_up / avg_down
    rsi = 100 - (100 / (1 + rs))

    return float(rsi)

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard Lambda fetchers
# These replicate the Next.js API route logic in Python so that AWS Lambda
# can serve the dashboard directly, replacing the Vercel/Next.js routes.
# ─────────────────────────────────────────────────────────────────────────────

_HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; financial-bot/1.0)'}


def _calc_pct(current: float, base: float) -> float:
    if not base or base == 0:
        return 0.0
    return ((current - base) / base) * 100


FRED_TIMEOUT_SECONDS = 8


def _fetch_fredgraph_csv(series_id: str, limit: int) -> list:
    """FRED's keyless chart-download host (fred.stlouisfed.org/graph/fredgraph.csv).
    Same data as the API, different host; on 2026-09-01 it answered in 0.3 s while the
    API host took 1-7 s and read-timed-out. Newest first, like the API call."""
    r = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}',
                     timeout=FRED_TIMEOUT_SECONDS, headers=_HEADERS)
    r.raise_for_status()
    rows = []
    for line in r.text.strip().split('\n')[1:]:
        parts = line.split(',')
        if len(parts) < 2 or parts[1].strip() in ('', '.'):
            continue
        try:
            rows.append({'date': parts[0].strip(), 'value': float(parts[1])})
        except ValueError:
            continue
    rows.reverse()
    return rows[:limit]


def _fetch_fred_series(series_id: str, api_key: str, limit: int = 35) -> list:
    """Newest-first observations. API host first; on any failure (timeout, 5xx,
    rate-limit) fall back to the keyless fredgraph.csv host."""
    url = (f'https://api.stlouisfed.org/fred/series/observations'
           f'?series_id={series_id}&api_key={api_key}'
           f'&file_type=json&sort_order=desc&limit={limit}')
    try:
        r = requests.get(url, timeout=FRED_TIMEOUT_SECONDS, headers=_HEADERS)
        r.raise_for_status()
        data = r.json()
        return [{'date': o['date'], 'value': float(o['value'])}
                for o in data.get('observations', []) if o['value'] != '.']
    except Exception as e:
        print(f'[FRED] {series_id} API failed ({e.__class__.__name__}); trying fredgraph.csv')
        return _fetch_fredgraph_csv(series_id, limit)


def _standardize_fred(data: list, multiplier: float = 1.0) -> Optional[Dict[str, Any]]:
    if not data or len(data) < 2:
        return None
    history = [{'date': d['date'], 'price': float(d['value']) * multiplier}
               for d in reversed(data)]
    current: float = history[-1]['price']
    prev: float = history[-2]['price']
    return {
        'current': current,
        'dailyChange': {'value': current - prev, 'pct': _calc_pct(current, prev)},
        'history': history,
        'lastDate': history[-1]['date'],
    }


def _is_stale(data: Optional[Dict[str, Any]]) -> bool:
    """True if the last data point is more than 1 calendar day old."""
    from datetime import datetime, timezone, timedelta
    if not data:
        return True
    last_date_str = data.get('lastDate') or (
        data['history'][-1]['date'] if data.get('history') else None)
    if not last_date_str:
        return True
    last_date = datetime.strptime(last_date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - last_date).days > 1


def _cross_rate_fred(usd_base: list, usd_target: list) -> Optional[Dict[str, Any]]:
    """Build a cross-rate series: target/base (e.g. INR per CAD = DEXINUS/DEXCAUS)."""
    if not usd_base or not usd_target:
        return None
    base_map = {d['date']: d['value'] for d in usd_base}
    history = []
    for t in usd_target:
        b = base_map.get(t['date'])
        if b and b != 0:
            history.append({'date': t['date'], 'price': round(t['value'] / b, 4)})
    if len(history) < 2:
        return None
    history.reverse()
    current = history[-1]['price']
    prev = history[-2]['price']
    return {
        'current': current,
        'dailyChange': {'value': round(current - prev, 4), 'pct': _calc_pct(current, prev)},
        'history': history,
        'lastDate': history[-1]['date'],
    }


def _spot_only(value: Optional[float]) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    return {'current': value, 'dailyChange': {'value': 0, 'pct': 0}, 'history': []}


def _fetch_erapi_rates() -> Optional[dict]:
    r = requests.get('https://open.er-api.com/v6/latest/USD', timeout=10, headers=_HEADERS)
    r.raise_for_status()
    data = r.json()
    return data.get('rates') if data.get('result') == 'success' else None


def _fetch_frankfurter_rates() -> Optional[dict]:
    """ECB reference rates (no BDT). Host moved from api.frankfurter.app (now a 301)."""
    r = requests.get('https://api.frankfurter.dev/v1/latest?base=USD', timeout=10, headers=_HEADERS)
    r.raise_for_status()
    return r.json().get('rates') or None


def _fetch_fawaz_rates() -> Optional[dict]:
    """fawazahmed0/currency-api on jsDelivr: keyless, ~200 currencies incl. BDT."""
    r = requests.get('https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/usd.min.json',
                     timeout=10, headers=_HEADERS)
    r.raise_for_status()
    usd = r.json().get('usd') or {}
    return {k.upper(): float(v) for k, v in usd.items()} or None


def _fetch_exchange_rates() -> Optional[dict]:
    """USD-base spot rates: ER-API -> Frankfurter -> Fawaz (same chain the dashboard's
    /api/market-extra uses). Replaces Finnhub's OANDA:* FX quotes, which 403 on the
    free tier."""
    for name, fn in (('ER-API', _fetch_erapi_rates), ('Frankfurter', _fetch_frankfurter_rates),
                     ('Fawaz', _fetch_fawaz_rates)):
        try:
            rates = fn()
            if rates and (rates.get('CAD') or rates.get('INR')):
                return rates
        except Exception as e:
            print(f'[ExchangeRate] {name} failed: {e}')
    return None


def _compute_dxy(rates: dict) -> Optional[float]:
    try:
        dxy = (50.14348112
               * rates['EUR'] ** 0.576
               * rates['JPY'] ** 0.136
               * rates['GBP'] ** 0.119
               * rates['CAD'] ** 0.091
               * rates['SEK'] ** 0.042
               * rates['CHF'] ** 0.036)
        return round(dxy * 100) / 100
    except (KeyError, TypeError):
        return None


def _fetch_yfinance(symbol: str, invert: bool = False, days: int = 1500) -> Optional[Dict[str, Any]]:
    """Fetch daily history from Yahoo Finance via yfinance. Top of every waterfall."""
    try:
        import yfinance as yf
        import os
        
        # In AWS Lambda, only /tmp is writable. yfinance needs to store tz and cookie cache
        # or else Yahoo Finance triggers instant rate-limiting for repeated cookie-less scrapes.
        cache_dir = '/tmp/yfinance'
        os.makedirs(cache_dir, exist_ok=True)
        yf.set_tz_cache_location(cache_dir)
        
        from datetime import datetime, timedelta
        start = (datetime.now() - timedelta(days=days + 60)).strftime('%Y-%m-%d')
        # We omit 'end' to ensure we get up to the latest available live/closed price (including today)
        # Raw closes (split-adjusted only), like Polygon/Nasdaq/the sheet. auto_adjust=True folds
        # dividends into old prices: SPY 3Y showed 86.75% instead of 80.10% (2026-10-10).
        hist = yf.Ticker(symbol).history(start=start, auto_adjust=False)
        if hist.empty or len(hist) < 2:
            return None
        import math
        rows = []
        for dt_idx, row in hist.iterrows():
            price = float(row['Close'])
            # keepna=False only drops a bar when EVERY column is NaN/0, so an evening bar with
            # a NaN close but a real volume got through and broke /api/spy (2026-10-09/10).
            if not math.isfinite(price):
                continue
            if invert and price != 0:
                price = round(1.0 / price, 6)
            rows.append({'date': str(dt_idx.date()), 'price': price})
        if len(rows) < 2:
            return None
        current = rows[-1]['price']
        prev = rows[-2]['price']
        return {
            'current': current,
            'dailyChange': {'value': round(current - prev, 6), 'pct': _calc_pct(current, prev)},
            'history': rows,
            'lastDate': rows[-1]['date'],
        }
    except Exception as e:
        print(f'[yfinance] {symbol}: {e}')
        return None


# Polygon's free tier allows 5 requests/min and the key is shared with the dashboard.
# One dashboard load = /api/spy (1) + /api/market-extra (4) = 5, so any second
# invocation inside the same minute (health-check retry, Vercel warm-up, a refresh)
# 429s -- CloudWatch 2026-09-01 showed 429 counts tracking invocation bursts 1:1.
# Three mitigations: results are cached in the warm container so a burst re-uses
# data instead of re-fetching; calls are staggered; the chain stops at the first
# 429 rather than burning the remaining calls (the next tier fills the gaps).
POLYGON_CACHE_TTL_SECONDS = 600
POLYGON_STAGGER_SECONDS = 1.0
_POLYGON_CACHE: Dict[str, Any] = {}   # (symbol, days) -> (monotonic_stamp, metric)


class PolygonRateLimited(Exception):
    """Polygon answered 429 -- the per-minute quota is spent for the whole key."""


def _fetch_polygon_aggs(symbol: str, api_key: str, days: int = 1500) -> Optional[Dict[str, Any]]:
    """Fetch daily aggregates from Polygon.io — returns standard data shape with history.
    Cached per (symbol, days) for POLYGON_CACHE_TTL_SECONDS while the container is warm."""
    if not api_key:
        return None
    import time
    cache_key = f'{symbol}|{days}'
    hit = _POLYGON_CACHE.get(cache_key)
    if hit and time.monotonic() - hit[0] < POLYGON_CACHE_TTL_SECONDS:
        return hit[1]
    from datetime import datetime, timedelta
    end = datetime.now().strftime('%Y-%m-%d')
    start = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    url = (f'https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{start}/{end}'
           f'?apiKey={api_key}&limit=50000&sort=asc&adjusted=true')  # 1000 + asc kept the OLDEST 1000: over ~4y it dropped the newest
    r = requests.get(url, timeout=20, headers=_HEADERS)
    if r.status_code == 429:
        raise PolygonRateLimited(f'Polygon 429 for {symbol}')
    r.raise_for_status()
    data = r.json()
    results = data.get('results', [])
    if len(results) < 2:
        return None
    from datetime import datetime as _dt, timezone as _tz
    rows = [{'date': _dt.fromtimestamp(res['t'] / 1000, _tz.utc).strftime('%Y-%m-%d'), 'price': res['c']}
            for res in results]
    current = rows[-1]['price']
    prev = rows[-2]['price']
    metric = {
        'current': current,
        'dailyChange': {'value': round(current - prev, 4), 'pct': _calc_pct(current, prev)},
        'history': rows,
        'lastDate': rows[-1]['date'],
    }
    _POLYGON_CACHE[cache_key] = (time.monotonic(), metric)
    return metric


def _fetch_finnhub_quote(symbol: str, api_key: str) -> Optional[Dict[str, Any]]:
    """Fetch current quote from Finnhub — spot-only, no history."""
    if not api_key:
        return None
    url = f'https://finnhub.io/api/v1/quote?symbol={symbol}&token={api_key}'
    r = requests.get(url, timeout=10, headers=_HEADERS)
    r.raise_for_status()
    data = r.json()
    current = data.get('c')
    prev = data.get('pc')
    if not current or current == 0:
        return None
    current = float(current)
    prev = float(prev) if prev else current
    # quote time -> its US session date (UTC-5 keeps 09:30-16:00 ET on the same date in EST and EDT)
    t = data.get('t')
    last_date = (datetime.fromtimestamp(int(t), timezone.utc) - timedelta(hours=5)).strftime('%Y-%m-%d') if t else None
    return {
        'current': current,
        'dailyChange': {'value': round(current - prev, 4), 'pct': _calc_pct(current, prev)},
        'history': [],
        'lastDate': last_date,
    }


def _fetch_gold_api() -> Optional[Dict[str, Any]]:
    """Live XAU/USD spot from gold-api.com (keyless; the dashboard's /api/fred uses it
    too). Spot-only, no history."""
    r = requests.get('https://api.gold-api.com/price/XAU', timeout=10, headers=_HEADERS)
    r.raise_for_status()
    price = r.json().get('price')
    return _spot_only(float(price)) if price else None


def _fetch_coinbase_spot() -> Optional[Dict[str, Any]]:
    """BTC-USD spot from Coinbase (keyless). Spot-only, no history."""
    r = requests.get('https://api.coinbase.com/v2/prices/BTC-USD/spot', timeout=10, headers=_HEADERS)
    r.raise_for_status()
    amount = (r.json().get('data') or {}).get('amount')
    return _spot_only(float(amount)) if amount else None


def _rows_to_metric(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """[{date, price}] oldest->newest -> the standard metric shape (needs >= 2 rows)."""
    if len(rows) < 2:
        return None
    current, prev = rows[-1]['price'], rows[-2]['price']
    return {
        'current': current,
        'dailyChange': {'value': round(current - prev, 6), 'pct': _calc_pct(current, prev)},
        'history': rows,
        'lastDate': rows[-1]['date'],
    }


# ── CNBC (keyless; live quote + 1Y daily bars; datacenter-reachable) ─────────
# The dashboard already trusts these endpoints for gold/copper/VIX (lib/sources.js
# cnbcQuotes / cnbcHistory). Symbols: '@GC.1' gold (COMEX front month), '@CL.1' WTI,
# 'CAD=' / 'INR=' USD FX spot, 'BTC.CB=' Bitcoin (Coinbase).
HISTORY_ROWS = 400  # what yfinance/Polygon return; keeps the Lambda payload the same size
CNBC_QUOTE_URL = 'https://quote.cnbc.com/quote-html-webservice/quote.htm?symbols={}&output=json'
CNBC_HISTORY_URL = 'https://ts-api.cnbc.com/harmony/app/charts/1Y.json?symbol={}'


def _fetch_cnbc_quotes(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """One batched call -> {symbol: {price, change, change_pct, as_of}}."""
    from urllib.parse import quote
    url = CNBC_QUOTE_URL.format('%7C'.join(quote(sym, safe='') for sym in symbols))
    r = requests.get(url, timeout=10, headers=_HEADERS)
    r.raise_for_status()
    raw = (r.json().get('QuickQuoteResult') or {}).get('QuickQuote')
    items = raw if isinstance(raw, list) else ([raw] if raw else [])
    out: Dict[str, Dict[str, Any]] = {}
    for it in items:
        try:
            price = float(it.get('last'))
        except (TypeError, ValueError):
            continue
        def _f(v: Any) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0
        last_time = it.get('last_time') or ''
        out[it.get('symbol')] = {'price': price, 'change': _f(it.get('change')),
                                 'change_pct': _f(it.get('change_pct')),
                                 'as_of': last_time[:10] if len(last_time) >= 10 else None}
    return out


def _fetch_cnbc_history(symbol: str) -> List[Dict[str, Any]]:
    """1Y daily closes, oldest -> newest."""
    from urllib.parse import quote
    r = requests.get(CNBC_HISTORY_URL.format(quote(symbol, safe='')), timeout=10, headers=_HEADERS)
    r.raise_for_status()
    bars = (r.json().get('barData') or {}).get('priceBars') or []
    rows = []
    for b in bars:
        tt = str(b.get('tradeTime') or '')
        try:
            price = float(b.get('close'))
        except (TypeError, ValueError):
            continue
        if len(tt) < 8:
            continue
        rows.append({'date': f'{tt[:4]}-{tt[4:6]}-{tt[6:8]}', 'price': price})
    # CNBC's 1Y feed carries several bars per day; keep the last close per date.
    by_date = {r['date']: r for r in rows}
    return [by_date[d] for d in sorted(by_date)][-HISTORY_ROWS:]


def _fetch_cnbc_metrics(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """{symbol: metric} — live quote merged onto the daily bars. A symbol with a
    quote but no bars is served spot-only; one with neither is omitted."""
    try:
        quotes = _fetch_cnbc_quotes(symbols)
    except Exception as e:
        print(f'[CNBC] quotes failed: {e}')
        quotes = {}
    out: Dict[str, Dict[str, Any]] = {}
    for sym in symbols:
        try:
            hist = _fetch_cnbc_history(sym)
        except Exception as e:
            print(f'[CNBC] history {sym} failed: {e}')
            hist = []
        q = quotes.get(sym)
        if q:
            if q['as_of'] and hist:  # merge the live print onto the bars (never a 1-point history)
                if hist[-1]['date'] == q['as_of']:
                    hist[-1] = {'date': q['as_of'], 'price': q['price']}
                elif hist[-1]['date'] < q['as_of']:
                    hist.append({'date': q['as_of'], 'price': q['price']})
            out[sym] = {'current': q['price'],
                        'dailyChange': {'value': q['change'], 'pct': q['change_pct']},
                        'history': hist, 'lastDate': hist[-1]['date'] if hist else q['as_of']}
        else:
            m = _rows_to_metric(hist)
            if m:
                out[sym] = m
    return out


def _fetch_frankfurter_series(symbols: List[str], days: int = 400) -> Dict[str, Dict[str, Any]]:
    """ECB daily USD-base rates with history (keyless; no BDT) -> {sym: metric}."""
    from datetime import datetime, timedelta
    start = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    url = f'https://api.frankfurter.dev/v1/{start}..?base=USD&symbols={",".join(symbols)}'
    r = requests.get(url, timeout=15, headers=_HEADERS)
    r.raise_for_status()
    by_date = r.json().get('rates') or {}
    out: Dict[str, Dict[str, Any]] = {}
    for sym in symbols:
        rows = [{'date': d, 'price': float(v[sym])} for d, v in sorted(by_date.items()) if v.get(sym) is not None]
        m = _rows_to_metric(rows[-HISTORY_ROWS:])
        if m:
            out[sym] = m
    return out


def _fetch_coinbase_candles() -> Optional[Dict[str, Any]]:
    """BTC-USD daily closes from Coinbase Exchange (keyless, ~300 days, newest first)."""
    from datetime import datetime, timezone
    r = requests.get('https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400',
                     timeout=10, headers=_HEADERS)
    r.raise_for_status()
    rows = []
    for c in r.json() or []:  # [time, low, high, open, close, volume]
        try:
            rows.append({'date': datetime.fromtimestamp(int(c[0]), timezone.utc).strftime('%Y-%m-%d'),
                         'price': float(c[4])})
        except (TypeError, ValueError, IndexError):
            continue
    rows.sort(key=lambda x: x['date'])
    return _rows_to_metric(rows[-HISTORY_ROWS:])


def _pct_cell(raw: Any) -> Optional[float]:
    """'81.19%' / '81.19' -> 81.19; anything else -> None."""
    try:
        return float(str(raw).replace('%', '').replace(',', '').strip())
    except (TypeError, ValueError):
        return None


def _nasdaq_rows(symbol: str, years: int = 4) -> List[Dict]:
    """Nasdaq.com daily closes (keyless) -> ascending [{'date','close'}]; [] on any failure."""
    try:
        to = datetime.now(timezone.utc).date()
        frm = to - timedelta(days=int(years * 365.25) + 14)
        url = (f'https://api.nasdaq.com/api/quote/{symbol}/historical?assetclass=etf'
               f'&fromdate={frm}&todate={to}&limit=9999')
        # 3 s, not 8: dead from AWS since 17 Dec 2026 (100 of 100 timed out), each /api/spy + brief paid 8 s.
        r = requests.get(url, timeout=3, headers={**_HEADERS, 'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
        r.raise_for_status()
        out = []
        for row in (((r.json() or {}).get('data') or {}).get('tradesTable') or {}).get('rows') or []:
            mm, dd, yy = str(row.get('date', '')).split('/') if row.get('date') else ('', '', '')
            close = _pct_cell(str(row.get('close', '')).replace('$', ''))
            if yy and close:
                out.append({'date': f'{yy}-{mm}-{dd}', 'close': close})
        return sorted(out, key=lambda x: x['date'])
    except Exception as e:  # noqa: BLE001
        print(f'[SPY] Nasdaq history failed: {e}')
        return []


def _return_3y_from_rows(rows: List[Dict], current: float, as_of: Optional[str] = None) -> Optional[float]:
    """3-year price return (same date 3 years back) from daily rows, or None when they span less.

    Polygon's free tier serves only ~2 years (~500 rows) however many days are asked
    for. The old `min(756, len(rows))` quietly turned that into a 2-YEAR return shown
    as "3Y Return" (2026-09-26: +34.8% on the dashboard vs the true ~+81%)."""
    # Base = last close on/before the same date 3 years earlier (Feb 29 -> Feb 28).
    # Owner's pick 2026-10-09 over "1095 days back" (which lands a day late after a leap year).
    if not rows:
        return None
    last = str(as_of or rows[-1].get('date', ''))[:10]  # as_of = the date `current` is for
    if len(last) != 10 or last[4] != '-':
        return None
    y, m, d = last.split('-')
    target = f"{int(y) - 3}-{m}-{'28' if (m, d) == ('02', '29') else d}"
    if not str(rows[0].get('date', ''))[:10] <= target:
        return None
    base = None
    for r in rows:
        if str(r.get('date', ''))[:10] <= target:
            base = r.get('close')
        else:
            break
    return _calc_pct(current, base) if base else None


def _daily_move_3y(tries: int = 1, timeout: int = 5) -> Optional[float]:
    """SPY_DAILY_MOVE row 11 "3 YR Return" (n8n). Uses the same-date-3-years-back rule."""
    try:
        rows = list(csv.reader(StringIO(_get_sheet_csv(URLS['SPY_DAILY_MOVE'], tries=tries, timeout=timeout))))
        ok = len(rows) > 10 and len(rows[10]) > 1 and '3' in rows[10][0]  # the "3 YR Return" row
        return _pct_cell(rows[10][1]) if ok else None
    except Exception as e:  # noqa: BLE001
        print(f'[SPY] sheet 3y return (daily move) failed: {e}')
        return None


def _sheet_return_3y() -> tuple:
    """A Google Sheet's own 3-year return, for when the price history is too short: (value, from).
    SPY_DAILY_MOVE first: it counts from the same date 3 years back, the owner's pick
    (2026-10-09); SPY_INDICATORS uses the same rule since 2026-10-10 (formula in AGENTS.md).
    SPY_DAILY_MOVE B11 is the S&P 500 INDEX's 3Y, not SPY's: `from` says which, so the brief
    never prints it under SPY's name (27 Dec 2026).
    One quick try per sheet (inside API Gateway's 30 s budget); (None, None) if both fail."""
    v = _daily_move_3y()
    if v is not None:
        return v, 'S&P 500 index'
    try:
        for line in _get_sheet_csv(URLS['SPY_INDICATORS'], tries=1, timeout=5).strip().split('\n'):
            parts = line.split(',')
            if len(parts) >= 2 and parts[0].strip() == 'Three-Year Return':
                val = _pct_cell(parts[1])
                if val is not None:
                    return val, 'SPY sheet'
    except Exception as e:  # noqa: BLE001
        print(f'[SPY] sheet 3y return (indicators) failed: {e}')
    return None, None


def fetch_spy_with_fallback(fred_api_key: Optional[str] = None,
                            polygon_api_key: Optional[str] = None,
                            finnhub_api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Fetch SPY stats with waterfall fallback.
    Returns JSON matching the Next.js /api/spy response shape.

    Layer 0: Polygon (full history → compute all indicators)
    Layer 1b: Nasdaq daily closes (keyless)
    Layer 2: Google Sheets pre-calculated indicators (last resort: the sheet's own RSI method)
    Layer 3: FRED SP500 series
    """
    if pd is None:
        logging.warning("pandas not available, returning placeholder SPY data")
        return {'current': 0, 'error': 'pandas dependency not available'}

    indicators = None
    rows: List[Dict] = []
    data_source = 'unknown'
    return3y_from = None  # 'bars' | 'SPY sheet' | 'S&P 500 index': where the 3Y came from

    # Layer 0: yfinance — full history, highest priority
    try:
        yf_spy = _fetch_yfinance('SPY', days=1500)
        if yf_spy and len(yf_spy['history']) >= 200:
            rows = [{'date': h['date'], 'close': h['price']} for h in yf_spy['history']]
            data_source = 'yfinance'
            print(f'[SPY] Layer 0 (yfinance) loaded {len(rows)} rows')
    except Exception as e:
        print(f'[SPY] Layer 0 (yfinance) failed: {e}')

    # Layer 1: Polygon — full history
    if not rows and polygon_api_key:
        try:
            poly = _fetch_polygon_aggs('SPY', polygon_api_key, days=1500)
            if poly and len(poly['history']) >= 200:
                rows = [{'date': h['date'], 'close': h['price']} for h in poly['history']]
                data_source = 'Polygon'
                print(f'[SPY] Layer 1 (Polygon) loaded {len(rows)} rows')
        except Exception as e:
            print(f'[SPY] Layer 1 (Polygon) failed: {e}')

    # Layer 1b: Nasdaq daily closes (keyless, ~4y) — computes RSI/MA/3Y from real bars, so the
    # sheet's pre-computed values (its 9d RSI read 63 vs 57 on 2026-10-09) are a last resort.
    if not rows:
        nq = _nasdaq_rows('SPY')
        if len(nq) >= 200:
            rows = nq
            data_source = 'Nasdaq'
            print(f'[SPY] Layer 1b (Nasdaq) loaded {len(rows)} rows')

    # Layer 2: Google Sheets (skip if yfinance, Polygon or Nasdaq already gave us rows)
    if not rows:
        try:
            r = requests.get(URLS['SPY_INDICATORS'], timeout=15, headers=_HEADERS)
            text = r.text
            if text and len(text.strip()) >= 50:
                parsed: Dict[str, float] = {}
                for line in text.strip().split('\n'):
                    parts = line.split(',')
                    if len(parts) >= 2:
                        # _pct_cell, not float(): "Three-Year Return,79.17%" made float() fail,
                        # so the 3Y silently came from the daily-move sheet (80.17%, a different anchor).
                        v = _pct_cell(parts[1])
                        if v is not None:
                            parsed[parts[0].strip()] = v
                required = ['200d MA SPY', '9d RSI SPY', 'SPY 52 week high', 'Current SPY']
                if all(k in parsed for k in required):
                    # same-date rule (daily-move sheet) first, the indicators' own value second
                    return3y_val = _daily_move_3y(tries=2, timeout=10)
                    return3y_from = 'S&P 500 index'
                    if return3y_val is None:
                        return3y_val = parsed.get('Three-Year Return')
                        return3y_from = 'SPY sheet'
                    indicators = {
                        'ma200': parsed['200d MA SPY'],
                        'rsi': parsed['9d RSI SPY'],
                        'week52High': parsed['SPY 52 week high'],
                        'current': parsed['Current SPY'],
                        'return3y': return3y_val,
                    }
                    data_source = 'Google Sheet'
                    print(f'[SPY] Layer 1 loaded: current={indicators["current"]}, MA200={indicators["ma200"]}, 3yr={return3y_val}')
        except Exception as e:
            print(f'[SPY] Layer 1 (Google Sheet) failed: {e}')

    # Layer 2: FRED SP500
    if not indicators and not rows and fred_api_key:
        try:
            url = (f'https://api.stlouisfed.org/fred/series/observations'
                   f'?series_id=SP500&api_key={fred_api_key}'
                   f'&file_type=json&observation_start=2010-01-01&limit=5000&sort_order=asc')
            r = requests.get(url, timeout=20, headers=_HEADERS)
            fred_rows = [{'date': o['date'], 'close': float(o['value'])}
                         for o in r.json().get('observations', []) if o['value'] != '.']
            if len(fred_rows) >= 10:
                rows = fred_rows
                data_source = 'FRED S&P 500 Index'
                print(f'[SPY] Layer 2 (FRED) loaded {len(rows)} rows')
        except Exception as e:
            print(f'[SPY] Layer 2 (FRED SP500) failed: {e}')

    # Drop any bar without a real close, whichever tier gave it: one NaN poisons the rolling
    # MA50/MA200 and round() raised "cannot convert float NaN to integer" (CloudWatch 2026-10-09/10).
    import math
    rows = [r for r in rows if isinstance(r.get('close'), (int, float)) and math.isfinite(r['close'])]

    if not indicators and len(rows) < 10:
        raise ValueError('Insufficient SPY data — all sources failed')

    chart_history = []

    if indicators:
        current: float = indicators['current'] or 0.0
        ma200: float = indicators['ma200'] or 0.0
        week52High: float = indicators['week52High'] or 0.0
        rsi: float = indicators['rsi'] or 0.0
        return3y = indicators.get('return3y')
        ma200_pct = _calc_pct(current, ma200)
        high52w_pct = _calc_pct(current, week52High)
        daily_change = None  # the sheet has no previous close: unknown, never a fake flat day

        # Fetch chart history from FRED for the SPY chart component
        if fred_api_key:
            try:
                url = (f'https://api.stlouisfed.org/fred/series/observations'
                       f'?series_id=SP500&api_key={fred_api_key}'
                       f'&file_type=json&observation_start=2010-01-01&limit=5000&sort_order=asc')
                r = requests.get(url, timeout=30, headers=_HEADERS)
                fred_rows = [{'date': o['date'], 'close': float(o['value'])}
                             for o in r.json().get('observations', []) if o['value'] != '.']
                if len(fred_rows) >= 200:
                    closes = pd.Series([row['close'] for row in fred_rows])
                    ma200_arr = closes.rolling(200).mean()
                    ma50_arr = closes.rolling(50).mean()
                    for i in range(199, len(fred_rows)):
                        chart_history.append({
                            'date': fred_rows[i]['date'],
                            'price': fred_rows[i]['close'],
                            'ma50': round(float(ma50_arr.iloc[i]) * 100) / 100,
                            'ma200': round(float(ma200_arr.iloc[i]) * 100) / 100,
                        })
            except Exception as e:
                print(f'[SPY] Chart history fetch failed: {e}')
    else:
        current = rows[-1]['close']
        prev_close = rows[-2]['close']
        
        # Override with Finnhub spot price to guarantee live data if Polygon metrics are stale
        # Finnhub 'c' (current) / 'pc' (previous close)
        spot_date = None
        # FRED rows are S&P 500 index points (~6,500): a SPY spot (~680) on them read
        # "-89% vs 200-day" (audit 1 Nov 2026), so they stay one scale, spot-free.
        if finnhub_api_key and not data_source.startswith('FRED'):
            try:
                fh = _fetch_finnhub_quote('SPY', finnhub_api_key)
                if fh and fh.get('current') and fh['current'] > 0:
                    current = fh['current']
                    # Ensure prev_close correctly targets the actual previous close depending on date staleness
                    # Finnhub handles "previous close" identically in `fh['dailyChange']['value']` via pc reference.
                    # so we calculate backwards from the dailyChange.value!
                    prev_close = current - fh['dailyChange']['value']
                    spot_date = fh.get('lastDate')
                    data_source += " + Finnhub Spot"
            except Exception:
                pass

        # The spot's session counts as a bar: Polygon's free bars end yesterday, and an RSI
        # without today's price was yesterday's (57.26 for Oct 8 vs 63.14 for Oct 9, 2026-10-09).
        # Only onto bars that reach the session before the spot: a spot days ahead skipped the
        # missing sessions (red team 28 Nov; dashboard spyTiers.js reach rule). NYSE holidays =
        # federal ones minus Columbus + Veterans Day (NYSE open) plus Good Friday (red team 29 Nov).
        from pandas.tseries.holiday import AbstractHolidayCalendar, USFederalHolidayCalendar, GoodFriday
        nyse = AbstractHolidayCalendar(rules=[r for r in USFederalHolidayCalendar.rules
                                              if r.name not in ('Columbus Day', 'Veterans Day')] + [GoodFriday])
        reach = spot_date and rows[-1]['date'] >= (pd.Timestamp(spot_date) - pd.offsets.CustomBusinessDay(
            calendar=nyse)).strftime('%Y-%m-%d')
        if spot_date and spot_date > rows[-1]['date'] and reach:
            rows = rows + [{'date': spot_date, 'close': current}]
        elif spot_date and spot_date == rows[-1]['date']:
            rows = rows[:-1] + [{'date': spot_date, 'close': current}]

        daily_change = {'value': current - prev_close, 'pct': _calc_pct(current, prev_close)}

        closes = pd.Series([row['close'] for row in rows])
        ma200 = float(closes.tail(200).mean()) if len(rows) >= 200 else float(closes.mean())
        ma200_pct = _calc_pct(current, ma200)

        week52High = float(closes.tail(252).max())
        high52w_pct = _calc_pct(current, week52High)

        rsi = float(calculate_rsi(closes, period=9))

        as_of = spot_date or rows[-1]['date']
        return3y = _return_3y_from_rows(rows, current, as_of)
        if return3y is None:  # Polygon free = ~2y of bars: take the 3Y base from Nasdaq's
            return3y = _return_3y_from_rows(_nasdaq_rows('SPY'), current, as_of)
        return3y_from = 'S&P 500 index' if data_source.startswith('FRED') else 'bars'
        if return3y is None:
            return3y, return3y_from = _sheet_return_3y()

        ma200_arr = closes.rolling(200).mean()
        ma50_arr = closes.rolling(50).mean()
        for i in range(199, len(rows)):
            chart_history.append({
                'date': rows[i]['date'],
                'price': rows[i]['close'],
                'ma50': round(float(ma50_arr.iloc[i]) * 100) / 100,
                'ma200': round(float(ma200_arr.iloc[i]) * 100) / 100,
            })

    return {
        'current': current,
        'dailyChange': daily_change,
        'ma200': {'value': ma200, 'pct': ma200_pct},
        'week52High': {'value': week52High, 'pct': high52w_pct},
        'rsi': rsi,
        'return3y': return3y,
        'chartHistory': chart_history,
        '_meta': {'source': data_source, 'hasErrors': False, 'messages': [f'Loaded from {data_source}'],
                  'return3yFrom': return3y_from if return3y is not None else None},
    }


def _get_sheet_csv(url: str, tries: int = 2, timeout: float = 8.0) -> str:
    """GET a Google Sheets CSV export with one retry. The export endpoint stalls for
    >10 s a few times a day (2026-09-09: one read timeout at the exact second the
    health check sampled /api/spy-daily-move paged the dashboard onto Finnhub).
    Two 8 s tries + a 1 s pause stay well inside API Gateway's 30 s cap."""
    last: Optional[Exception] = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers=_HEADERS)
            r.raise_for_status()
            return r.text
        except Exception as e:      # noqa: BLE001 — timeout / 5xx / reset: retry once
            last = e
            if i < tries - 1:
                time.sleep(1)
    assert last is not None
    raise last


def fetch_spy_daily_move() -> Dict[str, Any]:
    """
    Fetch the SPY daily move percentage from Google Sheets cell B12.
    Returns JSON matching the Next.js /api/spy-daily-move response shape.
    """
    try:
        rows = list(csv.reader(StringIO(_get_sheet_csv(URLS['SPY_DAILY_MOVE']))))
        value = rows[11][1].strip() if len(rows) > 11 and len(rows[11]) > 1 else None
        print(f'[spy-daily-move] B12 value: {value}')
        return {'value': value, 'source': 'Google Sheets'}
    except Exception as e:
        print(f'[spy-daily-move] Error: {e}')
        return {'value': None, 'source': 'Failed', 'error': str(e)}


# API Gateway HTTP APIs hard-cap every integration at 30 s and answer 503 past it;
# the dashboard then silently falls back to direct sources. Leave headroom for the
# gateway hop and JSON serialisation.
MARKET_EXTRA_DEADLINE_SECONDS = 22.0


def fetch_market_extra(fred_api_key: str,
                       polygon_api_key: Optional[str] = None,
                       finnhub_api_key: Optional[str] = None,
                       deadline_seconds: float = MARKET_EXTRA_DEADLINE_SECONDS) -> Dict[str, Any]:
    """
    Fetch FX rates, commodities, rates, and real-estate data.
    Returns JSON matching the Next.js /api/market-extra response shape.

    Layer 1: yfinance (everything it covers, with history)
    Layer 2: Polygon (FX with history, BTC, Gold)
    Layer 3: CNBC (keyless; live quote + 1Y daily bars for gold, WTI, USD/CAD, USD/INR,
             BTC). Added 2026-09-01 because yfinance is Yahoo-rate-limited for hours at a
             time and Polygon 429s on the free tier, leaving only spot-only fallbacks.
    Layer 4: FRED (FX, Oil, rates, real-estate, all with history; API host with a
             keyless fredgraph.csv fallback per series)
             + Frankfurter time-series (FX with history) + Coinbase candles (BTC history)
    Layer 5: spot last resorts: Finnhub BINANCE:BTCUSDT (its OANDA:* forex/commodity
             symbols are paid-tier, 403 forever, not requested), USD spot chain
             (ER-API -> Frankfurter -> Fawaz; BDT, DXY), gold-api.com (Gold), Coinbase (BTC).
             (Stooq, the old last resort, now sits behind a JS proof-of-work challenge.)

    The six provider chains are independent, so they run CONCURRENTLY and the whole
    fetch is bounded by `deadline_seconds`; a chain still running at the deadline is
    skipped (its metrics resolve from the next source in the waterfall) and noted in
    `_meta.messages`. WHY: run strictly one after another, the ~25 upstream calls
    (each with a 10-20 s timeout) averaged 10 s and exceeded 30 s on ~6% of Lambda
    invocations (max 59 s). API Gateway HTTP APIs cut the integration at 30 s with a
    503, so on any slow-upstream day the dashboard quietly served from its fallbacks
    while every check stayed green (health check `lambda_primary_path`, 2026-09-01).
    Calls WITHIN a chain stay sequential: those pauses are per-provider rate-limit
    etiquette (FRED 429s, Polygon's 5/min free tier).
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

    if not fred_api_key:
        raise ValueError('FRED_API_KEY not configured')

    late_messages: List[str] = []  # surfaced in _meta.messages (deadline skips, Polygon 429)

    # 1. FRED -- 3 series in flight at a time (was strictly serial: 9 x up to 15 s
    #    blew the deadline on a slow-FRED hour and took 10Y/2Y/mortgage, which only
    #    FRED serves, down with it). Each series also falls back to fredgraph.csv.
    #    (GOLDPMGBD228NLBM used to be here; FRED discontinued the LBMA gold fix.)
    def fred_chain() -> List[Any]:
        fred_spec = [
            ('MORTGAGE30US', 30),    # 0 - 30Y mortgage rate
            ('CUUR0000SEHA', 30),    # 1 - shelter/rent CPI
            ('MSPUS', 5),            # 2 - median home price
            ('DCOILWTICO', 35),      # 3 - WTI crude oil
            ('DGS10', 35),           # 4 - 10Y treasury yield
            ('DGS2', 35),            # 5 - 2Y treasury yield
            ('DEXCAUS', 35),         # 6 - USD/CAD
            ('DEXINUS', 35),         # 7 - USD/INR
            ('ATNHPIUS39300Q', 35),  # 8 - All-Trans House Price Index
        ]

        def one(spec: Any) -> list:
            series_id, limit = spec
            try:
                return _fetch_fred_series(series_id, fred_api_key, limit)
            except Exception as e:
                print(f'[FRED] {series_id} failed: {e}')
                return []

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix='fred') as fred_pool:
            return list(fred_pool.map(one, fred_spec))

    # 2. ExchangeRate-API (free, no key) for BDT pairs and DXY
    def er_chain() -> Optional[dict]:
        try:
            return _fetch_exchange_rates()
        except Exception as e:
            print(f'[ExchangeRate] failed: {e}')
            return None

    # 3. yfinance -- highest priority for everything it covers
    def yf_chain() -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        for sym, var_name, invert in [
            ('USDCAD=X', 'usdcad', False),
            ('USDINR=X', 'usdinr', False),
            ('BTC-USD',  'btc',    False),
            ('GC=F',     'gold',   False),
            ('CL=F',     'oil',    False),
        ]:
            try:
                result = _fetch_yfinance(sym, invert=invert, days=400)
                if result and result.get('current'):
                    out[var_name] = result
                    print(f'[yfinance] {sym}: {result["current"]}')
            except Exception as e:
                print(f'[yfinance] {sym} failed: {e}')
            time.sleep(0.1)
        return out

    # 4. Polygon -- FX with history, BTC, Gold (staggered; cached; stops at the first 429)
    def poly_chain() -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        if not polygon_api_key:
            return out
        symbols = [('C:USDCAD', 'usdcad'), ('C:USDINR', 'usdinr'), ('X:BTCUSD', 'btc'), ('C:XAUUSD', 'gold')]
        for i, (sym, var_name) in enumerate(symbols):
            if i:
                time.sleep(POLYGON_STAGGER_SECONDS)
            try:
                result = _fetch_polygon_aggs(sym, polygon_api_key, days=400)
                if result and result.get('current'):
                    out[var_name] = result
                    print(f'[Polygon] {sym}: {result["current"]}')
            except PolygonRateLimited as e:
                skipped = [s_ for s_, _ in symbols[i:]]
                print(f'[Polygon] {e} -- quota spent, skipping {", ".join(skipped)}')
                late_messages.append(f'Polygon 429: skipped {", ".join(skipped)}')
                break
            except Exception as e:
                print(f'[Polygon] {sym} failed: {e}')
        return out

    # 5. Finnhub -- BTC spot only (see docstring: OANDA:* symbols are paid-tier)
    def fh_chain() -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        if not finnhub_api_key:
            return out
        try:
            result = _fetch_finnhub_quote('BINANCE:BTCUSDT', finnhub_api_key)
            if result and result.get('current'):
                out['btc'] = result
                print(f'[Finnhub] BINANCE:BTCUSDT: {result["current"]}')
        except Exception as e:
            print(f'[Finnhub] BINANCE:BTCUSDT failed: {e}')
        return out

    # 6. CNBC -- live quote + daily history, one batched quote call + one history call each
    CNBC_SYMBOLS = {'gold': '@GC.1', 'oil': '@CL.1', 'usdcad': 'CAD=', 'usdinr': 'INR=', 'btc': 'BTC.CB='}

    def cnbc_chain() -> Dict[str, Dict]:
        try:
            got = _fetch_cnbc_metrics(list(CNBC_SYMBOLS.values()))
        except Exception as e:
            print(f'[CNBC] failed: {e}')
            return {}
        out = {name: got[sym] for name, sym in CNBC_SYMBOLS.items() if got.get(sym, {}).get('current')}
        for name in out:
            print(f'[CNBC] {CNBC_SYMBOLS[name]}: {out[name]["current"]}')
        return out

    # 7. Frankfurter time-series -- FX history when yfinance/Polygon/CNBC/FRED all miss
    def frankfurter_chain() -> Dict[str, Dict]:
        try:
            return _fetch_frankfurter_series(['CAD', 'INR'])
        except Exception as e:
            print(f'[Frankfurter] series failed: {e}')
            return {}

    # 8. Keyless last resorts
    def gold_api_chain() -> Optional[Dict]:
        try:
            return _fetch_gold_api()
        except Exception as e:
            print(f'[gold-api] failed: {e}')
            return None

    def coinbase_chain() -> Dict[str, Optional[Dict]]:
        out: Dict[str, Optional[Dict]] = {'candles': None, 'spot': None}
        try:
            out['candles'] = _fetch_coinbase_candles()
        except Exception as e:
            print(f'[Coinbase] candles failed: {e}')
        if not out['candles']:
            try:
                out['spot'] = _fetch_coinbase_spot()
            except Exception as e:
                print(f'[Coinbase] spot failed: {e}')
        return out

    chains = {'FRED': fred_chain, 'ER-API': er_chain, 'yfinance': yf_chain,
              'Polygon': poly_chain, 'Finnhub': fh_chain, 'CNBC': cnbc_chain,
              'Frankfurter': frankfurter_chain, 'gold-api': gold_api_chain, 'Coinbase': coinbase_chain}
    results: Dict[str, Any] = {'FRED': [], 'ER-API': None, 'yfinance': {}, 'Polygon': {}, 'Finnhub': {},
                               'CNBC': {}, 'Frankfurter': {}, 'gold-api': None, 'Coinbase': {}}
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=len(chains), thread_name_prefix='market-extra')
    futures = {name: pool.submit(fn) for name, fn in chains.items()}
    for name, fut in futures.items():
        remaining = max(0.0, deadline_seconds - (time.monotonic() - started))
        try:
            results[name] = fut.result(timeout=remaining)
        except FutureTimeout:
            print(f'[market-extra] {name} still running at the {deadline_seconds:.0f}s '
                  f'deadline -- skipped, resolving from the next source')
            late_messages.append(f'{name} skipped: deadline {deadline_seconds:.0f}s')
        except Exception as e:
            print(f'[market-extra] {name} chain failed: {e}')
    # Don't block on stragglers; they finish (or hit their own HTTP timeout) in the
    # background and are simply discarded.
    pool.shutdown(wait=False, cancel_futures=True)

    fred_raw: List[Any] = list(results['FRED'] or [])
    while len(fred_raw) < 9:
        fred_raw.append([])
    mortgage_data = fred_raw[0]
    rent_data     = fred_raw[1]
    home_data     = fred_raw[2]
    oil_data      = fred_raw[3]
    tnx_data      = fred_raw[4]
    t2y_data      = fred_raw[5]
    cad_data      = fred_raw[6]
    inr_data      = fred_raw[7]
    atnhpi_data   = fred_raw[8]

    er_rates: Optional[dict] = results['ER-API']

    _yf = results['yfinance'] or {}
    yf_usdcad: Optional[Dict] = _yf.get('usdcad')
    yf_usdinr: Optional[Dict] = _yf.get('usdinr')
    yf_btc: Optional[Dict] = _yf.get('btc')
    yf_gold: Optional[Dict] = _yf.get('gold')
    yf_oil: Optional[Dict] = _yf.get('oil')

    _poly = results['Polygon'] or {}
    poly_usdcad: Optional[Dict] = _poly.get('usdcad')
    poly_usdinr: Optional[Dict] = _poly.get('usdinr')
    poly_btc: Optional[Dict] = _poly.get('btc')
    poly_gold: Optional[Dict] = _poly.get('gold')

    fh_btc: Optional[Dict] = (results['Finnhub'] or {}).get('btc')

    _cnbc = results['CNBC'] or {}
    cnbc_usdcad: Optional[Dict] = _cnbc.get('usdcad')
    cnbc_usdinr: Optional[Dict] = _cnbc.get('usdinr')
    cnbc_gold: Optional[Dict] = _cnbc.get('gold')
    cnbc_oil: Optional[Dict] = _cnbc.get('oil')
    cnbc_btc: Optional[Dict] = _cnbc.get('btc')

    _fx_series = results['Frankfurter'] or {}
    fr_usdcad: Optional[Dict] = _fx_series.get('CAD')
    fr_usdinr: Optional[Dict] = _fx_series.get('INR')

    gold_spot: Optional[Dict] = results['gold-api']
    _cb = results['Coinbase'] or {}
    btc_candles: Optional[Dict] = _cb.get('candles')
    btc_coinbase: Optional[Dict] = _cb.get('spot')

    # 7. Compute spot-only values from ER-API
    bdt_rate = er_rates.get('BDT') if er_rates else None
    inr_rate = er_rates.get('INR') if er_rates else None
    cad_rate = er_rates.get('CAD') if er_rates else None
    dxy_value = _compute_dxy(er_rates) if er_rates else None

    usdbdt_primary = _spot_only(bdt_rate)
    inrbdt_primary = _spot_only(bdt_rate / inr_rate) if (bdt_rate and inr_rate) else None
    cadbdt_primary = _spot_only(bdt_rate / cad_rate) if (bdt_rate and cad_rate) else None
    dxy_primary = _spot_only(dxy_value)

    # 8. Standardize FRED series
    usdcad_fred = _standardize_fred(cad_data)
    usdinr_fred = _standardize_fred(inr_data)
    cadinr_fred = _cross_rate_fred(cad_data, inr_data)
    cl_fred = _standardize_fred(oil_data)
    tnx_fred = _standardize_fred(tnx_data)
    t2y_fred = _standardize_fred(t2y_data)
    mort_std = _standardize_fred(mortgage_data)
    rent_std = _standardize_fred(rent_data, multiplier=4.41)
    atnhpi_std = _standardize_fred(atnhpi_data)

    # 9. Build final values: yfinance → Polygon → Finnhub → FRED/ER-API → keyless spot
    source_log: Dict[str, str] = {}

    def _resolve(key: str, *candidates: Optional[Dict]) -> Optional[Dict]:
        """Pick first non-None candidate, log the source."""
        labels = {
            id(yf_usdcad): 'yfinance', id(yf_usdinr): 'yfinance',
            id(yf_btc): 'yfinance', id(yf_gold): 'yfinance', id(yf_oil): 'yfinance',
            id(poly_usdcad): 'Polygon', id(poly_usdinr): 'Polygon',
            id(poly_btc): 'Polygon', id(poly_gold): 'Polygon',
            id(fh_btc): 'Finnhub',
            id(cnbc_usdcad): 'CNBC', id(cnbc_usdinr): 'CNBC', id(cnbc_gold): 'CNBC',
            id(cnbc_oil): 'CNBC', id(cnbc_btc): 'CNBC',
            id(usdcad_fred): 'FRED', id(usdinr_fred): 'FRED',
            id(cl_fred): 'FRED', id(tnx_fred): 'FRED', id(t2y_fred): 'FRED',
            id(fr_usdcad): 'Frankfurter', id(fr_usdinr): 'Frankfurter',
            id(gold_spot): 'gold-api', id(btc_candles): 'Coinbase', id(btc_coinbase): 'Coinbase',
        }
        # The newest-dated print wins; ties (and undated spots, which rank after any dated
        # one) keep the waterfall order. 1 Nov 2026: Polygon's Oct 31 BTC bar outranked
        # CNBC's live Nov 1 quote. FX/gold/oil trade ~24/5, so their weekend-dated print
        # (CNBC dates Friday's settle Saturday) ranks as Friday's; BTC trades 24/7.
        def rank(c: Dict) -> str:
            d = c.get('lastDate') or ''
            if d and key != 'btc':
                day = datetime.strptime(d, '%Y-%m-%d')
                if day.weekday() >= 5:
                    d = (day - timedelta(days=day.weekday() - 4)).strftime('%Y-%m-%d')
            return d

        live = [c for c in candidates if c and c.get('current') is not None]
        newest = max((rank(c) for c in live), default='')
        for c in live:
            if rank(c) == newest:
                source_log[key] = labels.get(id(c), 'ER-API')
                return c
        source_log[key] = 'null'
        return None

    # USD/CAD: yfinance → Polygon → CNBC → FRED (stale-check) → Frankfurter series → spot chain
    usdcad = _resolve('usdcad', yf_usdcad, poly_usdcad, cnbc_usdcad)
    if usdcad is None:
        if usdcad_fred and not _is_stale(usdcad_fred):
            usdcad = usdcad_fred
            source_log['usdcad'] = 'FRED'
        elif fr_usdcad and fr_usdcad.get('current'):
            usdcad = fr_usdcad
            source_log['usdcad'] = 'Frankfurter'
        elif cad_rate:
            usdcad = _spot_only(cad_rate)
            source_log['usdcad'] = 'ER-API'

    # USD/INR: yfinance → Polygon → CNBC → FRED (stale-check) → Frankfurter series → spot chain
    usdinr = _resolve('usdinr', yf_usdinr, poly_usdinr, cnbc_usdinr)
    if usdinr is None:
        if usdinr_fred and not _is_stale(usdinr_fred):
            usdinr = usdinr_fred
            source_log['usdinr'] = 'FRED'
        elif fr_usdinr and fr_usdinr.get('current'):
            usdinr = fr_usdinr
            source_log['usdinr'] = 'Frankfurter'
        elif inr_rate:
            usdinr = _spot_only(inr_rate)
            source_log['usdinr'] = 'ER-API'

    # BDT pairs — only ER-API has BDT
    if usdbdt_primary and usdbdt_primary.get('current') is not None:
        usdbdt = usdbdt_primary
        source_log['usdbdt'] = 'ER-API'
    else:
        usdbdt = None
        source_log['usdbdt'] = 'null'

    if inrbdt_primary and inrbdt_primary.get('current') is not None:
        inrbdt = inrbdt_primary
        source_log['inrbdt'] = 'ER-API'
    else:
        inrbdt = None
        source_log['inrbdt'] = 'null'

    if cadbdt_primary and cadbdt_primary.get('current') is not None:
        cadbdt = cadbdt_primary
        source_log['cadbdt'] = 'ER-API'
    else:
        cadbdt = None
        source_log['cadbdt'] = 'null'

    if dxy_primary and dxy_primary.get('current') is not None:
        dxy = dxy_primary
        source_log['dxy'] = 'ER-API'
    else:
        dxy = None
        source_log['dxy'] = 'null'

    # CAD/INR: FRED cross-rate → computed from live USD pairs
    cadinr: Optional[Dict] = None
    if cadinr_fred and cadinr_fred.get('current') is not None and not _is_stale(cadinr_fred):
        cadinr = cadinr_fred
        source_log['cadinr'] = 'FRED'
    elif usdcad and usdinr and usdcad.get('current') and usdinr.get('current'):
        cadinr = _spot_only(usdinr['current'] / usdcad['current'])
        source_log['cadinr'] = 'computed'
    else:
        source_log['cadinr'] = 'null'

    # Oil: yfinance (WTI CL=F) → CNBC @CL.1 (live, with history) → FRED DCOILWTICO
    cl = _resolve('cl', yf_oil, cnbc_oil, cl_fred)

    # BTC: yfinance → Polygon → CNBC → Coinbase candles → Finnhub spot → Coinbase spot
    btc = _resolve('btc', yf_btc, poly_btc, cnbc_btc, btc_candles, fh_btc, btc_coinbase)

    # Gold: yfinance → Polygon → CNBC @GC.1 → gold-api spot
    gold = _resolve('gold', yf_gold, poly_gold, cnbc_gold, gold_spot)

    tnx = _resolve('tnx', tnx_fred)
    t2y = _resolve('t2y', t2y_fred)

    # 7. Compute mortgage payment (principal × 80% LTV, 30-year fixed)
    mort_payment: Optional[Dict] = None
    if home_data and mortgage_data:
        try:
            principal = home_data[0]['value'] * 0.80
            hist = []
            for m in reversed(mortgage_data):
                r_monthly = (m['value'] / 100) / 12
                pmt = ((principal * r_monthly * (1 + r_monthly) ** 360)
                       / ((1 + r_monthly) ** 360 - 1)) if r_monthly > 0 else principal / 360
                hist.append({'date': m['date'], 'price': round(pmt, 2)})
            if len(hist) >= 2:
                cur = hist[-1]['price']
                prv = hist[-2]['price']
                mort_payment = {
                    'current': cur,
                    'dailyChange': {'value': round(cur - prv, 2), 'pct': _calc_pct(cur, prv)},
                    'history': hist,
                }
        except Exception as e:
            print(f'[MORT] payment computation failed: {e}')

    # 10. Build _meta summary
    null_count = sum(1 for v in source_log.values() if 'null' in v)
    msgs = []
    for src in ['yfinance', 'Polygon', 'CNBC', 'Finnhub', 'FRED', 'Frankfurter', 'ER-API', 'gold-api', 'Coinbase']:
        n = sum(1 for v in source_log.values() if v == src)
        if n:
            msgs.append(f'{src}: {n}')
    if null_count:
        msgs.append(f'unavailable: {null_count} metrics')
    msgs.extend(late_messages)

    return {
        'fx': {'usdcad': usdcad, 'usdinr': usdinr, 'usdbdt': usdbdt,
               'inrbdt': inrbdt, 'cadinr': cadinr, 'cadbdt': cadbdt, 'dxy': dxy},
        'commodities': {'cl': cl, 'gc': gold, 'btc': btc},
        'rates': {'tnx': tnx, 't2y': t2y, 'mortgageRate': mort_std},
        'realEstate': {'rentIndex': rent_std, 'mortgagePayment': mort_payment, 'atnhpi': atnhpi_std},
        '_meta': {
            'source': 'yfinance/Polygon/Finnhub/FRED/ER-API',
            'hasErrors': null_count > 0,
            'sourceLog': source_log,
            'messages': msgs,
        },
    }


# ---------------------------------------------------------------------------------------
# Polymarket "Market Sentiment" board. Three lists, each mirroring a polymarket.com page:
#   trending = the front page's hand-picked cards (Gamma events/keyset ordered by
#              featuredOrder: the exact call the homepage makes)
#   breaking = the "Breaking News" page: biggest 24h moves (polymarket.com/api/biggest-movers),
#              backed up by Gamma markets ordered by oneDayPriceChange
#   macro    = the Macro dashboard (events Polymarket tags macro-*), each with a 30-day
#              sparkline from the CLOB price history
# Sports and esports are dropped from all three. Every source is public and keyless.
# dashboard/app/api/polymarket/route.js mirrors this as the Vercel fallback: change both.
# ---------------------------------------------------------------------------------------

PM_GAMMA = "https://gamma-api.polymarket.com"
PM_SITE = "https://polymarket.com"
PM_CLOB = "https://clob.polymarket.com"
PM_TIMEOUT = 10
PM_MIN_MOVER_VOLUME = 50_000     # a 24h move on a thinner market is noise, not news
PM_MIN_MOVE = 0.05               # 5 points
PM_MACRO_TAGS = ("macro-graph", "macro-single", "macro-fed", "macro-inflation", "macro-jobs",
                 "macro-unemployment", "macro-geopolitics")

# Untagged text (movers carry no tags). Word-bounded on purpose: the old substring list
# matched "inter" inside "interest rates" and "america" inside "Latin American".
_PM_SPORTS_RE = re.compile(
    r"\b(nfl|nba|wnba|nhl|mlb|mls|ncaa|cfb|ufc|mma|wwe|nascar|f1|formula 1|motogp|grand prix|"
    r"premier league|champions league|europa league|la liga|serie a|bundesliga|ligue 1|"
    r"world cup|super bowl|world series|stanley cup|ballon d'?or|heisman|wimbledon|"
    r"french open|australian open|atp|wta|pga|lpga|golf|tennis|cricket|ipl|rugby|boxing|"
    r"wrestling|esports?|league of legends|lol|dota|valorant|counter-strike|cs2|overwatch|"
    r"esl|bo[1357]|o/u|over/under|moneyline|touchdowns?|playoffs?|fc|vs\.?)\b|spread:", re.I)

# First match wins. Elections are claimed before geopolitics so "Prime Minister of Israel
# after the next election?" reads as politics, while "US-Iran ceasefire" stays geopolitics.
_PM_TOPICS = (
    ("Crypto", "🪙", r"\b(crypto|bitcoin|btc|ethereum|eth|solana|xrp|dogecoin|stablecoins?|airdrop|"
                    r"fdv|token|coinbase|binance|microstrategy)\b"),
    ("Tech", "🤖", r"\b(tech|ai|openai|anthropic|chatgpt|gpt|gemini|grok|claude|fable|llm|nvidia|"
                  r"spacex|spacexai|starship|tesla|apple|google|microsoft|meta|science|fda|"
                  r"vaccines?|ipo)\b"),
    ("Economy", "📉", r"\b(economy|finance|fed|fomc|rate (?:cut|hike)s?|interest rates?|inflation|"
                     r"cpi|gdp|recession|unemployment|jobs report|tariffs?|s&p|stocks?|"
                     r"consumer sentiment)\b"),   # not "macro": Polymarket tags elections "Macro Election"
    ("Politics", "🏛️", r"\b(elections?|midterms?|senate|house|congress|governor|mayor(?:al)?|"
                      r"nominee|primary|president(?:ial)?|prime minister|parliament)\b"),
    ("Geopolitics", "🌍", r"\b(geopolitics|military|war|ceasefire|invad\w*|invasion|iran|israel|"
                         r"gaza|ukraine|russia|putin|china|xi jinping|taiwan|nato|nuclear|"
                         r"hormuz|houthi|yemen|blockade|missiles?|sanctions?|middle east)\b"),
    ("Politics", "🏛️", r"\b(politics|trump|ambassador|cabinet|impeach\w*|supreme court)\b"),
    ("Culture", "🎬", r"\b(culture|pop culture|movies?|box office|music|album|songs?|youtube|"
                     r"mrbeast|views|netflix|oscars?|grammys?|emmys?|rotten tomatoes|spotify|"
                     r"billboard|celebrit\w+|tweets?)\b"),
)
_PM_TOPIC_RES = tuple((n, e, re.compile(p, re.I)) for n, e, p in _PM_TOPICS)


# The headers the dashboard sends (lib/constants.js DEFAULT_HEADERS): polymarket.com sits
# behind Cloudflare, which trusts a bare python-requests agent less.
_PM_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
}


def _pm_get(url: str, params: Optional[Dict[str, Any]] = None, timeout: int = PM_TIMEOUT):
    resp = requests.get(url, params=params, timeout=timeout, headers=_PM_HEADERS)
    resp.raise_for_status()
    return resp.json()


def _pm_list(raw) -> list:
    """Gamma sends outcomes/outcomePrices/clobTokenIds as JSON strings; accept either."""
    if isinstance(raw, list):
        return raw
    try:
        val = json.loads(raw or "[]")
        return val if isinstance(val, list) else []
    except Exception:
        return []


def _pm_float(raw) -> Optional[float]:
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _pm_tag_text(tags) -> str:
    return " ".join(f"{t.get('label') or ''} {(t.get('slug') or '').replace('-', ' ')}"
                    for t in (tags or []) if isinstance(t, dict))


def _pm_event(m: Dict[str, Any]) -> Dict[str, Any]:
    """A market's parent event (its slug is the one polymarket.com links to), or {}."""
    evs = m.get("events")
    ev = evs[0] if isinstance(evs, list) and evs else None
    return ev if isinstance(ev, dict) else {}


def _pm_is_sports(text: str, tags=None) -> bool:
    if any("sport" in (f"{t.get('label') or ''} {t.get('slug') or ''}").lower()
           for t in (tags or []) if isinstance(t, dict)):
        return True
    return bool(_PM_SPORTS_RE.search(text or ""))


def _pm_topic(text: str):
    for name, emoji, rx in _PM_TOPIC_RES:
        if rx.search(text or ""):
            return name, emoji
    return "World", "🌐"


def _pm_outcomes(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The event's still-open outcomes, likeliest first (how Polymarket's cards order them)."""
    rows = []
    for m in event.get("markets") or []:
        if not isinstance(m, dict) or m.get("closed") or m.get("archived") or m.get("active") is False:
            continue
        prices = _pm_list(m.get("outcomePrices"))
        odds = _pm_float(prices[0]) if prices else None
        if odds is None:
            continue
        outs = _pm_list(m.get("outcomes"))
        tokens = _pm_list(m.get("clobTokenIds"))
        rows.append({
            "label": (m.get("groupItemTitle") or "").strip() or (str(outs[0]) if outs else "Yes"),
            "odds": odds,
            "change": _pm_float(m.get("oneDayPriceChange")),
            "change30": _pm_float(m.get("oneMonthPriceChange")),
            "token": str(tokens[0]) if tokens else None,
        })
    rows.sort(key=lambda r: r["odds"], reverse=True)
    return rows


def _pm_ended(iso) -> bool:
    """True when the market's end date has passed (it only awaits resolution: old news)."""
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp() < time.time()
    except (TypeError, ValueError):
        return False


def _pm_round(val: Optional[float], nd: int = 3) -> Optional[float]:
    return round(val, nd) if val is not None else None


def _pm_spark(points, max_points: int = 48) -> List[float]:
    """[{t, p}] price history → at most `max_points` prices, oldest first."""
    prices = [p for p in (_pm_float(x.get("p")) for x in (points or []) if isinstance(x, dict))
              if p is not None]
    if len(prices) > max_points:
        step = (len(prices) - 1) / (max_points - 1)
        prices = [prices[round(i * step)] for i in range(max_points)]
    return [round(p, 3) for p in prices]


def _pm_trending_rows(limit: int) -> Tuple[List[Dict[str, Any]], str]:
    """Front-page cards. Raises when the feed itself fails (vs. [] = nothing to show)."""
    data = _pm_get(f"{PM_GAMMA}/events/keyset", {
        "active": "true", "archived": "false", "closed": "false",
        "order": "featuredOrder", "ascending": "true", "featured_order": "true",
    }, timeout=15)
    events = data.get("events") if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise ValueError("featured keyset returned no events list")
    rows = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        try:
            title = str(ev.get("title") or "").strip()
            slug = str(ev.get("slug") or "")
            text = f"{title} {slug.replace('-', ' ')} {_pm_tag_text(ev.get('tags'))}"
            # Sports, and the 5-minute "Up or Down" coin flips (pure intraday churn).
            if not title or _pm_is_sports(text, ev.get("tags")) or "updown" in slug or "up or down" in title.lower():
                continue
            outcomes = _pm_outcomes(ev)
            if not outcomes:
                continue
            topic, emoji = _pm_topic(text)
            rows.append({
                "title": title,
                "slug": slug,
                "topic": topic,
                "topicEmoji": emoji,
                "volume": _pm_float(ev.get("volume")) or 0.0,
                "volume24h": _pm_float(ev.get("volume24hr")) or 0.0,
                "endDate": ev.get("endDate"),
                "outcomes": [{"label": o["label"], "odds": _pm_round(o["odds"]),
                              "change": _pm_round(o["change"])} for o in outcomes[:6]],
                "nOutcomes": len(outcomes),
            })
        except Exception as e:
            logging.warning(f"Polymarket featured event skipped ({ev.get('slug')}): {e}")
        if len(rows) >= limit:
            break
    return rows, "featured"


def _pm_pick_movers(cands: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Biggest moves first, one per event (a date ladder can't fill the list)."""
    cands.sort(key=lambda c: abs(c["change"]), reverse=True)
    seen, out = set(), []
    for c in cands:
        if c["slug"] in seen:
            continue
        seen.add(c["slug"])
        out.append(c)
        if len(out) >= limit:
            break
    return out


def _pm_mover_row(question: str, slug: str, odds: float, change: float, volume: float,
                  spark: List[float]) -> Dict[str, Any]:
    topic, emoji = _pm_topic(f"{question} {slug.replace('-', ' ')}")
    return {"question": question, "slug": slug, "odds": _pm_round(odds), "change": _pm_round(change),
            "volume": volume, "spark": spark, "topic": topic, "topicEmoji": emoji}


def _pm_sports_ids() -> set:
    """Ids in the site's own sports bucket (dropped from "all"); empty when it fails."""
    try:
        data = _pm_get(f"{PM_SITE}/api/biggest-movers", {"category": "sports"}, timeout=4)
        return {str(m.get("id")) for m in (data.get("markets") or []) if isinstance(m, dict)}
    except Exception:
        return set()


def _pm_movers_site(limit: int) -> List[Dict[str, Any]]:
    """polymarket.com's own Breaking News feed (comes with each market's 24h history)."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=1)
    sports = ex.submit(_pm_sports_ids)   # in parallel with the main call, as route.js does
    ex.shutdown(wait=False)              # a failed main call doesn't wait for it
    data = _pm_get(f"{PM_SITE}/api/biggest-movers", timeout=6)
    movers = data.get("markets") if isinstance(data, dict) else None
    if not movers or not isinstance(movers, list):
        raise ValueError("biggest-movers returned no markets")
    sports_ids = sports.result()
    cands = []
    for m in movers:
        if not isinstance(m, dict):
            continue
        try:
            ev = _pm_event(m)
            question = str(m.get("question") or "").strip()
            slug = str(ev.get("slug") or m.get("slug") or "")
            odds = _pm_float(m.get("currentPrice"))
            if odds is None:
                prices = _pm_list(m.get("outcomePrices"))
                odds = _pm_float(prices[0]) if prices else None
            live = _pm_float(m.get("livePriceChange"))   # points, e.g. -54
            change = live / 100 if live is not None else _pm_float(m.get("oneDayPriceChange"))
            volume = _pm_float(ev.get("volume")) or 0.0
            if (not question or odds is None or change is None or m.get("closed")
                    or str(m.get("id")) in sports_ids
                    or _pm_is_sports(f"{question} {slug.replace('-', ' ')}")
                    or volume < PM_MIN_MOVER_VOLUME or abs(change) < PM_MIN_MOVE):
                continue
            cands.append(_pm_mover_row(question, slug, odds, change, volume, _pm_spark(m.get("history"))))
        except Exception as e:
            logging.warning(f"Polymarket mover skipped ({m.get('id')}): {e}")
    if not cands:   # 25 markets and not one usable: more likely a changed shape than a quiet day
        raise ValueError(f"biggest-movers: none of {len(movers)} markets passed the filters")
    return _pm_pick_movers(cands, limit)


def _pm_movers_gamma(limit: int) -> List[Dict[str, Any]]:
    """Backup: Gamma markets by 24h price change, both directions, plus a 24h sparkline
    from the CLOB so the list looks the same when this path is the one serving."""
    from concurrent.futures import ThreadPoolExecutor

    def page(ascending):
        return _pm_get(f"{PM_GAMMA}/markets", {
            "active": "true", "closed": "false", "order": "oneDayPriceChange",
            "ascending": ascending, "limit": 50, "volume_num_min": PM_MIN_MOVER_VOLUME,
        }, timeout=8) or []

    with ThreadPoolExecutor(max_workers=2) as ex:
        pages = list(ex.map(page, ("false", "true")))
    cands = []
    for m in (m for pg in pages for m in (pg if isinstance(pg, list) else [])):
        if not isinstance(m, dict):
            continue
        try:
            ev = _pm_event(m)
            question = str(m.get("question") or "").strip()
            slug = str(ev.get("slug") or m.get("slug") or "")
            prices = _pm_list(m.get("outcomePrices"))
            odds = _pm_float(prices[0]) if prices else None
            change = _pm_float(m.get("oneDayPriceChange"))
            volume = _pm_float(m.get("volumeNum") or m.get("volume")) or 0.0
            if (not question or odds is None or change is None
                    or m.get("sportsMarketType") or m.get("gameStartTime") or _pm_ended(m.get("endDate"))
                    or _pm_is_sports(f"{question} {slug.replace('-', ' ')}", m.get("tags"))
                    or volume < PM_MIN_MOVER_VOLUME or abs(change) < PM_MIN_MOVE):
                continue
            row = _pm_mover_row(question, slug, odds, change, volume, [])
            tokens = _pm_list(m.get("clobTokenIds"))
            row["_token"] = str(tokens[0]) if tokens else None
            cands.append(row)
        except Exception as e:
            logging.warning(f"Polymarket Gamma mover skipped ({m.get('id')}): {e}")
    rows = _pm_pick_movers(cands, limit)
    if rows:
        with ThreadPoolExecutor(max_workers=len(rows)) as ex:
            for row, spark in zip(rows, ex.map(lambda r: _pm_history(r["_token"], "1d", 30, 48), rows)):
                row["spark"] = spark
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def _pm_breaking_rows(limit: int) -> Tuple[List[Dict[str, Any]], str]:
    """Breaking News: the site's feed, else Gamma. Raises only when BOTH fail, so an empty
    list with a source means a genuinely quiet day."""
    try:
        return _pm_movers_site(limit), "biggest-movers"
    except Exception as e:
        logging.warning(f"Polymarket biggest-movers unavailable ({e}); using Gamma 24h change")
    return _pm_movers_gamma(limit), "gamma"


def _pm_history(token: Optional[str], interval: str, fidelity: int, max_points: int) -> List[float]:
    """CLOB price history for one outcome token → sparkline prices; [] on any failure
    (a row without a sparkline still shows its number)."""
    if not token:
        return []
    try:
        data = _pm_get(f"{PM_CLOB}/prices-history", {"market": token, "interval": interval,
                                                     "fidelity": fidelity}, timeout=6)
        return _pm_spark(data.get("history"), max_points=max_points)
    except Exception:
        return []


def _pm_macro_rows(limit: int) -> Tuple[List[Dict[str, Any]], str]:
    """Macro dashboard tiles. Raises when every macro tag failed to load, or when they all
    answered with nothing open: the dashboard always has tiles, so an empty strip means
    the tags changed, not a quiet day (an outage the card and health check must see)."""
    from concurrent.futures import ThreadPoolExecutor

    def by_tag(tag):
        try:
            return _pm_get(f"{PM_GAMMA}/events", {"tag_slug": tag, "active": "true",
                                                  "closed": "false", "archived": "false",
                                                  "limit": 10}, timeout=8)
        except Exception as e:
            logging.warning(f"Polymarket macro tag {tag} failed: {e}")
            return None

    with ThreadPoolExecutor(max_workers=len(PM_MACRO_TAGS)) as ex:
        groups = list(ex.map(by_tag, PM_MACRO_TAGS))
    if all(g is None for g in groups):
        raise ValueError("every macro tag failed")
    tiles, seen = [], set()
    for events in groups:
        for ev in events if isinstance(events, list) else []:
            if not isinstance(ev, dict):
                continue
            try:
                title = str(ev.get("title") or "").strip()
                slug = str(ev.get("slug") or "")
                text = f"{title} {slug.replace('-', ' ')} {_pm_tag_text(ev.get('tags'))}"
                if not title or slug in seen or _pm_is_sports(text, ev.get("tags")):
                    continue
                outcomes = _pm_outcomes(ev)
                if not outcomes:
                    continue
                seen.add(slug)
                lead = outcomes[0]
                tiles.append({"title": title, "slug": slug, "label": lead["label"],
                              "odds": _pm_round(lead["odds"]), "change": _pm_round(lead["change30"]),
                              "volume": _pm_float(ev.get("volume")) or 0.0, "spark": [],
                              "_token": lead["token"]})
            except Exception as e:
                logging.warning(f"Polymarket macro event skipped ({ev.get('slug')}): {e}")
    if not tiles:
        raise ValueError("macro tags answered but held no open events")
    tiles = tiles[:limit]
    if tiles:
        with ThreadPoolExecutor(max_workers=len(tiles)) as ex:
            for tile, spark in zip(tiles, ex.map(lambda t: _pm_history(t["_token"], "1m", 720, 40), tiles)):
                tile["spark"] = spark
                if len(spark) >= 2:   # the change the sparkline draws, so the two agree
                    tile["change"] = _pm_round(tile["odds"] - spark[0])
    return [{k: v for k, v in t.items() if not k.startswith("_")} for t in tiles], "macro-tags"


def _pm_safe(build, limit: int) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """(rows, source) from one builder; ([], None) when its sources all failed. Never raises."""
    try:
        return build(limit)
    except Exception as e:
        logging.error(f"Polymarket {build.__name__} failed: {e}")
        return [], None


def fetch_polymarket_trending(limit: int = 12) -> List[Dict[str, Any]]:
    """
    Polymarket's front-page cards: the hand-picked featured events, in Polymarket's own
    order, minus sports. Each row: {title, slug, topic, topicEmoji, volume, volume24h,
    endDate, outcomes: [{label, odds, change}] (likeliest first, ≤6), nOutcomes}.
    Returns [] on any failure (never raises).
    """
    return _pm_safe(_pm_trending_rows, limit)[0]


def fetch_polymarket_breaking(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Polymarket's "Breaking News": the biggest 24h moves (up AND down: a collapse is news
    too), minus sports, closed markets and markets under $50k. Each row: {question, slug,
    odds, change (24h, fraction), volume, spark (24h prices), topic, topicEmoji}.
    Primary = polymarket.com/api/biggest-movers; backup = Gamma by oneDayPriceChange.
    Returns [] on any failure (never raises).
    """
    return _pm_safe(_pm_breaking_rows, limit)[0]


def fetch_polymarket_macro(limit: int = 6) -> List[Dict[str, Any]]:
    """
    Polymarket's Macro dashboard: the events it tags macro-graph / macro-single /
    macro-fed / … / macro-geopolitics, in that order, minus sports. Each tile: {title,
    slug, label, odds, change (30d, fraction), volume, spark (≈30 days of prices)}.
    Returns [] on any failure (never raises).
    """
    return _pm_safe(_pm_macro_rows, limit)[0]


def fetch_polymarket_board() -> Dict[str, Any]:
    """The three lists at once (fetched in parallel), plus `sources`: which feed served
    each list, or None when all of that list's feeds failed (so an empty list can be told
    apart from a quiet day). Never raises."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as ex:
        trending = ex.submit(_pm_safe, _pm_trending_rows, 12)
        breaking = ex.submit(_pm_safe, _pm_breaking_rows, 10)
        macro = ex.submit(_pm_safe, _pm_macro_rows, 6)
        (t_rows, t_src), (b_rows, b_src), (m_rows, m_src) = trending.result(), breaking.result(), macro.result()
    macro_slugs = {m["slug"] for m in m_rows}
    return {
        "trending": [t for t in t_rows if t["slug"] not in macro_slugs],
        "breaking": b_rows,
        "macro": m_rows,
        "sources": {"trending": t_src, "breaking": b_src, "macro": m_src},
    }
