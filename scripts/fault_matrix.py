#!/usr/bin/env python3
"""Nightly fault matrix for the dashboard's layered backups (added 2026-10-09).

Switches sources off on PRODUCTION with ?_fail= (test mode never writes /tmp or KV),
one layer at a time, and checks the one rule that matters: a number is either live
and labelled live, a saved copy labelled stale, or "Unavailable" — never an old or
wrong number dressed as live. Alerts the 📡 thread ONLY when a check fails.

  .venv/bin/python scripts/fault_matrix.py            # run + alert on failure
  .venv/bin/python scripts/fault_matrix.py --no-alert # run, print only
  .venv/bin/python scripts/fault_matrix.py --catchup  # 04:30: re-run only if the last run wasn't N/N

Each case expects one of:
  live  — answered by a live tier (no saved-copy label, not stale-as-copy)
  copy  — answered by a saved copy (/tmp, KV, Sheet LKG), which MUST be stale-labelled
  none  — every tier off: no numbers at all (Unavailable / N/A / HTTP 5xx)
  any   — live or copy (a later live tier may or may not answer at night), still labelled right
"""
import html
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import concurrent.futures as cf
try:
    from tg_relay import open_tg            # run as scripts/<name>.py
except ImportError:
    from scripts.tg_relay import open_tg    # imported as scripts.<name> (tests)

BASE = os.environ.get('FTB_BASE', 'https://financial-telegram-bot-beryl.vercel.app') + '/api/'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPY_ALL = 'lambda,polygon,finnhub,nasdaq,cnbc,yahoo'
MOVE_ALL = 'lambda,finnhub,cnbc,nasdaq,polygon,yahoo'
ME_ALL = ('lambda,polygon,fred,treasury,pmms,cnbc,gold_api,coinbase,coingecko,kraken,erapi,'
          'frankfurter,fawaz,fawaz_bdt,dxy_computed')
HM_ALL = 'fred,hm_treasury,hm_bls,hm_dol,hm_fredcsv,fredcsv'
CG_ALL = 'cg_cnbc,cg_westmetall,cg_fred,cg_goldapi,cg_yahoo,cg_polygon'
SH_LIVE = 'sheets_main,sheets_alt,sheets_cboe,sheets_fred,vix_cboe,vix_fred,signals'
FG_LIVE = 'cnn,rapidapi,fg_yahoo,fg_cboe,fg_fred'
FX_LIVE = 'fx_cnbc,fx_cnbcw,fx_nasdaq,fx_polygon,fx_yahoo'
VOL_LIVE = 'vol_cboe,vol_cnbc,vol_fred,vol_yahoo,vol_polygon,vol_curve'

CASES = [
    ('spy', '', 'live'), ('spy', 'lambda', 'live'), ('spy', 'lambda,polygon,finnhub', 'live'),
    ('spy', SPY_ALL, 'copy'), ('spy', SPY_ALL + ',tmplg', 'copy'), ('spy', SPY_ALL + ',lastgood', 'none'),
    ('spy-daily-move', '', 'live'), ('spy-daily-move', 'lambda', 'live'), ('spy-daily-move', 'lambda,finnhub', 'live'),
    ('spy-daily-move', 'lambda,finnhub,cnbc', 'any'),
    ('spy-daily-move', MOVE_ALL, 'copy'), ('spy-daily-move', MOVE_ALL + ',lastgood', 'none'),
    ('market-extra', '', 'live'), ('market-extra', 'lambda', 'any'), ('market-extra', 'lambda,fred', 'any'),
    ('market-extra', ME_ALL, 'copy'), ('market-extra', ME_ALL + ',lastgood', 'none'),
    ('fred', '', 'live'), ('fred', 'cg_cnbc', 'live'), ('fred', 'pe_multpl,pe_yahoo', 'live'),
    ('fred', HM_ALL, 'copy'), ('fred', HM_ALL + ',' + CG_ALL + ',lastgood,sheetlkg', 'any'),
    ('sheets', '', 'live'), ('sheets', 'vix_cboe,vix_fred', 'any'), ('sheets', 'sheets_main,sheets_alt', 'any'),
    ('sheets', SH_LIVE + ',sheets_cache', 'copy'), ('sheets', SH_LIVE + ',sheets_cache,sheets_kvlg', 'none'),
    ('fear-greed', '', 'live'), ('fear-greed', 'cnn', 'any'), ('fear-greed', FG_LIVE, 'copy'),
    ('fear-greed', FG_LIVE + ',fg_cache,fg_kvlg', 'none'),
    ('factors', '', 'any'), ('factors', FX_LIVE + ',tmplg', 'copy'), ('factors', FX_LIVE + ',lastgood,fx_kv,fx_baked', 'none'),
    ('vol', '', 'live'), ('vol', VOL_LIVE + ',tmplg', 'copy'), ('vol', VOL_LIVE + ',lastgood,vol_curvelg,vol_curvekv', 'none'),
    ('breadth', '', 'live'), ('breadth', 'breadth_polygon', 'live'), ('breadth', 'breadth_polygon,breadth_cnbc', 'copy'),
    ('breadth', 'breadth_polygon,breadth_cnbc,lastgood', 'none'),
    ('polymarket', '', 'live'), ('polymarket', 'lambda,gamma', 'copy'), ('polymarket', 'lambda,gamma,lastgood', 'none'),
    ('rubber-band', '', 'live'), ('rubber-band', 'gist', 'copy'), ('rubber-band', 'gist,lastgood', 'none'),
    ('split', '', 'live'), ('split', 'gist', 'copy'), ('split', 'gist,lastgood', 'none'),
    ('centred', '', 'live'), ('centred', 'gist', 'copy'), ('centred', 'gist,lastgood', 'none'),
    ('own', '', 'live'), ('own', 'gist,push', 'copy'), ('own', 'gist,push,lastgood', 'none'),
    ('history', '', 'live'), ('history', 'history_sheet', 'copy'), ('history', 'history_sheet,lastgood', 'none'),
    ('aaii', '', 'live'), ('aaii', 'aaii_http', 'live'), ('aaii', 'aaii_http,aaii_substack,aaii_rss,aaii_lastgood', 'none'),
]

COPY_RE = re.compile(r'last-good|last-known-good|^Stale', re.I)
NONE_RE = re.compile(r'^(Unavailable|Failed|Static Defaults|none)$', re.I)
# A number the card would print. Excludes years/ids by only looking at known value keys.
VALUE_KEYS = {
    'spy': ['current', 'return3y'], 'spy-daily-move': ['value'], 'fear-greed': ['score'],
    'sheets': ['NotSoBoring', 'FrontRunner'], 'market-extra': [], 'fred': [], 'split': ['main'], 'centred': ['prices_to'], 'own': ['made'],
}


def fetch(route, faults):
    q = {'_t': str(random.randint(1, 10 ** 9))}
    if faults:
        q['_fail'] = faults
    url = BASE + route + '?' + urllib.parse.urlencode(q, safe=',')
    t = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={'user-agent': 'fault-matrix/1.0'}), timeout=70)
        status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    except Exception as e:  # network / timeout
        return None, None, round(time.time() - t, 1), str(e)[:80]
    try:
        return status, json.loads(body), round(time.time() - t, 1), None
    except ValueError:
        return status, None, round(time.time() - t, 1), 'non-JSON body'


def has_value(v):
    return v not in (None, '', 'N/A', 'n/a') and not (isinstance(v, str) and v.startswith('N/A'))


def classify(d):
    """-> 'copy' | 'live' | 'none', plus the label."""
    m = (d or {}).get('_meta') or {}
    src = str(m.get('source') or (d or {}).get('source') or '')
    if d is None or d.get('error') or NONE_RE.match(src):
        return 'none', src
    if m.get('lastGoodAt') or COPY_RE.search(src):
        return 'copy', src
    return 'live', src


def fred_upstream_down():
    """FRED's own API, asked directly. Keyless, it answers a JSON 400 when it is up; during its
    maintenance it serves an HTML "Site Maintenance" page at HTTP 200 (21 Oct 2026, 57/60).
    -> a short reason when FRED itself is down, else None."""
    url = 'https://api.stlouisfed.org/fred/series/observations?series_id=GDP&file_type=json&limit=1'
    try:
        body = urllib.request.urlopen(urllib.request.Request(url, headers={'user-agent': 'fault-matrix/1.0'}), timeout=20).read()
    except urllib.error.HTTPError as e:
        body = e.read()
    except Exception as e:
        return f'FRED unreachable ({str(e)[:40]})'
    try:
        json.loads(body)
        return None
    except ValueError:
        return 'FRED serving its maintenance page' if b'Maintenance' in body else 'FRED answering non-JSON'


def check(route, faults, expect):
    status, d, secs, err = fetch(route, faults)
    if err and d is None and status is None:
        return False, f'no answer ({err})', secs
    kind, src = classify(d)
    stale = bool(((d or {}).get('_meta') or {}).get('stale'))
    problems = []
    if kind == 'copy' and not stale and route not in ('aaii',):
        problems.append('saved copy NOT flagged stale')
    if expect == 'none':
        if kind != 'none' and status and status < 500:
            problems.append(f'expected Unavailable, got {kind} "{src[:50]}"')
        for k in VALUE_KEYS.get(route, []):
            if has_value((d or {}).get(k)):
                problems.append(f'everything off but {k}={d.get(k)!r} still shown')
    elif expect in ('live', 'copy', 'any'):
        if status != 200:
            problems.append(f'HTTP {status}')
        if kind == 'none':
            problems.append(f'Unavailable although a {"saved copy" if expect == "copy" else "tier"} should answer')
        elif expect == 'live' and kind != 'live':
            problems.append(f'expected live, got {kind} "{src[:50]}"')
            # Carry the route's own reason (which tier failed and how) up into the FAIL line:
            # 4 Nov 2026's two spy-daily-move FAILs said only "got copy", nothing to chase.
            why = ' | '.join(map(str, ((d or {}).get('_meta') or {}).get('messages') or []))
            if why:
                problems.append(f'why: {why[:300]}')
            # Still a FAIL; just say whether FRED itself is down, so nobody hunts a code regression.
            down = route == 'fred' and fred_upstream_down()
            if down:
                problems.append(f'upstream down: {down}, not a code fault')
        elif expect == 'copy' and kind != 'copy':
            problems.append(f'every live tier off but answer labelled live: "{src[:50]}"')
    return not problems, '; '.join(problems) or f'{kind}: {src[:60]}', secs


def spy_3y_agrees():
    """The 3Y return must match between the main source and the first backup (±0.6 pt)."""
    _, a, _, _ = fetch('spy', '')
    _, b, _, _ = fetch('spy', 'lambda')
    ra, rb = (a or {}).get('return3y'), (b or {}).get('return3y')
    if not isinstance(ra, (int, float)) or not isinstance(rb, (int, float)):
        # Carry the route's reason up (17 Nov 2026: 'backup None' said nothing; the cause was
        # Nasdaq's daily table lagging Polygon by a session, 'bars do not line up').
        why = ' | '.join(str(m) for x in (a, b) for m in (((x or {}).get('_meta') or {}).get('messages') or []))
        return False, f'3Y missing (main {ra}, backup {rb})' + (f'; why: {why[:300]}' if why else '')
    return abs(ra - rb) <= 0.6, f'3Y main {ra:.2f}% vs backup {rb:.2f}%'


def spy_3y_with_retry():
    """spy_3y_agrees with the same ONE calm 30 s re-try as every case. 17 Dec 2026 21:44: the Lambda
    and Nasdaq timed out together for a minute and this one check, never re-tried, turned the night red.
    A check that fails twice still FAILs."""
    ok, msg = spy_3y_agrees()
    if ok:
        return ok, msg
    time.sleep(30)
    ok2, msg2 = spy_3y_agrees()
    return ok2, f'{msg2} (re-try; 1st try: {msg[:200]})' if ok2 else f'{msg2} (failed twice)'


SHEET_3Y = [
    # (name, csv url, row label, pinned to TODAY()?[, index it tracks]) — the bot's last-resort 3Y layers
    # (bot/fetchers.py _sheet_return_3y). A TODAY()-pinned sheet only lines up on a trading day's evening.
    # An index sheet is checked against that index's own 3Y: SPY drops its dividend on one day a quarter and
    # the index does not, so index vs SPY 3Y differ up to ~0.65 pt for a few days each quarter (15 Dec 2026:
    # anchor 15 Dec 2023 = SPY ex-div $1.906 -> index 46.07% vs SPY 46.71%, both right).
    ('SPY_INDICATORS', 'https://docs.google.com/spreadsheets/d/1FPxydetBtxFIm-qxrF5BR-sMZAUnbdA09LPbSu5lUCs/export?format=csv&gid=941079229',
     'Three-Year Return', False),
    ('SPY_DAILY_MOVE', 'https://docs.google.com/spreadsheets/d/1T99550TEo19JB6I3aKnRRGXAblB8mWNBsM-48jrDGe4/export?format=csv&gid=0',
     '3 YR Return', False, '^GSPC'),  # B11 computed in-sheet, anchored on SPY's last trade since 2026-10-10
]


def index_3y(ticker, asof):
    """Index 3Y by the owner's rule: close on `asof` over the last close on/before the same date 3y back."""
    import datetime as dt
    import yfinance as yf
    end = dt.date.fromisoformat(asof)
    try:
        base = end.replace(year=end.year - 3)
    except ValueError:  # Feb 29 -> Feb 28
        base = end.replace(year=end.year - 3, day=28)
    c = yf.Ticker(ticker).history(start=base - dt.timedelta(days=10), end=end + dt.timedelta(days=1), auto_adjust=False)['Close']
    days = [i.date() for i in c.index]
    if days[-1] != end:
        raise ValueError(f'{ticker} last bar {days[-1]} != {asof}')
    b = [x for d, x in zip(days, c) if d <= base][-1]
    return (float(c.iloc[-1]) / float(b) - 1) * 100


def sheets_3y_agree():
    """Each Google Sheet's 3Y must match the dashboard's (±0.6 pt), so a sheet fallback never
    shows a different number. -> [(ok, msg)]"""
    _, d, _, _ = fetch('spy', '')
    main_3y = (d or {}).get('return3y')
    session = (((d or {}).get('chartHistory') or [{}])[-1]).get('date')
    ny_today = time.strftime('%Y-%m-%d', time.gmtime(time.time() - 4 * 3600))  # EDT; EST shifts it an hour, fine at 21:40
    out = []
    for name, url, label, pinned, *index in SHEET_3Y:
        if pinned and session != ny_today:
            out.append((True, f'{name} 3Y skipped (TODAY()-pinned, no session today)'))
            continue
        try:
            body = urllib.request.urlopen(urllib.request.Request(url + f'&_t={random.randint(1, 10 ** 9)}',
                                                                 headers={'user-agent': 'fault-matrix/1.0'}), timeout=30).read().decode()
            cell = next(l.split(',', 1)[1] for l in body.splitlines() if l.split(',', 1)[0].strip() == label)
            v = float(cell.strip().strip('"').rstrip('%'))
        except Exception as e:
            out.append((False, f'{name} 3Y unreadable ({str(e)[:60]})'))
            continue
        if not isinstance(main_3y, (int, float)):
            out.append((False, f'{name} {v:.2f}% but dashboard 3Y missing'))
            continue
        if index:
            try:
                ref = index_3y(index[0], session)
            except Exception as e:  # labelled, and graded against SPY's number (may read red near an ex-div anniversary)
                out.append((abs(v - main_3y) <= 0.6, f'{name} 3Y {v:.2f}% vs dashboard {main_3y:.2f}% '
                                                     f'({index[0]} ref unreadable: {str(e)[:60]})'))
                continue
            out.append((abs(v - ref) <= 0.6, f'{name} 3Y {v:.2f}% vs {index[0]} {ref:.2f}% (SPY dashboard {main_3y:.2f}%)'))
            continue
        out.append((abs(v - main_3y) <= 0.6, f'{name} 3Y {v:.2f}% vs dashboard {main_3y:.2f}%'))
    return out


def agree_checks_with_retry():
    """The sheet / signals / FRED-extras checks get the same ONE calm re-try (30 s) as a failed
    case. 3 Dec 2026: SPY_DAILY_MOVE's 3Y cell read '#N/A' once (a GOOGLEFINANCE blip) and,
    with no re-try here, turned the night red. A check that fails twice still FAILs."""
    fns = (sheets_3y_agree, signals_agree, fred_extras_agree)
    out = [fn() for fn in fns]
    if all(ok for res in out for ok, _ in res):
        return out
    time.sleep(30)
    for i, (fn, first) in enumerate(zip(fns, out)):
        if all(ok for ok, _ in first):
            continue
        again = fn()
        if len(again) != len(first):  # the list itself changed shape: the fresh read stands alone
            out[i] = again
            continue
        out[i] = [a if a[0] else (ok, f'{m} (re-try; 1st try: {a[1][:200]})' if ok else f'{m} (failed twice)')
                  for a, (ok, m) in zip(first, again)]
    return out


def signals_agree():
    """NotSoBoring/FrontRunner are computed from daily prices (dashboard lib/signals.js) with
    the sheets as backups. Checks: both computed and current; NotSoBoring equals the live
    sheet's; the CNBC backup gives the same answers as Nasdaq. -> [(ok, msg)]"""
    out = []
    _, d, _, _ = fetch('sheets', '')
    f = ((d or {}).get('_meta') or {}).get('fields') or {}
    for k in ('NotSoBoring', 'FrontRunner'):
        src = str((f.get(k) or {}).get('source') or '')
        ok = src.startswith('Computed') and not (f.get(k) or {}).get('stale')
        out.append((ok, f'{k} {(d or {}).get(k)!r} ← {src[:70]}'))
    _, sh, _, _ = fetch('sheets', 'signals')
    sh_src = str(((((sh or {}).get('_meta') or {}).get('fields') or {}).get('NotSoBoring') or {}).get('source') or '')
    a, b = (d or {}).get('NotSoBoring'), (sh or {}).get('NotSoBoring')
    if sh_src.startswith('Google Sheets'):
        out.append((a == b, f'NotSoBoring computed {a!r} vs sheet {b!r}'))
    else:
        out.append((False, f'NotSoBoring sheet unreadable ({sh_src[:60]})'))
    _, y, _, _ = fetch('sheets', 'signals_nasdaq')
    yf = ((y or {}).get('_meta') or {}).get('fields') or {}
    via = str((yf.get('FrontRunner') or {}).get('source') or '')
    same = all((y or {}).get(k) == (d or {}).get(k) for k in ('NotSoBoring', 'FrontRunner'))
    out.append(('CNBC prices' in via and same, f'CNBC backup: {(y or {}).get("NotSoBoring")!r}/{(y or {}).get("FrontRunner")!r} ← {via[:60]}'))
    return out


# FRED down: these four come from their own non-FRED sources and must stay LIVE on top of the
# saved copy (21 Oct 2026: the copy hid them and EPS went N/A). `lastgood` forces the Sheet base,
# which carries no source labels, so a dropped live value shows up as a missing source.
FRED_EXTRAS = {
    'EPS': lambda d: ((d.get('spEps') or {}).get('current'), (d.get('spEps') or {}).get('source')),
    'P/E': lambda d: (d.get('peRatio'), d.get('peSource')),
    'Copper/Gold': lambda d: (((d.get('indicators') or {}).get('copperGold') or {}).get('value'),
                              ((d.get('indicators') or {}).get('copperGold') or {}).get('source')),
    'Bankruptcies': lambda d: (((d.get('horsemen') or {}).get('bankruptcies') or {}).get('current'),
                               ((d.get('horsemen') or {}).get('bankruptcies') or {}).get('source')),
}
EXTRAS_ALL = 'eps_multpl,eps_derived,eps_datahub,pe_multpl,pe_yahoo,pe_computed,' + CG_ALL + ',bk_uscourts,bk_baked'
EXTRAS_CASES = [
    ('fred,lastgood', dict.fromkeys(FRED_EXTRAS, 'live')),
    ('fred,lastgood,eps_multpl', {'EPS': 'live'}),
    ('fred,lastgood,pe_multpl,pe_yahoo', {'P/E': 'live'}),
    ('fred,lastgood,cg_cnbc', {'Copper/Gold': 'live'}),
    ('fred,lastgood,bk_uscourts', {'Bankruptcies': 'live'}),
    ('fred,lastgood,' + EXTRAS_ALL, dict.fromkeys(FRED_EXTRAS, 'copy')),
]


def judge_extras(d, expect):
    """-> [(ok, msg)]. live = a value with its own source label; copy = no live label (the saved
    copy, or nothing for EPS, which the Sheet does not keep) inside a stale-labelled answer."""
    out = []
    stale = bool(((d or {}).get('_meta') or {}).get('stale'))
    for name, want in expect.items():
        v, src = FRED_EXTRAS[name](d or {})
        if want == 'live':
            ok = has_value(v) and bool(src)
        else:
            ok = not src and stale and (has_value(v) or name == 'EPS')
        out.append((ok, f'{name} want {want}: {v!r} ← {src or "no live source"}'))
    return out


def fred_extras_agree():
    out = []
    for faults, expect in EXTRAS_CASES:
        _, d, _, err = fetch('fred', faults)
        if d is None:
            out.append((False, f'{faults}: no answer ({err})'))
            continue
        out += [(ok, f'{faults[14:] or "FRED off"}: {m}') for ok, m in judge_extras(d, expect)]
    return out


def catchup_needed(log=os.path.expanduser('~/Library/Logs/ftb-fault-matrix.log')):
    """True unless the log's last line is a clean '=== N/N passed ===' (the fleet row's own rule).
    A one-night upstream outage at 21:40 (FRED, 21 Oct 2026) otherwise left the row red ~24 h."""
    try:
        lines = [l for l in open(log).read().splitlines() if l.strip()]
    except OSError:
        return True
    return not (lines and re.match(r'^=== (\d+)/\1 passed ===$', lines[-1]))


# The catch-up's own trace: the 06:00 blackout guard reads ~/Library/Logs/<label>.log, and a
# skip writes nothing to the shared log (26 Oct 2026: a clean night read as "01:40 missed").
CATCHUP_STAMP = os.path.expanduser('~/Library/Logs/ftb-fault-matrix-catchup.log')


def main():
    if '--catchup' in sys.argv:
        need = catchup_needed()
        with open(CATCHUP_STAMP, 'a') as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] catchup {'re-running' if need else 'skipped: last run N/N'}\n")
        if not need:
            return  # silent: printing would change the log's last line
    alert = '--no-alert' not in sys.argv
    # normal loads first (warms caches), then fault cases in modest parallel
    normal = [c for c in CASES if not c[1]]
    rest = [c for c in CASES if c[1]]
    results = []
    with cf.ThreadPoolExecutor(6) as ex:
        results += list(zip(normal, ex.map(lambda c: check(*c), normal)))
    with cf.ThreadPoolExecutor(4) as ex:
        results += list(zip(rest, ex.map(lambda c: check(*c), rest)))
    # A failed case gets ONE calm re-try, alone, 30 s later: same expectation, no burst beside it.
    # 4 Nov 2026: two spy-daily-move cases fell to the copy at 21:40 and passed on a re-run;
    # the 01:40 catch-up came too late (Watch saw red at 21:48). The first try's reason stays printed.
    if any(not r[0] for _, r in results):
        time.sleep(30)
        for i, (c, r) in enumerate(results):
            if not r[0]:
                ok, msg, secs = check(*c)
                results[i] = (c, (ok, f'{msg} (re-try; 1st try: {r[1][:200]})' if ok else f'{msg} (failed twice)', secs))
    ok3, msg3 = spy_3y_with_retry()
    sheet_checks, signal_checks, extra_checks = agree_checks_with_retry()

    fails = [(c, r) for c, r in results if not r[0]]
    for (route, faults, expect), (ok, msg, secs) in results:
        print(f"{'PASS' if ok else 'FAIL'} {route:15} {expect:5} {faults[:48]:48} {secs:5}s  {msg}")
    print(f"{'PASS' if ok3 else 'FAIL'} spy-3y-agree  {msg3}")
    for ok, msg in sheet_checks:
        print(f"{'PASS' if ok else 'FAIL'} sheet-3y      {msg}")
    for ok, msg in signal_checks:
        print(f"{'PASS' if ok else 'FAIL'} signals       {msg}")
    for ok, msg in extra_checks:
        print(f"{'PASS' if ok else 'FAIL'} fred-extras   {msg}")
    sheet_bad = [m for ok, m in sheet_checks if not ok]
    signal_bad = [m for ok, m in signal_checks if not ok]
    extra_bad = [m for ok, m in extra_checks if not ok]
    total = len(results) + 1 + len(sheet_checks) + len(signal_checks) + len(extra_checks)
    bad = len(fails) + (0 if ok3 else 1) + len(sheet_bad) + len(signal_bad) + len(extra_bad)
    print(f'=== {total - bad}/{total} passed ===')

    if bad and alert:
        e = html.escape  # sent as HTML: a raw '<urlopen error …>' made Telegram drop the alert (red team 28 Nov)
        lines = [f'• <b>{e(c[0])}</b> <code>{e(c[1] or "normal")}</code>: {e(r[1][:120])}' for c, r in fails[:8]]
        if not ok3:
            lines.append(f'• <b>spy 3Y</b>: {e(msg3)}')
        lines += [f'• <b>sheet 3Y</b>: {e(m)}' for m in sheet_bad]
        lines += [f'• <b>signals</b>: {e(m)}' for m in signal_bad]
        lines += [f'• <b>FRED-down extras</b>: {e(m)}' for m in extra_bad]
        # The 01:40 catch-up re-runs only after a failed 21:40, which already rang: post quietly.
        send(f'⚠️ <b>Dashboard backup · {bad}/{total} failed</b>\n' + '\n'.join(lines)
             + '\n<blockquote><i>scripts/fault_matrix.py · nightly · run it again to recheck</i></blockquote>',
             quiet='--catchup' in sys.argv)
    return 1 if bad else 0


def send(text, quiet=False):
    env = {}
    try:
        with open(os.path.join(REPO, '.env')) as f:
            for line in f:
                if '=' in line and not line.lstrip().startswith('#'):
                    k, v = line.strip().split('=', 1)
                    env[k] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    token = env.get('TELEGRAM_TOKEN') or os.environ.get('TELEGRAM_TOKEN')
    chat = os.environ.get('FAULT_MATRIX_ALERT_CHAT') or env.get('TELEGRAM_CHAT_ID')
    if not token or not chat:
        print('alert skipped: no TELEGRAM_TOKEN / chat id')
        return
    data = urllib.parse.urlencode({'chat_id': chat, 'text': text, 'parse_mode': 'HTML',
                                   'disable_web_page_preview': 'true',
                                   **({'disable_notification': 'true'} if quiet else {})}).encode()
    try:
        open_tg(token, 'sendMessage', data, 'faultmatrix').close()
    except Exception as e:
        print(f'alert failed: {e}')


if __name__ == '__main__':
    sys.exit(main())
