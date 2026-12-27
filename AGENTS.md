# AGENTS.md — Financial Telegram Bot & Dashboard

> **This is the single source of truth for anyone (human or AI) touching this repo.**
> Read it fully before changing code, deploying, or "fixing" anything. It absorbs and
> replaces the old scattered LLM-facing docs — `.cursorrules`, the
> `docs/superpowers/specs/*` design docs, and the `docs/superpowers/plans/*`
> implementation plans — which were point-in-time and have been **deleted** (their durable
> facts live here now). `README.md` (human/GitHub landing page) and
> is kept. If something
> here is wrong, fix *this* file.

This project is the owner's **most important** tool. Production stability matters more
than speed. When in doubt, prefer a graceful fallback over a hard change, and verify a
deploy actually worked before claiming success.

Repo slug: **`jalalchowdhury1/financial-telegram-bot`** (public). Stack: Python 3.11
(Lambda + bot package) + JavaScript/Next.js 15.5 (dashboard). AWS account `463256610967`,
region `us-east-1`.

---

## 1. What this is

One AWS **Lambda** (`financial-telegram-report`, `us-east-1`, python3.11, 512 MB, 300 s
timeout, account `463256610967`) that does **two** unrelated jobs from the same
`lambda_handler.py` (it dispatches on the event shape — `rawPath`/`requestContext.http`
present ⇒ HTTP, else EventBridge):

1. **Daily Telegram report** — an EventBridge schedule invokes the Lambda (~**09:15 UTC**,
   i.e. ~4:15 AM New York; the live rule is hand-managed — see the config-drift note in §2);
   it assembles a market brief (Google-Sheet indicators via `bot/fetchers.py:
   fetch_google_sheet_indicators` + a SPY snapshot via `fetch_spy_with_fallback`) and sends
   it to Telegram (`bot/utils.py:send_to_telegram`). Entry: `handle_eventbridge`.
   *(There is also an independent **runner** report path — `.github/workflows/daily_report.yml`
   runs `python -m bot.main report` (→ `bot/main.run_report()`) on the GitHub runner at
   **09:45 UTC**, 30 min after the Lambda. It is a backstop: a guard step queries CloudWatch
   for a `REPORT_DELIVERED` marker in the last 24 h and **skips** if the Lambda already sent,
   so there's no double report. Manual / repository_dispatch / auto-remediation runs always
   send. See §7.)*
2. **Dashboard data API** — serves read-only market-data endpoints (`/api/spy`,
   `/api/spy-daily-move`, `/api/market-extra`, `/api/polymarket`) consumed by the
   Next.js dashboard. Entry: `handle_http_api`. These four paths are in `_PUBLIC_GET_PATHS`
   (no auth). Any other path requires an `x-bot-secret` header equal to the last 10 chars of
   `TELEGRAM_TOKEN`, but the HTTP path is never given `TELEGRAM_TOKEN`, so every other path is
   a 401 (none are wired up). A new protected route needs its own secret.

The **dashboard** is a Next.js app in `/dashboard`, deployed on **Vercel**
(deploys when a push to `main` changes `dashboard/`, via `.github/workflows/deploy-dashboard.yml`, which runs `npm ci` + `npm test -- --watchAll=false` in `dashboard/` first: red tests = no deploy hook, no deploy): <https://financial-telegram-bot-beryl.vercel.app/>.

Commit EVERY dashboard file a change needs before pushing: CI tests the commit, not your working tree (14 Nov: f887a82 left `servedFreshness.js` uncommitted, tests failed, split tile not deployed). A local `.git/hooks/pre-push` blocks a push that changes `dashboard/` while tracked `dashboard/` files are modified; reinstall it from Watch cef66871 notes if the clone is new.

### Architecture you MUST get right (this trips people up)

```
Browser ─▶ Vercel (Next.js /dashboard) ─▶ /api/* route ─┬─▶ API Gateway ─▶ Lambda   (primary)
                                                         └─▶ direct public APIs       (fallback)
```

- The dashboard reaches the Lambda through an **HTTP API Gateway**
  (`q1zp14pxal` / `14wb2ubzh3`, `$default` stage, base like
  `https://q1zp14pxal.execute-api.us-east-1.amazonaws.com`). The dashboard's
  `process.env.LAMBDA_URL` points at that gateway base.
- **The Lambda *Function URL* (`…lambda-url…on.aws`) is NOT used. It returns 403 (blocked
  at the account/org level) and is effectively dead. Do not point the dashboard at it,
  and don't waste time "fixing" its auth.**
- Every dashboard `/api/*` route calls the Lambda first, then falls back to direct public
  sources, so the dashboard keeps working even if the Lambda is down. Only `/api/spy`,
  `/api/spy-daily-move`, `/api/market-extra`, `/api/polymarket` actually call the Lambda;
  `/api/fred`, `/api/sheets`, `/api/aaii`, `/api/fear-greed`, `/api/assessment`, `/api/last-run` are
  dashboard-only (no Lambda hop).

---

**Origin overlay (stale-stats audit, 19 Dec 2026).** `dashboard/lib/origin.js` lays two fresher origin prints over FRED in `/api/fred`: consumer sentiment from UMich's own `tbmics.csv` (FRED's UMCSENT is held back a month) and the 10Y real yield from Treasury's real yield curve CSV (FRED's DFII10 posts a day late). FRED stays the base; an origin row is used only when newer than FRED's newest, so a moved file or an outage changes nothing.

**SPY move on a dividend day (19 Dec 2026).** The sheet's SPY move (Google) includes the dividend on the 4 ex-dividend days a year (18 Dec: sheet +1.48%, SPY's closes +1.15%, index +1.46%). `priceMove` in `dashboard/lib/glance.js` hands the move to the SPY card's own closes when the sheet is 0.2 to 0.5 point above a healthy card, so the move matches the price beside it on both views. Copper and gold: a weekend quote stamp is shown as Friday's session (`sessionDay` in `/api/fred`).
**Holes in the prices (24 Dec 2026).** On any day the live SPY card's own move also wins when the sheet's cell is over 0.5 point off it (the cell has no date). `lib/spyTiers.js` takes "yesterday's close" only from the session just before, else the next source is tried. `lib/signals.js` serves a signal live only when every ticker has its last 15 sessions, and none at all after a 1.7x one-day jump (a share split in raw prices). The sheet's VIX 3M cell gets VIX's CBOE check, and a frozen VIX takes it along. `cnbcMetricFrom` uses the quote's own change when the bar before it is missing.

**No lone lines (his 19 Dec 2026).** A short piece of information never gets a row of its own. /v2 footer = `.v2-foot-row` (feeds left, links + i right). Classic footer = `.dashboard-footer` (feeds left; History, version, deploy time, i right) and "Econ checked" sits in `.mkt-clock-row` beside the market clock. Rows scroll sideways on a phone, never wrap.

**Owner card (his 19 Dec 2026).** A faint `i` in both footers (`dashboard/components/Owner.js`) shows the owner by NAME ONLY and a "Request contact" box. `POST /api/contact` (`dashboard/lib/contact.js`) keeps each request in KV list `contact:requests` and mails it to `OWNER_EMAIL` through Resend once `RESEND_API_KEY` is set on Vercel (neither set yet on 19 Dec: requests are kept, nobody is told). His address never goes on a page or in this PUBLIC repo. Limits: 3 a day per visitor, 40 a day in all. Algos carries the same files.

## 2. Deploying the Lambda (read before any backend change)

**You normally don't deploy by hand — just push to `main`.** GitHub Actions
(`.github/workflows/deploy-lambda.yml`) deploys automatically when a commit changes
`lambda_handler.py`, `bot/**`, `aws/requirements-lambda.txt`, or the deploy workflow
itself. You can also run it manually: Actions ▸ **Deploy to AWS Lambda** ▸ Run workflow.

The deploy: **runs the backend tests first** (`pip install -r requirements-dev.txt`,
`python -m pytest tests/ -q`; a red suite stops the deploy before anything ships) → builds the zip (deps from `aws/requirements-lambda.txt` + `lambda_handler.py`
+ `bot/*.py`) → uploads to S3 (`financial-telegram-bot-deployments`, key
`lambda-deployments/deployment_<TS>.zip`; the package is >50 MB so direct upload won't
work) → `update-function-code` from S3 (serialized via a `concurrency` group +
`function-updated` waits + retried up to 5× on `ResourceConflictException`) → waits →
**smoke-tests the live API Gateway** (discovers all HTTP APIs, hits `GET /api/spy` on each;
at least one must answer 200, and the gateway(s) that return 200 must return valid JSON with
no bare `NaN`/`Infinity`, or the deploy fails). Runs with `secrets.AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY` (the scoped IAM
user **`github-deploy-bot`**, not root).

### ⚠️ Config drift — the deploy only updates *code*
The deploy runs `update-function-code` ONLY. **`aws/template.yaml` (the SAM template) is
never applied.** Lambda env vars, memory/timeout, the EventBridge schedule, and the
Function URL are all hand-managed in the AWS console and can drift from the template.
**Editing `template.yaml` does NOT change the live function** — change those in the
console (or extend the workflow) and update the template to match. Live schedule (verified
against the actual rule 2026-08-06): EventBridge rule `daily-financial-report-trigger`,
`cron(15 8 * * ? *)` = **08:15 UTC**, matching the template. (This section used to claim
the live rule fired ~09:15 UTC — that was wrong. The downstream workflow crons at 09:45
and 14:00 UTC still work fine with an 08:15 send; they only assume "before 09:45".)

### Hard rules for the deployment package
- **Never build Lambda deps on a Mac.** Native wheels (numpy/pandas) built locally crash
  on Lambda's Linux with `Runtime.ImportModuleError`. When you change
  `aws/requirements-lambda.txt`, the CI build already compiles for the right platform:
  ```bash
  pip install --platform manylinux2014_x86_64 --target=package \
      --implementation cp --python-version 3.11 --only-binary=:all: \
      -r aws/requirements-lambda.txt
  ```
  Add new backend deps to `aws/requirements-lambda.txt` (separate from local
  `requirements.txt`). Keep `bot/` **lite** — no heavy plotting/bulky libs; deploy size
  and cold start depend on it. (`aws/requirements-lambda-minimal.txt` is a pure-Python
  subset kept for reference; CI uses `requirements-lambda.txt`, which adds
  pandas/yfinance.)
- If you ever build locally, clean up `package/` and `*.zip` so they don't pollute git
  (both are gitignored). A small committed `aws/deployment.zip` exists as a historical
  artifact and is **not** what CI ships — ignore it.

### Four Lambda gotchas that have caused real outages
0. **Recreating the Lambda wipes its resource policy — re-grant EventBridge, not just
   API Gateway.** The function was recreated 2026-06-01; the API Gateway invoke grants
   were restored (see "Wiring a new API Gateway" below) but the EventBridge grant was
   forgotten. Result: the schedule rule fired every morning and got AccessDenied at the
   Lambda — **1 silent `FailedInvocations`/day for 2 months** (the GHA 09:45 backstop
   masked it; fixed 2026-08-06). EventBridge invoke failures produce NO CloudWatch logs
   on the Lambda — check the `AWS/Events` `FailedInvocations` metric for the rule. Re-grant:
   ```bash
   aws lambda add-permission --function-name financial-telegram-report \
     --statement-id AllowEventBridgeDailyReport --action lambda:InvokeFunction \
     --principal events.amazonaws.com \
     --source-arn "arn:aws:events:us-east-1:463256610967:rule/daily-financial-report-trigger"
   ```
1. **yfinance must cache to `/tmp`.** Lambda's filesystem is read-only except `/tmp`.
   Without a writable TZ/cookie cache, every Yahoo call is a fresh cookieless scrape and
   Yahoo **429-rate-limits / IP-bans** the function. `bot/fetchers.py:_fetch_yfinance`
   already does `os.makedirs('/tmp/yfinance')` + `yf.set_tz_cache_location('/tmp/yfinance')`
   before any yfinance call — keep it that way.
2. **Sanitize NaN/Infinity before `json.dumps`.** Python emits bare `NaN`/`Infinity`
   tokens that AWS API Gateway (payload format 2.0) and JS parsers reject — a 200 locally
   becomes a **500 `Internal Server Error`** at the gateway. `lambda_handler.py:_clean_nans`
   recursively converts them to `null`; all dashboard responses go out through `_ok()`,
   which runs it. Never bypass `_ok()`.
3. **Polygon free tier is a day delayed.** When SPY falls back to Polygon, the spot price
   is yesterday's close. `fetch_spy_with_fallback` overrides the stale `current` with a
   live **Finnhub** quote (`_fetch_finnhub_quote`) — don't remove that override.

### Wiring a new API Gateway to the Lambda
If a newly attached gateway returns an instant **500 with no CloudWatch logs**, the
Lambda's resource policy is blocking it. Grant invoke:
```bash
aws lambda add-permission --function-name financial-telegram-report \
  --statement-id AllowMyAPIGatewayXYZ --action lambda:InvokeFunction \
  --principal apigateway.amazonaws.com \
  --source-arn "arn:aws:execute-api:us-east-1:463256610967:<API_ID>/*/*"
```

### SPY waterfall (Lambda `fetch_spy_with_fallback`)
yfinance (full history, raw closes — `auto_adjust=False` since 2026-10-10; adjusted closes gave 3Y 86.75% vs 80.10%) → Polygon (full history) → Nasdaq keyless history (`_nasdaq_rows`, ~4y,
added 2026-10-09 so RSI/MA/3Y come from real bars before any sheet) — 3 s timeout since 27 Dec 2026: it timed out on every call from AWS from 17 Dec (8 s each) → Google Sheet `SPY_INDICATORS`
(pre-computed values; `Three-Year Return` parsed with `_pct_cell`) → FRED `SP500`.
**The spot's session counts as a bar** (bot + `buildSpy`): Polygon's free bars end yesterday, so
before 2026-10-09 RSI/MA200/52w high were YESTERDAY's (RSI 57.26 for Oct 8 vs 63.14 for Oct 9;
the sheet's 63 was right).
**Dashboard `/api/spy` demotes a Lambda answer whose `_meta.source` starts "Google Sheet"**: its
own bar tiers go first; the sheet answer is served only if they fail or are stale-only.
**3Y rule everywhere (bot + `lib/spyTiers.js return3yFrom`), owner pick 2026-10-09: base = last
close on/before the SAME DATE 3 years earlier (Feb 29→28)**, as-of = the live spot's session date
(2026-10-09: 80.10%). **Sheets (last-resort 3Y layers, read-only for us — only the owner can edit):**
- `SPY_DAILY_MOVE` B11: S&P 500 **index** 3Y — NOT SPY's: SPY drops its dividend on one day a quarter, the index
  doesn't, so the two differ by up to ~0.65 pt for a few days each quarter (15 Dec 2026: 46.07% vs 46.71%, both right).
  The drill checks it against `^GSPC`'s own 3Y (`index_3y`, 5th field of its `SHEET_3Y` row) — never against SPY's. Until 2026-10-10
  an IMPORTRANGE of "AAII - FInance" (`1zQQ2am1…`, owned by financemeisterus@, view-only for us)
  pinned to TODAY() — drifted on weekends. Now computed in-sheet (owner pasted 2026-10-10):
  `=TEXT(GOOGLEFINANCE("INDEXSP:.INX","price")/LET(t, EDATE(INT(GOOGLEFINANCE("SPY","tradetime")), -36), raw, GOOGLEFINANCE("INDEXSP:.INX","close", t-10, t+1), d, INDEX(raw,0,1), c, INDEX(raw,0,2), ok, FILTER(c, IFERROR(INT(d)<=t, FALSE)), INDEX(ok, ROWS(ok)))-1, "0.00%")`
  — TEXT keeps the "%" in the CSV (`_pct_cell` would read a bare 0.8017 as 0.8%).
- `SPY_INDICATORS` (`1FPxyd…`, Sheet2) B5 was `INDEX(GOOGLEFINANCE("SPY","price",TODAY()-3*365),2,2)`
  (78.44% on Sat 10-10). **Owner pasted this replacement 2026-10-10 → 80.10%**, tested in a scratch sheet against Nasdaq closes
  (weekday 432.29, weekend → Fri 429.54, Jul 4 → Jul 3 443.79, Feb 29 → Feb 28):
  `=LET(t, EDATE(INT(GOOGLEFINANCE("SPY","tradetime")), -36), raw, GOOGLEFINANCE("SPY","close", t-10, t+1), d, INDEX(raw,0,1), c, INDEX(raw,0,2), ok, FILTER(c, IFERROR(INT(d)<=t, FALSE)), INDEX(ok, ROWS(ok)))`
  (anchored on the last trade's date, last close on/before the same date 3y back). For the index
  sheet swap `"SPY"` for `"INDEXSP:.INX"` in the `close` call, keep SPY's `tradetime`.
- Guard: `scripts/fault_matrix.py sheets_3y_agree` — each sheet's 3Y within ±0.6 pt of the dashboard;
  TODAY()-pinned sheets are only checked on a session day.
  It and every other `*_agree` check run through `agree_checks_with_retry()` (one 30 s re-try, like the
  cases; 3 Dec 2026 a single '#N/A' read went red). A new `*_agree` check goes in there, never straight into main().
(Stooq was removed 2026-09-01: its download endpoint sits behind a JS proof-of-work wall.)
**Bars without a real close are dropped (2026-10-10).** yfinance's `keepna=False` only drops a bar
when every column is NaN/0, so an evening bar with a NaN close + real volume got through; one NaN
poisoned the rolling MA50/MA200 and `/api/spy` died with `cannot convert float NaN to integer`
(CloudWatch 2026-10-09 00:34, 2026-10-10 01:23–01:29 UTC — the dashboard silently used its own
tiers). `_fetch_yfinance` skips such bars and `fetch_spy_with_fallback` filters every tier's rows;
never invent a price. Test: `tests/test_spy_nan_bars.py`.
Whichever wins, the result is normalized to the `/api/spy` shape and **chart history +
MA50/MA200 are computed from FRED `SP500`** when only pre-computed indicators are available.
Finnhub spot overrides the latest price (gotcha #3). `_meta.source` records the winning tier.
**The brief (27 Dec 2026):** `handle_eventbridge` passes `POLYGON_API_KEY` + `FINNHUB_API_KEY` like the HTTP path
(without them it ran on the sheet 9 of 11 mornings, 17-27 Dec). `_meta.return3yFrom` says where the 3Y came from
(`bars` / `SPY sheet` / `S&P 500 index`): the brief prints an index 3Y as "S&P 500 index 3Y", never "3Y Return". A
sheet (or FRED) tier adds "· sheet backup" ("· S&P 500 index, not SPY") to each SPY line and `backup=spy-sheet`
(`spy-fred`) to the `REPORT_DELIVERED` marker; `report_delivered_today` then warns.

### Main / Shartino split tile (14 Nov 2026)

The first Indicators tile on /v2 (it replaced the NotSoBoring tile; NotSoBoring still speaks on the
top line). `scripts/split.py run` (launchd `com.jalal.split`, 04:00 + 09:00 ET daily, log
`~/Library/Logs/split.log`) reads the anchor `~/.config/split-anchor.json` (his last two totals +
date, target, band, gist id: Mac only, never in this public repo), rolls each total forward with the
night shift's replay curve (`composer-auto-research/nightshift/state/curve-<sid>.json`, read-only, no
broker or Composer call) and publishes PERCENTAGES ONLY to a secret gist → `/api/split` →
the tile. It is an estimate: after he moves money, `split.py set MAIN_USD SHARTINO_USD [DATE]`.
Re-anchor after any edit of a live tree too.
`set` saves nothing when a replay failed (run it again), and dates a weekend or holiday anchor to the session before.
**Main replays here too (16 Dec 2026):** the anchor's `main` block carries `curve: ~/.config/split-curve-main.json` +
`start: 2013-10-01`, so `refresh()` replays Main AND the ballast back to back on one price pack (the 01:30 night-shift
curve missed a close the pack gained at 07:09 → "curves end on different days", tile 42 h old). Don't drop Main's `curve`.
A seat a day behind publishes the latest SHARED close (dated, graded); a failed replay still exits 1 after publishing.
**Another ballast algo (22 Nov 2026, his swap of Shartino for Opposite 3):** the anchor's `shartino` block may
carry `name` (the tile's label, published as `other`), `curve` (a Mac-only file) and `start`; then every run first
replays that algo on the night shift's own engine and prices (`refresh`: one read-only GET of its tree) into that
file, because the night shift measures Main and Shartino only. Anchor key `topup` `{next, every}` = his top-up
reminder: on that day, from 09:00, one Now-page card + doorbell with the share to move (silent under 1 point off),
then `next` moves on by `every` days. Freshness item `split` (grace 20.5 h: the 09:00 run is 20 h after a half day's close). Its input is the
newest close that is already DUE, not the newest close: counted from the newest one, each 16:00 reset the
clock and a split days behind read fine all evening and night (red team 14 Nov; `/api/rubber-band`'s item
still has that gap). The tile judges the same rule itself (`splitStale`): "Old · <day>", and "Totals Nd old ·
re-check" past 31 days. The big number, the alert and the meter all use the same rounded percent.
Tap the tile = its history (`components/SplitHistory.js`): `split.py` keeps `~/.config/split-history.json`
(one main % per close, kept across re-anchors so a money move shows as a step) and publishes the last 400
as `history`. The log was born 14 Nov 2026 with the 3 months before the anchor rolled BACKWARDS on the
curves (true only if no money moved then): `logFrom` marks where the real log starts, drawn dashed before it.
**Composer's curves first (23 Dec 2026):** an unposted payout cost Opposite 3 4.2 points on the engine on 21 Dec and the
tile read 0.8 point too much Main. `seat_curves()` now rolls each seat on Composer's OWN curve (the copy own-watch saves at
06:25 in `~/.config/own-watch/trees/last.json`, matched by tree `id` = the seat's `sid`). The engine only checks it: a close Composer has not served is not published
(24 Dec 2026: the 04:00 run showed last night's close unchecked until 09:00; it now repeats the last checked close), and a
copy more than one close behind the engine is a `flag` (`Main: Composer's curve ends <day>`). On /v2 a flagged split names
no move: the tile's sub line says "Not confirmed", the Today card "Split not confirmed", the reason is in both sheets. A day since the anchor where engine and Composer daily
returns differ by more than `GAP` (0.25 pt) is only a `note ·` log line (the number is already Composer's; a flag there
would hold the top-up until a re-anchor). A seat with no Composer curve, or a tree edited since the anchor (`refresh()`
prints each replayed tree's sha, as main-match's; `set` stores it per seat, an anchor without shas never flags) adds a
`flag` string to the feed (absent when clean, so a clean feed is byte-for-byte as before), ends the run non-zero with the
flag as its last line, and `topup_due()` gives NO move: on its day the Now page gets the why once (key `…:flag`) and
`next` stays, so the move comes when the flag clears. Every run also rewrites the last 10 logged history days after the
anchor from the corrected curves (days up to the anchor were rolled from older totals and stay).

### Centred strip (14 Nov 2026)

One slim full-width strip on /v2 directly under the Indicators tiles (the 4-tile grid stays as it was: he wants
it even and on one line), styled as the read's strips ("Dips pay"). Each night `~/.local/bin/centred-publish.py` (Mac mini,
written outside this repo) checks whether every setting of the live algo sits in the middle of a flat zone, and
publishes a PUBLIC feed `centred-public.json` to its own secret gist (`EXTERNAL_URLS.CENTRED_GIST`) →
`/api/centred` (relay as `/api/split`: `validateCentred` in `lib/centred.js`, `serve('centred')`, last good, else
`state "unknown"`, note "no feed"). **The public feed carries counts, state, dates and whole-algo deltas only:
never condition text, tickers, thresholds, algo ids or dollar amounts, here or in tests** (the conditions are in
the locked feed, read only by the nuts-radar Centred tab). Strip: dot + "Centred" + "all 5 in the middle" (green),
"Off centre · 2 of 5" (amber, leads the top line as "Off centre 2"), "not checked" (quiet; the feed's note on
hover and in the popup), "Old · <day>" past 30 h (`centredStale`, quiet), "no feed" (amber) when unreadable;
the segmented bar on the right. Unknown/old
never speak on the top line nor block "Nothing firing". Tap = `components/CentredDetails.js`: since when, the
compare line from `delta` (centred minus live) + verdict chip, off count per night from `history`, and one link
`https://nuts-radar.vercel.app/#centred`. It reports; it never suggests a trade. Freshness item `centred`:
servedAgeH from `generated_at`, grace = cap = 30 h (nothing served = red).

### Today card (28 Nov 2026)

His yes to "one screen that answers 'do I need to do anything today?'". One slim card on /v2 directly under the top line
(`components/TodayCard.js`, CSS at the end of `app/v2/v2.css`; one row at desktop width; below 1080 px the verdict stacks one part per line, on the phone a small grid with 32 px taps). Left: the
verdict; then five one-line cells that each tap to a plain-words sheet (Holds, Dip/hot rule, Split, Alarms, Race); right: four links
out (NUTS, Radar, Night Shift bare URL, Wayback). It reports, never advises. It reads the Signals card's own states through a
v2-only `onToday` prop (the split tile's rounded split / band / old rule, the Centred
strip's off count; `undefined` = loading, `null` = unread), and ONE relay:
`/api/own` (relay as `/api/centred`, `serve('own')`, cdn `[300, 360]`: an alarm ping links straight to the card, and over 600 s in all keeps it out of the off-hours 2 h stretch, as split; its last-good / fallback answers get the 2-min degraded copy). The Mac's `~/.local/bin/own-watch.py` (06:25 daily)
writes `own.json` to the SPLIT's gist (`EXTERNAL_URLS.OWN_GIST`); `lib/own.js publicOwn` REBUILDS it from an allow-list
(v, made, asof, holds[kind,pct], near{gap,side}, alarms[id,name,state,note], race{start,day,rows[id,name,vs,fall]}) with type and length checks; a name or note
passes only as ASCII letters, digits, space and `+ − - % .`, never with a ticker-like capital pair (a bad name or a repeated
alarm id fails the feed; so does anything the job cannot write: not exactly the four alarm ids with their fixed names, a note off the
job's list of shapes, a race runner off r1..r4 / its fixed name or twice, a holds kind twice, an asof that is no calendar date or after
`made`'s day; a bad race, `near` or `holds` (shares outside 95–105 in total) is dropped alone;
a `near.gap` above 0 never rounds to 0, its floor is 0.1).
**Main comes ONLY from own.json, never the FrontRunner sheet:** that sheet ("Robinhood - Ultimate Frontrunners") is a
different algo; on 28 Nov it said BIL / cash while Main held bonds 50 / cash 50 (red team). "Holds" = `own.holds`, what Main
held at the last close on Composer's own numbers, as kinds (stocks → "Stocks 3x", bonds, cash, fear → "Fear fund", short,
other; whole-number shares, biggest first, no ticker): one kind = its label, more = "Bonds 50 · Cash 50" (top 3, then "+N"),
N/A when null or unread, neutral tone. The FrontRunner tile and the top line keep reading the sheet, unchanged. "Hot rule" / "Dip rule" ("Dip/hot rule" when unread; was "Nearest" to 24 Dec) = the nearest of Main's top dip / hot rules, NOT its closest change (Algos has that), at the last close from `own.near` (gap 0–100 points,
side `dip` = a buy-the-dip rule, `hot` = a step-aside rule; no ticker, no level): "Hot rule 11.1 pts · Nov 27" (the side is the label and the date is the close, no longer than the old text, so the row still fits 1280; when `charts.near` reads another gap at `asof`, the price pack was a close ahead: no date, "Hot rule 11.1 pts · hot side"; `nearDay`), "Dip rule on · Nov 27"
(amber) at 0, N/A when null or unread. It is NOT the top line's closest signal. Never add tickers, thresholds, conditions, dollars or ids to it, here or in tests.
Verdict (`todayVerdict`), amber first in this order: split out of band (`Split 82 / 18`), each tripped alarm by its name,
`Dip day` / `Hot day` (ONLY `own.near` gap 0, on the dip / hot side; taps to Dip/hot rule), `N off centre`, `Split totals old`; then grey: `Own feed unread` (feed missing,
broken, v != 1 or `made` over 30 h: `ownStale`), `1 alarm unread` / `N alarms unread`, `Holds unread`, `Dip/hot unread`, `Race unread` (a read
feed with that field null), `Split unread`, `Centred unread`. The Alarms cell and sheet say both counts ("1 tripped · 1 unread"). While own.json
sends `slide_paused_until` (its why in `slide_paused_why`) Ballast slide reads "paused", not "quiet" (`alarmsNow` in `lib/own.js`); a trip still shows.
"Nothing to do" (green) only when every source was read and nothing is listed. Centred `unknown` (not checked) is unread on the card
(`Centred unread`), though the strip itself stays quiet.
Freshness item `own`: servedAgeH from `made`, grace = cap = 30 h (nothing served = red), read through `/api/own` as the card.
**Pop-up charts (28 Nov late, his "clarity with graphs and charts"):** own.json may carry an optional `charts` block (contract: "## `charts`"
in the private own-watch CONTRACT.md): `cal` (2..120 closes, last = asof), `live` (the day the ballast went live), `holds`, `rules`, `near`, `on`,
`dips`, `slide`, `fall`, `book`, `race`. `publicOwn` rebuilds each part from an allow-list and drops a bad part ALONE (`null`); a bad `cal` drops
every part counted on it (holds, near, slide, fall, book); `charts.race` only when the feed's own race survived; no block = `charts: null`.
The drawing is in `components/TodayCharts.js` (CSS `.v2-tcc-*` at the end of v2.css; Split reuses `SplitChart` from `SplitHistory.js`,
fed through `onToday`'s split `history` / `logFrom`). A missing part = that sheet stays as it was (text rows). Each chart's readout line
follows the pointer (default = latest day). Ballast charts draw the days before `live` dashed (not counted). Same privacy rule as the feed:
kinds, points and percent only; never a ticker, fund, rule name, level of one of Main's rules or dollars (the slide / fall lines are the
watch's own tripwires and come from the feed, never hard-coded). The runner lines on tap are fixed and vague on purpose (`WHAT`).

**Backup numbers + push route (29 Nov):** own.json may carry `"src": "backup"` (Composer could not be read, the numbers are the
job's own engine's); `publicOwn` relays exactly `'backup'`, anything else reads `src: null` (never fails the feed). On such a day the
Alarms and Race sheet subtitles end ` · backup numbers` and the Alarms sheet adds one foot line. The Mac can also `POST /api/own` the same
JSON with header `x-own-key` = env `OWN_PUSH_KEY` (server only, 32+ chars; unset, short or wrong = bare 401, before the body or the
store is touched; over 64 KB = 413; fails `publicOwn` or stamped 5+ min ahead = 422; KV unreadable or unwritable = 503; older `made`
than the stored copy = 409; else 200 `{ ok, made }`). The cleaned copy lives in KV `ftb:lg:own-push`. GET order: the gist first; the
pushed copy is read on every run (one KV read; the edge keeps the answer about 5 min; reading it only once the gist copy was 23 h
old hid a morning push behind the previous afternoon's gist copy, recheck 29 Nov) and is served
(`_meta.source: 'push'`, same `ownStale` grading, so the `own` freshness item reads `made` either way) when it is newer than the gist's,
or, with no gist, when it is inside the 30 h rule and no older than `serve`'s last-good copy (/tmp, then KV). Otherwise the gist's
error is thrown and `serve` answers from last-good: a stale or older pushed copy is never served as live (red team 29 Nov). `?_fail=push` skips the pushed copy in fault tests; a new live tier needs its switch in the drill's copy/none rows (tests/test_fault_matrix_upstream.py LiveTierSwitches catches a miss). Rotate the key: new value into Vercel
`OWN_PUSH_KEY` (production) + redeploy, then the same value into the Mac's `~/.config/own-watch/push.key` (mode 600).

---

**Later the same day (his "All of it. Make it better"):**
- Out of band (10+ points off): the tile's sub line says how much of the heavy side to move
  ("Move 15% of Main → Shartino", a share, never dollars) and the split leads the v2 top line
  ("Split 82 / 18", amber). Unread or old, it stays off the top line and never blocks "Nothing firing".
- NotSoBoring is off the v2 top line too (its tile left with this one). The route, v1 and the bot keep it.
- History popup: the fine zone (target ± band) is shaded and always in view.
- `rubberBandItem` and `splitItem` share `closeItem`: input = the newest close whose grace is up
  (`latestCloseMs(now - grace)`), so a new 16:00 close no longer hides a missed run.
- Look pass at the end of `app/v2/v2.css` (top glow, top-lit panels, hover edge, section tick,
  breathing dot, one rise-in on load; all off under reduced motion). CSS only.
- Cool pass (his picks, 14 Nov): charts sketch in from the left EACH time they scroll into view
  (`useDrawOnView`: one IntersectionObserver adds `.is-drawn` to the chart's BOX at 35% showing, drops it once fully gone; never watch the svg itself, it is clipped to nothing mid-draw and the observer loops;
  CSS clip-path); the top glow is a fixed layer (`.v2::before`), so it stays as he scrolls, and turns
  amber while Fear & Greed is live and under 45 (`data-mood="fear"` on `.v2`); one pill slides between
  the section tabs (`.v2-tab-pill`, measured in `SectionNav`). No new library, no new fetch.
  The mouse light on panels was built and pulled the same evening: he did not like it. Do not bring it back.

## 3. The dashboard (`/dashboard`)

Deploys only when a push to `main` changes `dashboard/` (10 Oct 2026). Vercel's git
auto-deploy is OFF (`dashboard/vercel.json`: `git.deploymentEnabled: false`, never remove it):
the account shares 100 deploys/day across all projects, and every bot-only push used to cost one.
`.github/workflows/deploy-dashboard.yml` calls a Vercel deploy hook (secret `VERCEL_DEPLOY_HOOK`)
90 s after a dashboard push (bursts collapse into one deploy), once `npm test` in `dashboard/`
is green (red tests = the hook never fires, 25 Oct 2026), and after a successful bankruptcies
or long-history rebake on `main` that moved main (never after a PR or other-branch dry run, nor
after a green rebake that merged nothing: for a workflow_run, `github.sha` is main's newest
commit, 11 Oct 2026). Its concurrency group sits on the deploy JOB: at workflow level it was
taken before the job's `if`, so a run that deployed nothing cancelled a push's deploy waiting
out its 90 s. A push that changes ONLY `dashboard/scripts/`
or `__tests__/` files deploys nothing (11 Oct 2026): neither reaches the site. Need a deploy without a dashboard change: Actions → Deploy dashboard → Run workflow.
No PR preview deploys any more. Tests: from `dashboard/`,
`npm test` (Jest) and `npm run build` must pass before merge; `npm run test:watch` for
watch mode; `--testPathPattern <Name>` filters. Next.js 15.5.28, React 19 (App Router; 25 Oct 2026, was 13.5.6). The last open alerts are postcss inside Next 15 (build-time CSS only); they clear on Next 16.

### Environment / secrets (Vercel, Production + Preview)
The repo is **public** — keys NEVER go in code; they live in **Vercel env vars**:
- `LAMBDA_URL` — the API Gateway base (NOT the Function URL — see §1).
- `FRED_API_KEY` — used by `/api/fred`, `/api/sheets` (Layer 4's VIX/sentiment proxy, AND
  now the primary source for the VIX pill's fear/greed TAG — see below), `/api/fear-greed`
  (VIXCLS), and the copper/gold legs.
- `POLYGON_KEY` — **note the name** (not `POLYGON_API_KEY`; the Lambda's *own* env var IS
  `POLYGON_API_KEY`, but the **dashboard** reads `process.env.POLYGON_KEY`). Used by spy,
  spy-daily-move, market-extra, and the gold leg of copper/gold.
- `FINNHUB_KEY` — real-time SPY spot for `/api/spy` + `/api/spy-daily-move`.
- `RAPIDAPI_KEY` — optional, Layer 2 of `/api/fear-greed`. (A RapidAPI key was once
  committed here; don't repeat it — see §4 open items.)
- `CLAUDE_CREDITS_API_KEY` — **primary** LLM for `/api/assessment` since 2026-10-09
  (`claude-haiku-5-5`, Max-plan API credit, Production only, Sensitive). Never name it
  `ANTHROPIC_API_KEY` (on the Mac that flips Claude Code to API billing; a test pins it).
- `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY` — optional
  FALLBACK LLM providers for `/api/assessment` (cascade in that priority; rule-based fallback
  if none). They run only when Claude fails, is over its daily cap, or has no key.
- **`/api/assessment` Claude leg (`lib/claudeAssessment.js`, 2026-10-09).** Claude first via
  the official `@anthropic-ai/sdk` (effort `low`, 12 s timeout, `maxRetries: 0`); ANY failure
  (error, timeout, refusal, empty text) → the old cascade unchanged. The route is a PUBLIC
  unauthenticated POST, so Claude calls are capped at `CLAUDE_DAILY_CAP` (100) per ET day via
  Upstash `INCR ftb:assessment:claude:<date>`; KV unreadable = no Claude (fails closed). The
  reply's `*(Provider: …)*` tag names who answered (`Claude Haiku 5.5 (claude-haiku-5-5)`).
  Nothing on the page calls this route today (2026-10-09). Tests:
  `lib/__tests__/claudeAssessment.test.js`.
  **Locked 2026-10-19 (API-credit audit):** a POST must carry header `x-assessment-secret`
  equal to env `ASSESSMENT_SECRET`, else **401** before any LLM call. Env unset = always 401
  (it is unset today, since nothing calls the route; set it in Vercel if a caller is added).
  The fallback cascade (its first leg, DeepSeek V4 Flash on OpenRouter, is paid) has its own
  cap, `FALLBACK_DAILY_CAP` (50) per ET day via `INCR ftb:assessment:fallback:<date>`;
  over the cap or KV unreadable = the rule-based answer, no paid call.
- `ASSESSMENT_SECRET` — optional; the shared secret for `/api/assessment` (above).
- `GITHUB_TOKEN` — optional, raises the GitHub API rate limit for `/api/last-run`.

### Conventions (enforce on every change)
- **Never hardcode secrets** — see the env list above; the repo is public.
- **Every new GET route handler must "touch the request" first** —
  `request.headers.get('user-agent');` as the opening line (see fred/market-extra/vol).
  Without it Next statically prerenders the handler at BUILD time: the payload freezes
  and query params (incl. `?_fail=`) are silently ignored on production. `faultsFrom`
  alone does NOT make a route dynamic (its try/catch swallows Next's DynamicServerError
  probe — this bit /api/vol on 2026-07-05). Verify in `npm run build` output: the route
  must be listed as `λ` (server), never `○` (static).
- **Every upstream call goes through `lib/fetcher.js` (`fetchJson`/`fetchText`/`proxyFetch`)**, whose
  `deadline()` race is the only timeout that holds: Next's cached fetch (revalidate > 0) ignores the abort
  signal while it pipes a body into the Data Cache (17 Dec 2026: Nasdaq stalled mid-body, /api/spy-daily-move
  hung ~2 min, "failed to pipe response"). A bare `fetch()` to a third party needs its own race; never remove
  `deadline()` (lib/__tests__/fetcher.test.js "ignores the abort signal" catches it). The race frees our code,
  not Next's cache fill: a cached URL whose fill stalled stays locked on that instance (prod Nasdaq "timed out
  after 6000ms" for hours, preview fine). Nasdaq SPY reads are `revalidate: 0` (spyTiers tripwire test).
  That was not the whole cause: on 18 Dec Vercel still timed out on Nasdaq while the Mac's Node read it in
  0.6 s (Nasdaq walls cloud IPs at times). SPY long history is `LONG_BARS` = Nasdaq → CNBC date-range bars
  (`cnbcBars`, ~4y raw closes, gate `cnbc`); never leave Nasdaq alone there (spyTiers tripwire test).
- **Never-throw routes.** Every cached `/api/*` GET (`spy`, `spy-daily-move`,
  `market-extra`, `polymarket`, `fred`) wraps its *entire* body in
  `lib/store.js: serve(key, produce, opts)`, which cascades **live → fallbacks →
  durable last-known-good (in `/tmp`, optionally Redis via `REDIS_URL`) → safe default** and
  always returns **HTTP 200 with valid JSON**. Define any `liveKey`/`faults`/`apiKey` vars
  *before* `serve()` so nothing can throw outside the try/catch (that would 500 with an empty
  body and break the guarantee). *(The legacy routes `sheets`, `fear-greed`, `last-run` use
  their own hand-rolled try/catch layer cascades + `/tmp` cache instead of `serve()`;
  `assessment` is POST-only and returns its own error JSON. Same never-blank goal, older
  pattern — match `serve()` for any new route.)*
- **Edge cache = one row in `lib/cdn.js`.** A route served through `serve(key, …)` is
  edge-cached only if `key` has a row in `CDN_POLICY`; no row → `no-store` as before. Only a
  healthy live answer gets the full policy; a degraded one gets 2 min (see "⚡ Loading speed" below).
  Every edge copy expires by the newest close + `SERVED_COPY_GRACE_H` (24 Nov 2026: a fred copy built at
  21:10 ET kept a behind multpl P/E red until midnight); keep every policy under 6 h or that cap stops being exact.
- **CPU budget (24 Oct 2026):** the free Vercel team has 4 h Active CPU per rolling 30 days for ALL
  his sites (over = every site pauses) and this project was #1. Every polled route needs an edge
  row, price rows stretch to ≤ 2 h off-hours (never past the open), degraded answers sit 2 min,
  `/api/freshness` caches a still-green reply ≤ 1 h; `__tests__/cpuBudget.test.js` is the tripwire. Never put
  `cache-control: max-age` on a data route — the browser must keep `no-store`.
- **Extract** new features into standalone components in `dashboard/components/`; add
  `'use client'` to any component with client-side state/interactivity.
- **External links** must use `target="_blank" rel="noopener noreferrer"`.
- Probability-bar colors (MarketModal `getOddsColor`): `<0.2` red, `0.2–0.4` orange,
  `0.4–0.6` yellow, `0.6–0.8` green, `≥0.8` bright green. The field is **`bet.odds`** (a
  decimal 0–1, rendered as a %) — not `bet.probability`. The modal links to that market's
  event page, `https://polymarket.com/event/<event slug>` (the slug polymarket.com's own links
  use; `bet.slug`), and to the bare homepage only when a row has no slug (an old saved copy).

### ✦ `/v2`: the calm second page (`app/v2/`) — Oct 2026

Same routes as `/`. v1 (`app/page.js`) stays as Jalal knows it: when v2 needs a shared component to
behave differently, it gets a v2-only prop (`race` on FactorRow, `asCards` on `pulseVerdicts`), never a v1 change.
- **Order** (most important first): top line → hero (SPY, F&G) → Readout chips → Signals (NotSoBoring,
  FrontRunner, AAII, VIX/3M tiles + Lead combos + Regime) → Market (SPY chart, Volatility) → Risk (Rubber band,
  Recession watch) → Economy (Bull checklist, Indicators) → World (USD/BDT, Global markets) → Crowd (Polymarket).
- **House rules**: nothing wraps (`white-space: nowrap`; check 1440 and 390 px wide), fewest words, detail
  opens on tap (More, drill-in dialogs), and nothing new rings him unless the event is rare and real.
- **Top line** (`TodayLine`): the signals firing, else `Nothing firing · closest …`. It reads the Signals
  tiles' and `LeadCombos`' own states (`onState`), so it never disagrees with them. An item is `null` when it
  was not read from today's data, and then the line never says "Nothing firing" (fires still show):
  - NotSoBoring + FrontRunner go first and in amber (`warn`), like their tiles' alert (31 Oct 2026). Fire =
    NotSoBoring OFF, FrontRunner on anything but BIL (`FrontRunner dip buy`, `… VIX hedge`). Unread = `N/A`, a
    saved copy, or a field in `_meta.staleFields`. Quiet "closest": NotSoBoring drawdown ÷ 8.5 %, FrontRunner's
    nearest RSI trigger (`FR_OVER` RSI ÷ line, `FR_UNDER` line ÷ RSI). An `N/A` value never lights a tile.
  - AAII: its fire comes from the sheet's own days (`seriesPoints`), not `useChart`, which is off the day this
    week's survey is far from the sheet's last. A quiet AAII counts only when those days reach the last 5.
  - VIX: not last visit's saved copy (`saved('sheets')`) and not a field the server marked stale. A refresh
    that fails after the feed landed flips `saved` too, and the items drop on that re-render.
  - Lead combos "Track record" (card foot, `components/ComboRecord.js`, 4 Dec 2026): every fire of every pair with SPY 6 months after, newest first; fires after `COMBOS_PICKED` (lib/signalStudy.js, the day the search kept the pairs) sit on top as the out-of-sample record, older ones dimmed. Computed from the same series as the card, nothing stored. A pair added later needs its own pick date.
  - Lead combos, USD/CAD (5 Dec 2026, his "official number decides"): `/api/history` swaps the sheet's USD/CAD days for FRED's
    official DEXCAUS (`officialUsdcad`, lib/marks.js) up to FRED's newest day (about a week behind); only the days after it are the
    sheet's, stored at 4 decimals from 5 Dec (was 2: 1.42 v 1.43 fired Jobs fine + CAD slump at 08:30 on 4 Dec and un-fired it by night).
    A fire on those last days can still be taken back when FRED's number lands. No FRED key or a failed read = the sheet's values.
  - Lead combos: a pair whose newest reading is more than 5 days old says N/A (`…` while `/api/history` is on
    its way). A fire stays true: it speaks for 6 months. A `young` pair joins the line only while it fires.
  - A card that crashes or unmounts sends `onState(null)`, never leaves its last state behind.
  - Fire rules = the study's and the ping's: AAII ≥ 20, VIX ÷ VIX 3M ≥ 1, a pair's lesser leg ÷ its line ≥ 1.
- **Readout chips** = `pulseVerdicts({…, asCards: true})`: Bull counts the items it could read (the Bull
  board's `good/live`); Dips follows the defensive mode, as the Rubber band headline and badge do (never
  "Dips pay ✓" over "Defensive"). Horsemen = the card's `N of 4 riding`, a grey pip for one with no data.
- **SPY chart lenses** (1 Nov 2026; v2-only `lenses` prop on `SpyChart` → `components/ValuationLens.js`):
  Price · Fwd P/E · P/E · Earnings, sharing the TF chips. Each view button shows its number now and a 1-year
  sparkline (his "display all of these more creatively"). The card OPENS on the view that needs a look
  (`lib/valuation.js attention`: fwd P/E at a 1-year+ low or high, earnings or SPY at a 1-year+ low, the rarest
  wins; ~11% of days since 2013) with a dot on its button, else Price; a tap wins for the visit. Nothing is saved
  (`ftb:lens:spy` is gone): his "default view should be the one that should get my immediate attention". Fwd P/E = FactSet's weekly
  Earnings Insight number (`public/history/fwdPE.json`, 2011→, + `/api/fwd-pe` for reports since the bake) made
  daily by `lib/valuation.js fwdDaily` (forward EPS = SPY ÷ P/E on each report's prior close, straight line
  between reports, held after the newest, so the line moves with SPY between reports); dashed lines = FactSet's
  own 5-yr / 10-yr averages. P/E = multpl trailing (the `peRatio` stat). Earnings = SPY vs forward EPS × the
  10-yr avg P/E, with the move drawn as three bars `Earnings × P/E = SPY` (`Split`, log scale so the first two add up
  to the third; `decompose`; a tap moves the start to that day). "Then what? ›" opens `SignalStudy` on the
  weeks fwd P/E sits under its 5-yr avg (`underAvg`; 2013→, the years FactSet printed a 5-yr avg).
  - Bake: `node scripts/bake-fwd-pe.mjs` (from dashboard/) adds the reports since the file's last row; it
    REFUSES to shrink the file. 2011–2016 came from Wayback copies (`--dir <folder of YYYY-MM-DD.pdf>`). A few
    reports have no forward P/E sentence (2021-06-25, 2022-01-07, 2023-07-14, 2024-06-21, 2024-10-11, 2024-12-20,
    and the short "Author's Note" editions 2025-06-06, 2026-06-18).
  - `/api/fwd-pe`: KV `ftb:fwdpe` {rows, seen, checkedAt}; looks at FactSet at most every 3 h and only once the
    newest is 5+ days old, newest day first, ≤ 25 s (`PROBE_BUDGET_MS`), 10 s a PDF (`freshnessTimeout.test.js`
    keeps `/api/freshness` waiting longer). PDF text = `unpdf` (pinned 1.6.2). Fault gates `fwdpe_http`, `fwdpe_blog`,
    `fwdpe_kv`, and `fwdpe_probe` = look again for the last 3 weeks' reports as if new (a live test of the layers:
    `?_fail=fwdpe_probe` proves the PDFs, `?_fail=fwdpe_probe,fwdpe_http` the blog). Under any fault nothing is
    written to KV or /tmp: a test answers only its caller. Backup layers (1 Nov 2026, his "layers of backups like
    the rest"): PDF → FactSet's blog (the earnings RSS `insight.factset.com/topic/earnings/rss.xml`; a post is
    dated by the date in its link, `…-update-november-6-2026`, so a mid-week post repeating Friday's ratio is never
    taken for a new report; only the earnings-season "update" posts print the ratio) → KV → this instance's /tmp
    copy (`fwd-pe` last-good) → the bake. A blog row counts as `seen` too, so freshness stays green while the blog carries
    it. One provider (FactSet) under both: WSJ's P/E table is off limits (auto-mode said no to its data endpoint).
  - Lens look (1 Nov 2026, "make it better"): y ticks on round numbers (1/2/5 × 10ⁿ, ≤ 6), idle header
    `16.0x → 18.4x` over the window, a dotted line at today's level back to the "Lowest since" day, a tap shows
    `SPY +x% in 6M` after that day (`since` inside the last 6M), and the legend says `· est. since Oct 30` in amber
    once FactSet's newest report is > 9 days older than SPY's last close.
  - When a source fails (1 Nov 2026, his "every metric needs to be robust"): `loadFwd` = the bake (tried twice)
    joined with `/api/fwd-pe` capped at 8 s, so a hung route never holds the lens; no bake → Fwd P/E says
    "Forward P/E unavailable right now" and the card's attention pick still runs on SPY. The P/E view and button
    show nothing old as today's: `peNow` null (multpl missing, or `peIsCape`, where `peRatio` holds CAPE) →
    "P/E unavailable right now".
  - **Bands view** (22 Nov 2026, his "S&P 500 Forward P/E Valuation Bands" tweet chart; `components/ValuationBands.js`,
    third button): SPY on a ladder of rungs, each = forward earnings (`fwdDaily`'s `eps`) × a whole P/E
    (`lib/valuation.js bandRungs`: the ones the window touches, 2 apart past 10 rungs), log scale. Quiet on
    purpose (a rainbow of bands shipped first; his "don't look too minimalistic"): grey hairline rungs, brighter
    near SPY, SPY in the card's blue, and ONE lit band, the one SPY is in today (teal under FactSet's 5-yr average
    P/E, amber over: the Fwd P/E view's colours). Never colour every band. Right of today the rungs run on dashed at
    the earnings growth analysts expect: `g` = the "For CY 20XX, analysts are projecting earnings growth of X%"
    line for the furthest year in the report (`parseFactSet`; optional `g` array in `fwdPE.json`, on route rows
    too). It looks ahead 60% of the window, at most a year; labels on the right = each rung's price there. No `g`
    in the last 45 days → no projection, labels = today's. It assumes that one growth rate holds (FactSet prints
    no year past the next): the legend says whose number it is. Motion (`.vb-*` in v2.css) is off under reduced motion.
    **🔭 look ahead** (22 Nov 2026, his "see till 2030, but not on the default screen"): a chip beside the band
    line runs the rungs to the end of the 4th year ahead (the chart glides out over 0.7 s; second tap = back; never
    saved). After the analysts' 12 months the rungs grow at forward earnings' own pace over the last 10 years
    (`eps` then vs now, 12.3%/yr on 22 Nov; needs 5+ years on file, else no chip), drawn fainter; the legend
    names both rates. A rule of thumb, not a forecast: say so if he asks what it means.
    **Red team 22 Nov 2026** (10 findings, all fixed): `g` travels with `gy`, its calendar year, and the legend
    names it ("if earnings +16.4% (analysts' 2027)"); the view takes the newest `g` of the furthest year in the
    last 45 days (the blog-read backup names only this year: +33% beside the PDF's +16%, never mix them). `CY_RE`
    reads FactSet's real wordings (decline printed "-12.6%", no comma after the year): test new wordings against a
    real PDF, never a made-up sentence. `/api/freshness` fwd-pe goes red 6 h after a report is read without `g`.
    The lit band is always one P/E wide (floor of SPY's P/E), also where the rungs step by 2.
    **Write-in year** (22 Nov 2026, his "if I want 2035, I can write that in"): the chip is 🔭 + a 4-digit box. It
    opens on the next year ending in 0 or 5 that is 2+ years out (2030 now, 2035 from 2029); a whole year typed in
    runs the rungs to the end of it (pulled into this year +2 … +30; never saved). The box is 16px scaled down so
    iOS does not zoom the page.
- **Young Lead combo** (1 Nov 2026, his "add it as young"): `pf` Fwd selloff + rates = `pt` with FactSet's forward
  P/E, a leg LeadCombos builds itself (`loadFwd` rows → `fwdDaily` with SPY; no /history file). 7 for 7 up 6M later
  since 2011, but chance-level (p ≈ 0.2), so `young`: a tag on the card, its proof, the top line only while it fires,
  and never in `SIGNALS` (no ping). To promote it, drop `young` AND teach `scripts/signal-states.mjs` the fwdPe leg:
  it would fetch `/history/fwdPe.json`, which does not exist, and the whole ping run would fail.
- **Economy charts** (1 Nov 2026, his "other charts where you can apply your creativity while still being robust"):
  v2-only `MiniChart` props, default off so v1 is unchanged. `nice` = y ticks on round numbers (1/2/5 × 10ⁿ, ≤ 6:
  the zero line reads 0.0, not 0.08). `inverted` = an amber fill between the yield curve and zero wherever it was
  under zero, with the word "inverted" where the line stays furthest under zero for the word's width (only when
  it fits: 56 px wide, 12 px deep). The change label never wraps; a tight tab row scrolls sideways.
- **Quits ÷ layoffs** (5 Nov 2026, his "graph we should have on our dashboard"): 4th Economy tile, `fred.quitsLayoffs`
  = FRED JTSQUL ÷ JTSLDL (full history, 2000→). Backups like the spread: BLS (JTS000000000000000QUL/LDL, the publisher)
  → fredgraph CSV → /tmp/KV last-good (`CARDS_BY_SERIES`); the outage merge keeps it out of `horsemen`. In the
  health-check N/A sweep (`TOP_LEVEL_FRED_CARDS`). FRED now loads 19 series.
- **Not built on purpose**: signal dots on the SPY chart, tap-a-number "ping me at X".
- Tests: `app/v2/__tests__/page.test.js` (`the top line`), `components/__tests__/LeadCombos.test.js`,
  `components/__tests__/RiskCards.test.js`, `lib/__tests__/pulseVerdicts.test.js` (`asCards`).

- **Volatility card (`VixYear` + `lib/vixYear.js`, 1 Nov 2026, his "be more creative with the vol chart"):** VIX's year on
  its fear zones (under 15 calm, 15–20 normal, 20–30 nervous, 30+ fear; the scale always spans 15–20), the line colored by
  the zone it is in (SVG gradient with hard stops), the peak flagged with its day, and how much SPY really moved dotted
  beside it (1-month realized vol from `/api/spy` `chartHistory`, the table's RV21 formula). Days come from `/api/vol`
  `vixYearDates`; an older saved copy has none → VIX alone, "1Y ago / 6M / Now". CBOE's VIX file also has NYSE holidays:
  that day keeps SPY's last move (a bar over 4 days older is not that day's). Tests: `lib/__tests__/vixYear.test.js`.
  The dotted line is inked by which way SPY went over those same 21 sessions (his "see if SPY moved up or down", 1 Nov):
  green up, red down, gray within ±1% (`moveDir`, so it doesn't flicker around zero), a horizontal SVG gradient with
  hard stops halfway between days (`ink`); the key and the tap readout add the month's move (`SPY moved 11.7 ▲2.1%`).
  **After spikes** (button left of More, red while VIX is 30+; his "what happens to SPY after massive vol spikes… a month
  later or 3m or 6m", 1 Nov): `components/VixSpikes.js` sheet, math in `spikeStudy` (`lib/signalStudy.js`). A spike = VIX's
  first close at 30+ after 91 calm days (`signalEpisodes`); each row = one spike, newest first (peak = highest close in the
  3 months after, number + bar), cells = SPY 1M/3M/6M/1Y later (each exactly `signalStudy`'s window; dashed blue = still
  running), on top the median and how often SPY rose, each vs any day. Tap a row → its year as a line (the newest opens).
  Data: `public/history/vix-daily.json` (FRED VIXCLS daily since 1990, written by `scripts/bake_vix_ratio.py` with the
  ratio file, quarterly) + the card's own year (`vol.vixYear`) + `spy.chartHistory` after the files end. SPY starts 1993,
  so the first spike is Oct 1997 (20 spikes on 1 Nov 2026). Tests: `lib/__tests__/signalStudy.test.js`, page.test.js.

### ⚡ Loading speed + robustness (`lib/cdn.js`, `lib/loadJson.js`, `app/page.js`) — 2026-09-26
Before: every route ran cold on every visit (all `no-store`), and the page waited on ONE
`Promise.all` of 8 feeds, so nothing showed until the slowest (`market-extra`, ~5 s cold)
answered. Three fixes, each safe on its own:
1. **Edge cache for healthy answers (`lib/cdn.js`).** `serve()` (and the hand-rolled
   `sheets` + `fear-greed` Layer 1) add `Vercel-CDN-Cache-Control: max-age=X,
   stale-while-revalidate=Y` from `CDN_POLICY` (prices + sentiment + jev-pills ≤10 min with max-age 330 s, just over the 5-min refresh so
   the next refresh HITs; Polymarket ≤1 h, rubber band + history ≤2 h, other daily data ≤3 h —
   a test pins these caps; raised 21 Oct 2026 for the Vercel Active CPU cap). Vercel
   strips that header at the edge; the browser still sees `cache-control: no-store`.
   **Degraded = 2-min edge copy only (`DEGRADED_MAX_AGE`, no swr; was never cached until
   24 Oct 2026):** anything with `_meta.stale` / `hasErrors` / `fallback`; a source
   label containing `(fallback)` (the Lambda-primary routes' direct-source answers — the
   same marker `health_check.py` reads); every last-good / last-resort / fallback tier;
   `jev-pills` when Jev or a sibling route failed; `sheets` when the VIX tag fell back to
   the sheet's own value. **Never cached:** every `?_fail=` request (on routes that parse faults); and
   every route without a policy row (`last-run`, `assessment`). So a degraded answer is retried by the
   next 5-min refresh, never pinned. **Off-hours** (market not open) the ≤10-min price rows
   get max-age up to 6900 s, capped so max-age + swr ends at the next open (none in the 5 min after a close). Check it: repeat `curl -sI <url>/api/spy` → the
   second shows `x-vercel-cache: HIT`.
2. **Cache busting.** The edge key includes the query string. The page's refresh button
   and the **R** key send `?_t=<now>` (always live); the automatic refresh (5 min while the US market is open, 30 min otherwise:
   `lib/marketClock.js refreshMs`) and the
   first load don't (fast). `scripts/health_check.py` always sends `?_t=` — a health probe
   must test the live route, never the edge copy. `FactorRow` busts on the same signal.
3. **Progressive feeds (`app/page.js` `FEEDS` + `pending`).** Each of the 8 feeds sets its
   own state the moment it answers; each card shows its skeleton only while ITS feed is
   pending. "Updated" stamps once spy/sheets/fg/fred are in; the status footer waits for all 8.
   `jev-pills` is asked for only after spy/sheets/fear-greed/fred/vol land: the route reads
   those siblings over HTTP, and asked in the same second they all MISSed and ran twice;
   asked after, its reads HIT the edge copies (21 Oct 2026).
- **`getJson` (`lib/loadJson.js`) never throws:** 60 s timeout (abort), one retry after
  1.5 s on a network error / unreadable JSON / 5xx (a final 5xx body is still parsed — the
  legacy routes send error JSON), no retry after a timeout (a hung route would just hang
  twice). `null` → the card keeps what it had. `FactorRow` reads through it too.
- **An error boundary around every card** (`ErrorBoundary resetKey={refreshTick}`). A
  malformed payload crashing a card's own render used to blank the WHOLE page (a card's
  internal boundary can't catch its own JSX). Now only that card shows a small "⚠️
  Component Error" box, and it retries on the next refresh. `refreshTick` counts finished
  refreshes (`lastUpdated` is per-minute, so two refreshes in one minute looked the same);
  it also drives `FactorRow`'s `refreshKey`, and a manual refresh skips the row's 60 s
  refetch floor. `app/__tests__/page.test.js` pins this with `{}` payloads.
- **Fonts:** a `<link>` + `preconnect` in `app/layout.js` `<head>`, not a CSS `@import`
  (that chained 3 round trips before any text painted). Not `next/font`: 41 literal
  `'JetBrains Mono'` references in CSS/inline styles would all need rewriting.
- **Measure, don't guess:** time `spy_price` visible (the `$` price in the SPY card),
  first contentful paint, and each `/api/*` time + `x-vercel-cache`, headless, 3+ runs
  (medians — cold starts vary 5–10 s).

### 🧭 Page QoL: jump menu, keyboard, phone timeline — 2026-09-26
- **Jump menu (`components/JumpNav.js`).** A round button bottom-right, shown after 500 px of
  scroll. It lists every section on the page that actually rendered (`[data-jump="Label"]`),
  plus "↑ Top". Esc or the backdrop closes it; reduced-motion users get an instant jump. A
  `display:contents` wrapper has no box, so the jump target is its first child. **To add a
  section:** put `data-jump="Name"` on its outermost element. That's all.
- **R = refresh everything, live** (skips the edge cache). Ignored while typing and with
  Cmd/Ctrl/Alt (Cmd+R stays the browser's reload).
- **Factor timeline keys:** ←/→ (↑/↓) step through the enabled windows, Home/End jump to
  the ends; one roving tab stop. On phones the timeline scrolls sideways under a fade
  mask; the active window scrolls itself into view.

### ⚡ Instant open · 📈 What moved · 📱 phone polish — 2026-09-26
- **Instant open (`lib/snapshot.js`).** Every page feed (plus `/api/factors`; the vol
  card reads the page's `/api/vol` feed, fetched once per refresh since 21 Oct 2026) saves its last good answer in this device's localStorage
  (`fd:snap:v1:<build>:<feed>`, ~1 MB total, 3-day max age). The key carries the deploy's
  commit (`NEXT_PUBLIC_VERCEL_GIT_COMMIT_SHA`, 'dev' locally) so an old-shape copy never meets
  new code; `purgeOldSnaps()` drops other deploys' copies on open. The next
  visit paints those numbers before the first frame (a layout effect), then each feed swaps
  to live as it lands. **A saved copy never passes for live:** each card showing one has a
  dashed outline and a "🕐 10:42" tag (`[data-cached]` in globals.css), the header reads
  "🕐 Saved 10:42 · loading live…", and fresh-print marks stay off while any of
  history/fred/extra/sheets is a saved copy. Blocked storage = the old skeleton load.
  - **A failure answer never replaces or overwrites a saved copy.** Every route answers
    200 with its own fallback body, often with no `error` field (`{fx:{}…}`, `tickers:[]`,
    `value:null`, all 'N/A'). `isLiveAnswer(feed, body)` in `lib/snapshot.js` holds one
    test per feed — add one when you add a feed.
  - "Updated … ago" is stamped only when at least one feed returned a live answer: an
    all-failed cycle (offline, a phone waking up) leaves "🕐 Saved 10:42 · no live data
    yet". A refresh asked for mid-fetch (reconnect, pull) is queued, not dropped.
  - To tag a new card: put `data-cached={saved('feedKey')}` on its `.card`. A component
    behind a `display:contents` wrapper gets `className="saved-wrap"`, the same
    `data-cached`, and `...savedVar('feedKey')` in the wrapper's style (the wrapper has no
    box, so it hands the label to its card as the `--saved` CSS variable).
  - Tests: `jest.setup.js` clears localStorage before every test, or one test's saved
    copy hydrates the next.
- **What moved (`components/WhatMoved.js` + `lib/whatMoved.js`).** One line under the
  header: the 5 biggest moves since the last close, ranked by **move ÷ that series' own σ
  of daily changes (last 60)** so units compare fairly ("× a normal day"; ⚡ at ≥ 2×). Tap
  a chip → scrolls to its card (`data-jump` label) and flashes it. Sources:
  - SPY, 10Y, Oil, Gold, BTC: the payload's own `dailyChange`, σ from its own `history`.
  - VIX: `/api/vol` `vixDay` (`lib/volRegime.js`) — today's level (live quote if newer)
    vs the last close before it, from the same CBOE → CNBC → FRED → Yahoo series as the
    table. F&G: CNN `previousClose` — only when `_meta.source` is CNN or RapidAPI (the
    route's VIX proxy would repeat the VIX chip; its stale cache is an old move).
  - **Market date** = newest of VIX's as-of and SPY's last chart date. A slower feed
    (FRED DGS10 is a business day behind) may trail it by ONE business day and then shows
    its weekday on the chip ("10Y +7bp Thu"); further behind, it is dropped. A move dated
    after the market date but not after New York's today (BTC's weekend) is tagged too
    ("BTC Sun"); a UTC-dated bar past New York's today (BTC on a weekday evening) is not.
  - Backup σ for VIX and F&G: `/api/history` `moves` (history sheet cols AK, BO); F&G
    falls back to `FG_SIGMA_BAKED` = 4.78 (measured from CNN graphdata, 268 days to
    2026-09-25) until col BO has 20 changes.
  - **Never use the history sheet as a "last close" baseline.** Its Date column is the
    GitHub runner's UTC date, so the 22:00 ET run is stamped the NEXT day and a date's
    last row is the 10:00 ET intraday snapshot. Using it made Friday's VIX move −6.6%
    instead of −5.1% (caught 2026-09-26). σ from it is fine (same scale).
  - Dollar and USD/BDT are not ranked: their live payload has no history, so there is no
    trustworthy last close. Unrankable series, stale quotes (> 5 days) and moves that
    round to zero are left out, never guessed. The strip holds its line (`is-waiting`)
    while its feeds load, then renders nothing if nothing moved.
- **Phone polish (`components/PhonePolish.js`).**
  - `UpdatedAgo`: "Updated 3 min ago" ticks every 15 s in its own component (the cards do
    not re-render) and turns amber past 10 min. Desktop also shows the clock time.
  - `OfflineBanner`: a sticky bar while `navigator.onLine` is false ("numbers are from
    16:42"); the `online` event runs the same refresh as ↻. The 5-min auto-refresh skips
    its tick while offline.
  - `PullToRefresh`: pull ≥ 70 px (after 0.5× damping) at scrollY 0 → the ↻ refresh
    (edge cache skipped). Sideways swipes, upward drags, a scrolled page, and touches in
    a fixed overlay (modal, jump menu) or a scrolled inner box are ignored. The label
    shows "Refreshing…" until `busy` drops (15 s cap). A second finger (pinch) or a
    zoomed-in page (`visualViewport.scale > 1`) cancels the pull. `html { overscroll-behavior-y:
    contain }` stops Android Chrome's own pull-to-reload from firing too.

### 🕰️ Market clock · 👋 Since last visit · 📈 Tap for 90 days — 2026-09-26
- **Market clock (`lib/marketClock.js` + `components/MarketClock.js`).** A header pill:
  "Open · closes in 2h 10m", "Pre-market · opens in 45m" (from 4:00 ET; before that it is
  "Closed · opens in …"), "Closed (Thanksgiving) · opens Fri 9:30 ET". Computed on the device from the NYSE calendar: no network, nothing to
  fail. All maths in America/New_York (Intl), so it is right from any time zone. Opens
  more than 18 h away read as weekday + 9:30 ET instead of a countdown. It renders
  nothing until mounted (the page is static-prerendered; a build-time clock would
  mismatch), ticks every 30 s, and catches up when the tab becomes visible.
  - **The holiday + 1 pm early-close calendar is hand-copied** from
    nyse.com/markets/hours-calendars (read 2026-09-26, covers 2026–2028). Past
    `CALENDAR_THROUGH` the weekday rule still runs and the pill says "≈". The REMINDER
    test in `lib/__tests__/marketClock.test.js` fails once the calendar reaches less than
    a year ahead (i.e. from 2028-01-01): copy the next year from nyse.com, bump
    `CALENDAR_THROUGH`.
  - "What moved" names its session: "What moved · today" when the market date (see
    above) is today in ET, else its weekday ("· Fri" all weekend) — `movedWhen()`.
- **Since last visit (`lib/lastVisit.js` + `components/SinceLastVisit.js`).** On open, one
  line: "👋 Since Thu 09:05 · SPY +1.3% · VIX −8.0% · F&G +6 · 10Y −5bp · 🆕 Initial
  Claims". ✕ hides it for that visit.
  - Record `fd:seen:v1` in localStorage: plain numbers, per-field `{x, at}`. **Not
    deploy-keyed** (unlike `fd:snap:v1:<sha>:`), so a deploy does not wipe it. `readSeen`
    drops junk fields; every read/write is try/catch.
  - Only LIVE numbers landed on THIS visit are used or recorded: `liveOnly` passes a feed
    as null unless its live answer landed after the baseline was read (`landedAt[key] >
    seenBase.at`). Without this, a tab coming back after an hour compared the numbers
    still on screen with themselves ("SPY flat") and re-stamped them as new (caught in
    review 2026-09-26; `app/__tests__/page.test.js` guards it). Each field is stamped with
    the time ITS feed landed (`mergeSeen(..., landedAt)`, `feedOf`), never a re-render's. F&G only from CNN/RapidAPI; prints only from
    `collectLiveValues` (already drops stale), only `SHEET_METRICS` kind 'print'.
  - The baseline is read once on open, and again when the tab comes back after ≥ 1 h
    hidden. Shown only when that visit was ≥ 1 h ago (a reload is not a visit); a visit a
    week or more ago is dated ("Thu Sep 17 09:05"). Each
    field must have been seen within 1 h of SPY's time on that visit, or it is left out
    (never compared across the wrong gap). Changes that round to zero read "flat". Colours
    are neutral on purpose: this is a catch-up line, not a signal.
- **Tap a number → 90-day chart (`buildChartSeries` / `chartFor` in `lib/marks.js`,
  `useChart` in `MarkProvider.js`, `SeriesChart` in `Delta.js`).**
  - `/api/history` now also returns `series`: `{from, days: 90, v: {key: [90 values|null]}}`
    — one shared day axis for every `SHEET_METRICS` column (~19 KB for 36 metrics), so it
    rides the route's last-known-good (/tmp + KV) and the page's saved copy for free. If
    building it throws, `series` is null and only the charts go (the digest stays fresh).
  - A day's value is its LAST sheet row (the 10:00 ET snapshot — daily snapshots, not
    closes; the popover foot says so). Points that are a ×1000 unit jump against the
    latest are dropped; a metric with < 10 points is left out (its number is not
    tappable).
  - **Basis guard:** `chartFor(series, key, live)` returns null when the sheet's latest
    value is not the number on screen (×1000 jump, or > 50% apart for |live| ≥ 1) — the
    chart must be of the number that was tapped. An N/A number (null, '', NaN) gets no
    chart either: FRED nulls stale values on purpose, the sheet must not bring them back.
  - The line is one neutral cyan (`--mark`), not green/red: "up" is bad news for VIX,
    claims or spreads.
  - Call sites pass `chartKey` + `raw` to `<Delta>`: the economy grid, checklist, Four
    Horsemen, AAII bar, hero values, and the Markets grid. `ExtraMarketsGrid.CHART_KEYS`
    maps tickers (TNX, DXY, CL, GOLD, BTC, the FX pairs) to sheet keys — add a row there
    when a new market row gets a history column.
  - One popover: a single tap (or Enter/Space) opens it; a marked number shows its mark
    AND the chart. The 2nd click of a double-click is ignored (`e.detail > 1`), so a
    double-click opens it once. Tooltips live on the labels, so the two never compete.

### 📜 Long look-back in the popover (decades, not since Mar 12) — 2026-10-10
Rollback: tag `known-good-pre-history-2026-10-10` (= b9fd5d8; the tag message has the
`vercel rollback` URL), or `git checkout known-good-pre-history-2026-10-10 -- dashboard/`.
- **Chips** (`lib/chartRange.js`): 1M 3M 6M 1Y 5Y MAX. A stat shows only the windows SHORTER
  than its history (`rangesFor(spanDays)`), then MAX; a remembered pick it doesn't offer opens
  as MAX (`pickFor`). The old saved `ALL` (localStorage `ftb:chartRange`) maps to MAX. The
  eyebrow counts a 1Y/5Y window as full when its first point is within 40 days of the window
  start (monthly history), else it says "since …".
- **Baked files** (`scripts/bake_long_history.py` → `public/history/<key>.json` +
  `lib/data/longHistoryIndex.json`): `{from, t:[day offsets], v:[5 sig figs]}`, one per stat,
  fetched only when that popover opens (`lib/longHistory.js loadLong`, once per page, a
  failure retries on the next open, never throws). 34 stats, 804 KB on disk, largest 49 KB.
  - **Join:** baked points only strictly BEFORE the cut = the sheet's first point for that key,
    or the index's `sheetFrom` when later. From the cut on, every point is the sheet's. A dotted
    line marks the cut; the foot reads "<source> · snapshots from <cut>".
  - **The history sheet is never touched** (append-only; backfilling would break MAX_ROWS,
    the KV cap and the marks).
  - Each value is computed like the live number (YoY %, Sahm, 4-wk claims, ratios, the 80%-LTV
    30-yr payment) and dated AS PUBLISHED (release-lag shift per stat in `SPECS`, measured from
    the sheet's change days). Daily series older than 5 years are thinned to one point a week.
  - **Self-check:** a stat is refused when the median |baked − sheet| over the overlap exceeds
    20% of its 10-year p10–p90 range, or when a re-bake starts later / has < 90% of the old
    file's points (delete the file first if a later start is on purpose, as for CNN below).
    **Except a `ROLLING` source** (creditSpread, 11 Oct 2026): FRED serves only the last 3
    years of the ICE BofA series, so each quarter's download starts a quarter later and was
    going to be refused from Jan 2027. There the file keeps its older points and the download
    goes after them, once the two share ≥ 90 days and their median gap there is ≤ 5% of the
    range (else refused: a unit or series change). Checked on real FRED data: today's join is
    identical to the file, and a window 97 days later kept 68 older points, same result.
  - `SHEET_FROM`: P/E (sheet switched source 2026-09-05, so multpl is drawn up to then) and
    savings (BEA's annual revision, live 2026-09-30, lifted PSAVERT ~1.5 pts).
- **Sources** (all free, no keys): FRED `fredgraph.csv` (curl's DEFAULT user agent only — a
  custom UA gets reset); CNBC ts-api for DXY, gold, copper (`1Y` daily ~2 y, `10Y` weekly
  dated Sunday → +5 d, `ALL` quarterly dated quarter start → quarter end); CNN graphdata
  (needs `Referer: https://edition.cnn.com/`; the feed opens with 6 months of flat-50 filler,
  dropped, so CNN starts 2021-01-22); AAII `sentiment.xls` (bear − bull, like the pill);
  multpl by-month P/E (1871→). Yahoo 429s and Stooq has a JS wall. **BDT pairs have no long
  source and stay sheet-only.**
- **New popovers:** VIX current + VIX 3M (`CustomIndicatorBar`), and the CNN F&G hero score
  (`SHEET_METRICS.cnnFearGreed`, col 66, from 2026-09-26). The VIX-proxy F&G gets no chart.
- **Re-baked automatically every quarter** (`.github/workflows/rebake-long-history.yml`, 15
  Jan/Apr/Jul/Oct 12:00 UTC): bake → PR → CI → self-merge on green (owner OK'd 2026-10-10)
  → `deploy-dashboard.yml` via workflow_run (only when main moved). **It alerts only when the
  owner must act** (his ask, 2026-10-11), and the run is red exactly then: 🔴 = the bake died
  before its summary (nothing shipped), baked nothing at all, or its PR could not be merged.
  Silent and green = merged, even if a stat kept its old bake (the PR body lists it; that file
  still draws ~2 years of chart and next quarter retries it), or nothing new to ship (a
  same-day re-run). 🟡, still green = the bake's last line `RUNWAY LOW`: a stat whose chart
  would show a gap within a year (file's last day + 730 < today + 365), i.e. a file kept too
  long or a source that still answers but stopped updating. Push, PR create, CI dispatch and
  merge get 3 tries; `NOTHING BAKED` marks a run where every stat failed. **A bot PR merges
  only because `ci.yml`'s `report` job copies the dispatched run's results onto the commit as
  `backend-tests` / `dashboard-tests` statuses** (11 Oct 2026). A GITHUB_TOKEN push starts no
  CI, and a dispatched run's check runs never reach the PR, so until then every bot PR sat
  BLOCKED and the self-merge had never once worked (bankruptcies PR #57 was merged by hand).
  Proven on throwaway PRs protected exactly like main: #65 stayed BLOCKED with dispatched CI
  green; #66 and #67 (UNSTABLE, as a real main PR is, beside its failed 0-job
  `pull_request` run) merged once the statuses were posted. Only the two rebakes can both
  dispatch CI (`actions: write`) and merge (`pull-requests: write`), and `test_workflows.py`
  holds that line: self-improve has `actions: read` and no shell, so its PRs still wait for
  the owner. **main's branch
  protection is strict** (a PR must be up to date to merge) and main takes ~50 commits on a
  busy day, so a PR that main moved past is re-cut on the newest main as a fresh PR (up to 3
  cuts, the old PR closed as superseded): GitHub's token cannot merge main into the old branch
  when main brought a workflow change. It never overwrites baked files that changed on main
  meanwhile (🔴 instead), and if main already has the identical stat files (the owner merged
  an older bot PR while this one waited), it closes its PR quietly. Branches are
  `rebake/long-history-<run id>-<attempt>[-<cut>]`, so a Re-run cuts its own. Checkout takes
  the ref's NEWEST commit, so a Re-run uses the fixed script and today's main (by default it
  would reuse the commit the run was queued at). Each ref has its own concurrency group: with
  one shared group, a push to a PR could cancel a pending scheduled run on main, silently.
  Every 🔴 ends with "once fixed, tap Run workflow" and links the workflow page, because
  `ci_health` warns until a green run on main, and a Re-run would still use this workflow
  file as it was. Only `main` ships: a dispatch on another branch is a dry run (it would
  otherwise self-merge that branch's commits). The bake step is capped at 75 min. Why it matters:
  `/api/history` `series` holds 730 days, so a bake left alone for ~2 years (the first one
  would hit it ~2028-10) leaves a hole between the bake's last day and the sheet window. A PR
  touching the workflow or the bake script dry-runs the bake on GitHub's runners (`ci_health`
  judges main only, so a failing PR or branch run is not a failure). A stat whose source fails is retried once 20 min
  later (`--retry-after=1200`). **CNBC's chart API caches each answer per exact URL, errors
  too, for hours**: `.DXY` `10Y`/`ALL` replayed a 503 from 23:42 until past 09:42 the next
  day and sank all four of PR #61's dry runs, so every bake try adds a unique `&_=` and
  reaches the backend. By hand: `cd dashboard && uv run scripts/bake_long_history.py
  [--dry] [key …]`, or Actions → Rebake Long History → Run workflow. The same run also
  re-bakes the SPY chart's `spy-daily.json` (see Chart helpers). Tests:
  `longHistory.test.js` checks every index row decodes, matches its file and ends after
  2026-03-12; `tests/test_rebake_long_history_workflow.py` runs the notify step against stub
  git/gh/curl for every way a run can end; `tests/test_bake_long_history.py` covers the
  cache-buster, the runway rule and one bad stat not ending the run.
- **Freshness:** unchanged. Baked files are static history; the newest point on every chart
  is still the sheet's, which `/api/freshness` already grades.

### 🧰 QoL ship 6: glance bar · Pulse verdicts · back pill · thumb taps · Markets windows · econ line — 2026-10-04
Twelve client-side upgrades; no `/api` route or feed contract changed. Rollback: tag
`known-good-2026-10-04` (= 210de43). CSS for each lane sits at the end of `globals.css` in
blocks headed `QoL ship 6 · lane A / B / C / integrate`.
1. **Jev card opens instantly.** `lib/snapshot.js` validator `jev` now accepts a saved
   `pills` object, so the card paints from the saved copy with the usual `saved-wrap` 🕐 tag
   instead of shoving the page down when it lands.
2. **What moved fits a phone.** ≤480px the strip wraps to two rows (title + 2 chips, then 3),
   70px tall, placeholder holds the same height. A saved copy there gets a bottom-right
   corner tag (`.moved-strip[data-cached]::before`) instead of the inline one — and drops it
   when the indicator bar below draws its own tag (integrate block), so two 🕐 never stack.
3. **Recession watch reads honestly** (`FourHorsemen.js`, `HorsemenRunup.js`). Rows wrap to
   two lines on a phone; header and run-up rail both use `latestYoY(history, 'pp'|'pct')` in
   `lib/horsemenRunup.js`: the latest print vs the print one calendar year before THAT
   print's date (±7 days), null when unsure. `yearAgoGap` names a missing year-ago print
   instead of "not enough history". The Pulse "Horsemen N/4" count (`horsemenRiding` in
   `lib/pulseVerdicts.js`) calls the same helper — change the card rule, change both
   (parity tests in `MarketPulse`/`pulseVerdicts` tests).
4. **Small wrong labels.** AAII pill: a phone-only caption `.pill-caption` "Bears +11.9 ·
   Sep 30" (orange "⚠ STALE · …" when a week was missed). Horsemen claims/unemployment
   tooltips show their real as-of dates. SPY move says "Fri" off-session. F&G history cells:
   `lib/fgHistory.js` turns 'N/A'/null into "—" (never NaN, never a made-up 0). Yield curve
   hero prints 2 decimals (+0.45%), same as its Pulse chip and the Horsemen spread.
5. **Glance bar** (`GlanceBar.js` + `lib/glance.js`). Fixed glass capsule "SPY 769.64
   ▲0.74% Fri · F&G 31 · 3m ago ↻", z 905. Numbers only from page state (no fetch). Shows
   once `.market-pulse` (else the header) scrolls above the top. **Hidden** while
   `html.sheet-open`, `html:has(.jump-menu)`, `html:has(.offline-banner)`; reduced motion =
   no slide. ≤374px drops the session word, ≤400px a saved copy reads "🕐 22:21". Tap the
   numbers = back to top (noted for the back pill); ↻ = the header's refresh. No SPY = no bar.
6. **Jev pills say why** (`lib/jevWhy.js` `pillWhy`, `JevPills.js`). One plain line under
   each verdict from that pill's fired rows; it never claims more than the badge's number.
7. **Market Pulse = verdict chips** (`MarketPulse.js` + `lib/pulseVerdicts.js`): "Vol calm ·
   Horsemen 1/4 · Curve +0.45% · Bull 7/8 · Dips pay ✓", same numbers/thresholds as each card
   (Rubber band hands its verdict up via `RubberBandRadar onVerdict`). Tap = `jumpToCard`.
   Missing source = no chip; stale = dashed chip with 🕐; a saved copy is said only in the
   chip's title/aria-label (the line's saved-wrap outline marks it; on a phone its corner tag
   is hidden — it covered a chip). Cold open holds "📡 …" until fred AND vol are in (cap
   `PULSE_WAIT_MS` 15 s). Phone line stays 58px: two rows of 26px chips, hit areas 29px
   (meeting mid-gap; a 44px hit would overlap the other row).
8. **Back pill** (`BackPill.js` + `lib/jumpBack.js`). After any jump (What moved chip, Pulse
   chip, ☰ menu, glance tap) "↩ Back to Economy" sits left of the ☰; the spot is kept as
   section + offset (cards landing above don't break it). Fades after `BACK_PILL_MS` 8 s or
   a screen of hand-scrolling. Hidden under `html.sheet-open` and the jump menu. No history
   entries / #hash.
9. **Thumb taps + sheets hold still.** Chart timeframe pills: invisible `.tf-btn::before`
   band (44px tall; z-index on the BUTTON, not the ::before). The tappable hero number is
   lifted above that band on purpose (`.hero-price-section :is(.chartable,.mark)` z 2), so
   e.g. Yield curve "ALL" gets 39px under "+0.45%" — don't "fix" by lifting the pill. Sheet ×
   (`.sheet-x`) 46px. Factor windows 44px tap on a phone. `components/useSheetLock.js`:
   while any sheet is open, **<html> has class `sheet-open` — the SHARED CONTRACT** every
   floating UI hides under (keep `html.sheet-open …` rules in their OWN rule, never in a
   selector list with `:has()`: a browser without `:has` drops the whole list).
   Page scroll locked (overflow hidden + touchmove guard outside `[data-sheet-scroll]`),
   scrollY restored; nested opens counted; `useSheetFocus` traps Tab and returns focus.
   Polymarket sheet closes on Esc. The Jev sheet header (title + ×) is sticky.
10. **Markets say the window** (`lib/marketWindow.js` → `ExtraMarketsGrid.js`). Each change
   is the row's own last two history points, tagged from their date gap: 1–4 days = that
   session's weekday ("Thu") if no session sits between, else "2d"; 6–8 "1w"; 28–31 "1mo";
   89–92 "3mo"; else no tag. Rates in bp (−5bp), prices in %. A trailing weekend/holiday bar
   that repeats the close is dropped (BTC never). No usable number = nothing, never +0.00%.
   Gotcha: yfinance stamps the FX Asia session with the NEXT day, so on Sunday night ET
   USD/CAD, USD/INR can say "Mon" and BTC "2d" — the tag matches the data.
11. **Next econ events** (`lib/econCalendar.js` + `NextEvents.js`, under the market clock):
   "Next · CPI Oct 14 8:30 ET", up to 3 within 14 days, amber on the day. Dates are
   HAND-COPIED (FOMC: federalreserve.gov/monetarypolicy/fomccalendars.htm; CPI + jobs:
   bls.gov/schedule/news_release/cpi.htm + empsit.htm). Never guessed: past `BLS_THROUGH`
   (2026-12-30) CPI/jobs vanish and "Next" drops. **REMINDER tests in
   `lib/__tests__/econCalendar.test.js` go RED** — BLS from 2026-12-17, Fed 6 months before
   `FED_THROUGH` (2027-07-01) — and jest gates /ship: copy next year's dates, bump the
   `*_THROUGH` constants. `.mkt-clock-row` reserves the line's height (no jump on mount).
12. **Readable chart labels** (`components/AxisLabels.js`, MiniChart, SpyChart,
   RubberBandRadar). Tick labels are 10px HTML spans placed over the SVG by viewBox % with
   `pointer-events:none` (the SVG stretches, so SVG text was 4–7px). Only the F&G gauge
   keeps SVG text.
- Pre-existing, not fixed here: desk warm-open CLS ~0.17 (indicator pills grow 77→134px as
  data lands; reserving their height would fix it). Not done from honest-labels: chart change
  labels with unit + window ("▼ 0.69 pts · 5Y"). ("Econ checked …" shipped 2026-10-25.)

### 🛡️ QoL + robustness batch: honest staleness · ● sheet · status line · phone fits — 2026-10-25
Branch `qol-2026-10-25` (30 commits). Theme: **nothing he trades on may look fresher than it
is**, one bad field never blanks the page, and every phone line keeps its key number.
**Staleness on screen (`app/page.js`, `lib/glance.js`, `lib/snapshot.js`)**
1. **Junk SPY move refused twice.** `/api/spy-daily-move` `isMove` (route) and `LIVE_TESTS.spyDailyMove`
   (snapshot) accept only a real `-0.52%`-style string: Sheet B12 `'#N/A'`, `'Loading...'`, blank
   fall through to Finnhub/CNBC/Nasdaq, are never edge-cached as good, never saved. The SPY card
   badge uses `isLiveAnswer('spyDailyMove', …)` too, so an old saved `#N/A` never draws red.
2. **SPY card is "unavailable", never a crash or an endless shimmer.** `LIVE_TESTS.spy` needs
   EVERY number the card draws (current, rsi, ma200, week52High). Card bodies render inside
   `<Body>{() => …}</Body>` so their `<ErrorBoundary>` catches a throw (inline JSX runs in
   Dashboard's render, outside every boundary). Skeleton only while `pending.<feed>`; after that
   `<Unavailable what="SPY">` "SPY unavailable · tap ↻" (= refresh). Same for F&G (`fgOk`: a real
   score, never NaN) and the SPY chart.
3. **A failed refresh keeps the numbers, tagged 🕐.** In `fetchAll` `load`: a non-live answer
   (fallback body OR `null`) with a live answer already on screen marks that feed saved at
   `landedRef.current[key]` (a ref, readable inside fetchAll). Glance bar + footer then say
   "saved 18:42". `null` fetches are now named in the diagnostic log ("[SPY] no answer").
4. **Server-stale copies named.** `staleOf(body)` (`lib/glance.js`): `_meta.stale` (not a VIX
   proxy) → "Thu 16:00" from `lastGoodAt`, or "Wed close" from `asOf` (spyTiers' older-close
   build), date once a week old. SPY card: `data-testid="spy-provenance"` "⚠ STALE · cached Thu
   16:00" / "⚠ STALE · Wed close". Glance bar: `glanceAge({updatedAt, saved, stale})` → stale (the
   OLDEST of SPY, its move, F&G) beats saved (`saved('spy','spyDailyMove','fg')`, not `anySaved`)
   beats "just now". ≤400px with the ● dot the stale label drops its time (`.glance-stale-time`).
5. **Header.** "Updated" stamps once spy/sheets/fg/fred are in (`core` promise + `stamp()`), so a
   hung market-extra no longer holds "Loading live data" 60 s; still only when ≥1 feed was live.
   `EconChecked.js`: "Econ checked 18:57" (today) / "Fri 18:57", device time via `savedLabel`
   (it is when /api/fred ran, NOT the data's date); tap → `newestPrint(fred)` "newest print:
   Copper/Gold · Oct 24" (fresh numbers only, date read at UTC noon). "AI-powered" copy removed.
6. **Refresh bar** fills over `refreshMs()` (5 min open / 30 closed) from `lastFetchRef`, memoised
   on `lastUpdated` so a re-render never restarts it.
**Feeds (`/api/market-extra`, `lib/marketExtraTiers.js`, `lib/servedFreshness.js`)**
7. **10Y/2Y from Treasury when newer.** The Lambda's are FRED, a session late; the route asks
   `tiers.tnx/t2y` (one shared CSV, 30 min fetch cache, fault `?_fail=treasury`) and swaps in a
   strictly newer `lastDate`; source log "US Treasury (fresher)". Never replaces a null Lambda value
   (that is the fill path).
8. **Weekend oil keeps Friday's move.** `dropPhantomBar` (oil, gold, USD/CAD, USD/INR; never BTC,
   which trades at weekends) drops an off-session last bar that only
   repeats the prior price (CNBC dates Friday's settle Saturday, change 0.00); `cnbcMetricFrom`
   dates such a quote by `settleDate` (`lib/sources.js cnbcQuotes` now passes it). A Sunday-evening
   futures price differs, so it stays.
9. **Freshness grades live payloads by their own dates.** `liveAsOfMs`: `served:market-extra` =
   oldest of 10Y, 2Y, oil dates; `served:fear-greed` = its `asOf`. `bondClosed` covers Columbus Day
   and Veterans Day (weekday, or Mon 12 Nov after a Sunday) so no-yield days stay green. No date →
   the old input-age grade.
**● sheet + footer + phone fits**
10. **● N opens a list** (`MarksSheet.js`, mounted once in page.js). Header chip and glance ● call
   `openMarksSheet()` (MarkChip.js); rows from `useMarkList` (MarkProvider.js) = the SAME `markFor`
   rule as the count, biggest relative change first, "Sahm Rule 0.03 → −0.00 · Economy". Tap = close,
   then scroll + `jump-flash` + back pill AFTER the sheet lock lets go (`go` effect). Finds the
   number by `Delta`'s `data-mark-key`. Portalled to body (backdrop-filter trap). The old
   `jumpToNextMark`/`resetMarkCursor` cursor is gone.
11. **Status footer = `StatusLine.js`** (`statusFeeds(bodies, saved)`): one line, "✓ feeds live"
   only when all are ok; a saved feed = amber "🕐 FRED: saved 10:42", a non-live body = red "⚠ SPY:
   no data", both tappable (`jumpToCard`, Sheets → new `data-jump="Indicators"`). Problems sort
   FIRST (phone scrolls sideways). FRED count is real (17/17), never the old hard-coded 18/18.
12. **Phone fits (≤480/400/640px).** Factor caption short form keeps its date (".factor-cap-short"
   "… lags · Oct 23"); What moved row fades its last 24px; ☰ fades on scroll down (`is-hidden`,
   back on scroll up / 900 ms rest, never while open; page gets 80px bottom room); glance bar drops
   the session word while ● shows (`.has-mark`). Jev Conflict line says "in an uptrend" once
   (`lib/jevWhy.js`). `sahmFromHistory` rounds to 2 dp (+0), never "-0.00".
**Traps, don't regress**
- A sheet error string is not a move: keep `isMove` in BOTH the route and snapshot.js.
- Card JSX that dereferences payload fields goes inside `<Body>` under its boundary, never inline.
- Glance age precedence is stale > saved > at; its `saved` is ONLY its own three feeds.
- `liveAsOfMs` must keep the bond-holiday walk, or Columbus/Veterans Day nights go red.
- `useMarkList` and `useMarkCounts` must share `markFor`, or the chip count and the list disagree.
- Every footer/glance/caption line stays one line (`nowrap`; scroll sideways, never wrap).
**Test:** `cd dashboard && npx jest` (new or extended: StatusLine, MarksSheet, EconChecked, JumpNav,
marketExtraTiers, servedFreshness, spyDailyMoveRoute, glance; page.test.js covers fallback-keeps,
null-refresh, Unavailable, spy-provenance) + `npm run build`. Live: `?_fail=treasury` on
`/api/market-extra`; Playwright `route()` a 500 / `{value:'#N/A'}` / `_meta.stale` body, check
the SPY card + glance bar at 390px and desk width. `jest.config.js` runs the gate on
`Asia/Dhaka` unless `TZ` is set (market maths is New York's whatever the device's clock).

### 🔸 AAII direct (`/api/aaii` + `lib/aaii.js`) — 2026-09-27
AAII no longer flows through a Google Sheet. The old chain (sentiment-scraper GHA →
sheet `1zQQ2am1…` E2 → `/api/sheets`) was retired because the sheet writer's
service-account key leaked; the sheet stays as frozen history — **never read it again**.
- **Tiers** (`fetchAaiiLive`): aaii.com `sent_results` table (strict cell regex, loose
  sum-checked pass; needs a browser UA — a bare curl UA gets 403) → Substack archive
  JSON → post JSON → Substack RSS (`insights.aaii.com`). Both ported from
  sentiment-scraper Tier 0 / Tier 2. **Proven reachable from Vercel 2026-09-27.**
  Substack prose has no date: survey date = the last Wednesday before the post day.
- **Cache:** 3 h per instance (`/tmp` `lg-aaii-live`), then live, then last good ≤ 21 d
  (`_meta.lastGood`). Edge row `aaii` in `lib/cdn.js`. `stale` is recomputed from
  `as_of` on every read (> 9 days = a missed week).
- **Never goes backwards (2026-10-09):** the newest survey ever served lives in Upstash KV
  `ftb:aaii:newest`. A live tier answering with an OLDER survey week loses to it, and KV is read
  before the 3 h instance cache. Why: aaii.com 503'd the day after printing 7 Oct (−1.3), the
  Substack still had 30 Sep (11.9), and the pill silently reverted while the history sheet kept
  −1.3 (which also hid the pill's tap chart: chartFor refuses when sheet ≠ screen).
- **🍎 Mac backup tier:** `scripts/aaii-mac/aaii-macromicro.mjs`, launchd
  `com.jalal.aaii-macromicro` (Thu 13:30 + 17:30, Fri 09:30 + 14:00). Opens MacroMicro chart
  20828 in REAL Chrome (headless and Vercel both get Cloudflare's challenge; a parked headful
  window passes), parses "Latest Stats", converts release Thursday → survey Wednesday, rounds to
  AAII's one decimal, and — only when the week is strictly newer — commits
  `dashboard/lib/data/aaiiNewest.json` to main via the GitHub contents API (`gh`, the Mac's own
  login; no KV/Vercel secrets on the Mac — `vercel env pull` blanks the Sensitive KV vars anyway).
  The push redeploys Vercel; `resolveAaii({ baked })` serves the file over any older live week
  (ignored once its week is > 21 days old). Pill label then reads `· macromicro`. Log:
  `~/Library/Logs/aaii-macromicro.log`. `--dry-run` reads only. Tests: `node --test` there.
  Pin playwright-core to a version that drives the installed Chrome (1.48 did not drive Chrome 154).
  **aaii.com first (26 Oct):** before MacroMicro the job reads aaii.com directly (Imperva 503s
  Vercel's IPs, not the Mac's; 60 s timeout × 3 tries, it can take 40 s) and commits a SAME-week
  aaii.com copy over a MacroMicro one. `beats()` in lib/aaii.js: same week, aaii.com wins over a
  live Substack read — keep both rules in step, or the "primary = aaii.com" fleet row goes red.
- **Contract (other repos read it — do not rename):** `GET /api/aaii` → 200
  `{bull, neutral, bear, diff, as_of, source: 'aaii.com'|'substack', stale, _meta}`;
  `diff` = bear − bull as `"15.40%"` (the exact string the sheet's E2 held). Total
  failure → **503 `{error}`**, never made-up numbers (deliberately NOT `serve()`).
- `/api/sheets` lays the same resolver over whichever sheet layer won: `AAIIDiff` (same
  string) + `AAII {bull, neutral, bear, as_of, source, stale, lastGood}`; AAII down →
  `'N/A'` + `hasErrors`; stale/last-good → `hasErrors` (so no edge cache, and
  `endpoint_sheets` warns). The old FRED UMCSENT "AAII proxy" in Layer 4 is gone (it
  was a different number wearing the AAII label). The pill shows "Survey Sep 23 ·
  aaii.com", or "⚠️ STALE · survey …".
- Faults: `aaii_http`, `aaii_substack`, `aaii_rss`, `aaii_lastgood`
  (`/api/aaii?_fail=aaii_http` proves the Substack tier). Health check probes `aaii`.
  Tests: `lib/__tests__/aaii.test.js`, `aaiiRoutes.test.js` (fixture = the real table,
  saved 2026-09-27), `components/__tests__/CustomIndicatorBar.test.js`.

### 🛟 Layered backups (every stat) — 2026-10-09
Rule: every number has ≥2 independent live sources, then saved copies, then an honest
"Unavailable". **A saved or lagging value is never labelled live**: it carries
`_meta.stale` / `staleFields` / `staleMetrics` and the card shows an orange "🕐 / ⚠ STALE".
- **`serve()` (`lib/store.js`) tiers:** live → /tmp last-good → **KV last-good**
  (`ftb:lg:<key>`, Upstash via `KV_REST_API_URL/TOKEN`, label `KV last-good (<savedAt>) ← <origin>`)
  → lastResort (Sheet) → fallback. KV writes: background (`lib/background.js`), ≤1 per
  key per 60 min per instance, never for partial/stale payloads (`isPartialPayload`).
  Test mode (`?_fail=`) never writes /tmp or KV.
- **Serve faults:** `tmplg` (/tmp only), `kvlg` (KV only), `lastgood` (both), `sheetlkg`.
- **SPY** (`lib/spyTiers.js`): Lambda → Polygon+Finnhub spot (3Y from Nasdaq bars) →
  Nasdaq+CNBC → Nasdaq → Yahoo → saved. Faults `lambda,polygon,finnhub,nasdaq,cnbc,yahoo`.
  The Nasdaq 3Y top-up lines up on Nasdaq's newest bar (its daily table lags Polygon a session in the
  evening); never require the two newest bars to match again (17 Nov 2026: 3Y N/A, fault matrix 77/78).
  Daily move: Lambda → Finnhub → CNBC → **Nasdaq quote** (`nasdaq`, dated) → Polygon → Yahoo → saved.
  (Polygon free never has today's bar and Yahoo 429s Vercel, so they rarely answer.)
- **market-extra** (`lib/marketExtraTiers.js`, per metric): fresher origin first — oil
  CNBC → FRED, 10Y/2Y US Treasury → FRED, mortgage Freddie Mac PMMS → FRED. FRED older
  than 3/4/13 days → `staleIfOld` marks it stale. Missing metrics fill from /tmp then KV.
  Faults `gold_api,treasury,pmms,cnbc_cl,cnbc_dxy,dxy_computed,fawaz_bdt,erapi,…`.
- **fred**: claims/unemployment/curve `fred → hm_treasury → hm_bls → hm_dol → hm_fredcsv`;
  copper `cg_cnbc → cg_westmetall (LME cash) → cg_fred → …`; P/E `pe_multpl → pe_computed → pe_yahoo`;
  P/E **computed** (`pe_computed`): CNBC `.SPX` (→ FRED SP500) ÷ multpl EPS (→ saved spEps),
  tile says "computed", ahead of Yahoo only while the EPS quarter-end is ≤ 200 days old (else after it); Yahoo
  (SPY P/E × 1.07) is an estimate: tile "est.", as-of = the last close (20 Dec 2026); the old FRED `PE10` CAPE tier was a phantom (no such series) and is gone.
  multpl is demoted the moment its page date is behind the newest close ≥ 6 h old (the `pe` freshness
  rule); never widen that to a day count: a 5-day leeway froze the tile on 2 Nov (tripwire in peRatio.test.js).
  EPS multpl. **sheets** per field: `sheets_main → sheets_alt → sheets_cboe/vix_cboe →
  sheets_fred/vix_fred (stale-flagged) → sheets_cache → sheets_kvlg`. **fear-greed**:
  `cnn → rapidapi → saved CNN index ≤24 h → fg_yahoo/fg_cboe/fg_fred` (VIX proxy, `_meta.proxy`
  + UI label; it read 81 vs CNN 45 on 2026-10-09) → saved index ≤3 days. **jev-pills**: missing inputs → verdict `unknown`, never a calm default.
- **Nightly guard:** `scripts/fault_matrix.py` (launchd `com.jalal.ftb-fault-matrix`, 21:40 daily,
  log `~/Library/Logs/ftb-fault-matrix.log`) runs 75 checks on prod (72 + the split relay, 14 Nov 2026; + 3 own relay cases, 28 Nov) and pings 📡 only on a FAIL.
  Add a case there whenever you add a tier.
  Catch-up: `com.jalal.ftb-fault-matrix-catchup` (01:40, `--catchup`) re-runs ONLY when the log's
  last line isn't `=== N/N passed ===`, and prints nothing on a skip — keep it silent, or the
  fleet row (which grades that last line) breaks (22 Oct 2026). Every --catchup run appends one line to its OWN
  `~/Library/Logs/ftb-fault-matrix-catchup.log` — the blackout guard's proof it ran; drop it and a clean night reads "01:40 missed" (26 Oct). Its FAIL card goes out quiet (`disable_notification`): 21:40 already rang.
  In-run re-try (4 Nov 2026): a failed case is re-checked ONCE, alone, 30 s later — same expectation, never loosened;
  a pass prints `(re-try; 1st try: …)`, a repeat prints `(failed twice)`. A live→copy FAIL carries the route's
  `_meta.messages` as `why:` — keep `fallbackMove`'s thrown error listing EVERY tier (not `slice(-2)`).
  A `fred … live` FAIL ending "upstream down: FRED serving its maintenance page" = FRED itself is
  down (HTTP 200 HTML, API and fredgraph CSV alike; 21 Oct 2026): the route is right to serve the
  stale copy + live Horsemen. Not a regression; it clears when FRED is back. The reason is in
  `/api/fred` `_meta.messages` ("Series failed: … Unexpected token '<'").
- **Freshness:** `/api/freshness` also reports `served:<route>` for spy, spy-daily-move,
  market-extra, fred, sheets, fear-greed (`lib/servedFreshness.js servedCopyItem`): a saved copy
  older than the newest NYSE close (past 6 h grace) or nothing served → red in the fleet row.
  A LIVE market-extra / fear-greed ages from its own dates (`liveAsOfMs`, 2026-10-25).
- **3Y convention (decided 2026-10-09): same date 3 years back.** `SPY_DAILY_MOVE` (n8n) already
  uses it; `SPY_INDICATORS` B5 switched 2026-10-10 (formula in "SPY waterfall" above; only read
  when the Lambda's yfinance, Polygon AND Nasdaq all fail).
- **Proof:** live fault matrix 2026-10-09 (each route: one tier off, all live off, + /tmp,
  + KV) → every row either a real number with the right label, or "Unavailable".

### 🧱 Robustness audit — 1 Nov 2026 (his "make it more robust: all stats, all calculations, everything")
Each rule has a tripwire test named in its commit (`audit A1…D11`).
- **SPY** (`/api/spy` `lambdaDoubt`): a Lambda answer in S&P index points (FRED rows) or with price / 200-day / chart on
  different scales is never served; a Sheet answer, or a newest bar older than `latestSessionDate`, goes behind the
  bar-computed tiers. The Lambda never puts a Finnhub SPY spot on FRED rows; Polygon `limit=50000` (1000 + asc kept the
  OLDEST bars). A spot joins bars only when they reach the session before it. `/api/spy-daily-move` needs a trailing `%`.
- **market-extra:** per instrument the newest-dated price wins (Lambda `_resolve`, route `withQuote`); FX/gold weekend
  dates count as Friday, BTC trades 24/7; gold's live quote is gold-api spot, never CNBC `@GC.1`. The Lambda's DXY gives
  way to CNBC's real `.DXY`; its FRED oil / 10Y / 2Y / mortgage get `staleIfOld` (`FRED_STALE_DAYS`). `cnbcHistory`
  keeps one bar per date. `/api/breadth`: a ticker behind the newest close gets one uncached CNBC refetch (`bust`); a pair still behind 6 h after the close (`SERVED_COPY_GRACE_H`, the freshness rule) is labelled stale, never saved as last-good. Never widen it back to a session (9 Nov: Friday bars served live for 78 h). Daily feeds exactly one session short: the close comes from `cnbcQuotes` only when the quote is dated that session (source `…+quote`; 27 Nov half-day: CNBC daily bars stuck on the 25th). Never append an undated or older quote.
- **`/api/fred`:** merge base /tmp → KV → Sheet (none → the live shape, cards unavailable); the series loop is capped at
  15 s so the Horsemen repair keeps its time; a failed series' cards come from last-good stamped `stale:true`; claims /
  Sahm are recomputed after a BLS/DOL repair; `findByMonthOffset` ±35 days or none; `housing6moAvg` undefined under 6
  points; a multpl P/E page over 5 days old is demoted (served last it is `peStale`, through the
  live-over-cache merge too, and the tile wears 🕐); a cached page that does not parse gets one uncached refetch.
- **Dateless sources** (sheet cell, scraped page) are cross-checked against a dated one (sheet VIX vs the CBOE close:
  15% market closed, 25% in session; a 25% in-session miss still stands live when the value sits inside today's
  CNBC .VIX low–high, a real spike day, 5 Nov 2026; that range check runs with NYSE closed too, since Cboe
  computes VIX overnight: 23 Nov 2026 a right Monday-dawn sheet was thrown out after a Friday spike) or their own page date before they count as live. In session the VIX tag says
  "prior close <date>" and is `live:false`. Sheet LKG `staleDays` = real age; over 30 days → none. A last-good copy is
  never re-saved to /tmp (that stamps savedAt = now on old data).
- **Inputs that are proxies or `stale:true`** count as missing in Jev pills; a missing input is "unknown" in the
  assessment, never a default reading.
- **Calculations:** a combo's asOf = its oldest leg's date; v2 AAII 20+ is bullish to 6 months after its survey
  (`AAII.as_of`, as v1), so it fires with `/api/history` down and a stuck one runs out.
- **Cards:** a failed feed says unavailable (v1 econ lines, Markets "tap ↻", Four Horsemen / Recession watch, USD/BDT
  when its history file fails too), never an endless shimmer: a skeleton waits on `loading`, never on "no data"; "Updated" is
  stamped only when a core feed (SPY, sheets, F&G, FRED) landed live.
- **Freshness rows:** fred, sheets and fear-greed grade a live answer flagged `hasErrors` / `stale` as unserved; vol and
  breadth grade by their oldest row date; polymarket by its `timestamp`, 6 h cap (no item when Unavailable).

### 🧮 Computed signals: NotSoBoring + FrontRunner (`lib/signals.js`) — 2026-10-10

The two strategy pills are no longer read from Google Sheets first. `lib/signals.js`
computes them from daily prices with the sheets' exact logic; the sheets are backups.

- **FrontRunner** = "Robinhood - Ultimate Frontrunners" `Sheet1!K2`, a nested IF over 16
  RSIs (RSI 9 of QQQ SPY IOO XLP VTV XLF VOX CURE RETL LABU SOXL FNGU TQQQ TECL UPRO, RSI 50
  of VIXY), ported verbatim (`frontRunnerDecision`). The sheet's inputs (column G) were typed
  in by an n8n job that **stopped on 2026-08-24**, so the sheet is frozen. Wilder RSI on
  Nasdaq raw closes reproduced all 16 of that day's inputs to the cent (2, 4 and 10 years of
  history alike). Inputs are rounded to 2 dp before the comparisons, like the sheet's. K2 has
  a dead branch (`H2>82.5` inside the `H4>79` arm can never fire); kept as-is.
- **NotSoBoring** = "TMF - TQQQ - Composer Daily Triggers" `'Trading Days'!I2`: TMF's 10-day
  max/min drawdown vs 8.5%, a ±8% open-to-open big-move flag, and "D and E unchanged on a
  normal day → yesterday's state". Matched the sheet on every full-window day (8/8 incl. the
  OFF→ON flip on 2026-10-07); TMF opens/closes equal GOOGLEFINANCE's to the cent. The sheet's
  'Original' tab only looks back ~25 calendar days, so its bottom rows use truncated windows.
  Harmless for I2, but don't validate against those rows.
- **Prices:** Nasdaq historical (3 y, keyless) → CNBC daily bars (`cnbcHistory`, ~500 raw bars,
  equal to Nasdaq's; CNBC's chart cache 503s per symbol+range — XLP/XLF on `3M` 2026-10-11,
  SPY on `1Y` — so an empty answer tries `1Y` then `6M` before failing; that cache holds an
  error per exact URL for hours and a unique `&_=` param gets past it, as the long-history
  bake does — not used here yet) → Yahoo `adjusted:false` (blocked from Vercel when 17 calls land at once,
  seen 2026-10-10; kept as the last try) per ticker, plus ONE
  CNBC quote call for all 17 tickers that adds today's session as a bar (the SPY RSI rule).
  All or none: if any ticker in a signal lacks today's quote, the plain closes are used, so
  the 16 RSIs always describe the same day. A completed session's official bar is never
  overwritten by a quote. ~1 s warm.
  A tier whose newest bar is short of the latest completed session is NOT taken: the next tier is
  tried and the freshest wins (30 Nov 2026: Nasdaq skipped the 27 Nov half day, CNBC had it; FrontRunner
  sat STALE on 25 Nov). Don't go back to "first tier with ≥60 bars wins" (replay test in signals.test.js).
- **Cascade** (`lib/sheetsCascade.js`): NotSoBoring = computed (live) → sheet → computed
  (stale) → /tmp → KV → N/A. FrontRunner = computed (live or stale) → /tmp → KV → frozen
  sheet, **always flagged stale** (`backups`, pill says "⚠ STALE · frozen sheet") → N/A. Live
  = built from at least the latest completed session. A close-based value is saved with
  savedAt = that close. The computed tier is capped at 12 s so it never holds the VIX answer.
  `_meta.fields.<signal>.detail` carries the 16 RSIs / TMF max, min, drawdown, watch-out level.
- **KV write never wipes (2026-10-19 audit):** the per-field KV last-good is a merge write.
  `readKvRecord` (via `defaultKv.read`) tells "KV unreadable" apart from "key empty"; on an
  unreadable KV `persistLiveFields` SKIPS the SET instead of writing only this run's live
  fields over every other field's last-good.
- **Faults:** `?_fail=signals` (tier off → sheets), `signals_nasdaq` (→ CNBC), `signals_cnbc`,
  `signals_yahoo`, `signals_spot` (no live today bar). `scripts/fault_matrix.py: signals_agree()` checks nightly that
  both are computed and current, that NotSoBoring equals the live sheet, and that the CNBC
  backup gives the same answers.
- **Telegram brief:** `bot/fetchers.py: fetch_signal_pills` reads both from `/api/sheets`
  (marked `⚠️ STALE` when the dashboard says so), sheet CSVs only as the fallback, the
  FrontRunner one marked `⚠️ frozen sheet`. Don't port the math to Python: one formula, one place.

### VIX pill fear/greed tag (`/api/sheets` + `lib/vixFearGreed.js`)
The VIX pill in `CustomIndicatorBar.js` shows a `current | threeMonth | fearGreed` triple
(e.g. "14.43 | 17.48 | GREED13"). `current`/`threeMonth` still come straight from the
Google Sheet (`GOOGLE_SHEETS.VIX`, gid `790638481`, cells A2/B2). `fearGreed` (the
"GREED13"-style tag) has been written into that sheet's **C2** once a day by a separate
repo, **vix-fear-greed**, which the owner is retiring — the computation (added
2026-08-28) is now folded into the dashboard itself so the pill keeps working once that
repo is deleted (it may still exist and still be writing C2 today; treat it as gone).
- **Formula** (`lib/vixFearGreed.js: fearGreedTag`, matches the retired repo's
  `fear_greed.py` exactly): `sma50` = 50-day rolling mean of VIX daily closes, `latest` =
  most recent close, `pct_diff = (latest - sma50) / sma50`, `score =
  round(abs(pct_diff)*100)` capped at 99 and zero-padded to 2 digits, tag = `FEAR<score>`
  if `pct_diff > 0`, `GREED<score>` if `pct_diff < 0`, else `NEUTRAL00`. Only the trailing
  50 valid closes matter (a rolling mean's last value depends on nothing earlier), so
  `computeVixFearGreedTag` fetches FRED `VIXCLS`'s newest ~280 observations (plenty of
  buffer for the odd missing `.` print) rather than a literal 1-year window.
- **⚠️ FRED runs a trading day behind — that is why CBOE is the primary tier.** The
  retired repo read yfinance `^VIX` (same-day). Verified 2026-08-29: FRED's newest
  `VIXCLS` print was Thu 08/27 (14.51 → `GREED12`) while Friday's real close of 14.43
  gives `GREED13`. Making FRED primary would have been a silent one-day regression on
  both the pill and the Telegram brief. `computeVixFearGreedTagFromCboe` reads CBOE's
  own keyless daily-history CSV (`cdn.cboe.com/.../VIX_History.csv`) with the SAME
  `parseCboeCsv` helper `/api/vol` already uses.
- **Source cascade** (`resolveVixFearGreedTag`): **CBOE-computed (primary, same-day)** →
  **FRED-computed** (fallback; correct formula but typically one trading day stale) → `'N/A'`.
  **C2 tier REMOVED 2026-10-09** (dashboard and bot): nothing reliable writes C2 any more. **Which source won
  is always named in `_meta.messages`** — the fallback never silently looks identical to a
  healthy computed reading (§7's governing principle: a fallback that satisfies the caller
  unnoticed is a false negative). Verify on prod after any change here with
  `?_fail=vix_cboe` (forces the FRED tier) and `?_fail=vix_cboe,vix_fred` (forces the
  sheet tier).
- **The Telegram brief consumes this route, not the sheet** (added 2026-08-29).
  `bot/fetchers.py: fetch_vix_row` fetches `URLS['DASHBOARD_SHEETS']`
  (`/api/sheets`) and takes `current`/`threeMonth`/`fearGreed` from it, falling back to
  the sheet CSV only if the dashboard is unreachable or returns `N/A`s. **This is why the
  bot must never go back to reading C2 first:** once vix-fear-greed is deleted nothing
  writes that cell, so it would serve a frozen tag forever with no error and no alert.
  One formula, one place — the site and the brief cannot disagree.
- **The tag is NOT passed through `clean_val()`.** That helper strips trailing digits
  because the FrontRunner cell arrives as `"BIL (T-Bill ETF)1"`; applied to the tag it
  also ate the score, so `GREED13` reached Telegram as bare `GREED`. The digits ARE the
  signal (13 ≈ VIX sitting 13% under its 50-day mean). Fixed 2026-08-29; `tests/
  test_vix_source.py::test_brief_keeps_the_fear_greed_score` pins both halves (score
  kept, FrontRunner artifact still stripped).
- **Don't confuse this with `/api/fear-greed`** — that route computes CNN's unrelated
  0–100 "EXTREME FEAR…EXTREME GREED" index (a different gauge, feeding a different
  component) and shares no code with this tag despite the similar name.
- Once vix-fear-greed is fully deleted and C2 stops being refreshed, the sheet fallback
  tier becomes permanently stale — harmless to leave as a dead tier (it degrades to
  `'N/A'` once the cell goes empty) rather than ripping it out, unless it gets confusing.

### Polymarket "Market Sentiment" board (`/api/polymarket` + `PolymarketTable.js`) — 2026-10-11
Three slices of polymarket.com, with **sports and esports dropped from all three**. Every source
is public and keyless. The Lambda (`bot/fetchers.py:fetch_polymarket_board`, **primary**) and
the Vercel fallback (`dashboard/app/api/polymarket/route.js:directBoard`) hold the **same
curation** (same feeds, filters, sports regex, topic table and row shapes), so change both
together. `/api/polymarket?debug=compare` prints both side by side (needs header
`x-assessment-secret` = env ASSESSMENT_SECRET; without it the param is ignored).
1. **📈 Macro** = polymarket.com/dashboards/macro: Gamma `/events?tag_slug=` for `macro-graph,
   macro-single, macro-fed, macro-inflation, macro-jobs, macro-unemployment, macro-geopolitics`
   (that order, de-duped by slug), top **6**. Tile = the leading outcome's `label` + odds + a
   ~30-day sparkline from the CLOB (`clob.polymarket.com/prices-history?market=<token>&interval=1m
   &fidelity=720`, ≤40 points). `change` = odds − the first spark point (so the number and the line
   agree), else Gamma's `oneMonthPriceChange`. **Tags that answer with no open event at all are
   an outage** (`sources.macro` null → "Macro odds unavailable", `hasErrors`, health warns),
   never a quiet day: the dashboard always has tiles. On 11 Oct 4 of the 7 tags were already
   empty (their 2024–25 events closed) and 5 of the 6 live tiles end by Jan 2027, so expect
   to re-point `PM_MACRO_TAGS` / `MACRO_TAGS` when Polymarket restocks the dashboard.
2. **🔥 Trending** = the front page's hand-picked cards: Gamma `/events/keyset?…&order=featuredOrder
   &ascending=true&featured_order=true` (the exact call the homepage makes). It is ~2.5 MB, over
   Next's 2 MB data-cache limit, so the JS side fetches it with `revalidate: 0`. Kept in
   Polymarket's own order, minus sports and the 5-minute "Up or Down" coin flips, top **12**, then
   minus any event already shown as a Macro tile. Row = title + the two likeliest outcomes (a
   single-market event reads "Chance") + 24h change (shown at ≥1 pt) + total volume.
3. **⚡ Breaking** = the "Breaking News" page: `polymarket.com/api/biggest-movers` (the site's own
   feed, with each market's 24h history). Anything also in `?category=sports` is dropped. Keeps
   open markets with volume ≥ **$50k** and a 24h move ≥ **5 pts**, up or down (a collapse is news
   too). One row per event, biggest move first, top **10**. **Backup** when that feed fails, or
   when none of its markets survive (a changed shape is likelier than 25 unusable markets): Gamma
   `/markets?order=oneDayPriceChange`, both directions, `volume_num_min=50000`, minus
   `sportsMarketType` / `gameStartTime` / past-`endDate` markets, with a 24h CLOB sparkline
   (`interval=1d&fidelity=30`).

**Payload:** `{trending, breaking, macro, sources: {trending, breaking, macro}, source, timestamp,
error, _meta}`. `sources.<list>` names the feed that served the list (`featured`;
`biggest-movers` | `gamma`; `macro-tags`). It is **null when all of that list's feeds failed**.
So the card can say "Quiet day: no market moved 5+ points" (empty list + a source) apart from
"Breaking moves unavailable" (null). Topic emoji: first match wins in `_PM_TOPICS` / `TOPICS`
(elections are claimed before geopolitics).

**Route:**
- **Lambda first** (10 s cap). Its answer is accepted only with a non-empty `trending` and no
  `error`, so an old `{bets}` Lambda is rejected.
- **Missing lists are filled directly.** A list the Lambda left empty with a null source comes
  straight from Polymarket, and its source reads e.g. `biggest-movers (direct)`. The top-level
  `source` stays `Polymarket API`.
- **Breaking upgrade.** When the Lambda settled for the Gamma backup (`sources.breaking:
  'gamma'`; polymarket.com may refuse an AWS address), the route tries the site's own feed from
  Vercel. If that works, the source reads `biggest-movers (direct)`. If not, the Lambda's Gamma
  rows stay.
- **Lambda down** → the direct board, labelled `Polymarket Gamma API (fallback)`. The
  `(fallback)` marker is what health_check's `lambda_primary_path` and `isDegraded` read.
- **`_meta.hasErrors`** = some list had no source at all. That answer is never edge-cached and
  never stored as last-good.
- **Total failure** → `serve()` serves the /tmp, then KV, last-good copy.
- **Every direct call is capped as a whole** (headers + body) by `makeGet`. `fetchJson`'s own
  timeout stops at the headers, and Next doesn't pre-read a revalidate-0 body. Without the cap,
  a stalled 2.5 MB keyset body would outlive the function and turn serve()'s answer into a 504.
- **Both sides skip one bad row instead of failing the whole list.** Python sends the
  dashboard's browser headers (`_PM_HEADERS` = `DEFAULT_HEADERS`).
- **Faults:** `?_fail=lambda,gamma,tmplg,lastgood`.

**Card:**
- Macro tiles on top, then Trending | Breaking side by side (one column ≤800 px), each showing 6
  rows with a "Show all N" button.
- Tap anything → `MarketModal`: every outcome, the sparkline (start → now, ▲/▼ pts) and the
  `/event/<slug>` link.
- Odds read like Polymarket's (`<1%`, `>99%`).
- `normalize()` still draws an old `{bets}` last-good copy as Trending.

Retired 2026-10-11: the `volume1wk` pool and the 8-row curated board (odds bands, 2-per-topic
cap, longshot cap). The front page already curates, and it does it better.

### ✦ Fresh Print Marks (`/api/history` + `Delta.js` + `lib/marks.js`)

Marks a number whose change is NEWS, so the owner can scan the page and see what moved.
Design doc: `docs/superpowers/specs/2026-08-25-fresh-print-marks-design.md`.

**The rule is CADENCE, not diff.** Measured over 167 days of the history sheet, the columns
split cleanly: 17 change <0.2×/day (they only move when an agency publishes, so a change IS
the news → `●` print mark), 5 change 0.35–0.67×/day (only a 2σ day is news → `⌃`/`⌄` move
mark), the rest change daily (never marked). The measured rate sits beside every entry in
`SHEET_METRICS` as its justification. **Do not derive the class at runtime** — a series
frozen by a dead upstream looks "slow" and would then fire loudly on recovery.
Result: **52% of days nothing lights at all.** That silence is the feature.

**Two clocks, and they must not be confused.** `/api/history` reads the sheet's DAILY
SNAPSHOT and returns only what history can know (`baseline`, `heldFrom`, `runs`, `sigma`).
`markFor()` compares that against the **live** value. Deciding the mark inside the digest is
wrong twice over: the sheet is a 10am/10pm snapshot, so a print landing at 8:30am would go
unmarked for hours, and before today's row exists the comparison degenerates to a row
against itself.

**Five traps, all of which bit during implementation:**
1. **Precision.** The scraper writes rounded values (`-0.56`); `/api/fred` returns full
   precision (`-0.559`). Comparing them directly lit SIX metrics every single day, all
   false. Compare at the sheet's stored precision (`decimalsOf` → `compareDp`, floored at
   2 dp). Regression-tested with the real observed pairs.
2. **Timezone.** `todayET()` is pinned to `America/New_York`. The route runs on Vercel in
   UTC while the sheet's dates come from an ET cron — a naive `new Date()` picks the wrong
   baseline every evening between 8pm and midnight.
3. **Stacking context.** The popover MUST be portalled to `document.body` with
   `position: fixed`. `.card` sets `backdrop-filter`, which creates a stacking context; an
   absolutely-positioned popover is trapped inside it and the next card paints over it. A
   test asserts the popover is not a descendant of its trigger.
4. **Chip vs. page.** The cards refuse to mark a stale/unavailable value; `collectLiveValues`
   applies the SAME `fresh()` filter. Without it the header chip claimed "4 new prints"
   above a page with no marks on it (seen on a Sheet-LKG load).
5. **Unit + sentinel changes in the history.** 2026-03-18 switched units
   (`212000 → 212`); rows before 2026-05-08 use a bare `0` as a missing sentinel. Both are
   rejected (`isUnitJump`, `parseValue`) or they light false marks.

**NOT markable, deliberately:** `spEps`, `horsemen.unemployment/bankruptcies/claims`.
`/api/fred` ships full `history[]` for them, but that is a list of OBSERVATIONS, not daily
snapshots — its newest point IS the current value, so a mark could never fire, and an
observation is dated to its period and published weeks later so its date says nothing about
when the print arrived. Marking them needs four new far-right scraper columns.

**Failure mode is invisible.** If `/api/history` fails, the digest is empty, no marks render,
and every number reads exactly as it does today. A wrong mark is far worse than a missing one,
so `isGood` rejects an empty digest rather than letting it claim "nothing changed".

### `market-extra` + the status footer (where a "red" bug lived)
- `/api/market-extra` is Lambda-primary, then fills only the metrics the Lambda returned
  `null` from **direct sources** (Polygon for FX/gold/BTC; FRED for oil/rates; ER-API →
  Frankfurter → Fawaz for USD FX rates; Coinbase → CoinGecko → Kraken for BTC; computed
  cross-rates for INR/BDT/CAD pairs). It **never overwrites a good Lambda value**, and **must
  reconcile `_meta` after backfilling** (drop the stale "unavailable: N" note, recompute
  `hasErrors` + the count from what's *still* missing). If you skip this, the page-bottom
  status footer shows red even when every metric was filled.
- The footer (`components/StatusLine.js`, `.system-status-bar`) colors each source from its
  route's `_meta`/`source` string: red if `hasErrors`/Failed/Static/Stale, yellow for
  degraded sources (FRED proxies/VIX proxy/cached), green otherwise. **Green must mean
  the data is actually healthy** — don't hardcode a status; derive it. (Note: `buildSpy` in
  `/api/spy` returns `hasErrors:false` on a *full validated build* — a degraded source is
  conveyed by the source label only; hard-coding `hasErrors:true` once made SPY perpetually red.)

### 🪢 Rubber Band Radar (`/api/rubber-band` + `RubberBandRadar.js` + `scripts/rubber_band.py`)
- Five daily regime dials ("is dip-buying still paying?"). **The maths runs OFF-platform**: a
  launchd job on the owner's Mac mini (`scripts/rubber_band_nightly.sh`, weekdays 18:30 ET)
  computes the snapshot from yfinance QQQ closes + Composer backtest curves and publishes it
  to a secret gist (`EXTERNAL_URLS.RUBBER_BAND_GIST`). Vercel only relays it; the Lambda is
  not involved. Research record + every threshold: `docs/rubber-band.md`. Do not change a
  threshold without re-running the record.
- **Every session or no snapshot (23 Dec 2026):** Yahoo served 22 Dec's QQQ close as null, the row was dropped and
  RSI read 21 → 23 Dec as one bar. `run()` now refuses (raises: last night's snapshot stays, the run fails and alerts)
  when any NYSE session among the last 15 finished ones is missing (`missing_sessions`, holidays in `NYSE_HOLIDAYS` =
  `dashboard/lib/marketClock.js`, a test fails on drift; extend both together). `fetch_qqq_closes` fills a missing LAST
  day from the same reply's quote (`history_metadata` regularMarketPrice) only when the quote is dated that day.
- **Percents publish at 4 dp (23 Dec 2026):** `_pct` (every `*_pct` of a dial + the history lines) keeps 4 decimals so a
  page rounds once (3 dp then `toFixed(2)` showed −0.0547% as −0.06%). Colours use the raw fraction; the re-entry check
  (`defensive_trigger.py`, edge > 0.2) reads the published 4 dp value.
- The route is never-throw via `serve()`; a snapshot older than 4 days is served with
  `_meta.stale` (a missed nightly run — nothing on Vercel can fix that). Health check:
  `check_rubber_band`. The Telegram brief carries one optional 🪢 line
  (`fetch_rubber_band_line`) that must never fail the brief.
- Alerts (colour change or failed run) go to the owner's alert thread from the Mac mini,
  chat id via the launchd env — never in the repo.
- The Mac's fleet check greps the wrapper's last line `=== exit 0 / evaluate 0 ===` exactly
  (github-notion-sync `fleet_health.py`, rubber-band row). Change that echo → change the row too
  (its roster test reads this script and fails on drift; 26 Oct a reworded line turned a good run red).
- **Card layout (10 Oct 2026 redesign, owner: "make it intuitive").** Top to bottom: one big
  answer (hero: "Stay invested" / "Go defensive…", from `defensive.mode` then verdict colour);
  **the 3 tripwires** (slow, rip, machines — the only dials that fire the trigger) as plain
  questions ("Do dips bounce back?") each with a which-side-of-zero gauge, a 3-year mini chart
  (slow and rip; red wash on the danger side) and a **fuse** (bad/hot days of 45, machines red
  closes of 5); the two look-only dials (fast, age) as chips; then the trigger as a 4-step rail
  with "you are here". Machines box leads with "N of M legs inside their limits"; each leg's bar
  fills toward the limit that trips first (line or worst completed drawdown — same rule as
  `colour_machines` in `scripts/rubber_band.py`). Tap/double-click/Enter any box → its ELI5
  panel (one at a time). Styles are `.rb-*` in `app/globals.css`; testids `rb-dial`,
  `rb-dial-<key>`, `rb-explain-<key>`, `rb-hedge-check`, `rb-mode`, `rb-trigger-rule` are pinned
  by the tests.

### 🧭 Jev regime pills (`/api/jev-pills` + `/api/breadth` + `JevPills.js`) — added 2026-09-19
- Five pills under Market Pulse — regime, recession, breadth, hedges, conflict — plus a
  "since yesterday" chip. Full contract + exact rule thresholds: `docs/jev-pills-BRIEF.md`.
  Written by the DeepSeek Harness from that brief; reviewed by Claude.
- **Rules ALWAYS decide first** (`lib/jevBrief.js: ruleVerdicts`). Jev (TypeSafe, one REST
  call per refresh, `lib/jev.js`) may override a pill only with confidence ≥ 0.6; every
  failure (no `TYPESAFE_API_KEY`, timeout, HTTP error, unknown verdict) = the rule verdict,
  shown as `rule`. Jev has NOT been calibrated on market regimes (its proven strengths are
  page-state and yes/no facts) — the daily log + `scripts/jev-score.mjs` exist to score it
  after ~30 days; until then treat `Jev` pills as an experiment running beside the rules.
- **Pill report card (17 Nov 2026):** `node dashboard/scripts/bake-pill-record.mjs` replays every day since 2000 through the real `ruleVerdicts` → `lib/data/pillRecord.json` (bundled; the popup's "Track record" table). A day counts only when ALL of that pill's inputs exist (junk spread = FRED from Nov 2023, F&G from 2021, so Regime/Conflict say "too short"). Re-run after any threshold change.
- **Weak pills KEPT (17 Nov 2026, Jalal's call):** Breadth, Hedges, Conflict showed no edge (or too little data) in the report card. He kept all 5; each of those popups shows a yellow "⚠ Weak signal" line (`weak:` in `components/jevExplain.js`). Do not cut them or drop the line without asking; update the line if a re-bake changes the verdict.
- **17 Nov 2026: Jev CUT from the pills (Jalal's call).** Production env `JEV_PILLS=rules`: rules decide every pill, no Jev call, headers read "Rule · <date>". Jev disagreed on 3 of 5 pills at 49–64% and was never calibrated. Do not set it back to `on`.
- **Kill switch:** Vercel env `JEV_PILLS=off` → route answers `{ enabled: false }`, the
  component renders nothing, the page is exactly the pre-feature site. `rules` = no Jev
  call. Git tag `pre-jev-pills` marks the last commit before the feature.
- Data to Jev = public market numbers only (FRED, CNN F&G, CBOE vol, SPY, ETF ratios,
  AAII spread). NEVER the sheet's custom indicators (`NotSoBoring`, `FrontRunner`) or
  anything from `/api/rubber-band` — `buildState` has a test for this.
- `/api/breadth`: RSP/SPY, IWM/SPY, XLK/XLU, HYG/LQD ratios, Polygon (`POLYGON_KEY`) →
  CNBC keyless backup → last-good; fault gates `breadth_polygon`, `breadth_cnbc`.
- Daily log + yesterday baseline live in Upstash (`KV_REST_API_URL`/`KV_REST_API_TOKEN`,
  keys `ftb:jev:*`); missing KV = no baseline chip, `logged:false`, nothing breaks.
- Tap-to-detail (2026-09-19, `docs/jev-pills-BRIEF-v2.md`): every pill is a button; the
  popup (`JevPillModal.js`, portalled to `<body>` because `.card`'s backdrop-filter traps
  `position:fixed`) lists the payload's `factors[pill].rows` — one row per input with its
  value, threshold, fired flag — plus `pills[pill].jev` (Jev's raw answer, even when the
  rule won). `pillFactors` mirrors `ruleVerdicts` and a consistency test keeps them equal;
  change a threshold in BOTH or that test fails. ≤640px = one-column tappable rows.
- Telegram: `bot/jev_line.py` adds one optional 🧭 section ONLY when the Lambda env var
  `JEV_PILLS_URL` is set (hand-managed, §2 config drift). Unset = brief unchanged; any
  failure = line omitted, never a failed brief.
- **Repair cascades** (2026-09-19, v3.1): four pill inputs that `/api/fred` can leave
  null — or not deliver at all (a FRED outage made that route ~18 s and the pills route
  waits 10 s for a sibling) — have a repair layer: `lib/jevInputs.js` (pure cascade) +
  `repairPillInputs()` in the route + `lib/jevStore.js` (last-good). Tiers, in order:
  T10Y3M → FRED API → **Treasury** daily-yield CSV (`10 Yr − 3 Mo`, by header name,
  = FRED's number to 2dp) → fredcsv → last-good. NFCI → **Sheet** (`dashboard_lkg` snapshot,
  `checklist.nfci`) → fredcsv → last-good. Claims → horsemen.claims.history (4-wk avg,
  `horsemen`) → Sheet (`indicators.claims`) → fredcsv → last-good. Sahm →
  horsemen.unemployment.history → Sheet (`indicators.sahmRule`) → fredcsv → last-good.
  The four run in parallel; one Sheet fetch is shared. **`fredcsv` is the documented
  phantom** (works locally, hangs on Vercel) — v3 shipped 2026-09-19 morning relying on it
  and `?_fail=fred` on prod returned n/a for all three (`fredcsv:err`); `fredGraphCsv` is now
  1 try × 5 s so an outage path stays inside the sibling timeout. Chicago Fed's own NFCI
  CSV was probed and REJECTED (file ends 2026-04-24 at every URL). **Last-good = /tmp + KV**
  (`ftb:jev:lg:<key>`, 14-day max age, rewritten only on change or every 6 h) and is SEEDED
  from the sibling's value on every healthy call — before v3.1 it was never written on a
  healthy day, so the tier was empty exactly when needed. Inputs the sibling serves are
  left alone (`fred-route`). `_meta.inputSources` names the winner per input,
  `_meta.inputTried` shows every tier tried with the error text; the popup shows a
  "Backups in use" line when any source is not `fred-route`/`fred`. Faults: `hm_<tier>` (`hm_fred`, `hm_treasury`, `hm_sheet`,
  `hm_horsemen`, `hm_fredcsv`) apply here AND in the sibling; `jev_lastgood` switches the
  pills' last-good off; the sibling's `lastgood` / `sheetlkg` are NOT applied here on purpose,
  so `?_fail=fred,lastgood,sheetlkg,hm_bls,hm_treasury` empties the sibling and shows these
  tiers carrying the pills. `fred` kills the sibling's API tier. `export const maxDuration = 30` on the
  route (outage path ≈ 10 s sibling + ≤ 15 s tiers). Prod proofs 2026-09-19: see
  `docs/jev-pills-BRIEF-v3.md` §"v3.1 proofs". Tests: `jevInputs.test.js`,
  `jevInputsTiers.test.js`, `jevStore.test.js`, + repairPillInputs tests in
  `jevPillsRoute.test.js`, + component tests in `JevPills.test.js`.

### 🧬 Factor row (`/api/factors` + `FactorRow.js` + `lib/factors.js`) — added 2026-09-26
A thin strip under the top indicator bar: **Value (VLUE), Momentum (MTUM), Quality (QUAL),
Small caps (IWM), Low vol (USMV)**, each as a **price ratio vs SPY** — the number is how far
$1 in the factor ETF is ahead of/behind $1 in SPY over the window; the sparkline is that
ratio over time, 0 (dashed) = window start. One timeline control (1M 3M 6M YTD 1Y 3Y 5Y 10Y
│ 20Y 30Y 40Y, remembered per device in localStorage) drives every chip; the window's leader gets a green
top accent; mouse hover / keyboard focus on a chip → the caption line explains it (no
tooltips: they bleed off 68px phone chips). **Click / tap a chip → that ETF's Yahoo Finance
page in a new tab** (`yahooUrl`, 2026-09-26; the placeholders carry tickers so it works
before data lands). Self-fetching, refetches on the page refresh tick, hides itself if the
route has no factors. Math cross-checked 2026-09-26 against Nasdaq raw closes: every window
for all 5 factors matched to the cent.
- **Price basis, on purpose.** No keyless datacenter source serves dividends (Yahoo adjclose
  is 429 from Vercel), and mixing adjusted + unadjusted vendors would change the basis
  mid-series. `yahooChart(..., { adjusted:false })` exists for this. Dividend gap between
  these ETFs ≈ 1 pt/yr; the UI says "price ratio".
- **Layers, deepest last.** Per ticker RECENT daily (must be ≤5 days old to win): CNBC `1Y`
  (~2y daily) → Nasdaq historical (keyless, ~10y DAILY in one call) → Polygon (2y; free tier
  5 req/min, so deliberately not first) → Yahoo 10y/1d (phantom from Vercel; free
  best-effort, never counted). Per ticker LONG history (only the part older than the recent
  series is used): CNBC `5Y` weekly → Nasdaq → Yahoo → baked weekly
  (`lib/data/factorsBaked.json`). Route: /tmp last-good → **Upstash KV** `ftb:factors:lg`
  (`lib/factorStore.js`, own no-store client, written once per asOf per 6h) → the all-baked
  payload. An all-baked produce() is NOT `isGood` (a warmer cache wins); a stale payload is
  served but never stored.
- **CNBC weekly traps.** Bars are dated by the week's SUNDAY but carry the FRIDAY close
  (verified 105/105) → shifted +5 days. The newest weekly bar is a moving snapshot and can
  stay WRONG after the week ends (IWM read 285.58 on Sat 2026-09-26 vs a 281.97 Friday
  close) → `weeklyToFriday` drops every bar from the last 7 days.
- **Timing + quota guards (review 2026-09-26).** New tiers stop starting at 18 s; tiers
  already in flight are capped at 23 s (then produce() throws → /tmp → KV → baked), because
  a Vercel 504 at 30 s would skip serve() entirely. CNBC runs `tries:1` here. Polygon's key
  is SHARED (5 req/min) with spy / spy-daily-move / market-extra / vol / breadth, so this
  route spends at most 2 Polygon calls per invocation, one reserved for SPY. A STALE live
  payload is not a live win (`isFreshGoodPayload`): a fresher /tmp or KV copy beats it,
  and it is still served when no cache exists. The long/recent seam is checked: a jump
  beyond `MAX_BAR_MOVE` (a split the bake predates) drops the long part.
- **Fault gates:** `fx_cnbc`, `fx_cnbcw`, `fx_nasdaq`, `fx_polygon`, `fx_yahoo`, `fx_baked`,
  `fx_kv`, plus serve()'s `lastgood` and `sheetlkg` (= skip KV here). `_meta.fallback` is
  true whenever any non-primary tier served; `_meta.source` names the tier per ticker.
- **Health check:** `check_factors` (scripts/health_check.py) warns on fallback / cache /
  stale / baked and is critical when the row would be hidden.
- **Bake refresh:** `node scripts/bake-factors.mjs` (from `dashboard/`). While any live
  daily tier works a bake stays useful for ~2 years; it refuses to write a smaller bake.

**20Y / 30Y / 40Y (`lib/factorsLong.js`) — added 2026-09-26.** The ETFs only start in
2011–2013, so the long windows use the **Ken French Data Library** (Dartmouth, free, no key)
research portfolios instead, monthly back to 1963-07:

| Chip | Research proxy (value-weighted, monthly %) | File |
|---|---|---|
| benchmark | whole US market = `Mkt-RF` + `RF` | `F-F_Research_Data_Factors` |
| Value | large-cap value `BIG HiBM` | `6_Portfolios_2x3` |
| Momentum | large-cap momentum `BIG HiPRIOR` | `6_Portfolios_ME_Prior_12_2` |
| Quality | large-cap high profitability `BIG HiOP` | `6_Portfolios_ME_OP_2x3` |
| Small caps | smallest 30% of stocks `Lo 30` | `Portfolios_Formed_on_ME` |
| Low vol | calmest 20% of stocks `Lo 20` | `Portfolios_Formed_on_VAR` |

- **Different basis, said out loud.** Long windows are TOTAL return (dividends in) vs the
  whole market, not price vs SPY; they lag ~1–2 months (the library updates monthly). The
  summary line says "research portfolios vs whole market, total return, through <month>",
  and the focus caption names the proxy and adds a per-year figure (`(1+rel)^(1/yrs) − 1`).
  More than 4 months behind → the caption gets the same orange "🕐 stale ·" prefix as
  any stale window.
- **Math:** compound exactly `12 × years` monthly returns, from the END of the base month to
  the end of `through`; `rel = F/B − 1`. Cross-checked 2026-09-26 against an independent
  Python run on the raw CSVs (Value 20Y: 240 months, +641.05% vs +772.74%, rel −15.09%);
  `factorsLong.test.js` pins those numbers while the bake is through 2026-08.
- **Parsing traps:** each zip holds ONE CSV with several tables — the FIRST monthly table is
  value-weighted (the parser refuses an equal-weighted first table); `-99.99` = missing
  (throws); the annual table's 4-digit years are ignored (monthly rows are 6-digit
  `YYYYMM`). `unzipFirst` is a tiny zip reader (EOCD → central dir → local header, stored or
  deflate); a non-zip body (e.g. an HTML error page) throws.
- **Layers:** live zips via `proxyFetch` with Next's data cache (`revalidate` 7 days, 8 s
  timeout, all 6 in parallel, started before the ETF tiers so they add no wall time) →
  the committed bake `lib/data/factorsLong.json` → no long windows (the 8 short windows
  still show; `_meta.messages` says why). The newer of live/bake wins. `validLong` gates
  both (≥481 months, no gaps, finite, > −100%). `attachLong` never throws and runs on every
  tier, including the all-baked fallback and a KV last-resort copy.
  `payload.long = {through, start, source: 'live' | 'baked <date>', provider, basis, benchmark}`.
- **Fault gates:** `fx_kf` (skip live Ken French), `fx_kfbaked` (skip the bake). Both →
  8 windows, no `long`.
- **Health check:** `check_factors_long` → finding `factors_long`: warn when `long` is
  missing, >4 months behind, or served from the bake (Dartmouth unreachable from Vercel).
- **Bake refresh:** `node scripts/bake-factors-long.mjs` (from `dashboard/`, ~5 s). Refuses
  to write a bake older than the committed one. Re-bake a few times a year so the fallback
  stays close.

### 🩺 Freshness endpoint (`/api/freshness` + `lib/servedFreshness.js`) — 2026-10-02
Fleet contract v1: `GET /api/freshness` (no auth, `no-store`) returns ONLY pipeline names +
ages in hours — `{"app","v":1,"items":[{name,inputAgeH,servedAgeH,graceH,maxAgeH?}]}`. It
fetches the SAME public routes the page reads (edge cache + last-good included), so it
measures what is SERVED, not whether a writer ran. The fleet monitor (github-notion-sync
`fleet_health.py`) judges red: `inputAgeH > graceH` and served older than input + 0.25 h, or
`servedAgeH > maxAgeH`. Sibling fetch failure → 500 `{"error"}` (rubber-band/history); a served:* route the probe
  can't read is retried once (`servedSibling`) then graded null WITH `why: "probe fetch failed: …"` — never swallow that error again (25 Nov: bare "(none)").
- `rubber-band` — Mac launchd (weekdays 18:30 ET) → gist → `/api/rubber-band`. input = newest
  NYSE close (`lib/marketClock.js` calendar, early closes); served = close of the snapshot's
  `asOf`; `graceH` 8 (early close waits 5.5 h for the run, + the 2 h edge cache).
- `history-sheet` — financial-dashboard-history scraper (GHA `0 14,2 * * *`) → Sheet1 →
  `/api/history` (marks, What-moved σ, tap charts). `/api/history` now carries
  `_meta.newestRow {date, rows}` (UTC date; 1 row = 02:00 run, ≥2 = 14:00 run too).
  `maxAgeH` 30 = one dropped GHA run + queue delay stays green, two in a row go red.
- `fwd-pe` — FactSet's weekly Earnings Insight PDF → `/api/fwd-pe` (route reads it itself). input = the newest
  report FOUND (`seen`, even one that would not parse), served = the newest report on screen (`latest.date`),
  both at 13:30 ET of the report day; `graceH` 6 (two 3-hourly looks), `maxAgeH` 30 days (FactSet skips up to
  4 weeks around holidays and late August). A changed PDF layout = seen moves, served does not = red in 6 h.
- `pe` (1 Nov 2026) — the Market Valuation tile's trailing P/E inside `/api/fred`. `served:fred` grades only the
  FRED series, so a frozen multpl page or CAPE standing in stayed green there. served = the P/E's own
  `peRatioAsOf` (multpl's intraday page stamp → that day's close; computed tier = its S&P close; Yahoo = fetch
  time); CAPE or no P/E = null. input = newest NYSE close; `graceH` 6.
- `served:factors` + `served:jev-pills` (27 Dec 2026) — the Factor row and the Regime pills, graded like served:*:
  factors = oldest of `asOf` + every `factors[].asOf`; pills = oldest of `_meta.dataAsOf` spy / breadth / vol (FRED +
  credit are monthly/weekly, left out). AAII needs no row of its own: a survey > 9 days old, a last-good copy or no
  AAII sets `/api/sheets` `hasErrors`, so `served:sheets` goes red with `why: "AAII is STALE …"`.
- NOT covered (no timestamp in the served value): `/api/sheets` (NotSoBoring / FrontRunner /
  VIX sheet cells) and the Lambda's Telegram brief built from them.
- Tests: `lib/__tests__/servedFreshness.test.js` (real producer shapes; fresh=green, stale=red).
- **Timeout order (21 Oct 2026):** `/api/freshness` `TIMEOUT_MS` (50 s) must stay above every served route's own budget (`/api/fred` `FRED_BUDGET_MS` 40 s) and the fleet probe (65 s) above freshness's `maxDuration` (60 s) — else a slow cold fred reads as "served nothing" (red). Tripwire: `lib/__tests__/freshnessTimeout.test.js`.

### 📉 Chart helpers (`lib/chartAxis.js`, MiniChart + SpyChart) — 2026-09-26
- Year labels go through `yearTicks`: round steps (1/2/5/10/20 years, max 8 labels) and a
  crowded partial first year is dropped. Before this the Profit Margin ALL view printed all
  80 years 1947→2026 on one axis.
- Tap (phone) or hover (mouse) a chart: the date + value of that point replace the change
  label, with a cursor line. `touch-action: pan-y` keeps vertical scrolling working.
- Each chart remembers its timeframe per device (`ftb:tf:<gradientId>`, `ftb:tf:spy`).
- A tab the history can't cover (<90% of its points) is disabled. The Lambda's Polygon SPY
  path carries ~14 months, so "5Y" there used to be 14 months under a 5Y label.
- **SPY 5Y/10Y/ALL (2026-10-27):** `/api/spy` `chartHistory` is only the last 302 bars, so
  SpyChart also fetches `public/history/spy-daily.json` (every daily raw close since
  1993-01-29, ~100 KB, `scripts/bake_spy_daily.py` via yfinance `auto_adjust=False` like the
  bot). `joinBaked` puts baked closes strictly BEFORE the live window's first date, recomputes
  50/200d MAs over the whole run, and returns the live bars alone when the bake has no point
  at/after that date (a hole) or differs >5% there (the Sheet path's index points). Drawn
  thinned to ~1,200 points; golden/death cross is found on the daily bars. Re-baked by the
  quarterly rebake (own step, `continue-on-error`, main only). Not in `longHistoryIndex.json`
  (no popover uses it). Tests: `SpyChart.test.js` (join, tabs unlock, and the committed file
  must be < 300 days old: a bake older than ~437 days = no overlap = tabs grey again);
  `tests/test_rebake_long_history_workflow.py` checks the step is still there.
- **SPY tabs 1M 3M 6M 1Y 5Y 10Y ALL + 📅 (2026-10-27, his ask):** 📅 opens From/To date
  boxes (1993-01-29 → last bar) over the joined history; a preset tab closes it. Picked dates
  aren't remembered (only the preset, `ftb:tf:spy`). Dates with < 2 trading days keep the
  preset and say so. Under ~18 months (550 days) the x-axis uses `shortTicks`
  (`lib/chartAxis.js`): weekly 'Oct 6' up to 70 days, else months ('Oct'; January = the
  year). Chips are one nowrap row; the return label drops below them on a phone.
- The Sheet SPY path charts FRED's S&P 500 INDEX (~10x SPY). SpyChart gets `current` and,
  when the chart is ~index scale, labels index points (no `$`) with a one-line note.

### 3Y return needs 3 years of bars (fixed 2026-09-26)
Polygon's free tier returns ~2 years however many days are asked for. Both the Lambda
(`bot/fetchers.py` `_return_3y_from_rows`) and the dashboard's own `/api/spy` backup used to
clamp the lookback to what they had, showing a 2-YEAR return as "3Y" (+34.8% vs a true ~+81%).
Now: fewer than 756 bars → the Sheet's own 3Y return (`_sheet_return_3y`) → else null (N/A).

### FRED route specifics (`/api/fred`) — subtle, don't regress
- The route uses `export const fetchCache = 'default-cache'` and stays dynamic by reading
  the request, so Next's Data Cache via per-fetch `revalidate` works (don't switch it to
  `force-dynamic` — that would force `no-store` and disable the caching below). FRED
  upstream + the P/E scrapes are cached **30 min** (`REVALIDATE_SECONDS = 1800`). It fetches
  17 FRED series in batches of 4 with a 150 ms stagger, plus a layered P/E scrape
  (multpl → Yahoo key-statistics → FRED CAPE `PE10`).
- FRED's free API ~120 req/min + shared-IP throttle → random `429`s. Retry `429` with backoff
  `[400, 900, 1800] ms`; **do not cache a final failure** (a thrown final 429 is not cached,
  so the next load retries). Mask any `api_key=…` in `_meta.messages` (`maskKey`).
- FRED dates observations at the *start* of the period and publishes weeks late, so fresh
  series legitimately look old. Per-metric freshness deadlines (`FRED_FRESHNESS` in
  `lib/constants.js`, days): daily≈7, weekly≈14, monthly≈80, JOLTS≈110, quarterly≈200.
  **Late-month monthlies are 95** (`UMCSENT`, `M2SL`, `DGORDER`, `PSAVERT`) — their free FRED
  series only print ~the 26th of the following month, so the newest point ages to ~85d before
  the next print; 80 false-alarmed them N/A for ~a week each month. Don't drop these to 80.
  **Corporate profits (`A053RC1Q027SBEA`, the Profit Margin card) is 250, not 200** — same
  class of mis-tuning. FRED dates a quarter at its START and BEA publishes corporate profits
  with the GDP **2nd estimate ~2 months after the quarter ENDS**, so Q2 2026 (dated
  `2026-04-01`) only prints ~2026-08-27 and then stays the newest point until Q3 prints
  ~2026-11-25 — ageing to **238 days while being completely current**. At 200 the card was
  wrongly orange 🕐 for ~5 weeks of every quarter (observed live 2026-08-06: newest point
  `2026-01-01`, 217 days old). 250 = the 238-day worst case + slack, and still catches a feed
  that misses a whole print. This mattered more once the card entered the N/A sweep below:
  a too-tight deadline stopped being a cosmetic 🕐 and became a daily false `warn`.
- **Stale ≠ N/A (graceful staleness).** A value past its deadline is NO LONGER nulled: it keeps
  showing as the **last-known value in orange with a 🕐 clock** ("As of <date> (stale)").
  `value` goes `null` (→ true N/A, yellow) ONLY when the fetch returns nothing
  (`unavailable:true`); `stale:true` means "had data, too old". `withFreshness` also returns
  `staleDays` (whole days past deadline) and `freshnessNote` returns `tone`
  (`fresh|stale|unavailable`). The health check (`scripts/health_check.py:check_indicators_na`)
  warns only when a metric is `unavailable` OR `staleDays > 3` (genuinely overdue) — normal
  reporting lag never alarms — and it sweeps `indicators`, `checklist`, the `horsemen`
  block AND the **top-level cards `yieldCurve` / `profitMargin` / `spEps`**
  (`fred_metrics_for_na_check` maps `current`→`value` for both groups, so e.g. a dead
  uscourts bankruptcies feed eventually warns as `horsemen_bankruptcies`). The top-level
  three were OUTSIDE the sweep until 2026-08-06, which mattered most for **`yieldCurve`,
  because it IS the 10Y−2Y horseman** (the card reuses `fred.yieldCurve` rather than
  duplicating it): if FRED froze `T10Y2Y` and the repair cascade adopted nothing, `failed`
  stayed empty, `hasErrors` stayed false and `endpoint_fred` stayed green **forever**, while
  claims and unemployment — the two lines drawn right beside it — would have warned via
  `staleDays > 3`. **When building these cards, SPREAD the whole `withFreshness` result
  (`{...yc, current: yc.value}`) — never cherry-pick.** `buildResponse` used to hand-pick
  `{current, asOf, stale, date, history}` and DROP `staleDays`/`unavailable`, which is
  exactly what made them invisible to the sweep; the same applies to the repaired spread in
  `repairHorsemen` and to `reconstructFred` in `lib/sheetLkg.js`. `resolveSpEps` now also
  returns `staleDays` for the same reason (graceful staleness is deliberate there, but it
  must still be VISIBLE — multpl and derived both dying, leaving datahub to serve a level
  years behind, is a real break, not reporting lag). `peRatio` is deliberately NOT in the
  sweep — `check_pe_source` reports the more specific CAPE-for-TTM substitution. A genuinely
  discontinued series keeps showing old orange data and warns daily until replaced or added to
  `KNOWN_DISCONTINUED`. `isGood` still keeps the payload as long as **≥1 series loaded**
  (`loadedCount > 0`); a total 0/17 outage falls through to last-known-good.
- **Three-tier FRED fallback (never N/A):** live FRED → `/tmp` last-known-good (`serve()`, 7d) →
  **Google-Sheet last-resort** (`lib/sheetLkg.js`, via `serve()`'s `lastResort` opt) → error. The
  last tier reads the `dashboard_lkg` helper tab of the financial-dashboard-history sheet
  (`EXTERNAL_URLS.SHEET_LKG`, public `export?format=csv&gid=` — NOT gviz, which merges the header
  row) only when the first two are BOTH gone (total outage on a cold instance). It's a
  self-describing `key,value` tab the **scraper** writes each run (values + asOf only, no chart
  history, N/A metrics omitted); the reader reconstructs an `/api/fred`-shaped payload with empty
  history, every metric `stale:true staleDays:4`, and `_meta.stale/hasErrors:true` so the health
  check still alerts. `fetchSheetLkg` never throws (returns null → falls to the error default).
  `?_fail=sheetlkg` disables it in fault tests. The helper tab is written by
  [[project-financial-dashboard-history]]'s `scraper.py` (`build_lkg_pairs`/`write_helper_tab`).
- **The history sheet reads five more routes (since 2026-09-26, Sheet1 columns AN–BS):**
  `/api/vol` (SPY/QQQ rows, `regime.curve` points + ratio, `regime.decay`, `regime.moves`),
  `/api/factors` (`factors[].windows.1M.rel`), `/api/spy` (`current`, `ma200`,
  `week52High.pct`, `rsi`, `return3y`), `/api/fear-greed` (`score`) and `/api/breadth`
  (`pairs.*.ratio`). The exact paths are in that repo's `scraper.py: EXTRA_COLUMNS`.
  **Renaming or moving one of those fields raises no error anywhere**: the column goes N/A
  and the carry-forward freezes it at its last value. Change `EXTRA_COLUMNS` in the same
  change. (`python scraper.py --dry-run` there prints every column's value.)
- **Copper/Gold ratio** (the `indicators.copperGold` tile) replaced the old `LEI`/`USSLIND`
  series, which FRED **discontinued/froze in 2020**. It is a leading growth/rates gauge
  (~1.4 = copper $/lb ÷ gold $/oz ×1000). The tile shows the **level + its ~1-month and
  ~3-month change** (the trend is what matters, not the level). Because this route runs on
  **Vercel datacenter IPs where Yahoo + Stooq are blocked/JS-walled** (the old 2-source
  version went permanently N/A), each leg cascades through several independent,
  datacenter-reachable sources, all normalized to the same unit so the ratio stays
  consistent regardless of which answered (see `fetchCopperGold` + `copperSources`/
  `goldSources` in the FRED route, the pure cascade in `lib/copperGold.js`
  (`resolveLeg`/`buildCopperGold`), and the parsers `cnbcQuotes`/`cnbcHistory`/`goldApiSpot`/
  `polygonDaily`/`fredObservations`/`yahooChart` in `lib/sources.js`):
  - **Copper $/lb**: CNBC `@HG.1` (keyless, daily history) → FRED `PCOPPUSDM` (key; ÷2204.6226
    from $/tonne; monthly) → gold-api.com `HG` (keyless spot) → Yahoo `HG=F` (self-heal).
  - **Gold $/oz**: CNBC `@GC.1` (keyless, daily history) → Polygon `C:XAUUSD` (key) →
    gold-api.com `XAU` (keyless spot) → Yahoo `GC=F`. (FRED's LBMA fix `GOLDPMGBD228NLBM`
    was discontinued — 404 on both FRED hosts — and was removed from every cascade 2026-09-01.)
  - The gold leg's Polygon source reads `process.env.POLYGON_KEY` (passed through from GET).
  CNBC + FRED give history → the 1mo/3mo delta; spot-only sources still give the level. A
  genuine N/A here (all sources down) is a real signal the daily health-check flags.
  **Verified live on production 2026-06-06** (curling the public dashboard): the default
  path resolves `copper:cnbc · gold:cnbc` → ratio ~1.44, ▲+9.9%/1mo, ▲+25.8%/3mo — so **CNBC
  is reachable from Vercel's datacenter** (no reorder needed). Fault-injection on prod also
  confirmed the fallbacks from the datacenter: `?_fail=cg_cnbc` → `copper:fred · gold:polygon`
  (full delta still computed), and `?_fail=cg_cnbc,cg_fred,cg_polygon` → `copper:goldapi ·
  gold:goldapi` (keyless spot, ratio shown without a delta).
- **S&P 500 EPS** (the `spEps` top-level key + the "🧾 S&P 500 EPS" card next to Profit
  Margin) shows trailing-12-month as-reported index EPS — the E in P/E. Three independent
  sources (owner's rule: 3+ so there is always a backup), resolved by the pure cascade in
  `lib/spEps.js` (`resolveSpEps`, fetched lazily in order, fresh level preferred, stale
  level served with `stale:true` → orange 🕐 rather than N/A, first history wins):
  - **multpl** `/s-p-500-earnings/table/by-month` (level + monthly history to 1871;
    **inflation-adjusted to current dollars**; as-reported TTM lags ~2-3 quarters, so its
    freshness window is 400d) →
  - **derived** = FRED `SP500` close ÷ the route's live TTM P/E (spot-only, daily-fresh;
    **refuses CAPE** — dividing by a 10-yr smoothed P/E wouldn't give TTM EPS; that's why
    the P/E block tracks `peSource`) →
  - **datahub** GitHub-raw mirror of Shiller's dataset (`Real Earnings` column, same units
    as multpl; its earnings run years behind → in practice the graceful-staleness fallback
    that keeps the CHART alive when multpl is down).
  History is the full MONTHLY series from 1947 (`toMonthlyHistory`, ~945 points), rendered
  with `<MiniChart cadence="monthly">` — an explicit mode (added for this card) whose tab
  row is 1Y/3Y/5Y/10Y/20Y/30Y/ALL with 12 points/yr math. Other MiniChart users keep the
  auto-detect (quarterly <500 points, else daily) — don't feed monthly data through
  auto-detect, it would misread it as daily/quarterly. The block is guarded like copper/gold: a failure appends a `_meta`
  message but never sets `hasErrors` and can't break the FRED payload. Note the deliberate
  contrast with `resolveLeg`: copper/gold REJECTS stale sources; EPS SERVES them marked
  stale, because an old real earnings number beats an N/A. (`spEps` is not in the
  `dashboard_lkg` sheet tab — in total-outage last-resort mode the card shows N/A.)
- **Volatility metrics** (`/api/vol` + `VolMetricsTable.js`, added 2026-07-05) — IV, IV
  rank (1y), IV percentile (1y), 21-day realized vol, and VRP (IV − RV) for **SPY, QQQ,
  TQQQ, SQQQ, UVXY**, rendered as the "🌡️ Volatility" card after SPY Historical. **Since
  2026-09-26 the card shows only the SPY + QQQ rows** (the owner reads nothing else); the
  route still computes all five because `lib/jevBrief.js` (Jev pills) reads them — do not
  drop rows from the payload. The card's lower half is the regime block below.
  Dashboard-only, `serve('vol', …)`-wrapped, 30-min cached. **IV is an index PROXY, not
  chain-derived** (Yahoo chains are unreachable from Vercel; same method as the owner's
  hedgelab tool): SPY→VIX, QQQ→VXN, TQQQ/SQQQ→**3×VXN** (leverage scales IV ~linearly),
  UVXY→VVIX. Rank/percentile are computed on the UNSCALED index series (a constant
  multiplier changes neither), the displayed IV level is scaled — keep it that way. Pure
  math + payload builder in `lib/vol.js` (`parseCboeCsv` handles BOTH CBOE schemas:
  `DATE,OPEN,HIGH,LOW,CLOSE` for VIX/VXN and two-column `DATE,VVIX`). Sources:
  - **Indices** (3-4 tiers each, hardened 2026-07-05): CBOE CDN daily-history CSVs
    (`cdn.cboe.com/api/global/us_indices/daily_prices/<NAME>_History.csv`, keyless, full
    history, verified reachable) → **CNBC `.VIX`/`.VXN`/`.VVIX`** daily bars (keyless; the
    `3M` range actually returns ~2y — enough for the 1y window; verified live, values match
    CBOE) → FRED `VIXCLS`/`VXNCLS` (key; **VVIX has NO FRED series**) → Yahoo
    `^VIX`/`^VXN`/`^VVIX` (blocked from Vercel today; self-heal tier like copper/gold).
  - **ETF closes** (for RV21, 3 tiers): CNBC harmony `3M` daily bars (keyless) → Polygon
    daily aggs (`POLYGON_KEY`; free-tier day delay is immaterial for a 21-day window) →
    Yahoo chart (self-heal tier).
  - **Live intraday overrides (added 2026-07-15)**: one keyless CNBC quote call
    (`.VIX`/`.VXN`/`.VVIX`, 5-min revalidate, gated by `vol_cnbc`) feeds
    `buildVolMetrics` a live "current" level that replaces the last EOD close ONLY
    when finite, > 0, and its date is a well-formed `YYYY-MM-DD` strictly newer than
    the last EOD point — rank/%ile still use the EOD 1y window (UNSCALED), the live
    quote never enters the RV 21d closes (CNBC daily bars verified EOD-only at the
    2026-07-15 open — no partial today-bar), VRP = live IV − EOD RV. Rows gain `live`, payload
    gains `live_at` (full ISO or null — a date-only quote timestamp is withheld so
    the UI can't misparse it as UTC midnight), sources show `VIX:cboe+live`, and the
    card footnote shows a green dot + ET time ("As of 2026-07-15, 1:42 PM ET ·
    intraday"). Off-hours / quote failure ⇒ identical to pre-2026-07-15 EOD behavior
    (never-throw kept). Values verified against CBOE's own delayed quotes 2026-07-15.
  Per-leg failures null the affected cells, never the payload. Fault gates are **per
  SOURCE** (tripping one disables it everywhere, like `cg_*`): **`vol_cboe` / `vol_cnbc` /
  `vol_fred` / `vol_polygon` / `vol_yahoo`**. `_meta.source` lists the winning source per
  series (e.g. `VIX:cboe · SPY:cnbc`). The endpoint is in the health-check's GET sweep.
  - **Staleness gate + honest `hasErrors` (added 2026-08-06).** Both cascades now go
    through `lib/vol.js: resolveVolSeries`, which is the SAME contract as copper/gold's
    `resolveLeg` — skip fault-injected sources, reject empty ones, and **reject any series
    whose newest point is older than `VOL_FRESHNESS_DAYS` (7)**, falling through to the next
    tier with a `tried` trail (`cboe:stale(2026-05-01) → cnbc:ok`). Before this the cascade
    accepted any array with `length > 0`, so a frozen CBOE CSV or a CNBC endpoint replaying
    an old window would win tier 1 forever and the table would present **months-old vol as
    today's number**. Everything here is a DAILY series, so 7 days = a long holiday weekend
    (same reasoning as `FRED_FRESHNESS.T10Y2Y`); Polygon's tier gets `freshnessDays: 10`
    because its free tier is a day behind BY DESIGN (§2 gotcha #3). A served value is
    therefore never stale — null is the only way a cell can be wrong.
    `_meta.hasErrors` is now `volIncompleteTickers(tickers).length > 0` — **any ticker
    missing `iv` OR `rv21`**. The old test was `hasErrors: !anyData`, which only tripped
    when EVERY cell of EVERY row was null: a permanently dead **VVIX** cascade (VVIX has
    **no FRED tier**, so it is the most fragile of the three indices) nulled UVXY's entire
    row while the endpoint still reported itself green. `/api/vol` gets no equivalent of
    `check_indicators_na`, so this `_meta` is the ONLY signal the health check has — it has
    to tell the truth. `_meta` also carries `incomplete` (the ticker names) and `tried`
    (the full per-series cascade trail).
  UI thresholds (hedgelab convention): percentile/rank ≤10 green (cheap), ≥70 orange,
  ≥90 red (panic); negative VRP orange (realized above implied = stress).
  - **`payload.vixDay` (added 2026-09-26)** — `{value, asOf, live, prev, prevDate, sigma}`: VIX
    vs its last close, for the "What moved" strip (see "⚡ Instant open · 📈 What moved" above).
    Built from the same cascaded VIX series as the table; null when there is no earlier close.
  - **Regime block (`payload.regime`, `lib/volRegime.js`, added 2026-09-26)** — the lower
    half of the card, three numbers the owner can act on:
    1. **VIX curve**: VIX9D / VIX / VIX3M / VIX6M (9D / 1M / 3M / 6M) as bars, plus a call
       from **VIX ÷ VIX3M: calm < 0.90 · watch 0.90–1.00 · stress ≥ 1.00**. Cut-offs
       measured on CBOE closes 2009-09-18 → 2026-09-25 (4,281 days): calm 59%, watch 33.5%,
       stress 7.6% (Feb 2018, Feb–Mar 2020; peaks 1.32–1.34); median 0.884. `frontInverted`
       (9D > 1M, ≈26% of days since 2011) is a note, not an alarm.
    2. **TQQQ decay**: if QQQ ends a year flat, a daily-rebalanced 3× fund ends
       `1 − e^(−3σ²)` lower (general: `(L²−L)/2 · σ²`), before fees. Shown at QQQ's RV 21d
       (`decay.realized`) and at VXN (`decay.implied`).
    3. **5-day ±1σ**: `IV × √(5/252)` for SPY (VIX) and QQQ (VXN); ~2 weeks in 3 stay inside.
    **Backups — every curve point has its own cascade**, then two saved copies:
    CBOE CDN CSV → CNBC `.VIX9D/.VIX3M/.VIX6M` 3M bars → FRED (`VXVCLS`, **VIX3M only**; no
    FRED series for 9D/6M) → Yahoo `^VIX9D/^VIX3M/^VIX6M` → the CNBC live quote alone
    (source `cnbc-quote`) → **/tmp last-good** (`loadLastGood('vol')`'s `regime.curve`) →
    **Upstash KV `ftb:vol:curve:lg`** (written once per close date per warm instance, only a
    complete all-CBOE curve, only with no `?_fail=`; max age 5 days) → "VIX curve
    unavailable" (table unaffected). VIX itself comes from the table's cascade. Live
    intraday levels come from the SAME single CNBC quote call as the table and apply only
    when BOTH VIX and VIX3M have a quote newer than their close (the ratio never divides
    an intraday VIX by yesterday's VIX3M). A saved copy carries `stale:true` +
    `backup:'KV 2026-09-25T21:00Z'` and the card shows "🕐 Saved copy from …"; the as-of
    line names the real sources (`CBOE · FRED`). `_meta.curveSource` names the tier,
    `_meta.fallback = curveDegraded(curve)` keeps any non-CBOE / stale / incomplete curve
    **out of the edge cache** (lib/cdn.js). Fault gates: **`vol_curve`** (all three
    curve-only indices + their quotes), **`vol_curvelg`** (/tmp tier), **`vol_curvekv`**
    (KV tier); the per-source `vol_cboe`/`vol_cnbc`/`vol_fred`/`vol_yahoo` gates cover the
    curve points too. Health check: `check_vol_curve` → finding `vol_curve`, warn on no call,
    a saved copy, < 4 points, or any non-CBOE point.
    The card refetches on the page's refresh tick (60 s floor; manual refresh busts the
    edge cache) and keeps what it shows when a refresh fails.
- **Four Horsemen — Recession Watch** (`FourHorsemen.js`, full-width card after the
  Economic Indicators grid, added 2026-07-23) — the classic "Four Horsemen of the
  Apocalypse" chart as ONE overlay (owner explicitly wanted the overlay, not small
  multiples): **Initial Jobless Claims** (ICSA, weekly, red), **Unemployment Rate**
  (UNRATE, monthly, green), **10Y−2Y spread** (reuses `fred.yieldCurve` — NOT duplicated
  in the payload, blue), and **US Bankruptcies** (quarterly, non-FRED — see below, light
  gray), with NBER recession shading (`fred.recessions`) behind all four. The units are
  incomparable, so each series is min-max normalized into its own (slightly overlapping)
  vertical band — **log-scaled for the three positive series** (linear flattens 40 years
  under the 2020 claims spike), linear for the spread (crosses zero; dashed
  inversion line at 0). Custom SVG in the component (not MiniChart): shared timeframe
  tabs (ALL=1979→ / 20Y / 10Y / 5Y / 1Y), series thinned to ≤1500 points, inline boxed
  labels pinned to each line, and hand-annotation-style direction notes at each line's
  right end (`trendOf`: sign of a least-squares trendline over the last 12 months of the
  RAW history, computed once in the parent and passed into the overlay — NEVER from the
  thinned/zoomed chart data, which once made the verdict flip between zoom tabs and
  devices; "flat" = fitted yearly change < 2% of the mean (count series) or < 0.08 pts
  (rate series); labels state the window ("· 1y"); flat claims reads "watch this line"). Stat chips above the chart double as
  the legend and carry the numbers/YoY/status; warn badges: claims YoY > +10%,
  Sahm ≥ 0.5, spread < 0, bankruptcies YoY > +10%; header badge counts "N of 4 riding".
  All data rides on the `/api/fred` payload's `horsemen` block; no new endpoint. Because
  the card needs full histories, the ICSA and UNRATE `FRED_REQUESTS` limits are `100000`
  — which is WHY the Sahm rule must stay on `unrate.slice(0, 15)` (3-mo average minus the lowest 3-mo average of the prior 12 months, `sahmFromHistory`): a min over
  the full history would break it. (MiniChart kept its `weekly` cadence /
  `defaultTimeframe` / `fmt` props from the first iteration — unused by this card now
  but tested and harmless.)
  - **Mobile (below 640px, via `matchMedia`; SSR/jsdom default to the wide variant):**
    the overlay switches to `OVERLAY_DIMS.compact` — a narrower/TALLER SVG canvas
    (720×800 vs 1200×430) with proportionally larger type, thicker strokes, `shortLabel`
    series names, `LABEL_AT_COMPACT` staggering (pulls labels left, away from the
    right-edge direction notes), fewer year ticks, and ≤700 points. Without this the
    wide viewBox scales down to an unreadable ~135px-tall sliver on phones. The stat
    chips are an EXPLICIT `minmax(0, 1fr)` grid (2×2 phone / 4-across desktop) — do not
    "simplify" it back to `repeat(auto-fit, minmax(150px, 1fr))`: auto-fit's intrinsic
    sizing let long chip content widen the whole card past the viewport.
  - **Visual QA recipe (works for any dashboard component):** bundle the component
    standalone with esbuild — `NODE_PATH=dashboard/node_modules npx esbuild harness.jsx
    --bundle --jsx=automatic --loader:.js=jsx --define:process.env.NODE_ENV='"production"'`
    (`--jsx=automatic` is required; Next injects the JSX runtime, so component files
    never import React) — into an HTML shell that inlines `app/globals.css`, feed it a
    downloaded production `/api/fred` JSON as the prop, and screenshot with headless
    Chrome. Iterating label/annotation placement this way beats deploying to look.
    GOTCHA: desktop headless Chrome clamps `--window-size` width to a ~500px minimum —
    a 390-wide screenshot silently CROPS a 500px viewport and looks exactly like an
    overflow bug; simulate phones by constraining a wrapper div to 390px instead.
  - **Bankruptcies source** (`lib/bankruptcies.js` + `lib/data/bankruptciesBaked.json`):
    the AOUSC publishes Table F-2 (business + nonbusiness filings, 12-month period ending
    each quarter) as a small XLSX at a predictable URL
    (`uscourts.gov/sites/default/files/document/bf_f2_<MMDD>.<YYYY>.xlsx`). Layers:
    **live** — try recent quarter-ends newest-first, falling back to scraping the
    quarter's F-2 landing page for a renamed link, time-boxed by `deadlineMs` (15 s) so a
    uscourts outage can't stall the route → **baked** — the full 2001→present quarterly
    history JSON committed in-repo (regenerate with
    `uv run scripts/build_bankruptcies_history.py`) → serve()'s /tmp last-known-good.
    The XLSX parse is a dependency-free mini ZIP reader (Node zlib) and is
    **column-anchored** (finds the Business/Nonbusiness header columns; cells can be
    formulas and zero cells are absent from the XML, so positional rules are unreliable)
    with a hard sanity check (business + nonbusiness ≈ total) so a reshuffled table can
    never ship a wrong number. The card shows BUSINESS filings (the classic recession
    line); freshness deadline 150d (quarterly print + ~4-6 wk publish lag), graceful
    staleness like S&P EPS (old real number in orange beats N/A). `spEps`-style guard in
    GET(); `_meta.messages` gets a `Bankruptcies: uscourts|baked|unavailable` line.
    Verified live 2026-07-23: resolver lands on `2026-03-31` (591,850 total /
    25,960 business — matches the AOUSC news release, YoY +11.4%).
    **Auto-rebake (added 2026-07-25):** the baked file was previously regenerated ONLY by
    hand, making it the one tier that could rot silently — a broken uscourts would fall
    back to a bake that stopped growing, and the card would show a confident number for the
    ~150 days it takes the freshness deadline to notice. `.github/workflows/rebake-bankruptcies.yml`
    now runs monthly (8th, 11:00 UTC — after the ~6wk publish lag) and opens a PR when the
    bake grows. `quarters()` derives its end from `latest_quarter_end()` (was a HARDCODED
    `(2026,3,31)`, which would have quietly stopped extending), and `main()` **refused to
    write a bake smaller than the existing one** and exited non-zero — a degraded uscourts
    must never gut years of history that no live tier can rebuild (since 11 Oct 2026 it keeps
    every quarter instead, see below). **SILENCE IS THE HEALTHY STATE**: it Telegrammed only
    when a PR was opened or the run failed, so no news = no new quarter. Test-fired 2026-07-25 (`workflow_dispatch`): walked all 99 quarters, newest
    `2026-03-31 total=591,850 business=25,960` (matches live), printed `no change (99
    quarters)`, opened no PR, sent no Telegram — i.e. the silent-when-healthy path works.
    **The notify could not fire in the failure it exists to catch (fixed 2026-08-06).** The
    PR work and the Telegram were two steps: the first did `URL=$(gh pr create … | tail -1)`
    under `set -uo pipefail` + `bash -e`, and the second was `if: env.MSG != ''` with no
    `if: always()`. A failing `gh pr create` (e.g. the "Allow GitHub Actions to create and
    approve pull requests" repo setting being OFF, which killed self-improve on 2026-08-05 —
    see §7) propagated its exit code out of the ASSIGNMENT and killed the step **before**
    the `echo "MSG=…"`, so the notify saw an empty `MSG` and was skipped. Net: branch
    pushed, no PR, **no Telegram** — and since silence is this workflow's healthy state,
    the failure read as success. A failing `git push` had the same shape. Both are now ONE
    step with `if: always()`, using self-improve's pattern (`if PR_OUT=$(gh pr create …)`
    / `if ! PUSH_OUT=$(git push …)`, a `::warning::` with the real error, and a
    `/compare/<branch>?expand=1` fallback link), sending only when `MSG` is non-empty so
    "no new quarter" stays silent. It also tests `steps.rebake.outcome != "success"` rather
    than `= "failure"`, so a **skipped** rebuild is not read as healthy. Shape-tested in
    `tests/test_workflows.py` (both this and `self-improve.yml`).
    **Since 11 Oct 2026 it self-merges and alerts only when the owner must act** (his ask),
    on long-history's pattern (§3 "Long look-back"): rebuild → PR → dispatched CI (which can
    merge only through `ci.yml`'s `report` statuses) → squash-merge → `deploy-dashboard.yml`.
    Silent and green = no new quarter, or a new one merged (no 🐎 ping any more: the card
    shows it). 🔴 and red = the rebuild failed (`NOT GROWING`: the quarter before the newest
    is missing though uscourts published it months ago, so the scraper needs a look;
    `REFUSING TO WRITE`: the existing bake is unreadable; or a crash), or its PR could not be
    merged. The bake is now the UNION of the file and the fetch (a fetched quarter wins), so a
    quarter a run could not fetch is kept and a uscourts outage changes nothing (exit 0);
    5xx/429/network errors get 2 retries (5 s, 20 s). An outage also ends the run in minutes:
    it fetches newest quarter first and stops after 5 quarters in a row with no answer, or
    after 30 min (each unanswered quarter costs ≥ 27 s, so ~100 of them would hit the step's
    45-min cap, and that timeout pings). The newest quarter missing is normal (published
    late): next month retries it. A PR that main moved past is re-cut on the newest main (up
    to 3 cuts), or closed quietly if main already has the identical bake; once one merges,
    older open `rebake/bankruptcies-*` PRs are closed as superseded (#52 sat open from 8
    Sep). Only `main` ships; a PR touching the workflow or the script runs it as a dry run
    with `--strict` (~6 min against uscourts), which fails if the run stopped early or left
    more than 2 baked quarters unread: the union would pass a scraper that reads nothing.
    Checkout, concurrency and the 🔴 "Run workflow" link work as in long-history (§3 "Long
    look-back"). Never baked: 2004-12-31 and 2005-03-31 (uscourts has no file link for
    them). Real run 11 Oct: `no change (100 quarters)`, newest `2026-06-30 total=608,511
    business=26,941`. Tests: `tests/test_build_bankruptcies_history.py` (union, retries,
    NOT GROWING, outage breaker and budget, strict) and
    `tests/test_rebake_bankruptcies_workflow.py` (the ship step against stub git/gh for every
    ending, real-git re-cuts, and `ci.yml`'s `report` step).
  - **INDEPENDENT SOURCES for the three FRED-fed lines** (`lib/horsemen.js`, added
    2026-07-25, PRs #35+#36). Before this, claims/unemployment/spread had exactly ONE live
    provider (the FRED API) behind ONE api key — while copper/gold got 4-5 providers per leg
    and the vol table 3-4 per cell. The most decision-relevant card was the least redundant
    one. Each line now cascades, and the tier-2s are deliberately the **ORIGIN publishers**
    (FRED merely republishes them), so a TOTAL FRED outage is survivable, not just a bad key.

    | line | primary | tier 2 | tier 3 | status |
    |---|---|---|---|---|
    | spread | FRED `T10Y2Y` | **US Treasury** yield-curve CSV (keyless) | `fredgraph` | ✅ prod-verified |
    | unemployment | FRED `UNRATE` | **BLS v2** `LNS14000000` (keyless) | `fredgraph` | ✅ prod-verified |
    | claims | FRED `ICSA` | — none exists — | `fredgraph` | ⚠️ single publisher |

    Both tier-2s reproduce FRED EXACTLY (verified against live data 2026-07-25):
    Treasury 4.69 − 4.33 = **0.36** = `T10Y2Y`; BLS June 2026 = **4.2%** = `UNRATE`.
    Treasury serves ONE calendar year per request, so we fetch the current + prior year.
    URL (1 Dec 2026 site rebuild, old `daily-treasury-rates.csv/<year>/all` = 404): `…/interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-<year>.csv`, backup `…/current-month/par-yield-curve/csv/current-month.csv`. If it moves again, read the TextView page's `dfu-textview` JS for the new paths; `sources.test.js` pins the URL.
    - **⚠️ `fredgraph.csv` (tier 3 everywhere) IS A PHANTOM — never count it as redundancy.**
      The intent was that it shares FRED's servers but not its api key, so it would survive a
      revoked key. **It works in local `next dev` (3107 pts) and FAILS on Vercel**
      (`fredcsv:err`, prod-verified via `?_fail=fred`); plain `curl` also fails from a
      residential connection (`HTTP/2 INTERNAL_ERROR`, then hangs). `fred.stlouisfed.org`'s
      WEB paths (`/graph/fredgraph.csv`, `/data/<ID>.txt`) gate on something browser-like;
      only the keyed `api.stlouisfed.org` is reliable from a server. Kept as a harmless
      best-effort last attempt (one failed request in an already-degraded path). **The local
      dev success is a trap — it is why this shipped in #35 looking like real redundancy.**
    - **⚠️ CLAIMS HAS ONLY ONE LIVE PUBLISHER — a known, ACCEPTED limit, not a gap to fix.**
      Nobody else publishes seasonally-adjusted weekly claims in a serverless-friendly form.
      DOL's ETA `oui.doleta.gov/unemploy/csv/ar539.csv` is the ORIGIN but is a 13MB
      **state-major** file (it honors `Range` → 206, but the newest national week is scattered
      across 53 jurisdiction blocks, so a range fetch cannot isolate it) and it is **NSA**.
      NSA is NOT a drop-in for SA: it swings ±30% seasonally, so charting it on the same line
      would MANUFACTURE FALSE RECESSION SIGNALS. Stale-but-correct SA beats
      fresh-but-incomparable NSA. DBnomics is out too — its FRED mirror is **404 dead**
      (re-verified 2026-07-25), no DOL provider. Claims is protected by the PERSISTENCE
      layers instead (/tmp last-known-good + the twice-daily `dashboard_lkg` snapshot with 5y
      of history), served frozen and honestly flagged stale.
    - **Costs nothing on the happy path** — `needsRepair()` only fires a cascade when the
      primary series is empty, `unavailable`, or already past its staleness deadline. That
      last trigger is what an ORIGIN source uniquely fixes: when FRED quietly stops updating
      one series the /tmp last-known-good is equally stale, but BLS/Treasury still publish.
      Prod happy path confirms zero cascade messages in `_meta`.
    - **Never regresses** — `isUpgrade()` adopts a fallback only when genuinely NEWER than the
      primary, so a lagging BLS print can't overwrite a fresh FRED one.
    - **Degraded history is BY DESIGN**: Treasury ~2y, BLS ~10y. Stat chips, the "N of 4
      riding" badge and the 12-month trend notes all still work; only the ALL/20Y tabs draw a
      shorter line. A short real chart beats a blank card.
    - **GOTCHA (BLS):** the keyless tier caps a request at 10 years and, when you ask for more,
      **silently returns the OLDEST 10 years** rather than erroring — a naive
      `startyear=1948` request yields 1948-1957 and the series looks dead. Always anchor the
      span to the CURRENT year. A free `BLS_API_KEY` raises the quota 25→500/day, NOT the span.
    - **GOTCHA (BLS):** period `M13` is the ANNUAL AVERAGE, not a 13th month — dropping it is
      mandatory or it lands as an extra point and corrupts the trend fit.
    - **GOTCHA (Treasury):** read the `2 Yr`/`10 Yr` columns BY HEADER NAME. Treasury has
      inserted tenors before (`1.5 Month` is recent), and a positional read that grabbed
      `20 Yr` instead of `2 Yr` would print a **FALSE INVERSION** (−0.49 vs +0.36) — the most
      consequential way this parser could be wrong. Regression-tested.
    - **Total-outage merge:** with 0/17 series loaded, returning the live payload would blank
      every other card, but returning the cache would throw away live recession data. So the
      route overlays the live lines onto the best cached base (/tmp last-good, else the Sheet
      tier) via `mergeHorsemenOverBase` and serves the union — marked `stale` + `hasErrors`,
      and **never stored back** (`serve()`'s `shouldStore` option, separate from `isGood`:
      storing a mostly-cached payload would refresh its `savedAt` and let stale data outlive
      the 7-day window forever). A missing `FRED_API_KEY` therefore no longer throws out of
      `produce()` — that IS the outage these fallbacks exist for.
      Then `overlayLiveExtras` puts back every value this request got LIVE from non-FRED
      sources (S&P EPS, P/E, Copper/Gold, Bankruptcies); before 21 Oct the cached base hid
      them and EPS went N/A (the Sheet base has no `spEps`). A new non-FRED field goes there too.
      Nightly guard: `fault_matrix.py` `fred_extras_agree()` turns FRED off (`fred,lastgood` →
      Sheet base) and checks each of the four stays live, each one's backup answers with its
      main source off, and all-off shows the unlabelled stale copy. Derived EPS reads CNBC
      `.SPX` before FRED SP500 so it works in a FRED outage (datahub is frozen at 2023 → refused).
    - **GOTCHA (#36, both found ONLY by testing on prod):** (a) this merge path reads /tmp
      **DIRECTLY** via `loadLastGood()`, bypassing `serve()`'s guarded reader — so
      `?_fail=lastgood` was silently ignored and the Sheet tier was unreachable alongside live
      horsemen. **Any direct cache read must re-check the fault set itself.** (b) The merged
      payload inherited the base snapshot's `_meta.source` ("St. Louis Fed") and messages
      ("Loaded 17/17 series") VERBATIM while carrying `loadedCount: 0` — self-contradictory,
      and it read as fresh live FRED data. **A merge-over-cache path must relabel BOTH:**
      `source` → `"<baseLabel incl. LKG timestamp> + live Horsemen (<lines>)"`, and inherited
      messages get a `cached: ` prefix. The premise of this card is that stale data must never
      look fresh; this was a place where it did.
    - **PROD VERIFICATION (2026-07-25, authoritative — local dev is NOT).** Happy path:
      `Loaded 17/17`, `hasErrors:false`, NO cascade messages, all four lines fresh with full
      history. Degraded paths, both rendering **4/4 lines** (pre-#35 the card vanished
      entirely in both):

      | injected fault | result |
      |---|---|
      | `?_fail=fred` | spread `treasury:ok(390)`, unemployment `bls:ok(113)`, claims `fredcsv:err` |
      | `?_fail=fred,lastgood` | live BLS+Treasury merged over the Sheet base; `source` = `Google Sheet (last-known-good …) + live Horsemen (unemployment, spread)` |
      | `?_fail=fred,lastgood,hm_treasury,hm_bls,hm_fredcsv` | Sheet tier serves all four (claims 260 pts, unemployment 118, spread 251, bankruptcies 99) |

      **Re-verify with `?_fail=` after ANY change here, on PROD not local** — three separate
      defects in this feature (the phantom tier, the ignored `lastgood` fault, the
      cached-as-live labelling) passed a green local test suite and were only exposed by
      hitting the deployed dashboard.
  - **Sheet last-resort tier now carries the card — LIVE and populated** (`lib/sheetLkg.js`
    + the scraper's `build_horsemen_pairs`, 2026-07-25). `reconstructFred` previously emitted
    no `horsemen` key and no history at all, so the deepest fallback restored every card
    EXCEPT this one: the component's `hasAnySeries` check failed and it rendered
    "N/A — Unavailable" — the single most decision-relevant card was the FIRST thing to
    vanish in a deep outage. The `dashboard_lkg` tab now holds 78 keys including all four
    lines (claims 260 pts / unemployment 118 / spread 251 / bankruptcies 99), confirmed by a
    manual `workflow_dispatch` of the scraper right after the companion PR merged — **a
    schema change here is not live until the scraper next runs** (cron `0 14,2 * * *`; dispatch
    it manually rather than waiting). The
    helper tab now also carries, per line, a thinned **packed history** in one cell
    (`YYYY-MM-DD:value|…`, `parsePackedHistory`) — claims 5y, unemployment 10y, spread 5y,
    bankruptcies 30y, largest ~4.7KB against Sheets' 50k cell limit. Cross-repo contract
    keys: `horsemen.<claims|unemployment|bankruptcies>.{value,asOf,history}`,
    `horsemen.bankruptcies.{total,changePct,status}`, `yieldCurve.history`. Backward
    compatible both ways (a tab written by the old scraper still parses; a line present as
    history-only still yields a current value). Writer lives in **financial-dashboard-history**
    (`build_horsemen_pairs`/`pack_history`) — don't rename keys in one repo without the other.
- The `?_fail=` fault-injection harness (`lib/faults.js`) is intentionally **kept in
  production** — it only degrades the caller's own response and never writes caches.
  **Fault names:** `lambda`, `polygon`, `finnhub`, `yahoo`, `gamma`, `coinbase`, `coingecko`,
  `kraken`, `erapi`, `frankfurter`, `fawaz` (per-source gates in the relevant routes);
  `fred` (forces an invalid FRED key → all FRED *series* fail, exercising last-known-good;
  note this does **not** disable the copper/gold FRED leg — that's `cg_fred`); `lastgood`
  (in `serve()`: also skip reading last-known-good, to reach the safe default); and the
  per-source copper/gold gates **`cg_cnbc` / `cg_fred` / `cg_polygon` / `cg_goldapi` /
  `cg_yahoo`** (each disables that source in **both** legs). E.g. `?_fail=cg_cnbc` forces both
  legs past CNBC; `?_fail=cg_cnbc,cg_fred,cg_polygon` forces them down to the keyless gold-api
  spot tier. The served object's `tried` field shows the per-leg cascade trail (e.g.
  `cnbc:off → polygon:off → fred:ok`). The S&P EPS cascade has the same per-source gates:
  **`eps_multpl` / `eps_derived` / `eps_datahub`** (e.g. `?_fail=eps_multpl` → derived serves
  the fresh level and datahub the chart; `spEps.tried` shows the trail). The bankruptcies
  cascade adds **`bk_uscourts`** (kill the live uscourts tier → baked serves, possibly
  stale-marked) and **`bk_baked`** (kill the baked history; both together → the
  unavailable/N-A path); `horsemen.bankruptcies.tried` shows the trail. The Four Horsemen
  fallback cascades add **`hm_treasury` / `hm_bls` / `hm_fredcsv`** (each disables that
  provider for every line that uses it). These only bite when the FRED primary has already
  failed — always pair them with `fred`. Each line's `source` + `tried` fields show which
  provider answered. The canonical ladder to re-verify after any change (run it on PROD):
  `?_fail=fred` → independent providers; `?_fail=fred,lastgood` → live horsemen merged over
  the Sheet base; `?_fail=fred,lastgood,hm_treasury,hm_bls,hm_fredcsv` → the Sheet tier
  alone. Note `lastgood` must be honoured by BOTH `serve()` and any code that calls
  `loadLastGood()` directly (see the #36 gotcha in §3). `/api/sheets` adds **`vix_fred`**
  (kill the VIX pill's FRED-computed fear/greed tag → falls back to the sheet's C2 value;
  see "VIX pill fear/greed tag" above) and **`vix_cboe`** (kill the CBOE tier → falls
  through to FRED; pair them as `?_fail=vix_cboe,vix_fred` to reach the sheet's C2).

---

## 4. Known issues / open items (updated 2026-06-08)

**✅ Resolved 2026-06-01** (kept here so the history is legible):
- `bot/config.py` `URLS` now has `SPY_DAILY_MOVE`, `SPY_INDICATORS` (mirrored from
  `dashboard/lib/constants.js`) — the Lambda SPY fallback tiers no longer `KeyError`.
  *Note:* it also had `STOOQ_SPY` until 2026-09-01, when the dead Stooq tier (JS-walled
  download endpoint) was removed from both bot and dashboard along with `pandas-datareader`.
- Silent daily-report failure fixed: `bot/main.py` `run_report()` returns `False` on empty
  content / failed send and `__main__` `sys.exit(1)` → green == sent, retry harness fires.
- Telegram delivery hardened: `send_to_telegram` retries as plain text on a Markdown 400 and
  chunks >4096 chars (`_post_telegram_text` / `_split_message`).
- The discontinued LEI tile was replaced by the multi-sourced **Copper/Gold ratio** (§3).

**Still open (needs the owner):**
- **Secrets:** the leaked RapidAPI key (in git history) must still be **rotated**; the old
  root AWS access keys should be deactivated/deleted (CI uses the scoped `github-deploy-bot`).
- **Delivery monitoring:** grant `github-deploy-bot` `logs:FilterLogEvents` on
  `/aws/lambda/financial-telegram-report` so the health-check can confirm delivery from
  CloudWatch. Until then `report_delivered_today` safely degrades to a `warn` ("could not
  confirm") — never a false `critical`.

**Stale-config note (verify before touching, don't trust blindly):**
- `bot/config.py` `FRED_SERIES` still lists `'LEI': 'USSLIND'`, and the prober's
  `KNOWN_DISCONTINUED` allowlist still includes `lei`. The dashboard FRED route no longer
  serves LEI (replaced by copper/gold), but these references linger. Remove `lei` from
  `KNOWN_DISCONTINUED` only once nothing surfaces an `lei` indicator.

## 5. Never-break checklist (before you commit)
1. Did you sanitize pandas/math floats (no bare `NaN`) before any API response (`_ok()` /
   `serve()`)?
2. Do yfinance calls still cache to `/tmp`?
3. Are Lambda deps built for `manylinux2014_x86_64` (i.e., changes go through CI, not a
   local zip)?
4. Does SPY still override stale Polygon spot with live Finnhub?
5. Is every new/changed cached `/api/*` route still never-throw (whole body inside
   `serve()`), returning 200 + valid JSON, with no hardcoded secrets?
6. Did you keep `bot/` lite and put new UI in `dashboard/components/`?
7. If you changed Polymarket curation (feeds, filters, sports regex, topics, row shape), did
   you mirror it in **both** `bot/fetchers.py` and `dashboard/app/api/polymarket/route.js`?
   (`/api/polymarket?debug=compare` shows both side by side.)
8. For backend changes: did the **Deploy to AWS Lambda** run go green (incl. the API
   Gateway smoke test)? For dashboard changes: does `npm test` + `npm run build` pass? For
   any change: does `ci.yml` (pytest + jest + build) pass — that's the merge gate.
9. Does every degraded answer set `_meta.stale` / `hasErrors` / `fallback`? Those flags
   are what keep a bad answer to a 2-min edge copy (`lib/cdn.js`). A route that hides
   its degradation gets that bad answer pinned for up to its `CDN_POLICY` total.

## 6. Map / quick reference

**Backend (Python — Lambda + runner + bot package)**
- `lambda_handler.py` — Lambda entry; `_clean_nans`, `_ok`/`_err`, `handle_http_api`
  (dashboard GET routes), `handle_eventbridge` (daily report). Dispatches HTTP vs schedule.
- `bot/fetchers.py` — the data waterfalls: `fetch_google_sheet_indicators` (Telegram report
  body), `fetch_spy_with_fallback` (yfinance→Polygon→Sheet→FRED, Finnhub spot override),
  `fetch_spy_daily_move`, `fetch_market_extra` (FX/commodities/rates/real-estate; six
  provider chains run concurrently under `MARKET_EXTRA_DEADLINE_SECONDS`: yfinance →
  Polygon → **CNBC** (keyless live quote + 1Y bars: `@GC.1` gold, `@CL.1` WTI, `CAD=`,
  `INR=`, `BTC.CB=`; the history-bearing middle tier that covers Yahoo rate-limit hours) →
  FRED (API host, 3 series in flight, keyless `fredgraph.csv` fallback per series) →
  Frankfurter time-series (FX history)
  / Coinbase candles (BTC history) → spot last resorts: Finnhub **BTC only** (its OANDA:*
  symbols are paid-tier, 403 forever), USD spot chain ER-API → Frankfurter → Fawaz,
  gold-api.com, Coinbase spot. Stooq is gone — its download endpoint sits behind a JS
  proof-of-work wall), and
  `fetch_polymarket_board` (the Market Sentiment board: macro / trending / breaking), and `calculate_rsi` (Wilder RSI
  used by the SPY waterfall).
- `scripts/rubber_band.py` — Rubber Band Radar engine (pure maths + Mac mini nightly I/O; see
  §3 and `docs/rubber-band.md`). `scripts/rubber_band_nightly.sh` — its launchd wrapper.
- `bot/config.py` — `URLS` (Google-Sheet/data source URLs, mirror `dashboard/lib/constants.js`)
  + `FRED_SERIES` IDs + `TIMEZONE` (used by `lambda_handler.py`).
- `bot/utils.py` — env loading (`load_environment_variables`, requires
  `FRED_API_KEY`/`TELEGRAM_TOKEN`/`TELEGRAM_CHAT_ID`), `send_to_telegram` (Markdown→plain
  retry + >4096 chunking), `report_marker` (the `REPORT_DELIVERED`/`REPORT_FAILED` CloudWatch line).
- `bot/main.py` — local/runner entry: `python -m bot.main report` → `run_report()`
  (Google-Sheet text only; SPY summary commented out). Bare `python -m bot.main` runs a
  Flask health server (foreground) and NOTHING else — the long-running mode used by Render
  (`render.yaml`, `startCommand: python -m bot.main`; Render service `srv-d6asj3h4tr6s73evgh90`,
  free plan, redeploys on EVERY push to main, sleeps after 15 min idle; its "deploy failed"
  emails go to the owner's Gmail). Nothing uses it any more, and it now sends nothing: its
  04:15 APScheduler report (a duplicate of the Lambda's) was removed 25 Oct 2026
  (`tests/test_no_render_scheduler.py` guards it); Flask stays so Render sees a live service.
  Suspending it in the Render dashboard is the owner's call. **It must never poll Telegram (2026-10-10).** `TELEGRAM_TOKEN` is @TweetSyn_bot, whose
  webhook is health-hub's `/api/defensive` (digest-card + defensive buttons); the old
  `run_polling()` deleted that webhook on every start → 26 wipes 26 Sep–10 Oct, each within
  ~1 min of a push. `tests/test_no_telegram_polling.py` fails on any `run_polling` /
  `deleteWebhook` / `getUpdates` / `Application.builder` in `bot/`, `scripts/`, `lambda_handler.py`.
- `bot/assessment.py` — rule-based + multi-LLM macro assessment (used by the bot path; the
  dashboard has its own `/api/assessment`). Not on the Lambda's daily path.
- `aws/template.yaml` — SAM template (reference only; **not** applied by CI — see §2).
- `aws/requirements-lambda.txt` — Lambda deps (CI). `aws/requirements-lambda-minimal.txt` —
  pure-Python subset (reference). `requirements.txt` — local/runner. `requirements-dev.txt`
  — adds `pytest`. `runtime.txt` — `python-3.11.10`.

**Dashboard (`/dashboard`, Next.js)**
- `dashboard/app/api/*/route.js` — per-metric routes:
  - Lambda-primary + never-throw via `serve()`: `spy`, `spy-daily-move`, `market-extra`,
    `polymarket`.
  - Dashboard-only: `fred` (also `serve()`-wrapped; FRED series + P/E + copper/gold),
    `sheets` (Google-Sheet brief, layered cache), `fear-greed` (CNN→RapidAPI→Yahoo VIX→FRED
    VIXCLS→cache), `last-run` (GitHub Actions status of `daily_report.yml`),
    `assessment` (**POST-only** LLM macro summary).
- `dashboard/lib/{store,sources,fetcher,faults,freshness,finance,copperGold,spEps,bankruptcies,constants}.js` —
  the never-throw store + last-known-good, direct data sources, fetch/proxy helpers, fault
  injection, FRED freshness, math (RSI/dailyChange/copperGoldRatio), copper/gold cascade,
  S&P 500 EPS parsers + cascade, the AOUSC bankruptcies resolver (mini ZIP/XLSX reader +
  live→baked cascade; baked history in `dashboard/lib/data/bankruptciesBaked.json`),
  and shared constants (FRED IDs, freshness deadlines, URLs).
- `dashboard/lib/{cdn,loadJson,factors,factorsLong,factorStore}.js` — the edge-cache policy
  table, the page's never-throw route reader (timeout + one retry), the factor-ETF math +
  tiers, the Ken French 20Y/30Y/40Y reader, and the factor KV last-good. Bakes:
  `lib/data/factorsBaked.json` (weekly ETF closes), `lib/data/factorsLong.json` (monthly
  Ken French), refreshed by `scripts/bake-factors.mjs` / `scripts/bake-factors-long.mjs`.
- `dashboard/lib/{snapshot,whatMoved}.js` — instant-open saved copies (localStorage) and
  the "What moved" ranking (σ-normalised moves + the history sheet's backup σ).
- `dashboard/lib/{marketClock,lastVisit}.js` + `components/{MarketClock,SinceLastVisit}.js`
  — the NYSE open/closed pill (hand-copied holiday calendar, see §3) and the "Since
  Thu 09:05" catch-up line (`fd:seen:v1`). The 90-day tap charts are `buildChartSeries` /
  `chartFor` in `lib/marks.js` (`/api/history` `series`).
- `dashboard/app/page.js` — dashboard page; the `.system-status-bar` footer is `components/StatusLine.js`.
- `dashboard/app/v2/page.js` + `useFeeds.js` — `/v2`, the calm second page (same routes; see "✦ `/v2`" in §3).
- `dashboard/components/*.js` — UI (MarketModal, PolymarketTable, SpyChart, Gauge,
  EconomicIndicatorGrid, BullChecklist, ExtraMarketsGrid, MarketPulse, MiniChart,
  FourHorsemen, CustomIndicatorBar, Skeleton, ErrorBoundary (with `resetKey`), FactorRow,
  JumpNav, WhatMoved, PhonePolish (UpdatedAgo / OfflineBanner / PullToRefresh),
  MarketModal.example).
- `dashboard/{jest.config.js,jest.setup.js,next.config.js,package.json}` — build/test config.

**Self-healing / ops (scripts + workflows)**
- `scripts/health_check.py` — the daily self-check prober (see §7); pure check functions +
  HTTP probes + `--notify`/`--summary`.
- `scripts/build_bankruptcies_history.py` — regenerates the Four Horsemen card's baked
  bankruptcies history from uscourts.gov F-2 tables (run with `uv run`; the monthly
  `rebake-bankruptcies.yml` runs it — the dashboard's live tier keeps the newest quarter
  fresh on its own).
- `tests/` — pytest: `test_polymarket_fetcher`, `test_run_report`, `test_utils`,
  `test_health_check`, `test_workflows` (shape tests for the
  "silence is healthy" rebake workflow — needs `PyYAML`, in `requirements-dev.txt`).
  Dashboard Jest tests live under `dashboard/**/__tests__/`.
- `.github/workflows/` — `deploy-lambda.yml` (auto-deploys the Lambda on `bot/**` /
  `lambda_handler.py` changes), `daily_report.yml` (09:45 UTC runner-based report backstop +
  CloudWatch skip-guard + self-retry harness), `ci.yml` (pytest + jest + build on every PR —
  the merge gate; on a bot's dispatch its `report` job posts the result as commit statuses,
  which is what lets a bot PR merge), `health-check.yml` (14:00 UTC daily self-check + Telegram alert),
  and
  `diagnose-lambda.yml` (manual on-demand: dumps the Lambda's recent CloudWatch invocations +
  outcomes to answer "why didn't the report send?"; read-only).
- `.env.example` / `setup_env.sh` — local env scaffolding (human-facing).
- `README.md` — human/GitHub landing page (kept).

---

## 7. The self-healing health-check — and how to read its alerts

The repo monitors itself. **Daily** (`health-check.yml`, **14:00 UTC**) a pure-code prober
(`scripts/health_check.py`) checks the LIVE system and, on any warn/critical, sends the owner
a Telegram alert **written to be pasted straight into a Claude session** (a plain-English
"💬" line per finding + an ELI10 BOTTOM LINE). The workflow is silent when green and alerts
only on warn/critical (`--notify`) — **except** a human manually re-running it via
`workflow_dispatch` with the `force_alert` input ticked, who always gets posted a result
(`--summary`): a clean ✅ green check, or the alert.

**`force_alert` (workflow_dispatch input, boolean, default `false`) — added 2026-08-29,
"One Clock".** Before this, the alert step keyed purely on
`github.event_name == 'workflow_dispatch'`, i.e. *any* manual dispatch always posted —
which was a fine proxy for "a human is testing this" back when workflow_dispatch had no
other caller. One Clock adds AWS EventBridge as a **second, automated** trigger for this
same workflow — it also fires `workflow_dispatch` (EventBridge can't originate a native
`schedule` event), daily, but sends no inputs. Left as `github.event_name ==
'workflow_dispatch'`, that would have posted a Telegram alert **every single day even when
completely healthy**, destroying the exact "silence when healthy" contract this section
documents. `force_alert` is the seam that tells the two apart: EventBridge's dispatch
always gets the default `false` → same silent-when-healthy path as the cron. A human
ticking the box in the Actions UI sets it `true` → still gets the old always-post testing
behavior. The step condition is `inputs.force_alert || steps.sev.outputs.overall != 'ok'`
(the `inputs` context, not the stringly-typed `github.event.inputs`, so the boolean
compares cleanly); on a `schedule`-triggered run `inputs` is not populated and
`inputs.force_alert` safely evaluates to `null`/falsy rather than erroring, so the
schedule path is unchanged. No other step in this workflow depended on the old
`github.event_name == 'workflow_dispatch'` condition. (The weekly
`self-improve.yml` agent was RETIRED 14 Oct 2026 — 1 PR in 10 weekly runs, owner's call.)

### ⚠️ The governing principle for every check in this file
**A green check must prove the PRIMARY path ran. If a FALLBACK can satisfy the check, the
check is a false negative** — and this system is built almost entirely out of fallbacks, so
that is the default failure mode, not an edge case. Every silent outage this repo has had
was of exactly this shape: something degraded, a backup absorbed it, and the monitor kept
reporting green. Known instances, all fixed 2026-08-06:
- `check_report_delivered` returned `ok` when only the **GHA backstop** delivered — hid a
  dead EventBridge→Lambda path for **two months** (§2 gotcha #0).
- The **P/E tile** silently served Shiller CAPE when the TTM scrape broke → `check_pe_source`.
- **`/api/vol`** accepted any non-empty series, so a frozen feed served months-old vol as
  current, and `hasErrors` only tripped if EVERY cell was null → staleness gate + per-ticker
  `hasErrors`.
- The **four Lambda-primary routes** fall back to direct sources with `hasErrors:false`, so
  a dead Lambda was invisible → `lambda_primary_path`.
- **`yieldCurve`/`profitMargin`/`spEps`** sat outside the N/A sweep, so a frozen `T10Y2Y`
  could never warn → they are in `fred_metrics_for_na_check` now.
- **`rebake-bankruptcies.yml`** could not Telegram in the failure it exists to catch, while
  "silence is the healthy state" made that read as success.

When you add or change a check, ask: *what would this report if the primary died and the
backup covered?* If the answer is "ok", it is not a check. The mirror-image rule still
applies though — **unknowable ≠ known-bad** (an unreadable CloudWatch or an unparseable
payload must never manufacture an alarm), and normal reporting lag must never alarm.

### How detection works (deterministic, $0)
`scripts/health_check.py` runs all checks, each yielding a finding
`{id, severity (ok|warn|critical), title, detail, remediation, evidence}`; `overall` = worst
severity. It is **never-throw** — a broken probe becomes a finding, not a crash. Checks:
- **`endpoint_<name>`** — HTTP-probes the live Vercel routes (`spy`, `spy-daily-move`,
  `market-extra`, `polymarket`, `fred`, `sheets`, `fear-greed`; **`assessment` is excluded**
  because it's POST-only). 200 + valid JSON + no bare `NaN`/`Infinity` + `_meta.hasErrors!=true`.
  It **warms up** the stack once, then retries each probe with backoff
  (`PROBE_ATTEMPTS=3`, `PROBE_BACKOFF=(3,10,20)`, `PROBE_TIMEOUT=45`), and **retries a
  self-reported-degraded 200** too — so a cold start / slow first load / momentary blip is
  never mistaken for an outage. Every probe URL carries `?_t=<now>` so it reaches the live route,
  never Vercel's edge-cache copy (see §3 "⚡ Loading speed").
- **`indicators_na`** — inspects `/api/fred`'s `indicators` + `checklist` + `horsemen` +
  the top-level `yieldCurve`/`profitMargin`/`spEps` cards
  (via `fred_metrics_for_na_check`); an unexpected `null`/`unavailable`/overdue metric
  is `warn`; a metric on the `KNOWN_DISCONTINUED` allowlist (currently `lei`) is expected and
  never alarmed.
- **`lambda_primary_path`** — **is the Lambda still serving the dashboard's HTTP data
  path, or is everything quietly on fallbacks?** `/api/spy`, `/api/market-extra`,
  `/api/spy-daily-move` and `/api/polymarket` are Lambda-primary; when the Lambda does not
  answer they fall back to direct public sources and return `hasErrors:false`
  **on purpose** (a full direct build IS healthy data — hard-coding `hasErrors:true` once
  made SPY perpetually red), recording the Lambda failure only in a `_meta.messages` string
  nothing reads. The prober only ever touches Vercel. So a lost `apigateway` invoke grant —
  the EXACT failure that hid on the EventBridge grant for two months (§2 gotcha #0) — would
  flip all four routes to fallbacks with every check still green. The check reads **which
  source won**: every dashboard fallback builder labels itself `… (fallback)`
  (`Polygon + Finnhub (fallback)`, `Direct sources (fallback)`, `Finnhub (fallback)`,
  `Polymarket Gamma API (fallback)`) and no Lambda label ever contains that marker
  (`Polygon + Finnhub Spot`, `yfinance/Polygon/Finnhub/FRED/ER-API`, `Google Sheets`), so
  one marker separates the paths for all four routes without a per-route allowlist that
  would rot the next time a waterfall tier is renamed. Unreadable payloads are **skipped,
  not counted against the Lambda** (`endpoint_<name>` already owns an outage; unknowable
  must never become known-bad). Verify it end-to-end with `?_fail=lambda`, which forces
  every one of the four onto its fallback.
- **`report_delivered_today`** — from delivery evidence gathered by the workflow (CloudWatch
  `REPORT_DELIVERED`/`REPORT_FAILED` markers in a **rolling 24 h** window + whether
  `daily_report.yml` succeeded in the same rolling 24 h). Lambda marker present → `ok`;
  `REPORT_FAILED`, or no marker with no GHA run → `critical` + `remediation:
  auto:redispatch_daily_report`; CloudWatch unreadable with no corroboration → `warn`
  ("could not confirm"), never a false critical.
  A Lambda marker ending `backup=spy-sheet` / `backup=spy-fred` (the brief's SPY came from its last resort) is `warn`.
  **A GHA success alone is NOT `ok`.** There are two senders — the Lambda (primary,
  EventBridge ~08:15 UTC) and the runner (backstop, ~09:45 UTC). CloudWatch readable + no
  Lambda marker + GHA success → **`warn`: "delivered by BACKSTOP only"**, because the report
  arrived but the primary is dead. Treating that as `ok` is what hid the 2026-06-01 →
  2026-08-06 EventBridge outage for two months. CloudWatch *unreadable* still returns `ok`
  (unknowable ≠ known-bad, so a missing IAM grant can't false-alarm).
  **Both windows are rolling 24 h on purpose — never a UTC calendar day.** A calendar-day
  query run just past 00:00 UTC finds zero runs "today", escalates to `critical`, and
  auto-redispatches a **duplicate report** (happened 2026-08-07T00:02Z; the same bug class
  was fixed once before in PR #5 and reintroduced by the GHA cross-check).
- **`known_issue_config_urls`**, **`secret_leak`** (gitleaks), **`ci_health`** (latest run
  ON MAIN per **active** workflow; a run on any other branch is skipped, it judges that
  branch, not main — PR #61's failed dry runs once read as "Rebake Long History is failing",
  and a red test dispatch on a scratch branch would have read the same, 2026-10-11) — see
  the table below.

### When the owner pastes you a health alert, act on it like this
Each finding has an `id`. Map id → meaning → fix:

| Finding `id` | What it means | How to act |
|---|---|---|
| `report_delivered_today` | Couldn't confirm today's Telegram report went out | `cloudwatch_readable:false` → the `logs:FilterLogEvents` IAM grant is missing (owner action), **not a real outage**. A `REPORT_FAILED` marker → a real send failure: read the Lambda's CloudWatch logs; the daily run may already have re-dispatched `daily_report.yml`. |
| `report_delivered_today` **severity `warn`, title "delivered by BACKSTOP only"** | The report *did* reach the owner, but the **runner backstop sent it and the Lambda did not** — the primary path is down and used to be invisible | Check `AWS/Events` **`FailedInvocations`** for rule `daily-financial-report-trigger` (a steady 1/day = the Lambda is rejecting EventBridge), then the Lambda's **resource policy** (needs an `events.amazonaws.com` invoke grant, Sid `AllowEventBridgeDailyReport`) and its **env vars**. See gotcha #0 in §2 — recreating the function wipes both. |
| `endpoint_<name>` | `/api/<name>` returned non-200, invalid JSON, a bare `NaN`, or `_meta.hasErrors` | Hit the live URL, read `_meta.messages`; fix per §3 (never-throw, sanitize NaN). Slow first loads + transient degradation are already retried, so a flagged endpoint is genuinely failing. |
| `indicators_na` | A dashboard indicator is N/A **unexpectedly** | `detail` names the metric; repair/extend its fallback. Known-discontinued metrics are allowlisted (`KNOWN_DISCONTINUED`) and never alarmed. |
| `lambda_primary_path` | The dashboard is serving correct numbers **from its fallbacks** | `evidence.fallback_routes` names which routes fell back; `evidence.lambda_routes` names which the Lambda DID serve. **If `lambda_routes` is non-empty, the Lambda is reachable and it is NOT the invoke grant** — that route's handler errored or ran past API Gateway's **30 s integration cap** (gateway answers 503, Vercel falls back). Check CloudWatch: the route's `Trigger: HTTP` line → its `REPORT` Duration (>30000 ms = timeout) and upstream failures logged between. Seen 2026-09-01: `market-extra` at 49–59 s from a serial 25-call waterfall; fixed by running its provider chains concurrently under `MARKET_EXTRA_DEADLINE_SECONDS` (22 s). **If `lambda_routes` is empty**, the hop itself is down: check the Lambda's **resource policy** for an `apigateway.amazonaws.com` invoke grant (§2 "Wiring a new API Gateway"), that Vercel's `LAMBDA_URL` still points at the gateway base (NOT the dead Function URL), and recent CloudWatch errors. Nothing looks broken on the page — that is exactly why this check exists. |
| `known_issue_config_urls` | `bot/config.py` `URLS` missing a required key | Add the key — the URLs live in `dashboard/lib/constants.js`. |
| `secret_leak` | gitleaks found a credential in the repo | **Rotate it immediately**, then remove the literal (env vars only). |
| `ci_health` | An **active** workflow's **latest** run failed | Open that run, read the failure, fix + PR. Historical/fixed failures, deleted workflows and runs on other branches (PRs, dry runs, bot CI) are already excluded. A rebake (monthly Bankruptcies, quarterly Long History) stays flagged until its next run on main: after the fix, Run workflow once (its 🔴 links the page). Prefer that to Re-run, which reuses the old copy of the workflow file. |

### Conventions
- Severity `ok` < `warn` < `critical`; a scheduled alert lists **only non-ok** findings. A
  `remediation: auto:redispatch_daily_report` tag means the daily workflow already retried.
- **History = artifacts, not commits.** Each daily run uploads `health-report.json` (90-day
  retention); `health-check.yml` runs with `contents: read` and does **not** push to `main`
  (branch protection blocks bot pushes).
- Delivery uses a **24h rolling CloudWatch window** for the Lambda's
  `REPORT_DELIVERED`/`REPORT_FAILED` markers (`bot/utils.report_marker`), cross-checked with
  the `daily_report.yml` run status.

### The weekly self-improve agent — RETIRED 14 Oct 2026
`self-improve.yml`, its prompt, `scripts/collect_health_context.py` and its test were deleted
(1 useful PR, #38, in 10 weekly Opus runs; the fleet health checks cover breakage). To bring it
back, restore them from git history (`git log --diff-filter=D -- .github/workflows/self-improve.yml`).

## 11 Sep 2026 — nag review changes
- The daily report (Lambda `handle_eventbridge` and the `bot.main report` backstop) is sent with
  `disable_notification=True` (`send_to_telegram(..., silent=True)`): it lands ~04:15 ET, so no buzz.
  Alerts (health check, failures) stay loud — `silent` defaults to False.
- `keepalive.yml` (2026-10-10, 1st + 15th 03:23 UTC) calls the enable-workflow API for every
  active workflow so GitHub's 60-day inactivity rule can't switch the crons off (a disabled
  workflow also rejects One Clock's dispatch). API mode, not an empty commit: `main` is protected.
  Failure alert = inline curl (public repo).
- `health-check.yml` has a `gate` job: the 14:00 UTC cron backstop yields when a One Clock
  `workflow_dispatch` run already succeeded in the last 20 h (both used to run at 10:00 EDT and
  both alerted on a bad day). Manual runs are never gated.
- `health-check.yml` setup-python is capped at 3 min with one no-cache retry, and a `failure() || cancelled()`
  step pings Telegram (30 Oct 2026: a 10-min setup hang cancelled the check silently). `test_health_check_cannot_die_silently` guards it.

## Defensive trigger: buttons instead of "Reply DONE" (11 Sep 2026)

**Curves not read (24 Dec 2026):** a machine curve missing, or ending more than one session before the closes, is not read
(one session behind is a normal night). The radar publishes `dials.machines.not_read: [names]` and says "Curves not read";
the trigger then never resets the red count, never counts a green close, never stands down or says re-enter on it. After 2
such closes a red on the legs left counts again (`MACHINES_HOLD_MAX`). A leg that stays dead therefore holds re-entry until
its id is fixed. On a night with an old curve, or an amber or red leg gone unread,
no calmer machines or verdict colour is sent or saved, even beside another dial's change; a worse one is.

`scripts/defensive_trigger.py` alerts and hourly reminders carry inline buttons
[✅ Done — cash parked / cash back in] [⏰ Defer 1h]. Taps are received by health-hub's
`api/defensive.js` — this bot's Telegram WEBHOOK — so never call getUpdates on this token
again (it would 409 against the webhook). The nag reads the tap back once an hour (only while an alert is pending or
a Done after a stand-down can still be logged, 27 Dec 2026) through
`DEFENSIVE_TAP_URL` + `DEFENSIVE_TAP_KEY` in `.env` (pulled by name, launchd never sources
the file). Done → ack; Defer → no reminder for 1 h, the stale-radar warning still fires.
A typed "done" in the chat still works (the webhook stores it as a text tap), and so does
`defensive_trigger.py ack` from the concierge. `--dry` never reads taps. Reminder shape:
`🛑 <b>Defensive · go defensive still open</b>` + italic `50% to cash · reminder #3` (ALERT-STYLE, 24 Oct 2026).
**Night reminders are silent (27 Dec 2026, his choice):** a reminder that lands 22:00 to 07:00 in his zone
(`~/.local/bin/his-tz --at <now>`: trip stops, else Eastern; any failure = Eastern) is still sent, with its buttons,
but with `disable_notification`. The first alert and daytime reminders stay loud. Tests: `test_night_reminders_*`.

Card anatomy (24 Oct 2026, ~/concierge/docs/ALERT-STYLE.md): bold `🛑 Defensive · <state>` (no ACT/INFO labels), an italic sub-line, a ≤3-line body (numbered Composer steps), buttons whose labels name the outcome, and the meta line LAST inside `<blockquote><i>…</i></blockquote>`. INFO cards go out with disable_notification.

## Silent digest hand-off (11 Sep 2026)

The overnight send calls `digest_post("report", text, parse_mode)` first (health-hub `api/digest.js`, env `DIGEST_URL` + `DIGEST_KEY` — Lambda environment, merged by hand with aws update-function-configuration on 11 Sep 2026; the push deploys via deploy-lambda.yml). Stored → no direct message; the 07:00 ⚪ Silent digest card carries a button that replays it in full (36 h). Collector down or env missing → the old silent direct send. Never make the direct send loud again.

## Signal ping (31 Oct 2026)

The day a /v2 signal fires (AAII fear 20+, VIX over VIX 3M, the 4 Lead combos, never a young one — `SIGNALS` in
`dashboard/lib/signalStudy.js`), Jalal gets one Telegram line + a Now-page item. The Mac runs it:
launchd `com.jalal.signal-ping` (daily 08:30) → `~/.local/bin/signal-ping` → `node
dashboard/scripts/signal-states.mjs` (the dashboard's own code over the LIVE site's baked files + sheet
series, prints JSON) → `now_ring.rang(signal:<id>)`, direct Telegram if the doorbell is off. A fire rings
once (`~/.local/state/signal-ping/seen.json`, written tmp + rename) and only while ≤ 7 days old; a failed
send isn't saved, so it retries the next day. `--dry` sends nothing; `--fake <id>` is a FAKE end-to-end
test. Log: `~/Library/Logs/signal-ping.log`. Rename a signal id and the next fire of it rings again — harmless.

`/api/signals` (19 Dec 2026) serves the same states for his phone widget (Claude app, "Market Tape", every 30 min):
`lib/signalFeed.js` holds the loader (`signalFeed`, shared with the script) and `signalUntil`, the day each signal
stops speaking, by /v2's own rules (AAII: 6 months after its newest 20+ survey; a combo: 6 months after its last fire,
or after today while both legs are past their lines; VIX: none). Change a "Bullish to" rule on /v2 → change `signalUntil` too.

A quiet run is not proof of calm markets (31 Oct 2026 robustness pass):
- A run that worked ends on `ok <date> · <N> signals`. That line is what the fleet row
  `signal-ping (dashboard signal fires -> one ping)` reads (github-notion-sync `fleet_health.py`, red after 26 h).
- A failed fetch exits 1 before anything rings (the script prints nothing).
- A signal whose newest reading is more than 5 days old can never fire: a sheet column that stopped, or a baked
  file that came back empty (`asOf: null`). The run still rings the fresh ones, then ends on `stale: <id> …`.
- Tests: `~/.local/bin/tests/test_signal_ping.py` (offline, stubs) and `dashboard/scripts/__tests__/signal-states.test.js`
  (the real script against a FAKE site on 127.0.0.1).

## Ask on /v2 (12 Dec 2026, his "the exact same thing done for the financial dashboard ... same level of discretion")

The 3 px grey dot right after "Markets" in the /v2 top bar (it reads as a full stop; `#ak-slot` in `app/v2/page.js`; `/` opens it
too) opens `components/Ask.js` (`#ask`; a 400 px column on desktop, a full sheet on phones; styles `app/v2/ask.css`). It is the
Algos site's Ask panel, ported: a Claude Code session on his Mac answers (the Mac side lives outside this repo).
**This site is public, so the passphrase is the only door.** The browser seals each question with his passphrase
(`lib/askSeal.js`: PBKDF2-SHA256 600,000 → AES-256-GCM; kept in this browser's localStorage `algos:cp`); the Mac opens it with
its own copy and refuses anything that does not open. Nothing here can check a passphrase, so a refusal forgets it and shows the
form again. Plaintext never reaches the server, a log, storage or a test (tests use FAKE words and a FAKE passphrase).
`POST /api/ask {env}` (`lib/ask.js cleanEnv` checks the shape) → `INCR fin:ask:n:<UTC day>` (over 80 → 429: this cap is what
stops passphrase guessing; do not raise it) → `RPUSH algos:ask:q {id, at, env, site:"fin"}` (this KV is the same Upstash the Algos
site uses: one queue, one relay on the Mac; the day counter is this site's own); `GET /api/ask?id=` returns KV `algos:ask:a:<id>` or
`{state:"queued"}`. The GET has no edge policy on purpose (`NO_EDGE` in `__tests__/cpuBudget.test.js`): only the panel polls it,
and only while one of his questions is out (2 s for a minute, then 5 s, gives up at 6 min). Opening the panel sends one sealed
`{wake: true}` (once per 20 min) so the Mac's session is ready; "–" minimises and the panel pops back with the answer; × stays
closed and the dot goes solid; the status line counts seconds; a reload keeps waiting. v1 (`/`) has no Ask.
**Width (his 12 Dec "I should be able to change the size ... automatically adjust ... especially a table").** The panel left edge drags (340 to 900 px, kept in localStorage `algos:ask:w`; double-click resets to 400); an answer whose table is wider than the panel grows the panel to fit (not saved). On a wide screen the page moves aside instead of lying under the panel: `Ask.js` sets `--ak-push` on `<html>` = min(panel width, viewport − 1100), and `.v2 { margin-right: var(--ak-push) }` (the page always keeps 1100 px; below that the panel overlays). Phones: full sheet, no drag.

## Owner card hardening (red team 19 Dec 2026)
- `/api/contact` counts the visitor (IPv4, or IPv6 /64) BEFORE the shared day count: a refused request never uses up the 40. Both counts refresh their TTL on every hit; the list is trimmed to 1,000.
- It takes only `application/json` from this site (`Sec-Fetch-Site` same-origin when the browser sends it): 415 otherwise.
- The hidden box is `hp_note`, `display:none` (a box named `company` gets filled by autofill). The page says "Received", never "Sent": nothing mails the owner until `RESEND_API_KEY` + `OWNER_EMAIL` are set (OWNER_EMAIL must be the Resend account address until a domain is verified; a reply shows the owner address).
- Read the requests: Upstash REST `LRANGE contact:requests 0 20` with the project KV token. Nothing reads them on a schedule yet.
- The opened card is `position: fixed` above the bottom-right corner, never inside the footer scrolling row; Escape or a tap outside closes it.
- Origin overlay (lib/origin.js): starts beside the FRED loop with its own 7 s cap, parse-checked, fault switches `?_fail=umich` / `treasury_real`; an origin outage carries the last good build's newer row (`carried`), never steps back; `_meta.messages` names the source; first week of January reads last year's Treasury file too.
- SPY day move (`priceMove`): the card's own move wins ONLY on an ex-dividend session (third Friday of Mar/Jun/Sep/Dec through Monday), gap 0.20–0.50, card live and not a saved copy. CNBC copper/gold dates follow the "weekend oil" rule (`quoteDay`): zero-change weekend stamp = settle date, a Sunday-evening price keeps its stamp.
- Footers: under 1100 px the links come first; classic footer keeps 60 px clear of the round menu button; `.econ-line` wraps last in the clock row.
- Contact requests LPUSH to contact:requests in the SAME Upstash store as Algos; the Mac job ~/.local/bin/contact-watch (launchd com.jalal.contact-watch) shows new ones on the Now page; keep the row shape {email, site, at} and the site name stable.
- Classic VIX card: the chip rides beside the numbers above 420 px and on the label line at 420 px and below (label reads "VIX" there); never alone on a line. Bull Checklist column is `minmax(0, 1fr)` on phones so the page never scrolls sideways at 320.
