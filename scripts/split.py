#!/usr/bin/env python3
"""Main / Shartino split for the dashboard's Indicators card (14 Nov 2026).

No broker or Composer call. It starts from the two totals Jalal last read off Composer
(the anchor, kept only on this Mac in ~/.config/split-anchor.json) and rolls each one
forward on Composer's own curve of that algo (the copy own-watch saves each morning). A replay on the night
shift's engine (refresh()) checks it and is never published for a close Composer has not served. Only percentages leave the
Mac: {asOf, main, target, band, anchored, history of main %} goes to a secret gist that /api/split relays.

  split.py run                       publish today's split
  split.py set MAIN_USD SHARTINO_USD [YYYY-MM-DD]   new anchor (after he moves money). Read the
                                     totals while the market is closed. No date = the last close
                                     (today from 16:00 New York time, 13:00 on a
                                     half day, else yesterday). Re-anchor
                                     after any edit of a live tree too: the curve replays the NEW
                                     tree over the days the money ran the old one.
"""
import datetime, json, os, subprocess, sys, tempfile, zoneinfo

CFG = os.path.expanduser("~/.config/split-anchor.json")
HIST = os.path.expanduser("~/.config/split-history.json")
CURVES = os.path.expanduser("~/PycharmProjects/composer-auto-research/nightshift/state/curve-{}.json")
OWN = os.path.expanduser("~/.config/own-watch/trees/last.json")   # Composer's own trees + curves, saved by own-watch 06:25 (Mac only)
GAP = 0.25   # points: an engine day further than this from Composer's since the anchor is noted in the log
GH = "/opt/homebrew/bin/gh"
EARLY = {"2026-11-27", "2026-12-24", "2027-11-26", "2028-07-03", "2028-11-24"}   # 13:00 closes: EARLY_CLOSES in dashboard/lib/marketClock.js
HOLIDAYS = {"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
            "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
            "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25"}   # NYSE_HOLIDAYS in the same file
DAY0 = datetime.date(1970, 1, 1)


def rolled(usd, curve, anchor, upto=None):
    """usd on the anchor day -> (usd at the curve's last close up to day `upto`, that close's date)."""
    a = max(d for d in curve if d <= (datetime.date.fromisoformat(anchor) - DAY0).days)
    last = max(d for d in curve if upto is None or d <= upto)
    return usd * curve[last] / curve[a], str(DAY0 + datetime.timedelta(last))


def own_curve(cfg, seat="shartino"):
    """A seat's own curve file, replayed here (22 Nov 2026: he swaps Shartino for Opposite 3; the night shift
    measures Main and Shartino only; 16 Dec: Main too, see refresh()). None = the night shift's file."""
    b = cfg[seat]
    return os.path.expanduser(b["curve"]) if b.get("curve") else None


def refresh(cfg):
    """Replays every seat that names its own curve file on the night shift's own engine and prices (read-only: one
    GET of each tree, no backtest call), back to back on one price pack, so both curves end on the same close. 16 Dec
    2026: the 01:30 night shift met Yahoo's empty 15 Dec bar, the pack was refilled at 07:09, and Main's night-shift
    curve stayed a day behind Opposite 3's. A failed replay keeps that seat's last file; its error is returned."""
    code = ("import hashlib,json,os,sys; from nightshift import run as R; t=R.composer_tree(sys.argv[1]); "
            "s=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()[:12]; "
            "c=R.run_bt(t,sys.argv[2])['curve']; json.dump(c,open(sys.argv[3]+'.tmp','w')); os.replace(sys.argv[3]+'.tmp',sys.argv[3]); print('sha',s)")
    failed, live = [], {}   # live: each replayed seat's tree sha (as main-match's), stored at `set`, checked every run
    for seat in ("main", "shartino"):
        if not own_curve(cfg, seat): continue
        try: r = subprocess.run(["/usr/bin/python3", "-c", code, cfg[seat]["sid"], cfg[seat]["start"], own_curve(cfg, seat)],
                                cwd=os.path.dirname(os.path.dirname(os.path.dirname(CURVES))), capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired: failed.append(f"{seat} replay failed: no answer in 300 s"); continue
        if r.returncode: failed.append(f"{seat} replay failed: {r.stderr.strip()[-200:]}")
        else: live[seat] = next((l[4:] for l in r.stdout.splitlines() if l.startswith("sha ")), None)
    return failed, live


def topup_due(snap, cfg, today):
    """The top-up reminder's text on its day, else None (his 22 Nov "set up a reminder for me": the ballast only
    protects while it is topped back up; quarterly had the smallest fall in the study). Under 1 point off = no card."""
    t = cfg.get("topup")
    if not t or today < t["next"]: return None
    if snap.get("flag"): return f"<b>⚖️ Top-up day · no move yet</b>\n{snap['flag']}: the split is not confirmed."
    m, tg, o = snap["main"], snap["target"], snap["other"]
    if abs(m - tg) < 1: return ""
    move = f"Move {round(100 * (m - tg) / m)}% of Main → {o}" if m > tg else f"Move {round(100 * (tg - m) / (100 - m))}% of {o} → Main"
    return f"<b>⚖️ Top-up day · Main {round(m)} / {o} {100 - round(m)}</b>\n{move} to be back at {tg} / {100 - tg}."


def remind(snap, cfg):
    """Sends the top-up reminder (Now page + doorbell, else the old Telegram message) and books the next one."""
    text = topup_due(snap, cfg, str(datetime.date.today()))
    if text is None or datetime.datetime.now().hour < 9: return
    if text:
        sys.dont_write_bytecode = True; sys.path.append(os.path.expanduser("~/.local/bin")); import now_ring
        if snap.get("flag"):   # no move while a flag stands: the why once on the Now page, and `next` stays, so the move comes when it clears
            now_ring.rang(f"split:topup:{cfg['topup']['next']}:flag", "split", message=text, tone="amber", ttl_h=72); return
        if not now_ring.rang(f"split:topup:{cfg['topup']['next']}", "split", message=text, tone="amber", ttl_h=72):
            env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
            tok = next(l.split("=", 1)[1].strip().strip("\"'") for l in open(env) if l.startswith("TELEGRAM_TOKEN="))
            chat = os.environ.get("RUBBER_BAND_ALERT_CHAT") or next(l.split("=", 1)[1].strip().strip("\"'") for l in open(env) if l.startswith("TELEGRAM_CHAT_ID="))
            import urllib.parse
            body = urllib.parse.urlencode({"chat_id": chat, "parse_mode": "HTML", "text": text})
            r = subprocess.run([os.path.expanduser("~/.local/bin/tgpost"), "split", tok, "sendMessage", "-X", "POST", "--data-binary", body],
                               capture_output=True, text=True, timeout=40)
            if r.returncode or '"ok":false' in r.stdout: raise SystemExit(f"top-up reminder not sent: {r.stdout[:120]}")
    nxt = datetime.date.fromisoformat(cfg["topup"]["next"]) + datetime.timedelta(cfg["topup"]["every"])
    write_cfg({**json.load(open(CFG)), "topup": {**cfg["topup"], "next": str(nxt)}})


def seat_name(cfg, k): return "Main" if k == "main" else cfg[k].get("name", "Opposite 3")


def seat_curves(cfg):
    """{seat: curve} on Composer's own curve (own-watch's copy, found by the tree's id = the seat's sid) for every day it has
    served + flags: a seat with no Composer curve, or one the engine is more than one close ahead of (24 Dec 2026: own-watch's
    copy could stand still for days with no flag). A newer engine-only close is not used: the 04:00 run published last
    night's close unchecked until 09:00. The engine carries on only up to an anchor day newer than the copy. 23 Dec 2026: a payout the
    price pack lacked cost Opposite 3 4.2 points on 21 Dec on the engine, and the tile read 0.8 point too much Main."""
    try: own = json.load(open(OWN))
    except FileNotFoundError: own = {"T": {}, "C": {}}
    a = (datetime.date.fromisoformat(cfg["date"]) - DAY0).days
    out, flags = {}, []
    for k in ("main", "shartino"):
        eng = {int(d): v for d, v in json.load(open(own_curve(cfg, k) or CURVES.format(cfg[k]["sid"]))).items()}
        key = next((o for o, t in own["T"].items() if t.get("id") == cfg[k]["sid"]), None)
        comp = {(datetime.date.fromisoformat(d) - DAY0).days: v for d, v in own["C"].get(key, {}).items()}
        if not comp:
            flags.append(f"{seat_name(cfg, k)}: no Composer curve"); out[k] = eng; continue
        both = sorted(d for d in comp if d in eng)
        off = [d for p, d in zip(both, both[1:]) if d > a and abs(100 * (eng[d] / eng[p] - comp[d] / comp[p])) > GAP]
        if off: print(f"note · {seat_name(cfg, k)} engine ≠ Composer on {DAY0 + datetime.timedelta(off[-1])}: Composer's curve is the one used")   # the number is right, so no flag: a flag would hold the top-up until a re-anchor
        L = max(comp)
        if sum(d > max(L, a) for d in eng) > 1: flags.append(f"{seat_name(cfg, k)}: Composer's curve ends {DAY0 + datetime.timedelta(L)}")   # one close is normal: 04:00 reads yesterday's 06:25 copy
        out[k] = {**comp, **{d: comp[L] * v / eng[L] for d, v in eng.items() if L < d <= a}} if L in eng else comp
    return out, flags


def snapshot(cfg, live=None):
    """live: {seat: tree sha} from refresh(); a seat whose anchor stored another sha was edited since (no sha stored = no check)."""
    c, flags = seat_curves(cfg)
    flags += [f"{seat_name(cfg, k)} edited since the anchor · re-anchor" for k in ("main", "shartino")
              if cfg[k].get("sha") and (live or {}).get(k) and live[k] != cfg[k]["sha"]]
    end = min(max(v) for v in c.values())   # the latest close both have: a curve a day behind = an older tile (dated, graded), not none
    main, d1 = rolled(cfg["main"]["usd"], c["main"], cfg["date"], end)
    shar, d2 = rolled(cfg["shartino"]["usd"], c["shartino"], cfg["date"], end)
    if d1 != d2: raise SystemExit(f"curves have no shared last close: {d1} / {d2}")
    snap = {"asOf": d1, "main": round(100 * main / (main + shar), 2), "target": cfg["target"],
            "band": cfg["band"], "anchored": cfg["date"], "other": cfg["shartino"].get("name", "Opposite 3"),
            "generatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    return {**snap, "flag": " · ".join(flags)} if flags else snap


def with_history(snap, cfg):
    """snap + history [[day, main %], ...] for the tile's chart. The log (Mac only) gains one day per
    close and survives a new anchor, so a money move shows as a step. Born with the 3 months before
    the anchor, rolled BACKWARDS on the curves: true only if no money moved in those months, so
    `logFrom` tells the chart where the real log starts."""
    try: log = json.load(open(HIST))
    except FileNotFoundError:
        c = {k: {int(d): v for d, v in json.load(open(CURVES.format(cfg[k]["sid"]))).items()} for k in ("main", "shartino")}
        a = max(d for d in c["main"] if d <= (datetime.date.fromisoformat(cfg["date"]) - DAY0).days)
        usd = lambda k, d: cfg[k]["usd"] * c[k][d] / c[k][a]
        log = {"from": str(DAY0 + datetime.timedelta(a)),
               "days": {str(DAY0 + datetime.timedelta(d)): round(100 * usd("main", d) / (usd("main", d) + usd("shartino", d)), 2)
                        for d in sorted(c["main"]) if a - 92 <= d < a and d in c["shartino"]}}
    if snap["asOf"] >= cfg["date"]: log["days"][snap["asOf"]] = snap["main"]   # a new anchor whose close is not served yet: the close before keeps the split it had (20 Nov 2026)
    else: log["days"][cfg["date"]] = snap["main"]   # and the anchor day has the new one, so the pop-up ends where the tile is
    c = seat_curves(cfg)[0]
    for d in sorted(log["days"])[-10:]:   # the last 10 days again on today's curves, so a day the engine got wrong heals; days up to the anchor were rolled from older totals and stay
        n = (datetime.date.fromisoformat(d) - DAY0).days
        if d > cfg["date"] and n in c["main"] and n in c["shartino"]:
            m, s = (rolled(cfg[k]["usd"], c[k], cfg["date"], n)[0] for k in ("main", "shartino"))
            log["days"][d] = round(100 * m / (m + s), 2)
    json.dump(log, open(HIST + ".tmp", "w")); os.replace(HIST + ".tmp", HIST)
    return {**snap, "logFrom": log["from"], "history": sorted(log["days"].items())[-400:]}


def write_cfg(cfg):
    json.dump(cfg, open(CFG + ".tmp", "w"), indent=1)
    os.replace(CFG + ".tmp", CFG)


def publish(snap, cfg):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "split.json")
        json.dump(snap, open(path, "w"))
        if cfg.get("gist"):
            subprocess.run([GH, "gist", "edit", cfg["gist"], "-f", "split.json", path], check=True, timeout=60)
        else:
            out = subprocess.run([GH, "gist", "create", "--filename", "split.json", path], check=True, timeout=60,
                                 capture_output=True, text=True).stdout
            cfg["gist"] = out.strip().rsplit("/", 1)[-1]
            write_cfg(cfg)


def last_close_day(now=None):
    """The day whose close the totals on his screen are: today from 16:00 New York time (13:00 on a half day), else yesterday."""
    now = now or datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York"))
    return str(now.date() if now.hour >= (13 if str(now.date()) in EARLY else 16) else now.date() - datetime.timedelta(1))


def session(day):
    """That day, or the last session before it on a weekend or holiday: the close its totals are."""
    d = datetime.date.fromisoformat(day)
    while d.weekday() > 4 or str(d) in HOLIDAYS: d -= datetime.timedelta(1)
    return str(d)


def new_anchor(cfg, main, shartino, date=None, live=None):
    """cfg with a new anchor (+ each replayed seat's tree sha from refresh(), an old one dropped); raises before anything is
    saved when a value is off."""
    date = str(datetime.date.fromisoformat(date)) if date else last_close_day()
    if min(main, shartino) <= 0 or date > str(datetime.date.today()):
        raise SystemExit("set: both totals must be above 0 and the date not in the future")
    date = session(date)
    seat = lambda k, usd: {**{x: v for x, v in cfg[k].items() if x != "sha"}, "usd": usd, **({"sha": live[k]} if (live or {}).get(k) else {})}
    cfg = {**cfg, "date": date, "main": seat("main", main), "shartino": seat("shartino", shartino)}
    snapshot(cfg)   # a bad anchor fails here, before it is saved
    return cfg


if __name__ == "__main__":
    cfg = json.load(open(CFG))
    failed, live = refresh(cfg)
    if sys.argv[1] == "set":
        if failed: raise SystemExit("; ".join(failed) + " · nothing saved, run set again")   # an anchor with no tree stamp never says "edited since the anchor"
        cfg = new_anchor(cfg, float(sys.argv[2]), float(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None, live)
        write_cfg(cfg)
    snap = with_history(snapshot(cfg, live), cfg)
    publish(snap, cfg)
    if sys.argv[1] == "run": remind(snap, cfg)
    print(f"=== split {json.dumps({**snap, 'history': len(snap['history'])})} ===")
    if failed or "flag" in snap: raise SystemExit("; ".join(failed + ([snap["flag"]] if "flag" in snap else [])))   # published the latest shared close (+ its flag); the job still shows red
