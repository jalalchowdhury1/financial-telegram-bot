"""Rubber Band Radar engine — pure-maths tests (no network).

The engine lives in scripts/rubber_band.py. These tests pin the maths that the dashboard
dials, the Telegram line and the nightly alerts all depend on. Golden RSI values come
from comp_eval.rsi_arr (composer-auto-research/slimmer) so the radar and the machine's
own evaluator agree bit-for-bit on what "oversold" means.
"""
import importlib.util
import json
import pytest
import os

_spec = importlib.util.spec_from_file_location(
    "rubber_band",
    os.path.join(os.path.dirname(__file__), "..", "scripts", "rubber_band.py"),
)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "rubber_band_rsi_golden.json")


# --- RSI -------------------------------------------------------------------
def test_rsi_wilder_matches_comp_eval_golden():
    g = json.load(open(FIX))
    out = rb.rsi_wilder(g["closes"], 10)
    assert len(out) == len(g["closes"])
    for mine, ref in zip(out, g["rsi10"]):
        if ref is None:
            assert mine is None
        else:
            assert abs(mine - ref) < 1e-5


def test_rsi_wilder_warmup_is_none_and_all_up_is_100():
    px = [float(i) for i in range(1, 30)]          # monotonically rising
    out = rb.rsi_wilder(px, 10)
    assert out[:10] == [None] * 10
    assert all(v == 100.0 for v in out[10:])


def test_rsi_wilder_too_short_series_is_all_none():
    assert rb.rsi_wilder([1.0, 2.0, 3.0], 10) == [None, None, None]


# --- returns & events -------------------------------------------------------
def test_daily_returns():
    r = rb.daily_returns([100.0, 110.0, 99.0])
    assert r[0] is None and r[1:] == pytest.approx([0.10, -0.10])


def test_dip_events_excludes_events_whose_payoff_is_not_yet_known():
    rsi = [None, 10.0, 50.0, 20.0, 60.0, 25.0]      # dips at 1, 3, 5 — but 5 is the last bar
    assert rb.events_below(rsi, 32, n=len(rsi), hold=1) == [1, 3]


def test_rip_events_uses_strict_greater_than():
    rsi = [None, 79.0, 79.5, 90.0, 10.0]
    assert rb.events_above(rsi, 79, n=len(rsi), hold=1) == [2, 3]


def test_drawdown_events_flag_ten_day_falls_deeper_than_six_percent():
    px = [100.0] * 15 + [93.0, 95.0, 100.0]        # 15: -7% from the 10-day high; 16: -5%
    assert rb.events_drawdown(px, days=10, below=-0.06, n=len(px), hold=1) == [15]


# --- the rolling window ------------------------------------------------------
def _toy():
    # 9 closes; events at 2, 4, 6. Returns: r[i] = px[i]/px[i-1]-1
    px = [100, 100, 90, 99, 90, 108, 90, 99, 100]
    ret = rb.daily_returns([float(p) for p in px])
    return px, ret


def test_window_stats_uses_last_n_paid_events_and_span_from_oldest():
    px, ret = _toy()
    st = rb.window_stats([2, 4, 6], ret, n_events=2, t=7, hold=1)
    # window = events 4 and 6 (payoffs at 5 and 7); span from 4 to 7 = 3 days
    m_ev = (ret[5] + ret[7]) / 2
    m_all = (ret[5] + ret[6] + ret[7]) / 3
    assert st["span_days"] == 3
    assert abs(st["mean_event"] - m_ev) < 1e-12
    assert abs(st["mean_all"] - m_all) < 1e-12
    assert abs(st["excess"] - (m_ev - m_all)) < 1e-12
    assert st["hit"] == 1.0
    assert st["n"] == 2
    assert st["se"] > 0


def test_window_stats_is_none_until_n_events_have_paid_off():
    px, ret = _toy()
    assert rb.window_stats([2, 4, 6], ret, n_events=3, t=6, hold=1) is None   # event 6 pays at 7
    assert rb.window_stats([2, 4, 6], ret, n_events=3, t=7, hold=1) is not None


def test_series_excess_gives_one_value_per_day_from_first_full_window():
    px, ret = _toy()
    s = rb.series_excess([2, 4, 6], ret, n_events=2, n=len(px), hold=1)
    assert len(s) == len(px)
    assert s[:5] == [None] * 5                       # 2nd payoff lands on day 5
    assert all(v is not None for v in s[5:])


def test_run_length_at_end_counts_consecutive_days_on_the_wrong_side():
    assert rb.run_length_at_end([0.1, -0.1, -0.2, -0.3], negative=True) == 3
    assert rb.run_length_at_end([-0.1, 0.1, 0.2], negative=True) == 0
    assert rb.run_length_at_end([-0.1, 0.1, 0.2], negative=False) == 2
    assert rb.run_length_at_end([None, None], negative=True) == 0


# --- colours (the tested thresholds; see docs/rubber-band.md) ---------------
def test_count_at_end_counts_wrong_side_days_in_the_window():
    s = [0.1, -0.1, None, -0.2, -0.3]
    assert rb.count_at_end(s, 4, negative=True) == 3
    assert rb.count_at_end(s, 10, negative=True) == 3          # window longer than the series is fine
    assert rb.count_at_end(s, 4, negative=False) == 0
    assert rb.count_at_end([None, None], 5) == 0


def test_dip_colour_green_amber_red():
    assert rb.colour_dip(0.005, neg_days=0, stop_of=45) == "green"
    assert rb.colour_dip(0.0, neg_days=0, stop_of=45) == "green"
    assert rb.colour_dip(-0.001, neg_days=10, stop_of=45) == "amber"     # below water today
    assert rb.colour_dip(0.002, neg_days=33, stop_of=45) == "green"      # the 2002 near-miss level
    assert rb.colour_dip(0.002, neg_days=34, stop_of=45) == "amber"      # most of the window was bad
    assert rb.colour_dip(-0.001, neg_days=45, stop_of=45) == "red"
    assert rb.colour_dip(0.002, neg_days=45, stop_of=45) == "red"        # one good day does not reset STOP


def test_age_colour_thresholds_in_years():
    assert rb.colour_age(2.8) == "green"
    assert rb.colour_age(3.3) == "green"
    assert rb.colour_age(3.31) == "amber"
    assert rb.colour_age(4.01) == "red"


def test_rip_colour_hot_only_when_rips_keep_going():
    assert rb.colour_rip(-0.001, hot_days=0, hot_of=45) == "green"
    assert rb.colour_rip(0.0, hot_days=0, hot_of=45) == "green"
    assert rb.colour_rip(0.001, hot_days=10, hot_of=45) == "amber"
    assert rb.colour_rip(0.001, hot_days=45, hot_of=45) == "red"
    assert rb.colour_rip(-0.001, hot_days=45, hot_of=45) == "red"


# --- machines ------------------------------------------------------------------
def test_drawdown_and_months_underwater():
    dates = ["2026-01-05", "2026-02-02", "2026-03-02", "2026-04-01", "2026-05-01"]
    vals = [100.0, 120.0, 90.0, 100.0, 108.0]
    m = rb.leg_health(dates, vals)
    assert m["dd_pct"] == -10.0            # 108 vs peak 120
    assert m["peak_date"] == "2026-02-02"
    assert m["months_underwater"] == 3     # Feb 2 -> May 1
    assert m["worst_dd_pct"] == -25.0
    assert m["worst_dd_prior_pct"] == 0.0 and m["longest_underwater_prior_months"] == 0   # nothing completed before the Feb peak
    assert m["days_before_peak"] == 1 and m["first_date"] == "2026-01-05" and m["ret_window_pct"] is None


def test_leg_health_records_close_when_a_new_high_is_set():
    dates = [f"2025-{m:02d}-01" for m in range(1, 13)] + ["2026-01-01", "2026-02-01"]
    vals = [100, 80, 70, 90, 110, 100, 95, 120, 130, 125, 128, 135, 140, 120]    # -30% Jan->Mar completed; now -14%
    m = rb.leg_health(dates, vals, window=3)
    assert m["worst_dd_prior_pct"] == -30.0 and m["longest_underwater_prior_months"] == 3    # Jan 1 -> Apr 1
    assert m["dd_pct"] == pytest.approx(-14.29, abs=0.01) and m["months_underwater"] == 1
    assert m["ret_window_pct"] == pytest.approx(round((120 / 128 - 1) * 100, 2), abs=0.01)


def test_leg_health_at_a_new_high_is_zero():
    m = rb.leg_health(["2026-01-05", "2026-01-06"], [100.0, 101.0])
    assert m["dd_pct"] == 0.0 and m["months_underwater"] == 0


def test_underwater_record_is_elapsed_time_not_month_boundaries():
    # Red team 28 Nov #4: record 2021-11-01 -> 2023-02-28 (484 days, "15 months"); the current
    # stretch from 2025-01-31 checked 2026-05-07 is 461 days but crosses 16 month boundaries.
    from datetime import date, timedelta
    d, dates = date(2020, 1, 1), []
    while d <= date(2026, 5, 7):
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d += timedelta(days=1)
    vals, v = [], 100.0
    for s in dates:
        if s <= "2021-11-01" or "2023-03-01" <= s <= "2025-01-31":
            v += 0.1                                   # climbing to a new high
            vals.append(v)
        else:
            vals.append(v - 5)                         # underwater below the last peak
    m = rb.leg_health(dates, vals)
    assert m["peak_date"] == "2025-01-31" and m["dd_pct"] < 0
    leg = dict(m, name="C3", line_pct=None)
    out = rb.colour_machines([leg])
    assert out["colour"] != "red", out["reasons"]
    while dates[-1] < "2026-07-15":                    # past the record's length in sessions: now it IS red
        d += timedelta(days=1)
        if d.weekday() < 5:
            dates.append(d.isoformat()); vals.append(v - 5)
    assert rb.colour_machines([dict(rb.leg_health(dates, vals), name="C3", line_pct=None)])["colour"] == "red"


def test_monthly_lag_counts_full_months_where_a_trails_b():
    dates = ["2026-05-29", "2026-06-15", "2026-06-30", "2026-07-15", "2026-07-31", "2026-08-14", "2026-08-31", "2026-09-01"]
    a = [100, 101, 102, 103, 103, 104, 103, 103.5]       # Jun +2%, Jul +0.98%, Aug 0%
    b = [100, 100, 101, 104, 105, 105, 106, 106.2]       # Jun +1%, Jul +3.96%, Aug +0.95%
    assert rb.lag_months(dates, a, dates, b) == 2         # Jul and Aug (the last two full months)
    assert rb.lag_months(dates, b, dates, a) == 0


def test_machine_colour_written_line_and_own_records():
    base = {"months_underwater": 1, "worst_dd_prior_pct": -60.0, "longest_underwater_prior_months": 8, "days_before_peak": 400}
    legs = [dict(base, name="C3", dd_pct=-55.0, line_pct=-54), dict(base, name="C8-T", dd_pct=-5.0, line_pct=-31)]
    assert rb.colour_machines(legs, lag_months=0)["colour"] == "red"           # through the written line
    legs[0]["dd_pct"] = -45.0                                                   # within 10 pts of the line
    assert rb.colour_machines(legs, lag_months=0)["colour"] == "amber"
    legs[0]["dd_pct"] = -20.0
    assert rb.colour_machines(legs, lag_months=0)["colour"] == "green"
    assert rb.colour_machines(legs, lag_months=2)["colour"] == "green"         # lag is shown, never judged (2026-09-08)
    legs[0]["worst_dd_prior_pct"] = -30.0
    legs[0]["dd_pct"] = -31.0                                                   # deeper than any completed drawdown
    out = rb.colour_machines(legs)
    assert out["colour"] == "red" and "deepest drawdown ever" in out["reasons"][0]
    legs[0]["dd_pct"] = -26.0                                                   # 85% of the record
    assert rb.colour_machines(legs)["colour"] == "amber"
    legs[0]["dd_pct"] = -20.0
    legs[1]["months_underwater"] = 9                                            # longer than its record (8)
    assert rb.colour_machines(legs)["colour"] == "red"
    legs[1]["months_underwater"] = 6                                            # 75% of the record
    assert rb.colour_machines(legs)["colour"] == "amber"
    legs[1]["days_before_peak"] = 100                                           # too little history: records do not judge
    assert rb.colour_machines(legs)["colour"] == "green"


def test_machine_hedge_failure_is_red_only_when_book_falls_and_hedges_do_not_rise():
    base = {"months_underwater": 0, "worst_dd_prior_pct": -30.0, "longest_underwater_prior_months": 8,
            "days_before_peak": 400, "line_pct": None, "dd_pct": -6.0}
    legs = [dict(base, name="C3", ret_window_pct=-14.0), dict(base, name="m1", ret_window_pct=-6.0),
            dict(base, name="hedges", role="hedge", ret_window_pct=-1.0)]
    out = rb.colour_machines(legs)
    assert out["colour"] == "red" and "not hedging" in out["reasons"][0]        # book -10.8%, hedges down too
    legs[2]["ret_window_pct"] = 3.0                                             # hedges paid: fine
    assert rb.colour_machines(legs)["colour"] == "green"
    legs[2]["ret_window_pct"] = -1.0
    legs[0]["ret_window_pct"] = -2.0                                            # book only -2.7%: not a fall
    assert rb.colour_machines(legs)["colour"] == "green"
    del legs[2]                                                                 # no hedges curve: the check is off, not red
    out = rb.colour_machines(legs)
    assert out["colour"] == "green" and out["hedge_check"].startswith("off")


# --- snapshot & change detection --------------------------------------------------
def _synthetic_closes(n=2600, seed=7):
    import random
    rnd = random.Random(seed)
    px = [100.0]
    for _ in range(n - 1):
        px.append(px[-1] * (1 + rnd.gauss(0.0004, 0.014)))
    return px


def test_build_snapshot_has_five_dials_verdict_and_history():
    px = _synthetic_closes()
    dates = [f"D{i:05d}" for i in range(len(px))]
    curves = {"C3": (dates[-300:], px[-300:]), "m1": (dates[-300:], px[-300:]), "C8-T": (dates[-300:], px[-300:]), "Main": (dates[-300:], px[-300:])}
    snap = rb.build_snapshot(dates, px, curves, spec=rb.SPEC, generated_at="2026-09-02T22:30:00Z")
    assert snap["asOf"] == dates[-1]
    for k in ("slow", "fast", "age", "rip", "machines"):
        assert snap["dials"][k]["colour"] in ("green", "amber", "red", "grey"), k
    assert snap["verdict"]["colour"] in ("green", "amber", "red")
    assert isinstance(snap["verdict"]["text"], str) and snap["verdict"]["text"]
    assert snap["spec"]["version"] == rb.SPEC["version"]
    assert len(snap["history"]) > 100 and set(snap["history"][-1]) >= {"d", "slow", "fast", "rip"}
    assert snap["dials"]["slow"]["n"] == rb.SPEC["dip"]["slow_n"]


def test_percents_publish_at_4_dp_so_the_page_rounds_once():
    """FAKE number shaped like the 23 Dec 2026 rallies dial: −0.0547% was published as −0.055 and shown as −0.06%."""
    assert rb._pct(-0.0005471) == -0.0547 and f"{rb._pct(-0.0005471):.2f}" == "-0.05" and rb._pct(None) is None


def test_build_snapshot_with_too_little_history_goes_grey_not_crash():
    px = _synthetic_closes(n=40)
    dates = [f"D{i:05d}" for i in range(len(px))]
    snap = rb.build_snapshot(dates, px, {}, spec=rb.SPEC, generated_at="x")
    assert snap["dials"]["slow"]["colour"] == "grey"
    assert snap["dials"]["machines"]["colour"] == "grey"
    assert snap["verdict"]["colour"] in ("green", "amber", "red")


def test_colour_changes_reports_only_dials_that_changed():
    old = {"dials": {"slow": {"colour": "green"}, "fast": {"colour": "green"}, "rip": {"colour": "green"}, "age": {"colour": "green"}, "machines": {"colour": "green"}}, "verdict": {"colour": "green"}}
    new = json.loads(json.dumps(old))
    new["dials"]["fast"]["colour"] = "amber"
    new["verdict"]["colour"] = "amber"
    ch = rb.colour_changes(old, new)
    assert [c["dial"] for c in ch] == ["fast", "verdict"]
    assert ch[0] == {"dial": "fast", "from": "green", "to": "amber"}
    assert rb.colour_changes(None, new) == []       # first run: nothing to compare, no alert storm


# --- live-path guards -------------------------------------------------------------
def test_trim_intraday_drops_todays_bar_before_the_close_only():
    from datetime import datetime
    dates = ["2026-09-01", "2026-09-02"]; px = [1.0, 2.0]
    # 15:59 ET on the 2nd: today's bar is still forming -> drop it
    d, p = rb.trim_intraday(dates, px, now_et=datetime(2026, 9, 2, 15, 59))
    assert d == ["2026-09-01"] and p == [1.0]
    # 18:30 ET on the 2nd: the close is final -> keep it
    d, p = rb.trim_intraday(dates, px, now_et=datetime(2026, 9, 2, 18, 30))
    assert d == dates and p == px
    # next morning: yesterday's bar is obviously final
    d, p = rb.trim_intraday(dates, px, now_et=datetime(2026, 9, 3, 9, 0))
    assert d == dates


from datetime import date as _date, datetime as _dt, timedelta as _td
AFTER_CLOSE = _dt(2026, 12, 23, 18, 30)                         # the 23 Dec 2026 nightly run, New York time


def _sessions(n, end=_date(2026, 12, 23)):
    """n weekday dates up to `end`, NYSE holidays left out (FAKE prices go with them)."""
    out = []
    while len(out) < n:
        if end.weekday() < 5 and end.isoformat() not in rb.NYSE_HOLIDAYS:
            out.append(end.isoformat())
        end -= _td(days=1)
    return out[::-1]


def test_missing_sessions_names_a_dropped_finished_day_only():
    full = _sessions(40)
    assert rb.missing_sessions(full, AFTER_CLOSE) == []
    assert rb.missing_sessions([d for d in full if d != "2026-12-22"], AFTER_CLOSE) == ["2026-12-22"]   # the 23 Dec 2026 null
    assert rb.missing_sessions(full[:-1], _dt(2026, 12, 23, 15, 0)) == []        # today's close not final yet
    assert rb.missing_sessions(full[:-1], AFTER_CLOSE) == ["2026-12-23"]
    nov = _sessions(40, _date(2026, 12, 1))
    assert "2026-11-26" not in nov and rb.missing_sessions(nov, _dt(2026, 12, 1, 18, 30)) == []   # Thanksgiving is no session


def test_run_refuses_a_series_missing_a_session_and_keeps_the_last_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    dates = [d for d in _sessions(6001) if d != "2026-12-22"]; px = _synthetic_closes(n=6000)   # FAKE prices
    sent = []
    with pytest.raises(RuntimeError, match="2026-12-22"):
        rb.run(publish=False, fetch_closes=lambda: (dates, px), fetch_curves=lambda: {}, notifier=sent.append,
               log=lambda *_: None, now_et=AFTER_CLOSE)
    assert sent == [] and not (tmp_path / "rubber-band.json").exists()


def test_a_null_last_close_is_filled_from_the_quote_dated_that_day(monkeypatch):
    import sys, types, pandas as pd
    def fake_yf(closes, quote_day):
        idx = pd.DatetimeIndex(list(closes)).tz_localize("America/New_York")
        t = types.SimpleNamespace(history=lambda **kw: pd.DataFrame({"Close": list(closes.values())}, index=idx),
                                  history_metadata={"regularMarketTime": pd.Timestamp(quote_day + " 16:00", tz="America/New_York"),
                                                    "regularMarketPrice": 669.19})   # FAKE quote
        monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda _: t))
    fake_yf({"2026-12-21": 677.99, "2026-12-22": None}, "2026-12-22")                 # FAKE closes
    assert rb.fetch_qqq_closes() == (["2026-12-21", "2026-12-22"], [677.99, 669.19])
    fake_yf({"2026-12-21": 677.99, "2026-12-22": None, "2026-12-23": 677.26}, "2026-12-23")   # quote is the 23rd's: the 22nd stays out
    assert rb.fetch_qqq_closes() == (["2026-12-21", "2026-12-23"], [677.99, 677.26])


def test_nyse_holidays_match_the_dashboard_market_clock():
    import re
    js = open(os.path.join(os.path.dirname(__file__), "..", "dashboard", "lib", "marketClock.js")).read()
    block = js[js.index("NYSE_HOLIDAYS = {"):js.index("};", js.index("NYSE_HOLIDAYS = {"))]
    assert set(re.findall(r"'(\d{4}-\d{2}-\d{2})'", block)) == rb.NYSE_HOLIDAYS


def test_run_refuses_a_truncated_price_history(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    short = ([f"D{i:05d}" for i in range(400)], [100.0 + (i % 7) for i in range(400)])
    with pytest.raises(RuntimeError, match="too short"):
        rb.run(publish=False, alert=False, fetch_closes=lambda: short, fetch_curves=lambda: {}, log=lambda *_: None)


def test_run_end_to_end_with_injected_sources_alerts_only_on_change(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    px = _synthetic_closes(n=6000)
    dates = _sessions(len(px))                                  # real weekdays to 23 Dec 2026, the last 15 sessions complete
    sent = []
    args = dict(publish=False, fetch_closes=lambda: (dates, px), fetch_curves=lambda: {},
                notifier=lambda text: sent.append(text) or True, log=lambda *_: None, now_et=AFTER_CLOSE)
    snap1 = rb.run(**args)                       # first run: no previous state -> no alert
    assert sent == [] and snap1["asOf"] == dates[-1]
    snap2 = rb.run(**args)                       # same data -> same colours -> no alert
    assert sent == []
    # now force a colour change in the stored state and rerun -> exactly one alert
    st = rb.load_state(); st["last_snapshot"]["dials"]["slow"]["colour"] = "grey"; rb.save_state(st)   # grey never occurs with 6000 bars
    rb.run(**args)
    assert len(sent) == 1 and "slow" in sent[0]


def test_a_curve_more_than_one_session_old_is_missing_and_one_session_is_a_normal_night():
    px = _synthetic_closes(); dates = [f"D{i:05d}" for i in range(len(px))]       # FAKE
    cut = lambda k: (dates[-300:len(dates) - k], px[-300:len(px) - k])
    legs = [l["name"] for l in rb.SPEC["machines"]["legs"] if l.get("id")]
    build = lambda **behind: rb.build_snapshot(dates, px, {n: cut(behind.get(n.replace("-", "_"), 0)) for n in legs}, generated_at="x")
    normal = build(**{legs[0]: 1})
    assert "not_read" not in normal["dials"]["machines"] and "not read" not in normal["verdict"]["text"]
    s = build(**{legs[0]: 2})
    row = next(l for l in s["dials"]["machines"]["legs"] if l["name"] == legs[0])
    assert row["missing"] and row["dd_pct"] is None and row["asOf"] == dates[-3]
    assert s["dials"]["machines"]["not_read"] == [legs[0]]
    assert f"Curves not read: {legs[0]}." in s["verdict"]["text"] and "All legs" not in s["verdict"]["text"]
    s = rb.build_snapshot(dates, px, {n: cut(5) for n in legs}, generated_at="x")
    assert s["dials"]["machines"]["colour"] == "grey" and s["dials"]["machines"]["reason"] == "curves not read"
    assert "Machine curves not read." in s["verdict"]["text"]


def test_old_curves_send_no_message_and_keep_the_last_machines_colour(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    px = _synthetic_closes(n=6000); dates = _sessions(len(px)); sent = []          # FAKE
    legs = [l["name"] for l in rb.SPEC["machines"]["legs"] if l.get("id")]
    go = lambda k: rb.run(publish=False, fetch_closes=lambda: (dates, px), log=lambda *_: None, now_et=AFTER_CLOSE,
                          fetch_curves=lambda: {n: (dates[:len(dates) - k], px[:len(px) - k]) for n in legs}, notifier=lambda t: sent.append(t) or True)
    go(0); st = rb.load_state(); st["last_snapshot"]["dials"]["machines"]["colour"] = st["last_snapshot"]["verdict"]["colour"] = "red"; rb.save_state(st)
    s = go(4)
    assert s["dials"]["machines"]["colour"] == "grey" and s["changesSinceLastRun"] == [] and sent == []
    kept = rb.load_state()["last_snapshot"]
    assert kept["dials"]["machines"]["colour"] == kept["verdict"]["colour"] == "red"
    go(0)
    assert len(sent) == 1 and "machines" in sent[0].lower()                        # told once, by a night that read them


def _blind_night(tmp_path, monkeypatch, curves, **last):
    """FAKE: a full first night, its saved colours set to `last`, then one night on `curves(names, dates, px)`; slow and rip read green."""
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path)); build = rb.build_snapshot
    def calm(*a, **k):
        s = build(*a, **k); s["dials"]["slow"]["colour"] = s["dials"]["rip"]["colour"] = "green"
        return {**s, "verdict": rb.verdict(s["dials"])}
    monkeypatch.setattr(rb, "build_snapshot", calm)
    px = _synthetic_closes(n=6000); dates = _sessions(len(px)); sent = []
    go = lambda c: rb.run(publish=False, fetch_closes=lambda: (dates, px), log=lambda *_: None, now_et=AFTER_CLOSE,
                          fetch_curves=lambda: c, notifier=lambda t: sent.append(t) or True)
    names = [l["name"] for l in rb.SPEC["machines"]["legs"] if l.get("id")]
    go({n: (dates, px) for n in names}); st = rb.load_state()
    for k, c in last.items(): (st["last_snapshot"]["verdict"] if k == "verdict" else st["last_snapshot"]["dials"][k])["colour"] = c
    rb.save_state(st)
    return go(curves(names, dates, px)), sent, rb.load_state()["last_snapshot"]


OLD = lambda names, dates, px: {n: (dates[:-4], px[:-4]) for n in names}


@pytest.mark.parametrize("was", ["amber", "red"])
@pytest.mark.parametrize("curves", [OLD, lambda *_: {}], ids=["old", "missing"])
def test_an_alarm_whose_curves_went_unread_sends_no_message_and_is_kept(tmp_path, monkeypatch, curves, was):
    s, sent, kept = _blind_night(tmp_path, monkeypatch, curves, machines=was, verdict="red")
    assert s["dials"]["machines"]["colour"] == "grey" and sent == [] and s["changesSinceLastRun"] == []
    assert (kept["dials"]["machines"]["colour"], kept["verdict"]["colour"]) == (was, "red")


def test_another_dial_changing_on_a_blind_night_carries_no_all_clear(tmp_path, monkeypatch):
    s, sent, kept = _blind_night(tmp_path, monkeypatch, OLD, machines="red", verdict="red", age="FAKE")
    assert [c["dial"] for c in s["changesSinceLastRun"]] == ["age"]
    assert len(sent) == 1 and "• age" in sent[0] and "• verdict" not in sent[0] and "• machines" not in sent[0]
    assert kept["dials"]["machines"]["colour"] == kept["verdict"]["colour"] == "red"
    assert kept["dials"]["age"]["colour"] == s["dials"]["age"]["colour"]


def test_a_red_leg_that_was_read_still_rings_beside_an_old_one(tmp_path, monkeypatch):
    def curves(names, dates, px):                                                 # one leg old, the rest down 99% today
        return {n: (dates[:-4], px[:-4]) if n == names[0] else (dates, px[:-1] + [px[-1] * 0.01]) for n in names}
    s, sent, kept = _blind_night(tmp_path, monkeypatch, curves, machines="green", verdict="green")
    assert s["dials"]["machines"]["colour"] == s["verdict"]["colour"] == "red" and s["dials"]["machines"]["not_read"]
    assert len(sent) == 1 and "• machines" in sent[0] and "• verdict" in sent[0]
    assert kept["dials"]["machines"]["colour"] == kept["verdict"]["colour"] == "red"


def test_a_failed_alert_is_sent_again_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    px = _synthetic_closes(n=6000)
    dates = _sessions(len(px))
    base = dict(publish=False, fetch_closes=lambda: (dates, px), fetch_curves=lambda: {}, log=lambda *_: None, now_et=AFTER_CLOSE)
    rb.run(**base, notifier=lambda text: True)
    st = rb.load_state(); st["last_snapshot"]["dials"]["slow"]["colour"] = "grey"; rb.save_state(st)
    rb.run(**base, notifier=lambda text: False)  # Telegram down: the change must not be forgotten
    sent = []
    rb.run(**base, notifier=lambda text: sent.append(text) or True)
    assert len(sent) == 1 and "slow" in sent[0]
    rb.run(**base, notifier=lambda text: sent.append(text) or True)
    assert len(sent) == 1                        # delivered once, then quiet


def test_main_reports_a_failed_run_to_the_alert_thread(monkeypatch, tmp_path):
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    sent = []
    monkeypatch.setattr(rb, "send_alert", lambda text: sent.append(text) or True)
    def boom(): raise RuntimeError("yfinance returned no rows")
    monkeypatch.setattr(rb, "fetch_qqq_closes", boom)
    rc = rb.main(["rubber_band.py", "run", "--no-publish"])
    assert rc != 0 and len(sent) == 1 and "FAILED" in sent[0] and "yfinance" in sent[0]


def test_failed_run_alert_is_html_safe(monkeypatch, tmp_path):
    # Red team 28 Nov #5: the alert goes out as HTML; a raw '<' ("20 bars < 5000") made Telegram 400 it.
    monkeypatch.setattr(rb, "STATE_DIR", str(tmp_path))
    sent = []
    monkeypatch.setattr(rb, "send_alert", lambda text: sent.append(text) or True)
    monkeypatch.setattr(rb, "fetch_qqq_closes", lambda: ([f"d{i}" for i in range(20)], [1.0] * 20))
    assert rb.main(["rubber_band.py", "run", "--no-publish"]) == 1
    assert len(sent) == 1 and "<" not in sent[0] and "&lt;" in sent[0]


def test_defensive_summary_reads_trigger_state(tmp_path):
    assert rb.defensive_summary(str(tmp_path / "missing.json")) is None
    p = tmp_path / "defensive.json"
    p.write_text(json.dumps({"mode": "DEFENSIVE", "last_asof": "2026-09-08", "streak": {"slow": 0, "rip": 0, "machines": 2},
                             "green_streak": 3, "pending": None, "history": [], "defensive_since": "2026-09-01"}))
    s = rb.defensive_summary(str(p))
    assert s["mode"] == "DEFENSIVE" and s["streak"]["machines"] == 2 and s["defensive_since"] == "2026-09-01"
    assert s["rules"]["reentry_closes"] == 10
