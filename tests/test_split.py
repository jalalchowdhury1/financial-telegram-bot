"""scripts/split.py: the split maths on FAKE curves (no gist, no real anchor)."""
import json, re, sys, os
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import split

DAY = 20770  # 2026-11-13, a Friday


@pytest.fixture
def curves(tmp_path, monkeypatch):
    monkeypatch.setattr(split, "CURVES", str(tmp_path / "curve-{}.json"))
    monkeypatch.setattr(split, "HIST", str(tmp_path / "history.json"))
    monkeypatch.setattr(split, "OWN", str(tmp_path / "own-watch-last.json"))   # never the Mac's real copy
    def write(sid, curve): json.dump({str(k): v for k, v in curve.items()}, open(tmp_path / f"curve-{sid}.json", "w"))
    return write


def cfg(date="2026-11-13"):
    return {"date": date, "main": {"sid": "M", "usd": 700.0}, "shartino": {"sid": "S", "usd": 300.0}, "target": 70, "band": 10}


def test_anchor_day_is_the_anchor_split(curves):
    curves("M", {DAY - 1: 5.0, DAY: 9.0}); curves("S", {DAY - 1: 2.0, DAY: 2.0})
    s = split.snapshot(cfg())
    assert (s["asOf"], s["main"], s["anchored"]) == ("2026-11-13", 70.0, "2026-11-13")


def test_rolls_each_total_with_its_own_curve(curves):
    curves("M", {DAY: 10.0, DAY + 3: 12.0}); curves("S", {DAY: 4.0, DAY + 3: 4.2})   # Main +20%, Shartino +5%
    s = split.snapshot(cfg())
    assert s["asOf"] == "2026-11-16" and s["main"] == round(100 * 840 / (840 + 315), 2) == 72.73


def test_weekend_anchor_uses_the_last_close_before_it(curves):
    curves("M", {DAY: 10.0, DAY + 3: 5.0}); curves("S", {DAY: 4.0, DAY + 3: 4.0})    # Main halves on Monday
    assert split.snapshot(cfg("2026-11-15"))["main"] == round(100 * 350 / 650, 2)


def test_history_rewritten_by_a_new_tree_only_needs_the_ratio(curves):
    curves("M", {DAY: 1e9, DAY + 3: 1.1e9}); curves("S", {DAY: 3.0, DAY + 3: 3.0})
    assert split.snapshot(cfg())["main"] == round(100 * 770 / 1070, 2)


def test_curves_ending_on_different_days_publish_the_latest_shared_close(curves):
    """16 Dec 2026 known-bad replay: Main's night-shift curve ended 14 Dec, Opposite 3's replay 15 Dec -> the job
    exited 1 and the tile sat on an old day for 42 h. Now it publishes 14 Dec (dated, so the freshness row grades it)."""
    d14 = 20801                                    # 2026-12-14, a Monday
    curves("M", {DAY: 10.0, d14: 12.0}); curves("S", {DAY: 4.0, d14: 4.2, d14 + 1: 9.9})
    s = split.snapshot(cfg())
    assert s["asOf"] == "2026-12-14" and s["main"] == round(100 * 840 / (840 + 315), 2)


def test_a_gap_on_the_shared_close_still_publishes_nothing(curves):
    curves("M", {DAY: 10.0, DAY + 3: 12.0}); curves("S", {DAY: 4.0, DAY + 1: 4.0, DAY + 4: 4.0})   # S has no DAY+3
    with pytest.raises(SystemExit): split.snapshot(cfg())


def test_refresh_replays_main_and_ballast_and_reports_a_failed_seat(monkeypatch, tmp_path):
    calls = []
    def fake(args, **kw):
        calls.append(args[3])
        return type("R", (), {"returncode": 1 if args[3] == "M" else 0, "stderr": "ReadTimeout api.composer.trade\n",
                              "stdout": "engine chatter\nsha 0123abcd4567\n"})()
    monkeypatch.setattr(split.subprocess, "run", fake)
    c = {**cfg(), "main": {"sid": "M", "usd": 1.0, "curve": str(tmp_path / "m"), "start": "2013-10-01"},
         "shartino": {"sid": "S", "usd": 1.0, "curve": str(tmp_path / "s"), "start": "2019-11-26"}}
    assert split.refresh(c) == (["main replay failed: ReadTimeout api.composer.trade"], {"shartino": "0123abcd4567"}) and calls == ["M", "S"]
    assert split.refresh(cfg()) == ([], {}) and calls == ["M", "S"]             # no own files = the night shift's, nothing replayed


def test_anchor_before_the_curve_starts_fails_loudly(curves):
    curves("M", {DAY: 10.0}); curves("S", {DAY: 4.0})
    with pytest.raises(ValueError): split.snapshot(cfg("2020-01-01"))


def test_no_date_means_the_last_close_not_today(curves):
    import datetime, zoneinfo
    ny = zoneinfo.ZoneInfo("America/New_York")
    assert split.last_close_day(datetime.datetime(2026, 11, 17, 8, 0, tzinfo=ny)) == "2026-11-16"    # Tuesday before the open
    assert split.last_close_day(datetime.datetime(2026, 11, 18, 0, 30, tzinfo=ny)) == "2026-11-17"   # after midnight
    assert split.last_close_day(datetime.datetime(2026, 11, 17, 16, 5, tzinfo=ny)) == "2026-11-17"   # after the close
    assert split.last_close_day(datetime.datetime(2026, 12, 24, 12, 55, tzinfo=ny)) == "2026-12-23"  # a half day before its 13:00 close
    assert split.last_close_day(datetime.datetime(2026, 12, 24, 13, 30, tzinfo=ny)) == "2026-12-24"  # and after it
    clock = open(os.path.join(os.path.dirname(split.__file__), "..", "dashboard", "lib", "marketClock.js")).read()
    assert split.EARLY == set(re.findall(r"\d{4}-\d\d-\d\d", re.search(r"EARLY_CLOSES = new Set\((.*?)\)", clock)[1]))
    assert split.HOLIDAYS == set(re.findall(r"'(\d{4}-\d\d-\d\d)':", re.search(r"NYSE_HOLIDAYS = \{(.*?)\};", clock, re.S)[1]))


def test_a_bad_set_is_refused_before_it_is_saved(curves):
    curves("M", {DAY: 10.0}); curves("S", {DAY: 4.0})
    for bad in ((700.0, 300.0, "11/13/2026"), (700.0, 300.0, "2026-11-5"), (0.0, 300.0, "2026-11-13"), (700.0, 300.0, "2999-01-01")):
        with pytest.raises((SystemExit, ValueError)): split.new_anchor(cfg(), *bad)
    ok = split.new_anchor(cfg(), 600.0, 400.0, "2026-11-13")
    assert (ok["main"], ok["date"]) == ({"sid": "M", "usd": 600.0}, "2026-11-13") and split.snapshot(ok)["main"] == 60.0


def test_a_weekend_or_holiday_anchor_is_the_session_before(curves):
    """FAKE: set on a Sunday, the pop-up kept Friday's old split until Monday's close was served."""
    curves("M", {DAY - 1: 10.0, DAY: 10.0}); curves("S", {DAY - 1: 4.0, DAY: 4.0})
    split.with_history(split.snapshot(cfg()), cfg())
    new = split.new_anchor(cfg(), 600.0, 400.0, "2026-11-15")
    snap = split.with_history(split.snapshot(new), new)
    assert new["date"] == "2026-11-13" and snap["main"] == 60.0 and list(snap["history"][-1]) == ["2026-11-13", 60.0]
    assert (split.session("2026-11-26"), split.session("2027-07-05")) == ("2026-11-25", "2027-07-02")


def test_a_replay_that_hangs_is_a_failed_seat_not_a_stopped_publish(monkeypatch, tmp_path):
    def hang(args, **kw): raise split.subprocess.TimeoutExpired(args, kw["timeout"])
    monkeypatch.setattr(split.subprocess, "run", hang)
    c = {**cfg(), "main": {"sid": "M", "usd": 1.0, "curve": str(tmp_path / "m"), "start": "2013-10-01"}}
    assert split.refresh(c) == (["main replay failed: no answer in 300 s"], {})


def test_an_anchor_set_before_its_close_is_served_leaves_the_close_before_as_it_was(curves):
    m, s = {DAY - 1: 10.0, DAY: 10.0}, {DAY - 1: 4.0, DAY: 4.0}; curves("M", m); curves("S", s)
    split.with_history(split.snapshot(cfg()), cfg())
    moved = {**cfg("2026-11-16"), "main": {"sid": "M", "usd": 600.0}, "shartino": {"sid": "S", "usd": 400.0}}
    assert dict(split.with_history(split.snapshot(moved), moved)["history"])["2026-11-13"] == 70.0       # it was published as 70
    assert json.load(open(split.HIST))["days"]["2026-11-16"] == 60.0            # and the chart ends on the tile's new split
    curves("M", {**m, DAY + 3: 10.0}); curves("S", {**s, DAY + 3: 4.0})
    assert [list(x) for x in split.with_history(split.snapshot(moved), moved)["history"][-2:]] == [["2026-11-13", 70.0], ["2026-11-16", 60.0]]


def test_history_is_born_with_the_months_before_the_anchor_then_gains_a_day_per_close(curves):
    m = {DAY - 200: 1.0, DAY - 2: 8.0, DAY - 1: 10.0, DAY: 10.0}; s = {DAY - 200: 4.0, DAY - 2: 4.0, DAY - 1: 4.0, DAY: 4.0}
    curves("M", m); curves("S", s)
    one = split.with_history(split.snapshot(cfg()), cfg())
    assert one["logFrom"] == "2026-11-13"
    assert one["history"] == [("2026-11-11", round(100 * 560 / 860, 2)), ("2026-11-12", 70.0), ("2026-11-13", 70.0)]   # 200 days back is left out
    curves("M", {**m, DAY + 3: 12.0}); curves("S", {**s, DAY + 3: 4.0})
    two = split.with_history(split.snapshot(cfg()), cfg())
    assert [d for d, _ in two["history"]] == ["2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16"] and two["history"][-1][1] == two["main"]
    moved = {**cfg("2026-11-16"), "main": {"sid": "M", "usd": 600.0}, "shartino": {"sid": "S", "usd": 400.0}}   # he moved money: the old days stay, the new day steps
    three = split.with_history(split.snapshot(moved), moved)
    assert [list(x) for x in three["history"][-2:]] == [["2026-11-13", 70.0], ["2026-11-16", 60.0]]


def test_ballast_swap_and_topup(curves, tmp_path):
    """22 Nov: the ballast seat can be another algo with its own curve file and name; the top-up card is due on its day."""
    curves("M", {DAY: 10.0, DAY + 3: 12.0}); curves("S", {DAY: 4.0, DAY + 3: 4.2}); own = tmp_path / "own.json"; own.write_text(json.dumps({str(DAY): 4.0, str(DAY + 3): 4.2}))
    c = {**cfg(), "shartino": {"sid": "X", "usd": 300.0, "name": "Opposite 3", "curve": str(own), "start": "2019-11-26"}, "topup": {"next": "2027-02-22", "every": 91}}
    composer(tmp_path, {DAY: 10.0, DAY + 3: 12.0}, {DAY: 4.0, DAY + 3: 4.2}, o3="X")   # Composer agrees: no flag
    s = split.snapshot(c)
    assert s["other"] == "Opposite 3" and s["main"] == round(100 * 840 / 1155, 2) and split.snapshot(cfg())["other"] == "Opposite 3"
    assert split.topup_due(s, c, "2027-02-21") is None and split.topup_due(s, cfg(), "2027-02-22") is None
    assert split.topup_due(s, c, "2027-02-22") == "<b>⚖️ Top-up day · Main 73 / Opposite 3 27</b>\nMove 4% of Main → Opposite 3 to be back at 70 / 30."
    assert split.topup_due({**s, "main": 70.4}, c, "2027-02-22") == ""


# --- 23 Dec 2026: Composer's own curves set the split; the engine only checks them (FAKE numbers throughout) -----------
def composer(tmp_path, m, s, o3="S"):
    """own-watch's saved copy: trees by id, curves by ISO day (FAKE)."""
    iso = lambda c: {str(split.DAY0 + __import__("datetime").timedelta(d)): v for d, v in c.items()}
    (tmp_path / "own-watch-last.json").write_text(json.dumps({"T": {"main": {"id": "M"}, "o3": {"id": o3}}, "C": {"main": iso(m), "o3": iso(s)}}))


def test_composer_curves_set_the_split_and_an_engine_slip_is_noted_not_flagged(curves, tmp_path, capsys):
    """FAKE: an unposted payout makes the engine's Opposite 3 fall 4.2 % on DAY+4 where Composer rose 1.7 %."""
    m = {DAY: 10.0, DAY + 3: 12.0, DAY + 4: 12.0}
    curves("M", {**m, DAY + 5: 13.2}); curves("S", {DAY: 4.0, DAY + 3: 4.2, DAY + 4: 4.2 * 0.958, DAY + 5: 4.2 * 0.958})
    composer(tmp_path, m, {DAY: 4.0, DAY + 3: 4.2, DAY + 4: 4.2 * 1.017})   # Composer has not served DAY+5 yet
    s = split.snapshot(cfg())
    main, shar = 700 * 12.0 / 10, 300 * 4.2 * 1.017 / 4.0                   # Composer to DAY+4; the engine-only DAY+5 waits for the 09:00 run
    assert s["asOf"] == "2026-11-17" and s["main"] == round(100 * main / (main + shar), 2)
    assert "flag" not in s and "note · Opposite 3 engine ≠ Composer on 2026-11-17" in capsys.readouterr().out   # the number is Composer's: a note, never a hold
    s = {**s, "flag": "Opposite 3: no Composer curve"}
    t = {**cfg(), "topup": {"next": "2026-11-18", "every": 91}}
    assert split.topup_due(s, t, "2026-11-18") == "<b>⚖️ Top-up day · no move yet</b>\nOpposite 3: no Composer curve: the split is not confirmed."


def test_engine_and_composer_agreeing_publish_the_same_feed_as_before(curves, tmp_path):
    m, sh = {DAY: 10.0, DAY + 3: 12.0}, {DAY: 4.0, DAY + 3: 4.2}
    curves("M", m); curves("S", sh); composer(tmp_path, m, {DAY: 4.0, DAY + 3: 4.2 * 1.002})   # 0.2 pt apart: under the line
    s = split.snapshot(cfg()); s.pop("generatedAt")
    assert s == {"asOf": "2026-11-16", "main": round(100 * 840 / (840 + 300 * 4.2 * 1.002 / 4), 2), "target": 70, "band": 10,
                 "anchored": "2026-11-13", "other": "Opposite 3"}
    (tmp_path / "own-watch-last.json").unlink()
    assert split.snapshot(cfg())["flag"] == "Main: no Composer curve · Opposite 3: no Composer curve"   # nothing to check it on


def test_a_composer_copy_that_stands_still_is_flagged_and_one_close_behind_is_not(curves, tmp_path):
    """FAKE: 24 Dec 2026, own-watch's copy could stop for days while the engine carried the split on with no flag."""
    m, sh = {DAY: 10.0, DAY + 3: 12.0}, {DAY: 4.0, DAY + 3: 4.2}
    composer(tmp_path, m, sh)
    curves("M", {**m, DAY + 4: 13.0}); curves("S", {**sh, DAY + 4: 4.2})         # the 04:00 run on a normal night
    s = split.snapshot(cfg())
    assert "flag" not in s and (s["asOf"], s["main"]) == ("2026-11-16", 72.73)
    curves("M", {**m, DAY + 4: 13.0, DAY + 5: 14.0}); curves("S", {**sh, DAY + 4: 4.2, DAY + 5: 4.2})
    s = split.snapshot(cfg())
    assert s["flag"] == "Main: Composer's curve ends 2026-11-16 · Opposite 3: Composer's curve ends 2026-11-16"
    assert (s["asOf"], s["main"]) == ("2026-11-16", 72.73)                       # and never the engine's own number


def test_an_anchor_newer_than_composers_copy_still_publishes_the_anchor(curves, tmp_path):
    m, sh = {DAY: 10.0, DAY + 3: 12.0}, {DAY: 4.0, DAY + 3: 4.2}                 # FAKE
    curves("M", m); curves("S", sh); composer(tmp_path, {DAY: 10.0}, {DAY: 4.0})
    s = split.snapshot(cfg("2026-11-16"))
    assert (s["asOf"], s["main"]) == ("2026-11-16", 70.0) and "flag" not in s
    curves("M", {**m, DAY + 4: 13.0}); curves("S", {**sh, DAY + 4: 4.2})         # two closes past the copy, one past the anchor
    s = split.snapshot(cfg("2026-11-16"))
    assert (s["asOf"], s["main"]) == ("2026-11-16", 70.0) and "flag" not in s


def test_a_flag_rings_the_why_and_keeps_the_topup_day(curves, tmp_path, monkeypatch):
    import datetime, types
    rung = []
    monkeypatch.setitem(sys.modules, "now_ring", types.SimpleNamespace(rang=lambda key, src, **kw: rung.append((key, kw["message"])) or True))
    class Ten(datetime.datetime):
        @classmethod
        def now(cls, tz=None): return datetime.datetime(2026, 11, 18, 10, 0)
    monkeypatch.setattr(split, "datetime", types.SimpleNamespace(date=datetime.date, timedelta=datetime.timedelta, datetime=Ten))
    monkeypatch.setattr(split, "CFG", str(tmp_path / "anchor.json"))           # write_cfg would book the next day here
    c = {**cfg(), "topup": {"next": "2026-11-18", "every": 91}}
    split.remind({"main": 80.0, "target": 70, "other": "Opposite 3", "flag": "Main edited since the anchor · re-anchor"}, c)
    assert rung == [("split:topup:2026-11-18:flag", "<b>⚖️ Top-up day · no move yet</b>\nMain edited since the anchor · re-anchor: the split is not confirmed.")]
    assert not (tmp_path / "anchor.json").exists()                              # `next` not moved on: the move comes when it clears


def test_the_last_ten_logged_days_heal_on_corrected_curves(curves, tmp_path):
    """FAKE: DAY+3 logged on an engine slip; the next run's repaired curve rewrites it. Days up to the anchor stay."""
    curves("M", {DAY - 1: 10.0, DAY: 10.0, DAY + 3: 10.0}); curves("S", {DAY - 1: 4.0, DAY: 4.0, DAY + 3: 4.0 * 0.96})
    split.with_history(split.snapshot(cfg()), cfg())
    log = json.load(open(split.HIST)); log["days"]["2026-11-12"] = 55.0; json.dump(log, open(split.HIST, "w"))   # an older anchor's day
    curves("M", {DAY - 1: 10.0, DAY: 10.0, DAY + 3: 10.0, DAY + 4: 10.0}); curves("S", {DAY - 1: 4.0, DAY: 4.0, DAY + 3: 4.0, DAY + 4: 4.0})
    h = dict(split.with_history(split.snapshot(cfg()), cfg())["history"])
    assert (h["2026-11-12"], h["2026-11-16"], h["2026-11-17"]) == (55.0, 70.0, 70.0)        # 11-16 was logged 70.85


def test_a_tree_edited_since_the_anchor_flags_and_set_stores_the_sha(curves, tmp_path):
    curves("M", {DAY: 10.0, DAY + 3: 12.0}); curves("S", {DAY: 4.0, DAY + 3: 4.2}); composer(tmp_path, {DAY: 10.0, DAY + 3: 12.0}, {DAY: 4.0, DAY + 3: 4.2})
    live = {"main": "bbbbbbbbbbbb", "shartino": "cccccccccccc"}
    assert "flag" not in split.snapshot(cfg(), live)                            # today's anchor has no shas: never a flag
    c = {**cfg(), "main": {"sid": "M", "usd": 700.0, "sha": "aaaaaaaaaaaa"}}
    assert split.snapshot(c, live)["flag"] == "Main edited since the anchor · re-anchor"
    assert "flag" not in split.snapshot(c, {**live, "main": "aaaaaaaaaaaa"}) and "flag" not in split.snapshot(c, {})   # same tree, or a failed replay
    new = split.new_anchor(c, 600.0, 400.0, "2026-11-13", {"main": "bbbbbbbbbbbb"})
    assert new["main"] == {"sid": "M", "usd": 600.0, "sha": "bbbbbbbbbbbb"} and new["shartino"] == {"sid": "S", "usd": 400.0}


def test_a_flag_publishes_then_ends_the_run_non_ok(tmp_path, monkeypatch):
    """The whole `split.py run` under a FAKE home: every subprocess (replay, gh) is stubbed, nothing leaves."""
    import runpy
    home = tmp_path / "home"; state = home / "PycharmProjects/composer-auto-research/nightshift/state"; state.mkdir(parents=True)
    (home / ".config/own-watch/trees").mkdir(parents=True)
    json.dump({**cfg(), "gist": "FAKE"}, open(home / ".config/split-anchor.json", "w"))
    for sid, c in (("M", {DAY: 10.0, DAY + 3: 12.0}), ("S", {DAY: 4.0, DAY + 3: 4.0 * 0.958})):
        json.dump({str(k): v for k, v in c.items()}, open(state / f"curve-{sid}.json", "w"))
    gh = []
    monkeypatch.setenv("HOME", str(home)); monkeypatch.setattr(sys, "argv", ["split.py", "run"])
    monkeypatch.setattr(split.subprocess, "run", lambda args, **kw: gh.append(json.load(open(args[-1]))))
    with pytest.raises(SystemExit, match="no Composer curve"):
        runpy.run_path(split.__file__, run_name="__main__")
    assert gh[0]["flag"] == "Main: no Composer curve · Opposite 3: no Composer curve" and gh[0]["asOf"] == "2026-11-16"


def test_a_failed_replay_stops_set_before_anything_is_saved(tmp_path, monkeypatch):
    """FAKE home: the seat's replay hangs, so the anchor (and its tree stamp) stays as it was and nothing is published."""
    import runpy
    (tmp_path / ".config").mkdir(); path = tmp_path / ".config/split-anchor.json"
    c = {**cfg(), "main": {"sid": "M", "usd": 700.0, "sha": "aaaaaaaaaaaa", "curve": str(tmp_path / "m"), "start": "2013-10-01"}, "gist": "FAKE"}
    path.write_text(json.dumps(c)); calls = []
    def hang(args, **kw): calls.append(args[0]); raise split.subprocess.TimeoutExpired(args, kw["timeout"])
    monkeypatch.setenv("HOME", str(tmp_path)); monkeypatch.setattr(sys, "argv", ["split.py", "set", "600", "400", "2026-11-13"])
    monkeypatch.setattr(split.subprocess, "run", hang)
    with pytest.raises(SystemExit, match="main replay failed.*nothing saved"):
        runpy.run_path(split.__file__, run_name="__main__")
    assert json.loads(path.read_text()) == c and calls == ["/usr/bin/python3"]


def test_topup_telegram_fallback_reads_the_chat_from_env(curves, tmp_path, monkeypatch):
    """money-bot-4: FAKE ids; the old Telegram path (doorbell down) sends to .env's TELEGRAM_CHAT_ID, nothing hard-coded."""
    import datetime, types, urllib.parse
    (tmp_path / "scripts").mkdir(); (tmp_path / ".env").write_text("TELEGRAM_TOKEN=t\nTELEGRAM_CHAT_ID=111\n")
    monkeypatch.setattr(split, "__file__", str(tmp_path / "scripts" / "split.py"))
    monkeypatch.setitem(sys.modules, "now_ring", types.SimpleNamespace(rang=lambda *a, **k: False))
    class Ten(datetime.datetime):
        @classmethod
        def now(cls, tz=None): return datetime.datetime(2026, 11, 18, 10, 0)
    monkeypatch.setattr(split, "datetime", types.SimpleNamespace(date=types.SimpleNamespace(today=lambda: datetime.date(2026, 11, 18), fromisoformat=datetime.date.fromisoformat), timedelta=datetime.timedelta, datetime=Ten))
    sent = []
    monkeypatch.setattr(split.subprocess, "run", lambda args, **k: sent.append(args) or types.SimpleNamespace(returncode=0, stdout='{"ok":true}'))
    monkeypatch.setattr(split, "CFG", str(tmp_path / "anchor.json"))
    json.dump({}, open(tmp_path / "anchor.json", "w"))
    monkeypatch.delenv("RUBBER_BAND_ALERT_CHAT", raising=False)
    split.remind({"main": 80.0, "target": 70, "other": "Opposite 3"}, {**cfg(), "topup": {"next": "2026-11-18", "every": 91}})
    body = dict(urllib.parse.parse_qsl(sent[0][sent[0].index("--data-binary") + 1]))
    assert body["chat_id"] == "111"
