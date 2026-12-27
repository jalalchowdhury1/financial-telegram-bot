"""Defensive trigger — state machine tests (no network, no clock)."""
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone

import pytest

# Hermetic: the trigger reads the Tranche Map files from ~/concierge on the Mac mini; tests must never see them.
os.environ["TRANCHE_MD"] = "/nonexistent/TRANCHE-EXECUTION.md"
os.environ["TRANCHE_INSTRUMENTS"] = "/nonexistent/INSTRUMENTS.json"
os.environ["HIS_TZ"] = "/nonexistent/his-tz"          # his zone lookup fails in tests = Eastern

_spec = importlib.util.spec_from_file_location(
    "defensive_trigger", os.path.join(os.path.dirname(__file__), "..", "scripts", "defensive_trigger.py"))
dt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dt)

T0 = datetime(2026, 9, 15, 22, 40, tzinfo=timezone.utc)


def snap(asof, slow="green", rip="green", machines="green", edge=0.6, reasons=None, red_days=3, hot_days=2):
    worst = max((slow, rip, machines), key=lambda c: dt._RANK[c])
    return {"asOf": asof, "verdict": {"colour": worst, "text": f"verdict {worst}"},
            "spec": {"machines": {"book": {"C3": 0.68, "m1": 0.20, "hedges": 0.12}}},
            "dials": {"slow": {"colour": slow, "excess_pct": edge, "red_days": red_days, "window": 60},
                      "fast": {"colour": "green"}, "age": {"colour": "green"},
                      "rip": {"colour": rip, "hot_days": hot_days, "window": 60},
                      "machines": {"colour": machines, "reasons": reasons or []}}}


def closes(start="2026-09-15", n=1):
    d = datetime.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.date().isoformat())
        d += timedelta(days=1)
    return out


def run(seq, st=None, sent=None):
    st = st or dt.fresh_state()
    sent = sent if sent is not None else []
    for i, s in enumerate(seq):
        st, _ = dt.evaluate(s, st, send=lambda t: sent.append(t) or True, now=T0 + timedelta(days=i), log=lambda *_: None)
    return st, sent


def test_all_green_stays_invested_and_silent():
    st, sent = run([snap(d) for d in closes(n=12)])
    assert st["mode"] == "INVESTED" and sent == [] and st["green_streak"] == 12


def test_slow_red_fires_on_one_close_and_a_repeat_snapshot_does_not_count_twice():
    d = closes(n=2)
    st, sent = run([snap(d[0], slow="red", red_days=47)])
    assert st["mode"] == "PENDING_DEFENSIVE" and len(sent) == 1
    assert "go defensive" in sent[0] and "47 of the last 60" in sent[0] and "C3" in sent[0] and "50%" in sent[0]
    st, sent = run([snap(d[0], slow="red")], st, sent)              # holiday re-run: same asOf
    assert st["streak"]["slow"] == 1 and len(sent) == 1
    st, sent = run([snap(d[1])], st, sent)                          # alarm clears before he acted
    assert st["mode"] == "INVESTED" and len(sent) == 2 and "stand down" in sent[1]


def test_machines_needs_five_consecutive_red_closes():
    d = closes(n=6)
    st, sent = run([snap(x, machines="red", reasons=["C3 is in its deepest drawdown ever"]) for x in d[:4]])
    assert st["mode"] == "INVESTED" and sent == [] and st["streak"]["machines"] == 4
    st, sent = run([snap(d[4])], st, sent)                          # one green close resets the count
    assert st["streak"]["machines"] == 0 and sent == []
    st, sent = run([snap(x, machines="red", reasons=["C3 is in its deepest drawdown ever"]) for x in closes("2026-09-22", 5)])
    assert st["mode"] == "PENDING_DEFENSIVE" and len(sent) == 1 and "deepest drawdown ever" in sent[0]


def test_a_composer_outage_close_holds_the_machines_streak_instead_of_resetting_it():
    d = closes(n=6)
    red = lambda x: snap(x, machines="red", reasons=["C3 is in its deepest drawdown ever"])
    st, sent = run([red(x) for x in d[:4]])
    down = snap(d[4], machines="grey")                                   # every Composer leg failed
    st, sent = run([down], st, sent)
    assert st["streak"]["machines"] == 4 and sent == []
    part = snap(d[5], machines="green")                                  # the red leg is the one missing
    part["dials"]["machines"]["legs"] = [{"name": "C3", "missing": True}, {"name": "m1", "dd_pct": -1}]
    st, sent = run([part], st, sent)
    assert st["streak"]["machines"] == 4 and sent == []
    st, sent = run([red(closes("2026-09-23")[0])], st, sent)
    assert st["mode"] == "PENDING_DEFENSIVE" and st["streak"]["machines"] == 5


def test_a_leg_that_stays_missing_holds_only_two_closes_then_red_counts_again():
    d = closes(n=8)
    st, sent = run([snap(x, machines="red") for x in d[:3]])
    stuck = lambda x: dict(snap(x, machines="red"), dials=dict(snap(x, machines="red")["dials"],
                           machines={"colour": "red", "reasons": [], "legs": [{"name": "C3", "missing": True}]}))
    st, sent = run([stuck(x) for x in d[3:5]], st, sent)
    assert st["streak"]["machines"] == 3                                 # two closes held
    st, sent = run([stuck(x) for x in d[5:7]], st, sent)
    assert st["streak"]["machines"] == 5 and st["mode"] == "PENDING_DEFENSIVE"   # then the red legs left count


def unread(x, machines="green"):
    """FAKE close with one Composer leg not read: the legs left show `machines`."""
    s = snap(x, machines=machines)
    s["dials"]["machines"]["legs"] = [{"name": "C3", "missing": True}, {"name": "m1", "dd_pct": -1}]
    return s


def test_curves_not_read_never_reset_the_red_count_or_stand_the_alarm_down():
    d = closes(n=11)
    st, sent = run([snap(x, machines="red") for x in d[:4]])
    st, sent = run([unread(x) for x in d[4:8]], st, sent)                 # 4 closes: past the 2-close hold
    assert st["streak"]["machines"] == 4 and sent == []
    st, sent = run([snap(d[8], machines="red")], st, sent)
    assert st["mode"] == "PENDING_DEFENSIVE" and len(sent) == 1
    st, sent = run([unread(d[9]), snap(d[10], machines="grey")], st, sent)
    assert st["mode"] == "PENDING_DEFENSIVE" and len(sent) == 1           # no stand-down on curves nobody read
    st, sent = run([unread(x) for x in closes("2026-09-30", 4)], st, sent)
    assert st["mode"] == "PENDING_DEFENSIVE" and len(sent) == 1
    st, sent = run([snap(closes("2026-10-06")[0])], st, sent)
    assert st["mode"] == "INVESTED" and len(sent) == 2                    # a real green reading does


def test_curves_not_read_never_count_as_a_green_close_or_say_re_enter():
    st, sent = run([snap(closes()[0], slow="red")])
    dt.ack(st, send=lambda t: True, now=T0, log=lambda *_: None)
    d = closes("2026-09-16", 13)
    st, sent = run([snap(x, edge=0.5) for x in d[:9]], st, [])
    st, sent = run([unread(x) for x in d[9:12]], st, sent)
    assert (st["mode"], st["green_streak"], sent) == ("DEFENSIVE", 9, [])
    st, sent = run([snap(d[12], edge=0.5)], st, sent)
    assert st["mode"] == "PENDING_REENTRY" and "re-enter" in sent[-1]


def test_ten_green_closes_already_counted_do_not_say_re_enter_on_a_night_not_read():
    st, sent = run([snap(closes()[0], slow="red")])
    dt.ack(st, send=lambda t: True, now=T0, log=lambda *_: None)
    st["green_streak"] = 10                                               # FAKE: the tenth was counted, its message is still to come
    d = closes("2026-09-16", 2)
    st, sent = run([unread(d[0])], st, [])
    assert (st["mode"], st["green_streak"], sent) == ("DEFENSIVE", 10, [])
    st, sent = run([snap(d[1], edge=0.5)], st, sent)
    assert st["mode"] == "PENDING_REENTRY" and "re-enter" in sent[-1]


def test_rip_red_fires_on_one_close():
    st, sent = run([snap(closes()[0], rip="red", hot_days=46)])
    assert st["mode"] == "PENDING_DEFENSIVE" and "Rips stopped fading" in sent[0]


def test_ack_then_ten_green_closes_with_edge_then_ack_again():
    sent = []
    st, _ = run([snap(closes()[0], slow="red")], sent=sent)
    st, ok = dt.ack(st, send=lambda t: sent.append(t) or True, now=T0, log=lambda *_: None)
    assert ok and st["mode"] == "DEFENSIVE" and "50% cash" in sent[-1] and st["green_streak"] == 0
    greens = closes("2026-09-16", 10)
    st, _ = run([snap(x, edge=0.5) for x in greens[:9]], st, sent)
    assert st["mode"] == "DEFENSIVE" and st["green_streak"] == 9
    st, _ = run([snap(greens[9], edge=0.5)], st, sent)
    assert st["mode"] == "PENDING_REENTRY" and "re-enter" in sent[-1] and "68 / 20 / 12" in sent[-1]
    st, ok = dt.ack(st, send=lambda t: sent.append(t) or True, now=T0, log=lambda *_: None)
    assert ok and st["mode"] == "INVESTED" and st["streak"] == {"slow": 0, "rip": 0, "machines": 0}


def test_green_streak_needs_the_edge_above_threshold_and_breaks_on_amber():
    sent = []
    st, _ = run([snap(closes()[0], slow="red")], sent=sent)
    st, _ = dt.ack(st, send=lambda *_: True, now=T0, log=lambda *_: None)
    days = closes("2026-09-16", 12)
    st, _ = run([snap(x, edge=0.5) for x in days[:5]] + [snap(days[5], edge=0.1)], st, sent)
    assert st["green_streak"] == 0                                     # green but the edge is too thin
    st, _ = run([snap(x, edge=0.5) for x in days[6:12]], st, sent)
    assert st["green_streak"] == 6 and st["mode"] == "DEFENSIVE"
    st, _ = run([snap(x, edge=0.5) for x in closes("2026-10-02", 4)], st, sent)
    assert st["mode"] == "PENDING_REENTRY"
    st, _ = run([snap(closes("2026-10-08")[0], machines="amber")], st, sent)
    assert st["mode"] == "DEFENSIVE" and "stay defensive" in sent[-1]


def test_ack_with_nothing_pending_is_a_noop():
    st, ok = dt.ack(dt.fresh_state(), send=lambda *_: True, now=T0, log=lambda *_: None)
    assert not ok and st["mode"] == "INVESTED"


def test_nag_reminds_only_while_pending_and_repeats_steps_every_sixth_time():
    sent = []
    st, _ = run([snap(closes()[0], slow="red")], sent=sent)
    for i in range(6):
        st, out = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: {}, now=T0 + timedelta(hours=i + 1), log=lambda *_: None)
    assert st["pending"]["reminders"] == 6 and "#6" in sent[-1] and "Withdraw" in sent[-1]
    assert "Withdraw" not in sent[-2]                                  # reminder 5 was the short form
    st, out = dt.nag(dt.fresh_state(), send=lambda t: sent.append(t) or True, taps=lambda: {}, now=T0, log=lambda *_: None)
    assert out == []


def test_a_lost_fire_alert_puts_the_steps_on_the_next_reminder():
    st, _ = dt.evaluate(snap(closes()[0], slow="red"), dt.fresh_state(), send=lambda *a: False, now=T0, log=lambda *_: None)
    assert st["mode"] == "PENDING_DEFENSIVE" and st["pending"]["delivered"] is False
    sent = []
    st, _ = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: {}, now=T0 + timedelta(hours=1), log=lambda *_: None)
    assert "#1" in sent[-1] and "Withdraw" in sent[-1] and "delivered" not in st["pending"]
    st, _ = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: {}, now=T0 + timedelta(hours=2), log=lambda *_: None)
    assert "#2" in sent[-1] and "Withdraw" not in sent[-1]               # back to the short form once one got through


def test_nag_picks_up_a_done_tap_only_when_it_came_after_the_alert():
    sent = []
    st, _ = run([snap(closes()[0], slow="red")], sent=sent)
    sent_at = datetime.fromisoformat(st["pending"]["sent_at"])
    old = {"kind": "done", "at": (sent_at - timedelta(minutes=5)).isoformat(), "via": "button"}   # before the alert
    st, out = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: old, now=T0 + timedelta(hours=1), log=lambda *_: None)
    assert st["mode"] == "PENDING_DEFENSIVE" and "ack" not in out and st["pending"]["reminders"] == 1
    new = {"kind": "done", "at": (sent_at + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.000Z"), "via": "text"}
    st, out = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: new, now=T0 + timedelta(hours=2), log=lambda *_: None)
    assert st["mode"] == "DEFENSIVE" and "ack" in out and st["pending"] is None and "still open" not in sent[-1]


def test_a_done_tap_after_an_automatic_stand_down_is_logged_not_dropped():
    sent = []
    st, _ = run([snap(closes()[0], slow="red"), snap(closes("2026-09-16")[0], slow="amber")], sent=sent)
    assert st["mode"] == "INVESTED" and st["pending"] is None and "stand down" in sent[-1]
    fired_at = datetime.fromisoformat(st["history"][-2]["t"])
    stray = {"kind": "done", "at": (fired_at + timedelta(hours=20)).isoformat(), "via": "text"}
    st, out = dt.nag(st, send=lambda *a: sent.append(a[0]) or True, taps=lambda: stray, now=T0 + timedelta(days=1, hours=2), log=lambda *_: None)
    assert st["mode"] == "INVESTED" and out == []                        # a typed "done" never re-opens a closed move
    tap = {"kind": "done", "at": (fired_at + timedelta(hours=20)).isoformat(), "via": "button"}
    st, out = dt.nag(st, send=lambda *a: sent.append(a[0]) or True, taps=lambda: tap, now=T0 + timedelta(days=1, hours=3), log=lambda *_: None)
    assert st["mode"] == "DEFENSIVE" and out == ["ack"] and "book 50% cash" in sent[-1]
    st, out = dt.nag(st, send=lambda *a: sent.append(a[0]) or True, taps=lambda: tap, now=T0 + timedelta(days=1, hours=4), log=lambda *_: None)
    assert st["mode"] == "DEFENSIVE" and out == []                       # a second tap is a no-op


def test_an_old_done_tap_weeks_after_a_stand_down_is_ignored():
    sent = []
    st, _ = run([snap(closes()[0], slow="red"), snap(closes("2026-09-16")[0], slow="amber")], sent=sent)
    stood_down = datetime.fromisoformat(st["history"][-1]["t"])
    old = {"kind": "done", "at": (stood_down + timedelta(days=20)).isoformat(), "via": "button"}
    st, out = dt.nag(st, send=lambda *a: sent.append(a[0]) or True, taps=lambda: old, now=stood_down + timedelta(days=20, hours=1), log=lambda *_: None)
    assert st["mode"] == "INVESTED" and "ack" not in out


def test_a_snooze_tap_quiets_the_next_reminder_and_reminders_carry_buttons():
    sent, buttons = [], []
    def send2(t, b=None):
        sent.append(t); buttons.append(b); return True
    st, _ = run([snap(closes()[0], slow="red")], sent=sent)
    sent_at = datetime.fromisoformat(st["pending"]["sent_at"])
    tap = {"kind": "snooze", "at": (sent_at + timedelta(minutes=30)).isoformat(), "via": "button"}
    st, out = dt.nag(st, send=send2, taps=lambda: tap, now=sent_at + timedelta(hours=1), log=lambda *_: None)
    assert out == [] and st["pending"]["reminders"] == 0                 # quiet for 2 h after the tap
    st, out = dt.nag(st, send=send2, taps=lambda: {}, now=sent_at + timedelta(hours=3), log=lambda *_: None)
    assert st["pending"]["reminders"] == 1 and "still open" in sent[-1] and buttons[-1] == dt.BUTTONS("PENDING_DEFENSIVE") and "cash parked" in buttons[-1]["inline_keyboard"][0][0]["text"]


def test_nag_survives_a_dead_tap_endpoint_and_warns_once_a_day_when_the_radar_is_stale():
    sent = []
    st, _ = run([snap("2026-09-15")], sent=sent)
    later = datetime(2026, 9, 23, 14, 0, tzinfo=timezone.utc)        # 6 business days, no new close
    st, out = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: None, now=later, log=lambda *_: None)
    assert out == ["stale"] and "blind" in sent[-1]
    st, out = dt.nag(st, send=lambda t: sent.append(t) or True, taps=lambda: None, now=later + timedelta(hours=1), log=lambda *_: None)
    assert out == []


def test_cli_dry_run_never_writes_state(tmp_path, monkeypatch):
    monkeypatch.setattr(dt, "STATE_DIR", str(tmp_path))
    p = tmp_path / "s.json"
    p.write_text(json.dumps(snap("2026-09-15", slow="red")))
    assert dt.main(["x", "evaluate", "--snapshot", str(p), "--dry"]) == 0
    assert not (tmp_path / "defensive.json").exists()
    monkeypatch.setattr(dt, "send_telegram", lambda t: True)
    assert dt.main(["x", "evaluate", "--snapshot", str(p)]) == 0
    st = json.load(open(tmp_path / "defensive.json"))
    assert st["mode"] == "PENDING_DEFENSIVE" and (tmp_path / "defensive.last_ok").exists()


# --- dashboard hand-off (v1.1: the trigger's state rides inside the published snapshot) ---
def test_summary_shape_and_republish(tmp_path, monkeypatch):
    st = dt.fresh_state()
    st["history"] = [{"t": "2026-09-08T22:31:00+00:00", "asof": "2026-09-08", "to": "INVESTED", "note": "x"}]
    s = dt.summary(st)
    assert s["mode"] == "INVESTED" and s["since"] == "2026-09-08T22:31:00+00:00" and s["pending"] is None
    assert s["rules"]["fire_after"]["machines"] == 5 and s["rules"]["reentry_closes"] == 10
    monkeypatch.setattr(dt, "STATE_DIR", str(tmp_path))
    logs = []
    assert dt.republish(st, log=logs.append) is False and "no snapshot" in logs[-1]        # nothing published yet → skip
    json.dump({"asOf": "2026-09-08", "dials": {}}, open(tmp_path / "rubber-band.json", "w"))
    assert dt.republish(st, log=logs.append, gh_path="/nonexistent/gh") is False           # no gist id → skip, but the file is stamped
    assert json.load(open(tmp_path / "rubber-band.json"))["defensive"]["mode"] == "INVESTED"
    json.dump({"gist_id": "abc123"}, open(tmp_path / "state.json", "w"))
    fake_gh = tmp_path / "gh"
    fake_gh.write_text("#!/bin/sh\necho \"$@\" > \"$(dirname \"$0\")/gh.args\"\n")
    fake_gh.chmod(0o755)
    assert dt.republish(st, log=logs.append, gh_path=str(fake_gh)) is True
    assert "gist edit abc123 -f rubber-band.json" in (tmp_path / "gh.args").read_text()


# --- Tranche Map wiring: the steps name the symphonies that hold money TODAY, never the radar's look-through book
CTX_PRE_SWITCH = {"funded": [{"name": "Main", "login": "jalal", "account": "Composer · taxable · Owner"},
                             {"name": "Old-B", "login": "jalal", "account": "Composer · taxable · Owner"}],
                  "notes": ["Switch day while DEFENSIVE: HALF into C8-T."], "ticks": {}, "loaded": True}
CTX_BOOK_B = {"funded": [{"name": "C8-T", "login": "jalal", "account": "Composer · taxable · Owner"},
                         {"name": "C3", "login": "spouse", "account": "Composer Roth IRA · Spouse"},
                         {"name": "C9", "login": "spouse", "account": "Composer Roth IRA · Spouse"},
                         {"name": "m1", "login": "spouse", "account": "Composer Roth IRA · Spouse"}],
              "notes": [], "ticks": {"S2.1": True, "S2.6": True}, "loaded": True}


def test_fire_names_the_funded_symphonies_and_the_collision_note_not_the_radar_book():
    st, sent = dt.fresh_state(), []
    st, _ = dt.evaluate(snap("2026-09-15", slow="red"), st, send=lambda t: sent.append(t) or True, now=T0,
                        ctx=lambda mode: CTX_PRE_SWITCH)
    msg = sent[0]
    assert "Main" in msg and "Old-B" in msg and "Your Composer login" in msg
    assert "hedges" not in msg and "C3" not in msg
    assert "HALF into C8-T" in msg
    assert "Main" in st["pending"]["steps"]              # the hourly reminder repeats the same names


def test_fire_without_an_instrument_list_falls_back_to_the_book_and_says_so():
    st, sent = dt.fresh_state(), []
    dt.evaluate(snap("2026-09-15", slow="red"), st, send=lambda t: sent.append(t) or True, now=T0,
                ctx=lambda mode: {"funded": [], "notes": [], "ticks": {}, "loaded": False})
    assert "C3" in sent[0] and "hedges" in sent[0] and "Instrument list unavailable" in sent[0]


def test_reenter_names_book_b_under_the_spouse_login_and_c8t_under_yours():
    st, sent = dt.fresh_state(), []
    st.update(mode="DEFENSIVE", green_streak=dt.REENTRY_CLOSES - 1, last_asof="2026-11-02")
    dt.evaluate(snap("2026-11-03"), st, send=lambda t: sent.append(t) or True, now=T0, ctx=lambda mode: CTX_BOOK_B)
    msg = sent[0]
    assert "re-enter" in msg and "C8-T" in msg and "C3" in msg and "C9" in msg and "m1" in msg
    assert "Spouse's Composer login" in msg and "Your Composer login" in msg
    assert "hedges" not in msg


def test_default_context_with_no_files_is_the_empty_fallback():
    ctx = dt.default_ctx("PENDING_DEFENSIVE")
    assert ctx == {"funded": [], "notes": [], "ticks": {}, "loaded": False, "md_loaded": False}


# --- nag outcome line (the fleet probe reads the log tail; a failed send must show) ---------------
def _nag_logged(st, send, now=T0 + timedelta(hours=1)):
    lines, out = [], {}
    st, sent = dt.nag(st, send=send, taps=lambda: {}, now=now, log=lines.append, outcome=out)
    return st, sent, lines, out


def test_nag_outcome_nothing_pending():
    st = dt.fresh_state()
    st["last_asof"] = T0.date().isoformat()                            # fresh radar: no stale shout either
    st, sent, lines, out = _nag_logged(st, lambda *a: True, now=T0)
    assert sent == [] and out == {"sent": 0, "failed": 0, "pending": None}
    assert lines[-1] == "  nag outcome: sent=0 failed=0 pending=none"


def test_nag_outcome_pending_and_the_send_works():
    st, _ = run([snap(closes()[0], slow="red")])
    st, sent, lines, out = _nag_logged(st, lambda t, b=None: True)
    assert len(sent) == 1 and out["sent"] == 1 and out["failed"] == 0
    assert lines[-1] == "  nag outcome: sent=1 failed=0 pending=PENDING_DEFENSIVE"
    assert not any("send FAILED" in l for l in lines)


def test_nag_outcome_pending_and_the_send_fails():
    st, _ = run([snap(closes()[0], slow="red")])
    st, sent, lines, out = _nag_logged(st, lambda t, b=None: False)
    assert sent == [] and out["sent"] == 0 and out["failed"] == 1
    assert lines[-1] == "  nag outcome: sent=0 failed=1 pending=PENDING_DEFENSIVE"
    fail = [l for l in lines if l.startswith("  send FAILED: ")]
    assert len(fail) == 1 and "go defensive" in fail[0] and "<" not in fail[0]
    assert st["pending"]["reminders"] == 1                             # what it decides is unchanged


def test_nag_outcome_one_arg_sender_still_falls_back_and_counts():
    st, _ = run([snap(closes()[0], slow="red")])
    st, sent, lines, out = _nag_logged(st, lambda t: False)            # arity TypeError must not be counted
    assert out["failed"] == 1 and out["sent"] == 0 and lines[-1].endswith("failed=1 pending=PENDING_DEFENSIVE")


def test_get_taps_sends_the_key_in_a_header_not_the_url(monkeypatch):
    seen = {}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"tap": {"kind": "done"}}'

    def fake_urlopen(req, timeout=None):
        seen["url"], seen["key"] = req.full_url, req.get_header("X-app-key")
        return R()
    monkeypatch.setenv("DEFENSIVE_TAP_URL", "https://hub.test/api/defensive")
    monkeypatch.setenv("DEFENSIVE_TAP_KEY", "FAKE-KEY")
    monkeypatch.setattr(dt.urllib.request, "urlopen", fake_urlopen)
    assert dt.get_taps() == {"kind": "done"}
    assert seen == {"url": "https://hub.test/api/defensive", "key": "FAKE-KEY"}


def test_chat_comes_from_the_environment_or_the_repo_env_never_the_code(tmp_path, monkeypatch):
    """money-bot-4: the chat id is not written in this public repo; launchd's env var, else .env."""
    (tmp_path / ".env").write_text("TELEGRAM_TOKEN=t\nTELEGRAM_CHAT_ID=111\n")      # FAKE id
    monkeypatch.setattr(dt, "REPO", str(tmp_path))
    monkeypatch.delenv("RUBBER_BAND_ALERT_CHAT", raising=False)
    assert dt._chat() == "111"
    monkeypatch.setenv("RUBBER_BAND_ALERT_CHAT", "222")
    assert dt._chat() == "222"
    assert not hasattr(dt, "FALLBACK_CHAT")


# --- Night reminders arrive silently (his choice 27 Dec 2026): 22:00 to 07:00 where he is -----------------
def _zone_script(tmp_path, monkeypatch, zone):
    f = tmp_path / "his-tz"
    f.write_text(f"#!/bin/sh\necho {zone}\n")
    f.chmod(0o755)
    monkeypatch.setattr(dt, "HIS_TZ", str(f))


def _reminder_call(st, now):
    calls = []
    dt.nag(st, send=lambda *a: calls.append(a) or True, taps=lambda: {}, now=now, log=lambda *_: None)
    return calls[0]                              # the reminder (a stale-radar warning may follow)


@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Dhaka"])
@pytest.mark.parametrize("hm,quiet", [((21, 59), False), ((22, 0), True), ((6, 59), True), ((7, 0), False)])
def test_night_reminders_are_silent_where_he_is(tmp_path, monkeypatch, zone, hm, quiet):
    from zoneinfo import ZoneInfo
    _zone_script(tmp_path, monkeypatch, zone)
    st, _ = run([snap(closes()[0], slow="red")])
    now = datetime(2027, 1, 20, *hm, tzinfo=ZoneInfo(zone)).astimezone(timezone.utc)
    call = _reminder_call(st, now)
    assert "#1" in call[0] and call[1] == dt.BUTTONS("PENDING_DEFENSIVE")   # still sent, still with its buttons
    assert (call[2:] == (True,)) == quiet


def test_first_alert_is_never_silent_even_at_night(tmp_path, monkeypatch):
    from zoneinfo import ZoneInfo
    _zone_script(tmp_path, monkeypatch, "Asia/Dhaka")
    calls = []
    now = datetime(2027, 1, 20, 2, 0, tzinfo=ZoneInfo("Asia/Dhaka")).astimezone(timezone.utc)
    st, _ = dt.evaluate(snap(closes()[0], slow="red"), dt.fresh_state(), send=lambda *a: calls.append(a) or True,
                        now=now, log=lambda *_: None)
    assert st["mode"] == "PENDING_DEFENSIVE" and len(calls[-1]) == 2   # text + buttons, no silent flag


@pytest.mark.parametrize("script", [None, "#!/bin/sh\necho Not/AZone\n", "#!/bin/sh\nexit 3\n"])
def test_zone_lookup_failure_falls_back_to_eastern(tmp_path, monkeypatch, script):
    f = tmp_path / "his-tz"
    if script:
        f.write_text(script)
        f.chmod(0o755)
    monkeypatch.setattr(dt, "HIS_TZ", str(f))
    assert dt.his_zone(datetime(2027, 1, 20, 12, tzinfo=timezone.utc)).key == "America/New_York"
    st, _ = run([snap(closes()[0], slow="red")])
    # 23:00 in Dhaka is 12:00 Eastern: with no zone it is daytime, so the reminder is loud
    assert len(_reminder_call(st, datetime(2027, 1, 20, 17, 0, tzinfo=timezone.utc))) == 2


def test_taps_are_read_only_while_a_tap_can_matter():
    # 27 Dec: 1,645 hourly runs read the tap endpoint (Vercel + KV) with nothing pending
    reads = []
    tap_read = lambda: reads.append(1) or {}
    quiet = lambda *a: True
    st, _ = dt.nag(dt.fresh_state(), send=quiet, taps=tap_read, now=T0, log=lambda *_: None)
    assert reads == []                                                   # INVESTED, no history: no read
    st, _ = run([snap(closes()[0], slow="red")], sent=[])
    dt.nag(st, send=quiet, taps=tap_read, now=T0 + timedelta(hours=1), log=lambda *_: None)
    assert len(reads) == 1                                               # pending: read
    st, _ = run([snap(closes()[0], slow="red"), snap(closes("2026-09-16")[0], slow="amber")], sent=[])
    stood_down = datetime.fromisoformat(st["history"][-1]["t"])
    st, _ = dt.nag(st, send=quiet, taps=tap_read, now=stood_down + timedelta(days=2), log=lambda *_: None)
    assert len(reads) == 2                                               # inside the Done-after-stand-down window: read
    st, _ = dt.nag(st, send=quiet, taps=tap_read, now=stood_down + timedelta(days=3, hours=2), log=lambda *_: None)
    assert len(reads) == 3                                               # last read was inside: one read past it
    st, out = dt.nag(st, send=quiet, taps=tap_read, now=stood_down + timedelta(days=3, hours=3), log=lambda *_: None)
    assert len(reads) == 3 and out == []                                 # every tap in the window was read: stop
