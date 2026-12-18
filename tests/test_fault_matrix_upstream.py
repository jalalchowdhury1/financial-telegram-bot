"""fault_matrix: a FRED outage stays a FAIL but is named as one (FAKE data; 21 Oct 2026 57/60)."""
import io
import os
import re
import sys
import urllib.error
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import fault_matrix  # noqa: E402

MAINT = b"<!doctype html><title>Site Maintenance | St. Louis Fed</title>We'll be back soon!"
COPY = {"_meta": {"source": "Google Sheet (last-known-good 2026-10-22T01:30:35Z)", "stale": True,
                  "lastGoodAt": "2026-10-22T01:30:35Z"}}


def _body(b):
    r = mock.Mock()
    r.read.return_value = b
    return r


class FredUpstream(unittest.TestCase):
    def test_maintenance_page_is_down(self):
        with mock.patch("urllib.request.urlopen", return_value=_body(MAINT)):
            self.assertEqual(fault_matrix.fred_upstream_down(), "FRED serving its maintenance page")

    def test_keyless_json_400_is_up(self):
        err = urllib.error.HTTPError("u", 400, "x", {}, io.BytesIO(b'{"error_code":400}'))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            self.assertIsNone(fault_matrix.fred_upstream_down())

    def test_fred_copy_still_fails_but_says_upstream(self):
        with mock.patch.object(fault_matrix, "fetch", return_value=(200, COPY, 1.0, None)), \
                mock.patch.object(fault_matrix, "fred_upstream_down", return_value="FRED serving its maintenance page"):
            ok, msg, _ = fault_matrix.check("fred", "", "live")
        self.assertFalse(ok)  # never loosened: a copy where live is expected is a FAIL
        self.assertIn("upstream down", msg)

    def test_fred_copy_with_fred_up_has_no_excuse(self):
        with mock.patch.object(fault_matrix, "fetch", return_value=(200, COPY, 1.0, None)), \
                mock.patch.object(fault_matrix, "fred_upstream_down", return_value=None):
            ok, msg, _ = fault_matrix.check("fred", "", "live")
        self.assertFalse(ok)
        self.assertNotIn("upstream", msg)


class RouteKeepsFailReason(unittest.TestCase):
    def test_merged_outage_payload_keeps_series_failed(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "dashboard", "app", "api", "fred", "route.js")).read()
        m = re.search(r"messages: messages\.filter\(\(m\) => (.+?)\),\n", src)
        self.assertIsNotNone(m, "merged-outage messages filter moved; keep the FRED fail reason in it")
        self.assertIn("Series failed", m.group(1))



class FredExtras(unittest.TestCase):
    """FAKE payloads: the four non-FRED numbers must stay live on top of a FRED-down copy."""
    LIVE = {"_meta": {"stale": True}, "spEps": {"current": 298.0, "source": "multpl"},
            "peRatio": 26.5, "peSource": "multpl",
            "indicators": {"copperGold": {"value": 1.58, "source": "copper:cnbc"}},
            "horsemen": {"bankruptcies": {"current": 27054, "source": "uscourts"}}}
    DROPPED = {"_meta": {"stale": True}, "peRatio": 26.3, "peSource": None,
               "indicators": {"copperGold": {"value": 1.57}}, "horsemen": {"bankruptcies": {"current": 26941}}}

    def test_live_overlay_passes(self):
        want = dict.fromkeys(fault_matrix.FRED_EXTRAS, "live")
        self.assertTrue(all(ok for ok, _ in fault_matrix.judge_extras(self.LIVE, want)))

    def test_cached_copy_hiding_live_values_fails(self):
        want = dict.fromkeys(fault_matrix.FRED_EXTRAS, "live")
        self.assertFalse(any(ok for ok, _ in fault_matrix.judge_extras(self.DROPPED, want)))

    def test_all_sources_off_is_an_unlabelled_stale_copy(self):
        want = dict.fromkeys(fault_matrix.FRED_EXTRAS, "copy")
        self.assertTrue(all(ok for ok, _ in fault_matrix.judge_extras(self.DROPPED, want)))
        self.assertFalse(all(ok for ok, _ in fault_matrix.judge_extras(self.LIVE, want)))


class CatchUp(unittest.TestCase):
    """--catchup (04:30): re-run only when the 21:40 drill did not end N/N (FAKE logs)."""
    def _needed(self, text):
        p = os.path.join(os.path.dirname(__file__), "_catchup_fake.log")
        with open(p, "w") as f:
            f.write(text)
        try:
            return fault_matrix.catchup_needed(p)
        finally:
            os.remove(p)

    def test_green_last_run_skips(self):
        self.assertFalse(self._needed("=== 57/60 passed ===\nx\n=== 72/72 passed ===\n"))

    def test_red_last_run_reruns(self):
        self.assertTrue(self._needed("=== 72/72 passed ===\nFAIL fred\n=== 57/60 passed ===\n"))

    def test_skip_still_leaves_a_trace(self):
        # 26 Oct 2026: a silent skip read as "01:40 missed" to the blackout guard
        p = os.path.join(os.path.dirname(__file__), "_catchup_stamp.log")
        try:
            with mock.patch.object(sys, "argv", ["fault_matrix.py", "--catchup"]), \
                    mock.patch.object(fault_matrix, "catchup_needed", return_value=False), \
                    mock.patch.object(fault_matrix, "CATCHUP_STAMP", p):
                self.assertIsNone(fault_matrix.main())
            self.assertRegex(open(p).read(), r"^\[\d{4}-\d\d-\d\d [\d:]{8}\] catchup skipped: last run N/N\n$")
        finally:
            if os.path.exists(p):
                os.remove(p)

    def test_crashed_or_missing_run_reruns(self):
        self.assertTrue(self._needed("=== 72/72 passed ===\nTraceback (most recent call last):\n"))
        self.assertTrue(fault_matrix.catchup_needed("/nonexistent/ftb.log"))


class CatchupAlert(unittest.TestCase):
    """The 01:40 catch-up re-runs after a failed 21:40 that already rang: its card is quiet."""

    def run_main(self, argv):
        sent = []
        tg = mock.MagicMock(side_effect=lambda token, method, data, src: sent.append(data) or mock.Mock())
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(fault_matrix, "CASES", [("fred", "", "live")]), \
                mock.patch.object(fault_matrix, "catchup_needed", return_value=True), \
                mock.patch.object(fault_matrix, "CATCHUP_STAMP", os.devnull), \
                mock.patch.object(fault_matrix, "check", return_value=(False, "FAKE fail", 1.0)), \
                mock.patch.object(fault_matrix, "spy_3y_agrees", return_value=(True, "ok")), \
                mock.patch.object(fault_matrix, "sheets_3y_agree", return_value=[]), \
                mock.patch.object(fault_matrix, "signals_agree", return_value=[]), \
                mock.patch.object(fault_matrix, "fred_extras_agree", return_value=[]), \
                mock.patch.object(fault_matrix, "open_tg", tg), \
                mock.patch.dict(os.environ, {"TELEGRAM_TOKEN": "FAKE", "FAULT_MATRIX_ALERT_CHAT": "1"}), \
                mock.patch("sys.stdout", io.StringIO()):
            self.assertEqual(fault_matrix.main(), 1)
        self.assertEqual(len(sent), 1)
        return sent[0].decode()

    def test_catchup_card_is_silent(self):
        self.assertIn("disable_notification=true", self.run_main(["fault_matrix.py", "--catchup"]))

    def test_nightly_card_still_rings(self):
        self.assertNotIn("disable_notification", self.run_main(["fault_matrix.py"]))


if __name__ == "__main__":
    unittest.main()


class CopyFailCarriesWhy(unittest.TestCase):
    """FAKE: 4 Nov 2026 spy-daily-move fell to the copy; the FAIL line must say why, and stays a FAIL."""
    COPY = {"value": "1.65%", "_meta": {"source": "KV last-good (2026-11-05T02:40:07Z) ← Google Sheets", "stale": True,
                                        "messages": ["live sources failed (all SPY move tiers failed: Finnhub failed: HTTP 429 | CNBC failed: timeout)"]}}

    def test_fail_line_names_the_tier_errors(self):
        with mock.patch.object(fault_matrix, "fetch", return_value=(200, self.COPY, 1.0, None)):
            ok, msg, _ = fault_matrix.check("spy-daily-move", "lambda", "live")
        self.assertFalse(ok)
        self.assertIn("why: live sources failed (all SPY move tiers failed: Finnhub failed: HTTP 429", msg)


class Spy3yMissingCarriesWhy(unittest.TestCase):
    """FAKE: 17 Nov 2026 'backup None' named nothing; the FAIL must carry the route's reason and stay a FAIL."""
    MAIN = {"return3y": 62.48}
    BACKUP = {"return3y": None, "_meta": {"messages": ["3Y from Nasdaq unavailable: bars do not line up (2026-11-16 739.95 vs 2026-11-17 745.1)"]}}

    def test_missing_backup_3y_names_the_cause(self):
        with mock.patch.object(fault_matrix, "fetch", side_effect=[(200, self.MAIN, 1.0, None), (200, self.BACKUP, 1.0, None)]):
            ok, msg = fault_matrix.spy_3y_agrees()
        self.assertFalse(ok)
        self.assertIn("why: 3Y from Nasdaq unavailable: bars do not line up", msg)


class AlertIsHtmlSafe(unittest.TestCase):
    """Red team 28 Nov #10: '<urlopen error ...>' went raw into the HTML alert; Telegram 400'd it."""

    def test_every_interpolated_message_is_escaped(self):
        sent = []
        err = "no answer (<urlopen error timed out>)"
        with mock.patch.object(fault_matrix, "CASES", [("spy", "", "live")]), \
                mock.patch.object(fault_matrix, "check", return_value=(False, err, 1.0)), \
                mock.patch.object(fault_matrix, "spy_3y_agrees", return_value=(False, "<x1> 3y")), \
                mock.patch.object(fault_matrix, "sheets_3y_agree", return_value=[(False, "<x2> sheet")]), \
                mock.patch.object(fault_matrix, "signals_agree", return_value=[(False, "<x3> sig")]), \
                mock.patch.object(fault_matrix, "fred_extras_agree", return_value=[(False, "<x4> fred")]), \
                mock.patch.object(fault_matrix.time, "sleep"), \
                mock.patch.object(fault_matrix, "send", side_effect=lambda t, quiet=False: sent.append(t)), \
                mock.patch.object(sys, "argv", ["fault_matrix.py"]), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            fault_matrix.main()
        self.assertEqual(len(sent), 1)
        for raw in ("<urlopen", "<x1>", "<x2>", "<x3>", "<x4>"):
            self.assertNotIn(raw, sent[0])
        self.assertIn("&lt;urlopen error timed out&gt;", sent[0])


class SheetBlipGetsRetry(unittest.TestCase):
    """FAKE sheet CSVs: one '#N/A' read (3 Dec 2026 21:40, 80/81) is re-tried, not a red night."""
    NA = b"Ticker,SPY\n3 YR Return,#N/A\n"
    GOOD = b"Ticker,SPY\n3 YR Return,61.19%\n"

    def run_checks(self, bodies):
        sheet = [("SPY_DAILY_MOVE", "https://example.invalid/x?a=1", "3 YR Return", False)]
        with mock.patch.object(fault_matrix, "SHEET_3Y", sheet), \
                mock.patch.object(fault_matrix, "fetch", return_value=(200, {"return3y": 61.0}, 1.0, None)), \
                mock.patch("urllib.request.urlopen", side_effect=[_body(b) for b in bodies]), \
                mock.patch.object(fault_matrix, "signals_agree", return_value=[(True, "ok")]), \
                mock.patch.object(fault_matrix, "fred_extras_agree", return_value=[(True, "ok")]), \
                mock.patch.object(fault_matrix.time, "sleep") as slept:
            sheets, signals, extras = fault_matrix.agree_checks_with_retry()
        return sheets, slept

    def test_na_then_good_passes_on_retry(self):
        sheets, slept = self.run_checks([self.NA, self.GOOD])
        slept.assert_called_once_with(30)
        self.assertTrue(sheets[0][0], sheets)
        self.assertIn("re-try; 1st try", sheets[0][1])
        self.assertIn("#N/A", sheets[0][1])

    def test_na_twice_still_fails(self):
        sheets, _ = self.run_checks([self.NA, self.NA])
        self.assertFalse(sheets[0][0])
        self.assertIn("failed twice", sheets[0][1])

    def test_good_first_read_never_waits(self):
        sheets, slept = self.run_checks([self.GOOD])
        slept.assert_not_called()
        self.assertTrue(sheets[0][0])

    def test_tripwire_main_calls_no_agree_check_directly(self):
        """A new *_agree check added straight into main() would skip the re-try (the 3 Dec hole)."""
        import inspect
        src = inspect.getsource(fault_matrix.main)
        direct = sorted(set(re.findall(r"\b(\w+_agree)\(\)", src)))
        self.assertEqual(direct, [], f"call {direct} through agree_checks_with_retry(), not directly in main()")


class IndexSheetVsIndex(unittest.TestCase):
    """15 Dec 2026 80/81 replay (real numbers): SPY_DAILY_MOVE B11 is the S&P 500 INDEX 3Y. Anchor 15 Dec 2023
    was SPY's ex-dividend day ($1.906): index 46.07% vs SPY dashboard 46.71%, both right. Index sheets are
    checked against the index's own 3Y, tolerance unchanged."""
    SHEET = [("SPY_DAILY_MOVE", "https://example.invalid/x?a=1", "3 YR Return", False, "^GSPC")]
    DASH = (200, {"return3y": 46.71, "chartHistory": [{"date": "2026-12-15"}]}, 1.0, None)

    def run_check(self, sheet_pct, index_3y):
        with mock.patch.object(fault_matrix, "SHEET_3Y", self.SHEET), \
                mock.patch.object(fault_matrix, "fetch", return_value=self.DASH), \
                mock.patch("urllib.request.urlopen", return_value=_body(f"3 YR Return,{sheet_pct}%\n".encode())), \
                mock.patch.object(fault_matrix, "index_3y", **index_3y) as ix:
            res = fault_matrix.sheets_3y_agree()
        return res[0], ix

    def test_ex_div_anniversary_passes_against_index(self):
        (ok, msg), ix = self.run_check(46.07, {"return_value": 46.07})
        ix.assert_called_once_with("^GSPC", "2026-12-15")
        self.assertTrue(ok, msg)
        self.assertIn("vs ^GSPC 46.07%", msg)

    def test_sheet_really_off_still_fails(self):
        (ok, msg), _ = self.run_check(46.07, {"return_value": 46.71})
        self.assertFalse(ok, msg)

    def test_index_ref_unreadable_is_labelled_and_graded_on_spy(self):
        (ok, msg), _ = self.run_check(46.07, {"side_effect": ValueError("no bars")})
        self.assertFalse(ok, msg)
        self.assertIn("^GSPC ref unreadable: no bars", msg)

    def test_tripwire_daily_move_row_keeps_its_index(self):
        """Dropping the index field would compare index vs SPY again and go red every ex-div anniversary."""
        row = next(r for r in fault_matrix.SHEET_3Y if r[0] == "SPY_DAILY_MOVE")
        self.assertEqual(row[4:], ("^GSPC",), "SPY_DAILY_MOVE B11 is the S&P 500 index: keep '^GSPC' on its row")


class LiveTierSwitches(unittest.TestCase):
    """29 Nov 79/81: /api/own got a pushed-copy tier ('push') and the drill's 'own' copy row still switched off only
    the gist, so the pushed copy answered as live. Every live-tier switch a route reads must be off in its copy row."""
    KEPT = re.compile(r"lastgood|tmplg|kvlg|_baked$")  # kept-copy switches: on in the copy row by design

    def test_copy_rows_switch_off_every_live_tier(self):
        api = os.path.join(os.path.dirname(__file__), "..", "dashboard", "app", "api")
        for route, faults, expect in fault_matrix.CASES:
            path = os.path.join(api, route, "route.js")
            if expect != "copy" or not os.path.exists(path):
                continue
            src = open(path).read()
            names = set(re.findall(r"trip\('([a-z_]+)'", src))
            for args in re.findall(r"off\(((?:'[a-z_]+'(?:, )?)+)\)", src):
                names |= set(re.findall(r"'([a-z_]+)'", args))
            live = {n for n in names if not self.KEPT.search(n)}
            self.assertLessEqual(live, set(faults.split(",")), f"{route} copy row {faults!r} leaves a live tier on")


class Spy3yGetsRetry(unittest.TestCase):
    """FAKE /api/spy answers: Lambda + Nasdaq timed out once (17 Dec 2026 21:44, 78/81); the 3Y check is re-tried."""
    MISSING = (200, {"return3y": None, "_meta": {"messages": ["Lambda failed: timeout"]}}, 1.0, None)
    GOOD = (200, {"return3y": 52.5}, 1.0, None)

    def run_check(self, answers):
        with mock.patch.object(fault_matrix, "fetch", side_effect=answers), \
                mock.patch.object(fault_matrix.time, "sleep") as slept:
            return fault_matrix.spy_3y_with_retry(), slept

    def test_missing_then_good_passes_on_retry(self):
        (ok, msg), slept = self.run_check([self.MISSING, self.MISSING, self.GOOD, self.GOOD])
        slept.assert_called_once_with(30)
        self.assertTrue(ok, msg)
        self.assertIn("re-try; 1st try: 3Y missing", msg)

    def test_missing_twice_still_fails(self):
        (ok, msg), _ = self.run_check([self.MISSING] * 4)
        self.assertFalse(ok)
        self.assertIn("failed twice", msg)

    def test_tripwire_main_uses_the_retry(self):
        import inspect
        src = inspect.getsource(fault_matrix.main)
        self.assertIn("spy_3y_with_retry()", src, "main() calls spy_3y_agrees with no re-try again")
