"""The Finnhub spot joins the bars only when they reach the session right before it.

Red team 28 Nov 2026 #3: bars ending Fri 2026-11-20 + a spot dated Thu 2026-11-27 gave a chart
tail 11-19, 11-20, 11-27 and an RSI across the missing week, and the dashboard served it first
(its lambdaDoubt reads only the newest chart date). Same rule as dashboard spyTiers.js."""
from datetime import date, timedelta

import bot.fetchers as f


def _yf_metric(prices, last):
    end = date.fromisoformat(last)
    days = [end - timedelta(days=i) for i in range(len(prices))][::-1]
    return {'history': [{'date': d.isoformat(), 'price': p} for d, p in zip(days, prices)]}


def _isolate(monkeypatch):
    monkeypatch.setattr(f, '_fetch_polygon_aggs', lambda *a, **k: None)
    monkeypatch.setattr(f, '_nasdaq_rows', lambda *a, **k: [])
    monkeypatch.setattr(f, '_sheet_return_3y', lambda *a, **k: (None, None))


def _run(monkeypatch, last_bar, spot_date):
    prices = [400.0 + i * 0.3 for i in range(1200)]
    monkeypatch.setattr(f, '_fetch_yfinance', lambda *a, **k: _yf_metric(prices, last_bar))
    monkeypatch.setattr(f, '_fetch_finnhub_quote',
                        lambda *a, **k: {'current': 760.0, 'dailyChange': {'value': 2.0}, 'lastDate': spot_date})
    _isolate(monkeypatch)
    return f.fetch_spy_with_fallback(finnhub_api_key='stub')['chartHistory'][-1]['date']


def test_spot_days_after_the_bars_is_not_joined(monkeypatch):
    assert _run(monkeypatch, '2026-11-20', '2026-11-27') == '2026-11-20'


def test_spot_the_session_after_the_bars_is_joined(monkeypatch):
    assert _run(monkeypatch, '2026-11-20', '2026-11-23') == '2026-11-23'   # Fri bars, Mon spot
    assert _run(monkeypatch, '2026-11-25', '2026-11-27') == '2026-11-27'   # over Thanksgiving


def test_monday_after_good_friday_is_joined(monkeypatch):
    # Good Friday is an NYSE holiday, not a federal one: Thu bars reach Mon's session.
    assert _run(monkeypatch, '2026-04-02', '2026-04-06') == '2026-04-06'


def test_day_after_veterans_day_skips_a_session(monkeypatch):
    # Veterans Day (Wed 11 Nov 2026) is federal but NYSE is open: Tue bars miss Wed's session.
    assert _run(monkeypatch, '2026-11-10', '2026-11-12') == '2026-11-10'
