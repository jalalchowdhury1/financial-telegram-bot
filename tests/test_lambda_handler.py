import lambda_handler


def _brief(monkeypatch, spy):
    monkeypatch.delenv('JEV_PILLS_URL', raising=False)
    monkeypatch.setattr(lambda_handler, 'fetch_google_sheet_indicators', lambda: 'NotSoBoring : ON\nFrontRunner : BIL')
    monkeypatch.setattr(lambda_handler, 'fetch_spy_with_fallback', lambda **k: spy)
    sent = {}
    monkeypatch.setattr(lambda_handler, 'digest_post', lambda *a, **k: sent.update(text=a[1], sig=k['sig']) or True)
    lambda_handler.handle_eventbridge({'TELEGRAM_TOKEN': 't', 'TELEGRAM_CHAT_ID': 'c'}, 'now')
    return sent


def test_lost_section_is_named_and_never_a_quiet_heartbeat(monkeypatch):
    sent = _brief(monkeypatch, {'error': 'all tiers failed'})
    assert sent['text'].endswith('⚠️ Missing today: SPY')
    assert sent['sig'] == ''


def test_full_brief_keeps_its_signal_sig(monkeypatch):
    sent = _brief(monkeypatch, {'current': 500.0})
    assert 'Missing' not in sent['text']
    assert sent['sig'] == 'NotSoBoring=ON|FrontRunner=BIL'


def test_non_public_path_rejects_an_empty_secret_header():
    event = {'rawPath': '/api/send', 'requestContext': {'http': {'method': 'GET'}}, 'headers': {'x-bot-secret': ''}}
    assert lambda_handler.handle_http_api(event, {'FRED_API_KEY': 'f'})['statusCode'] == 401


# --- money-bot-1 (27 Dec 2026): the brief's SPY tiers, run through the real waterfall ------------
import bot.fetchers as f


def _bars(n=600, last='2026-12-24', price=700.0):
    from datetime import date, timedelta
    end = date.fromisoformat(last)
    return [{'date': (end - timedelta(days=i)).isoformat(), 'price': price} for i in range(n)][::-1]


def _tiers(monkeypatch, yf=None, poly=None, sheet=None, three=(None, None)):
    """Stub every SPY source; `sheet` = the SPY_INDICATORS csv text (None = the sheet is down)."""
    monkeypatch.setenv('POLYGON_API_KEY', 'pk')
    monkeypatch.setenv('FINNHUB_API_KEY', 'fk')
    monkeypatch.setattr(f, '_fetch_yfinance', lambda *a, **k: yf)
    monkeypatch.setattr(f, '_fetch_polygon_aggs', lambda sym, key, **k: poly if key == 'pk' else None)
    monkeypatch.setattr(f, '_fetch_finnhub_quote', lambda sym, key: None)
    monkeypatch.setattr(f, '_nasdaq_rows', lambda *a, **k: [])
    monkeypatch.setattr(f, '_sheet_return_3y', lambda: three)
    monkeypatch.setattr(f, '_daily_move_3y', lambda **k: three[0] if three[1] == 'S&P 500 index' else None)

    class R:
        text = sheet or ''
    monkeypatch.setattr(f.requests, 'get', lambda *a, **k: R())
    monkeypatch.setattr(lambda_handler, 'fetch_spy_with_fallback', f.fetch_spy_with_fallback)
    monkeypatch.delenv('JEV_PILLS_URL', raising=False)
    monkeypatch.setattr(lambda_handler, 'fetch_google_sheet_indicators', lambda: 'NotSoBoring : ON\nFrontRunner : BIL')
    sent, logged = {}, []
    monkeypatch.setattr(lambda_handler, 'digest_post', lambda *a, **k: sent.update(text=a[1]) or True)
    monkeypatch.setattr(lambda_handler.logger, 'info', lambda m, *a, **k: logged.append(str(m)))
    lambda_handler.handle_eventbridge({'TELEGRAM_TOKEN': 't', 'TELEGRAM_CHAT_ID': 'c'}, 'now')
    return sent['text'], next(m for m in logged if m.startswith('REPORT_DELIVERED'))


SHEET = '200d MA SPY,737.04\n9d RSI SPY,63.1\nSPY 52 week high,745.00\nCurrent SPY,740.23\nThree-Year Return,56.10%\n'


def test_brief_primary_yfinance_works_no_label(monkeypatch):
    text, marker = _tiers(monkeypatch, yf={'history': _bars(1200)})
    assert '(yfinance)' in text and 'Price : $700.00' in text
    assert 'backup' not in text and 'S&P 500 index' not in text
    assert marker == 'REPORT_DELIVERED ok=true sections=2 errors=0'


def test_brief_passes_the_polygon_key_so_polygon_is_tried_before_the_sheet(monkeypatch):
    text, marker = _tiers(monkeypatch, poly={'history': _bars(600)}, sheet=SHEET, three=(56.29, 'S&P 500 index'))
    assert '(Polygon)' in text and 'Price : $700.00' in text
    assert 'sheet backup' not in text and 'backup=' not in marker
    # Polygon's ~2y of bars cannot make a 3Y: the index sheet's number is named as the index, never as SPY's.
    assert 'S&P 500 index 3Y : +56.3%' in text and '3Y Return' not in text


def test_brief_on_the_last_resort_sheet_says_so_on_each_line(monkeypatch):
    text, marker = _tiers(monkeypatch, sheet=SHEET, three=(56.29, 'S&P 500 index'))
    lines = {l.split(' : ')[0]: l for l in text.split('\n') if ' : ' in l}
    assert lines['Price'] == 'Price : $740.23 (n/a) · sheet backup'
    assert lines['vs MA200'].endswith('· sheet backup')
    assert lines['RSI(9)'].startswith('RSI(9) : 63.1 · sheet backup | S&P 500 index 3Y : +56.3%')
    assert '3Y Return' not in text
    assert marker == 'REPORT_DELIVERED ok=true sections=2 errors=0 backup=spy-sheet'


def test_brief_sheet_with_spys_own_3y_keeps_the_spy_label(monkeypatch):
    text, _ = _tiers(monkeypatch, sheet=SHEET)        # the index row is down: SPY's own row
    assert '3Y Return : +56.1%' in text and 'S&P 500 index' not in text


def test_brief_when_nothing_works_says_so_and_shows_no_number(monkeypatch):
    text, marker = _tiers(monkeypatch)
    assert 'SPY Snapshot' not in text and 'Price' not in text
    assert text.endswith('⚠️ Missing today: SPY')
    assert marker == 'REPORT_DELIVERED ok=true sections=1 errors=1'
