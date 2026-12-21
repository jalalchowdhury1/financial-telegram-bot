import { render, screen } from '@testing-library/react';
import CustomIndicatorBar, { aaiiAsOf, aaiiCaption, staleNote } from '../CustomIndicatorBar';
import { MarkProvider } from '../MarkProvider';
import { plusMonthsIso } from '../../lib/signalStudy';

const SeriesProvider = ({ series, children }) => <MarkProvider history={null} series={series}>{children}</MarkProvider>;

describe('AAII as-of line', () => {
    test('fresh survey shows its date and source', () => {
        render(<div>{aaiiAsOf({ as_of: '2026-09-23', source: 'aaii.com', stale: false })}</div>);
        expect(screen.getByTestId('aaii-asof').textContent).toBe('Survey Sep 23 · aaii.com');
    });
    test('a stale survey is labelled STALE, never shown as fresh', () => {
        render(<div>{aaiiAsOf({ as_of: '2026-09-09', source: 'substack', stale: true })}</div>);
        expect(screen.getByTestId('aaii-asof').textContent).toBe('⚠️ STALE · survey Sep 9 · substack');
    });
    test('no AAII block (old payload / AAII down) renders nothing', () => {
        expect(aaiiAsOf(null)).toBeNull();
        expect(aaiiAsOf({ as_of: 'junk' })).toBeNull();
    });
});

// Phones hide every .pill-detail (globals.css ≤500px), so the AAII pill needs its own
// one-line caption: who leads + the survey date, orange when the survey is stale.
// Live /api/sheets 2026-10-04: AAIIDiff "11.90%", AAII bear 46.5 − bull 34.6, as_of 2026-09-30.
const LIVE_AAII = { bull: 34.6, neutral: 18.9, bear: 46.5, as_of: '2026-09-30', source: 'aaii.com', stale: false, lastGood: false };

describe('AAII phone caption', () => {
    test('says who leads (diff = bear − bull) and the survey date', () => {
        render(<div>{aaiiCaption(LIVE_AAII, '11.90%')}</div>);
        const c = screen.getByTestId('aaii-caption');
        expect(c.textContent).toBe('Bears +11.9 · Sep 30');
        expect(c).toHaveClass('pill-caption');
        expect(c).not.toHaveClass('pill-detail');          // .pill-detail is display:none on phones
        expect(c).not.toHaveClass('pill-caption-stale');
    });
    test('bulls ahead reads as bulls', () => {
        render(<div>{aaiiCaption({ ...LIVE_AAII, bull: 45, bear: 30 }, '-15.00%')}</div>);
        expect(screen.getByTestId('aaii-caption').textContent).toBe('Bulls +15.0 · Sep 30');
    });
    test('a stale survey turns into an orange STALE warning, still visible on phones', () => {
        render(<div>{aaiiCaption({ ...LIVE_AAII, as_of: '2026-09-23', stale: true }, '11.90%')}</div>);
        const c = screen.getByTestId('aaii-caption');
        expect(c.textContent).toBe('⚠ STALE · Sep 23');
        expect(c).toHaveClass('pill-caption');
        expect(c).toHaveClass('pill-caption-stale');
        expect(c).not.toHaveClass('pill-detail');
    });
    test('no date, junk date or no number -> no caption (never a guess)', () => {
        expect(aaiiCaption(null, '11.90%')).toBeNull();
        expect(aaiiCaption({ ...LIVE_AAII, as_of: 'junk' }, '11.90%')).toBeNull();
        expect(aaiiCaption(LIVE_AAII, 'N/A')).toBeNull();
        expect(aaiiCaption(LIVE_AAII, undefined)).toBeNull();
    });
    test('the bar renders the caption under the AAII number; desktop detail lines stay', () => {
        render(<CustomIndicatorBar loading={false}
            sheets={{ AAIIDiff: '11.90%', AAII: LIVE_AAII, VIX: { current: '15.31', threeMonth: '18.01', fearGreed: 'GREED03' } }} />);
        expect(screen.getByTestId('aaii-caption').textContent).toBe('Bears +11.9 · Sep 30');
        expect(screen.getByTestId('aaii-asof').textContent).toBe('Survey Sep 30 · aaii.com');
    });
    test('AAII down (N/A) or a payload without the AAII block: no caption, nothing throws', () => {
        const { rerender } = render(<CustomIndicatorBar loading={false} sheets={{ AAIIDiff: 'N/A' }} />);
        expect(screen.queryByTestId('aaii-caption')).toBeNull();
        rerender(<CustomIndicatorBar loading={false} sheets={{ AAIIDiff: '11.90%' }} />);
        expect(screen.queryByTestId('aaii-caption')).toBeNull();
        rerender(<CustomIndicatorBar loading={false} sheets={{}} />);
        expect(screen.queryByTestId('aaii-caption')).toBeNull();
    });
});

// /api/sheets per-field last-good (lib/sheetsCascade.js): a value served from a cached
// copy or a lagged source must carry a visible STALE line, on every screen size.
describe('stale pill line', () => {
    const meta = (staleFields, fields) => ({ _meta: { staleFields, fields } });
    test('a KV/tmp copy shows "⚠ STALE · cached <date>" with its source as the tooltip', () => {
        const s = meta(['NotSoBoring'], { NotSoBoring: { source: 'KV last-good (2026-10-08T20:00:00.000Z) ← Google Sheets (Live)', stale: true, savedAt: '2026-10-08T20:00:00.000Z' } });
        render(<div>{staleNote(s, ['NotSoBoring'])}</div>);
        const el = screen.getByTestId('stale-NotSoBoring');
        expect(el.textContent).toBe('⚠ STALE · cached Oct 8');
        expect(el.getAttribute('title')).toMatch(/^KV last-good/);
    });
    test('a FRED-lagged VIX says so', () => {
        const s = meta(['vixCurrent'], { vixCurrent: { source: 'FRED VIXCLS (close 2026-10-08; lags a trading day)', stale: true } });
        render(<div>{staleNote(s, ['vixCurrent', 'vixThreeMonth'])}</div>);
        expect(screen.getByTestId('stale-vixCurrent').textContent).toBe('⚠ STALE · FRED, lags a day');
    });
    test('the frozen FrontRunner sheet fallback says "frozen sheet"', () => {
        const s = meta(['FrontRunner'], { FrontRunner: { source: 'Google Sheets (Live), backup only: its RSI inputs stopped updating on 2026-08-24', stale: true } });
        render(<div>{staleNote(s, ['FrontRunner'])}</div>);
        expect(screen.getByTestId('stale-FrontRunner').textContent).toBe('⚠ STALE · frozen sheet');
    });
    test('nothing stale (or an old payload without _meta) renders nothing', () => {
        expect(staleNote(meta([], {}), ['FrontRunner'])).toBeNull();
        expect(staleNote({}, ['FrontRunner'])).toBeNull();
        expect(staleNote(null, ['FrontRunner'])).toBeNull();
    });
    test('the bar renders the line under the right pill', () => {
        const sheets = {
            NotSoBoring: 'ON', FrontRunner: 'BIL (T-Bill ETF)', AAIIDiff: 'N/A', VIX: { current: '14.84', threeMonth: '17.77', fearGreed: 'GREED04' },
            _meta: { staleFields: ['FrontRunner'], fields: { FrontRunner: { source: '/tmp last-good (2026-10-09T13:00:00.000Z) ← Google Sheets (Live)', stale: true, savedAt: '2026-10-09T13:00:00.000Z' } } },
        };
        render(<CustomIndicatorBar sheets={sheets} loading={false} />);
        expect(screen.getByTestId('stale-FrontRunner').textContent).toBe('⚠ STALE · cached Oct 9');
        expect(screen.queryByTestId('stale-NotSoBoring')).toBeNull();
        expect(screen.queryByTestId('stale-vixCurrent')).toBeNull();
    });
});

describe('📈 VIX current and VIX 3M open their own charts', () => {
    const { MarkProvider } = require('../MarkProvider');
    const ramp = (base) => Array.from({ length: 40 }, (_, i) => base + (i % 4) / 10);
    const series = { from: '2026-09-01', days: 40, v: { vixCurrent: ramp(14.5), vix3m: ramp(17.5) } };
    const sheets = { AAIIDiff: 'N/A', VIX: { current: '14.84', threeMonth: '17.77', fearGreed: 'GREED04' } };

    test('each number is tappable on its own; the pill still reads "14.84 | 17.77 | GREED04"', () => {
        global.fetch = jest.fn(() => new Promise(() => {})); // baked file never lands: the sheet line still draws
        const { container } = render(<MarkProvider history={null} series={series}><CustomIndicatorBar sheets={sheets} loading={false} /></MarkProvider>);
        const pill = [...container.querySelectorAll('.indicator-pill')].find((p) => /VIX \(Current \| 3M\)/.test(p.textContent));
        expect(pill.querySelector('.value').textContent).toBe('14.84 | 17.77 | GREED04');
        const taps = pill.querySelectorAll('.chartable');
        expect([...taps].map((t) => t.textContent)).toEqual(['14.84', '17.77']);
        require('@testing-library/react').fireEvent.click(taps[1]);
        expect(document.querySelector('.mark-pop').getAttribute('aria-label')).toBe('VIX (3M) chart');
        expect(document.querySelector('.mark-pop-foot').textContent).toMatch(/loading history since 2007/);
        delete global.fetch;
    });

    test('no sheet history → plain numbers, exactly as before', () => {
        const { container } = render(<CustomIndicatorBar sheets={sheets} loading={false} />);
        expect(container.querySelectorAll('.chartable')).toHaveLength(0);
    });
});

// v1 fires on the same rules as v2, the study and the ping (audit C4).
describe('fire rules match v2', () => {
    const pill = (c, re) => [...c.querySelectorAll('.indicator-pill')].find((p) => re.test(p.textContent));
    test('AAII 20.0 and VIX equal to VIX 3M light their pills (≥, not >)', () => {
        const { container } = render(<CustomIndicatorBar loading={false} sheets={{ AAIIDiff: '20.00%', VIX: { current: '20.00', threeMonth: '20.00', fearGreed: 'X' } }} />);
        expect(pill(container, /AAII Diff/)).toHaveClass('pill-alert');
        expect(pill(container, /VIX \(Current/)).toHaveClass('pill-alert');
    });
    test('N/A feeds light nothing, and AAII N/A says no outlook', () => {
        const { container } = render(<CustomIndicatorBar loading={false} sheets={{ NotSoBoring: 'N/A', FrontRunner: 'N/A', AAIIDiff: 'N/A', VIX: { current: 'N/A', threeMonth: 'N/A' } }} />);
        expect(container.querySelectorAll('.pill-alert')).toHaveLength(0);
        expect(container.textContent).not.toMatch(/outlook/);
    });
    test('the AAII outlook runs 6 months from the survey, not from today, and an expired one is plain Neutral', () => {
        const asOf = new Date(Date.now() - 7 * 864e5).toISOString().slice(0, 10);
        const month = new Date(`${plusMonthsIso(asOf, 6)}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });
        const { rerender } = render(<CustomIndicatorBar loading={false} sheets={{ AAIIDiff: '25.00%', AAII: { ...LIVE_AAII, as_of: asOf } }} />);
        expect(screen.getByText(/Bullish outlook/).textContent).toBe(`🟢 Bullish outlook → ${month}`);
        rerender(<CustomIndicatorBar loading={false} sheets={{ AAIIDiff: '25.00%', AAII: { ...LIVE_AAII, as_of: '2026-03-12', stale: true } }} />);
        expect(screen.getByText(/Neutral/).textContent).toBe('⚪ Neutral');
    });
    test('as v2: a 20+ run in the sheet keeps the pill bullish after a low week (same until-date)', () => {
        const day = (n) => new Date(Date.now() - n * 864e5).toISOString().slice(0, 10);
        const from = day(45), v = Array.from({ length: 46 }, (_, i) => (i >= 2 && i < 14 ? 24 : 1)); // 20+ from 43 to 32 days ago
        const until = plusMonthsIso(day(43), 6); // one repeated survey value: the run's first day is its last survey
        const month = new Date(`${until}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });
        render(<SeriesProvider series={{ from, v: { aaiiDiff: v } }}><CustomIndicatorBar loading={false} sheets={{ AAIIDiff: '1.00%', AAII: { ...LIVE_AAII, as_of: day(1) } }} /></SeriesProvider>);
        expect(screen.getByText(/Bullish outlook/).textContent).toBe(`🟢 Bullish outlook → ${month}`);
    });
});
