/**
 * East of UTC: jest.config.js runs the gate on Dhaka's clock (UTC+6), a phone clock the page must work on.
 * From Dhaka midnight to New York midnight the phone's calendar day is already tomorrow, so anything that takes
 * "today" from the device instead of New York (lib/marks todayET) lands a day late. Fixed instants only.
 */
import { render, screen, waitFor } from '@testing-library/react';
import { marketStatus, clockLabel, latestCompletedSessionDate } from '../marketClock';
import { movedWhen } from '../whatMoved';
import { exDividendSession } from '../glance';
import { savedLabel } from '../snapshot';
import LeadCombos from '../../components/LeadCombos';

jest.mock('../../components/MarkProvider', () => ({ useSeries: () => null }));
jest.mock('../../components/ValuationLens', () => ({ loadFwd: jest.fn(() => Promise.resolve(null)) }));

const at = (iso) => Date.parse(iso);

it('runs on Dhaka\'s clock (UTC+6) unless the shell sets another', () => {
    if (process.env.TZ === 'Asia/Dhaka') expect(new Date(0).getTimezoneOffset()).toBe(-360);
});

describe('market clock is New York\'s whatever the device says', () => {
    it.each([
        ['2026-12-24T17:30:00Z', 'Open · closes in 30m (1 pm early close)', '2026-12-23'],
        ['2026-12-25T15:00:00Z', 'Closed (Christmas) · opens Mon 9:30 ET', '2026-12-24'],
        ['2027-01-01T15:00:00Z', "Closed (New Year's Day) · opens Mon 9:30 ET", '2026-12-31'],
    ])('%s', (iso, label, done) => {
        expect(clockLabel(marketStatus(at(iso)))).toBe(label);
        expect(latestCompletedSessionDate(at(iso))).toBe(done);
    });

    it('a Dhaka morning is still New York\'s evening: Friday\'s close reads "today", and the ex-dividend window holds', () => {
        const feeds = { spy: { chartHistory: [{ date: '2026-12-17', price: 1 }, { date: '2026-12-18', price: 2 }] } };
        expect(movedWhen(feeds, new Date('2026-12-19T02:00:00Z'))).toBe('today'); // Sat 08:00 Dhaka = Fri 21:00 ET
        expect(exDividendSession(new Date('2026-12-22T03:00:00Z'))).toBe(true); // Tue 09:00 Dhaka = Mon 22:00 ET, after Fri 18 Dec
    });
});

it('a saved-copy stamp is the device clock on purpose (it is read on the phone)', () => {
    if (process.env.TZ !== 'Asia/Dhaka') return;
    expect(savedLabel(at('2026-12-20T07:35:00Z'), at('2026-12-21T00:00:00Z'))).toBe('Sun 13:35');
});

describe('a firing lead combo runs 6 months from New York\'s today', () => {
    const DAY = 864e5;
    const from = new Date(Date.parse('2027-01-11') - 500 * DAY).toISOString().slice(0, 10); // 501 days ending Mon 11 Jan (ET)
    const file = (v) => ({ from, t: Array.from({ length: 501 }, (_, i) => i), v: Array.from({ length: 501 }, (_, i) => v(i)) });
    const flat = (x) => file(() => x);
    const trend = (base, r) => file((i) => base * Math.exp((r * i) / 91)); // past both lines for 16 months: still firing
    const FILES = {
        aaiiDiff: flat(5), cl: flat(100), vixCurrent: flat(30), housing: flat(1500), peRatio: flat(25), tnx: flat(4),
        claims: trend(100, -0.1), usdcad: trend(1.3, 0.05), 'spy-daily': file((i) => 100 + i / 10),
    };
    beforeEach(() => {
        jest.useFakeTimers({ now: at('2027-01-12T02:00:00Z'), doNotFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'setImmediate', 'clearImmediate', 'queueMicrotask', 'nextTick', 'requestAnimationFrame', 'cancelAnimationFrame', 'requestIdleCallback', 'cancelIdleCallback', 'performance', 'hrtime'] });
        global.fetch = jest.fn((url) => {
            const key = String(url).match(/\/history\/(.+)\.json/)?.[1];
            return Promise.resolve(key in FILES ? { ok: true, json: async () => FILES[key] } : { ok: false });
        });
    });
    afterEach(() => jest.useRealTimers());

    it('Tue 08:00 in Dhaka = Mon 21:00 in New York: bullish to Jul 11, not Jul 12', async () => {
        render(<LeadCombos spy={null} />);
        const row = () => screen.getByText('Jobs fine + CAD slump').closest('button');
        await waitFor(() => expect(row().querySelector('.v2-cb-now').textContent).toMatch(/^Bullish to /));
        expect(row().querySelector('.v2-cb-now').textContent).toBe('Bullish to Jul 11');
    });
});
