import { parseUmich, parseTreasuryReal, fresher } from '../origin';

test('UMich table: newest first, dated the 1st, junk lines dropped', () => {
    expect(parseUmich('Month,YYYY,ICS_ALL\r\nNovember,2026,51.5\r\nDecember,2026,56.4\r\nJanuary,2027,\r\n<html>')).toEqual([{ date: '2026-12-01', value: 56.4 }, { date: '2026-11-01', value: 51.5 }]);
    expect(parseUmich(null)).toEqual([]);
});

test('Treasury real curve: the 10-year column, never the 20 or 30', () => {
    const csv = 'Date,"5 YR","7 YR","10 YR","20 YR","30 YR"\n12/18/2026,2.69,2.76,2.84,3.08,3.22\n12/17/2026,2.71,2.78,2.86,3.10,3.24\n';
    expect(parseTreasuryReal(csv)).toEqual([{ date: '2026-12-18', value: 2.84 }, { date: '2026-12-17', value: 2.86 }]);
    expect(parseTreasuryReal('<html>moved</html>')).toEqual([]);
});

test('fresher: only rows newer than FRED go in front; FRED is never rewritten', () => {
    const fred = [{ date: '2026-12-17', value: 2.86 }, { date: '2026-12-16', value: 2.9 }];
    expect(fresher(fred, [{ date: '2026-12-18', value: 2.84 }, { date: '2026-12-17', value: 9 }])).toEqual([{ date: '2026-12-18', value: 2.84 }, ...fred]);
    expect(fresher(fred, [])).toEqual(fred);
    expect(fresher([], [{ date: '2026-12-18', value: 2.84 }])).toEqual([{ date: '2026-12-18', value: 2.84 }]);
});

import { priceMove, exDividendSession } from '../glance';
const EX = { now: new Date('2026-12-19T15:00:00Z') };   // the Saturday after SPY's 18 Dec 2026 ex-dividend Friday
test('exDividendSession: the third Friday of Mar/Jun/Sep/Dec, through the Monday after; no other day', () => {
    for (const d of ['2026-12-18T20:00:00Z', '2026-12-19T15:00:00Z', '2026-12-20T15:00:00Z', '2026-12-21T13:00:00Z', '2026-09-18T15:00:00Z']) expect(exDividendSession(new Date(d))).toBe(true);
    for (const d of ['2026-12-17T20:00:00Z', '2026-12-22T15:00:00Z', '2026-12-11T15:00:00Z', '2026-12-25T15:00:00Z', '2026-11-20T15:00:00Z']) expect(exDividendSession(new Date(d))).toBe(false);
});
test('priceMove: only an ex-dividend session, a dividend-sized gap and a live healthy card hand the move to SPY own price', () => {
    const sheet = { value: '1.48%', source: 'Google Sheets' }, card = { current: 727.39, dailyChange: { pct: 1.1472 } };
    expect(priceMove(card, sheet, EX)).toEqual({ value: '1.15%', source: 'SPY price' });
    expect(priceMove(card, sheet, { now: new Date('2026-12-23T15:00:00Z') })).toBe(sheet);                 // an ordinary day: a lagging card is not a dividend
    expect(priceMove(card, sheet, { ...EX, saved: true })).toBe(sheet);                                    // yesterday's saved card
    expect(priceMove({ ...card, _meta: { stale: true, lastGoodAt: '2026-12-17T21:00:00Z' } }, sheet, EX)).toBe(sheet);
    expect(priceMove({ current: 1, dailyChange: { pct: 1.28 } }, sheet, EX)).toEqual({ value: '1.28%', source: 'SPY price' });   // exactly 0.20
    expect(priceMove({ current: 1, dailyChange: { pct: 0.98 } }, sheet, EX)).toEqual({ value: '0.98%', source: 'SPY price' });   // exactly 0.50
    expect(priceMove({ current: 1, dailyChange: { pct: 1.29 } }, sheet, EX)).toBe(sheet);
    expect(priceMove({ current: 1, dailyChange: { pct: 0.97 } }, sheet, EX)).toEqual({ value: '0.97%', source: 'SPY price' });   // past 0.50: the any-day rule
    expect(priceMove({ current: 1, dailyChange: { pct: 1.8 } }, sheet, EX)).toBe(sheet);
    expect(priceMove({ current: 1, dailyChange: { pct: -1.15 } }, { value: '-0.85%' }, EX)).toEqual({ value: '-1.15%', source: 'SPY price' });
    expect(priceMove({ current: 1, dailyChange: { pct: -0.001 } }, { value: '0.30%' }, EX).value).toBe('0.00%');
    expect(priceMove({ error: 'x', dailyChange: { pct: 1.1 } }, sheet, EX)).toBe(sheet);
    expect(priceMove(null, sheet, EX)).toBe(sheet);
    expect(priceMove(card, null, EX)).toBe(null);
});

import { carried, realYieldYears } from '../origin';
test('carried: an origin outage keeps the last good build newer row; never an older or broken one', () => {
    const fred = [{ date: '2026-10-01', value: 48 }];
    expect(carried(fred, { value: 56.4, asOf: '2026-12-01' })).toEqual([{ date: '2026-12-01', value: 56.4 }, ...fred]);
    expect(carried(fred, { value: 47, asOf: '2026-09-01' })).toBe(fred);
    expect(carried(fred, { value: 'N/A', asOf: '2026-12-01' })).toBe(fred);
    expect(carried(fred, undefined)).toBe(fred);
    expect(carried([], { value: 56.4, asOf: '2026-12-01' })).toEqual([]);
});
test('realYieldYears: New York year; last year too in the first week of January', () => {
    expect(realYieldYears(new Date('2027-01-01T02:00:00Z'))).toEqual([2026]);      // still 31 Dec in New York
    expect(realYieldYears(new Date('2027-01-04T15:00:00Z'))).toEqual([2027, 2026]);
    expect(realYieldYears(new Date('2027-01-12T15:00:00Z'))).toEqual([2027]);
});
test('Treasury real curve keeps a negative yield and skips an N/A cell', () => {
    expect(parseTreasuryReal('Date,"5 YR","7 YR","10 YR"\n01/05/2021,-1.5,-1.2,-0.5\n01/04/2021,-1.5,-1.2,N/A\n')).toEqual([{ date: '2021-01-05', value: -0.5 }]);
});

import { quoteDay } from '../origin';
test('quoteDay: Saturday and Sunday daytime are Friday settle; a Sunday-evening price and a weekday keep their date', () => {
    expect(quoteDay({ asOf: '2026-12-19', change: 0.05, lastTime: '2026-12-19T00:00:00.000-0500' })).toBe('2026-12-18');
    expect(quoteDay({ asOf: '2026-12-20', lastTime: '2026-12-20T10:00:00.000-0500' })).toBe('2026-12-18');
    expect(quoteDay({ asOf: '2026-12-20', lastTime: '2026-12-20T18:05:00.000-0500' })).toBe('2026-12-20');
    expect(quoteDay({ asOf: '2026-12-26', settleDate: '2026-12-24' })).toBe('2026-12-24');   // Friday was Christmas: the settle date wins
    expect(quoteDay({ asOf: '2026-12-17' })).toBe('2026-12-17');
    expect(quoteDay(undefined, { date: '2026-12-19' })).toBe('2026-12-18');
    expect(quoteDay(undefined, undefined)).toBe(undefined);
});

import { quotePrice } from '../origin';
test('quotePrice: on a weekend the settle in the bars beats CNBC\'s pre-settlement quote (20 Dec 2026)', () => {
    const fri = { date: '2026-12-18', price: 5.45 };
    expect(quotePrice({ asOf: '2026-12-20', price: 5.4665, lastTime: '2026-12-20T10:00:00.000-0500' }, fri)).toBe(5.45);
    expect(quotePrice({ asOf: '2026-12-19', price: 5.4665, lastTime: '2026-12-19T00:00:00.000-0500' }, fri)).toBe(5.45);
    // bars without that session's settle: the quote stays
    expect(quotePrice({ asOf: '2026-12-20', price: 5.4665, lastTime: '2026-12-20T10:00:00.000-0500' }, { date: '2026-12-17', price: 5.4 })).toBe(5.4665);
    // Sunday evening (futures reopened) and weekdays: the quote
    expect(quotePrice({ asOf: '2026-12-20', price: 5.47, lastTime: '2026-12-20T18:05:00.000-0500' }, fri)).toBe(5.47);
    expect(quotePrice({ asOf: '2026-12-18', price: 5.46, lastTime: '2026-12-18T15:00:00.000-0500' }, fri)).toBe(5.46);
    // no quote: the last bar
    expect(quotePrice(undefined, fri)).toBe(5.45);
});

test('priceMove: any day more than half a point apart, the live SPY card wins over the undated sheet cell (24 Dec 2026)', () => {
    const day = { now: new Date('2026-12-23T15:00:00Z') }, frozen = { value: '-1.21%', source: 'Google Sheets' }, card = { current: 734.44, dailyChange: { pct: 0.79 } };
    expect(priceMove(card, frozen, day)).toEqual({ value: '0.79%', source: 'SPY price' });
    expect(priceMove(card, { value: '1.29%' }, day)).toEqual({ value: '1.29%' });                        // exactly 0.50: untouched
    expect(priceMove(card, { value: '0.29%' }, day)).toEqual({ value: '0.29%' });
    expect(priceMove(card, { value: '1.30%' }, day).value).toBe('0.79%');
    for (const c of [{ ...card, _meta: { stale: true, lastGoodAt: '2026-12-21T21:00:00Z' } }, { ...card, error: 'x' }]) expect(priceMove(c, frozen, day)).toBe(frozen);
    expect(priceMove(card, frozen, { ...day, saved: true })).toBe(frozen);
});
