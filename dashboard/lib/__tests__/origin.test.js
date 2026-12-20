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

import { priceMove } from '../glance';
test('priceMove: a dividend-sized gap hands the move to SPY own closes; any other gap or a sick card changes nothing', () => {
    const sheet = { value: '1.48%', source: 'Google Sheets' };
    expect(priceMove({ current: 727.39, dailyChange: { pct: 1.1472 } }, sheet)).toEqual({ value: '1.15%', source: 'SPY closes' });
    expect(priceMove({ current: 727.39, dailyChange: { pct: 1.4 } }, sheet)).toBe(sheet);
    expect(priceMove({ current: 727.39, dailyChange: { pct: 0.2 } }, sheet)).toBe(sheet);
    expect(priceMove({ current: 727.39, dailyChange: { pct: 1.8 } }, sheet)).toBe(sheet);
    expect(priceMove({ error: 'x', dailyChange: { pct: 1.1 } }, sheet)).toBe(sheet);
    expect(priceMove(null, sheet)).toBe(sheet);
    expect(priceMove({ dailyChange: { pct: -2 } }, null)).toBe(null);
});
