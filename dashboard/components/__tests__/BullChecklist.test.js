import { render, screen } from '@testing-library/react';
import BullChecklist from '../BullChecklist';

const mk = (over) => ({
    value: 1, asOf: '2026-04-01', stale: false, unavailable: false, staleDays: 0,
    bullish: true, status: 'good', label: 'Item', ...over,
});

test('stale item shows a clock icon + value (not N/A) and still counts in the score', () => {
    const fred = { checklist: {
        a: mk({ label: 'Fresh A', value: 5, bullish: true }),
        b: mk({ label: 'Stale B', value: 3, stale: true, staleDays: 2, bullish: true }),
    }};
    render(<BullChecklist fred={fred} loading={false} />);
    expect(screen.getByText('+3.0%')).toBeInTheDocument(); // stale value shown, not N/A
    expect(screen.getByText('🕐')).toBeInTheDocument();      // clock on the stale row
    expect(screen.getByText('✅')).toBeInTheDocument();      // fresh bullish row keeps its check
    // score counts the stale-bullish item (appears in both the header badge and score line)
    expect(screen.getAllByText(/2\/2/).length).toBeGreaterThanOrEqual(1);
});

test('an empty checklist (all metrics dropped) renders 0/0 without NaN', () => {
    render(<BullChecklist fred={{ checklist: {} }} loading={false} />);
    // Guard against the 0/0 -> NaN% regression in the degraded sheet-fallback path
    expect(screen.queryByText(/NaN/)).toBeNull();
    expect(screen.getAllByText(/0\/0/).length).toBeGreaterThanOrEqual(1);
});

test('unavailable item shows N/A with the ⚪ icon', () => {
    const fred = { checklist: {
        a: mk({ label: 'Gone', value: null, unavailable: true, stale: false, bullish: false }),
    }};
    render(<BullChecklist fred={fred} loading={false} />);
    expect(screen.getByText('N/A')).toBeInTheDocument();
    expect(screen.getByText('⚪')).toBeInTheDocument();
});

test('savings is a level (no + sign), housing and JOLTS carry the thousands comma, growth rows keep their sign', () => {
    const fred = { checklist: {
        savings: mk({ label: 'Savings Rate', value: 4.1 }),
        housing: mk({ label: 'Housing Starts', value: 1191 }),
        retail: mk({ label: 'Retail Sales', value: 2.3 }),
    }};
    render(<BullChecklist fred={fred} loading={false} />);
    expect(screen.getByText('4.1%')).toBeInTheDocument();
    expect(screen.getByText('1,191K')).toBeInTheDocument();
    expect(screen.getByText('+2.3%')).toBeInTheDocument();
});
