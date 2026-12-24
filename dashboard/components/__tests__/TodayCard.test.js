import { render, screen, fireEvent } from '@testing-library/react';
import TodayCard from '../TodayCard';
import fixture from '../../lib/__tests__/own.fixture.json';
import withCharts from '../../lib/__tests__/own.charts.fixture.json';

// A day the Mac read its own engine instead of Composer: both sheets say so, the Alarms sheet in one foot line.
const show = async (src) => {
    global.fetch = jest.fn(async () => ({ status: 200, json: async () => ({ ...fixture, charts: undefined, made: new Date().toISOString(), src }) }));
    render(<div className="v2"><TodayCard sig={{}} tick={0} /></div>);
    return screen.findByText('4 quiet');
};
const head = () => screen.getByRole('dialog').querySelector('.v2-aa-title p').textContent;
const FOOT = 'Its saved numbers, moved on by our own engine.';   // 29 Nov round 3: a backup day is Composer's saved curves + the engine's moves since, not the engine's own numbers

it('backup numbers: the Alarms and Race sheets end their subtitle with it, the Alarms sheet adds one foot line', async () => {
    fireEvent.click(await show('backup'));
    expect(head()).toBe('4 quiet · as of Nov 27 · backup numbers');
    expect(screen.getByText(FOOT)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    fireEvent.click(screen.getByText(/ahead$/));
    expect(head()).toMatch(/^Day \d+ since .+ · backup numbers$/);
});

it('a normal day says nothing of it', async () => {
    fireEvent.click(await show(undefined));
    expect(head()).toBe('4 quiet · as of Nov 27');
    expect(screen.queryByText(FOOT)).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    fireEvent.click(screen.getByText(/ahead$/));
    expect(head()).not.toMatch(/backup/);
});

it('a split the Mac could not confirm: the card says so and never names it as a move', () => {
    const { todayVerdict } = require('../TodayCard');
    const split = { main: 85, other: 'FAKE', target: 70, band: 10, out: true };
    expect(todayVerdict({ split, centred: null }, null).parts[0].text).toBe('Split 85 / 15');
    const texts = todayVerdict({ split: { ...split, flag: "Main: Composer's curve ends 2026-12-18" }, centred: null }, null).parts.map((p) => p.text);
    expect(texts[0]).toBe('Split not confirmed');
    expect(texts.join()).not.toMatch(/85/);
});

it('a slide alarm that cannot trip reads paused, not quiet; a past pause and a trip do not', async () => {
    const card = async (x, cell) => {
        global.fetch = jest.fn(async () => ({ status: 200, json: async () => ({ ...fixture, made: new Date().toISOString(), ...x }) }));
        const r = render(<div className="v2"><TodayCard sig={{}} tick={0} /></div>);
        fireEvent.click(await screen.findByText(cell));
        const t = screen.getByRole('dialog').textContent;
        r.unmount();
        return t;
    };
    const pause = { slide_paused_until: '2027-08-03', slide_paused_why: 'a 30%+ year ended 5 Feb 2026' };
    for (const charts of [undefined, withCharts.charts]) {   // both row layouts
        const t = await card({ ...pause, charts }, '3 quiet');
        expect(t).toContain('3 quiet · 1 paused');
        expect(t).toContain('Ballast slidepaused');
        expect(t).toContain('Ballast slide paused to about Aug 3, 2027.');
        expect(t).toContain('Paused: a 30%+ year ended 5 Feb 2026.');
    }
    expect(await card({ slide_paused_until: '2026-08-03' }, '4 quiet')).not.toMatch(/paused/i);
    expect(await card({ ...pause, alarms: fixture.alarms.map((a) => (a.id === 'ballast1' ? { ...a, state: 'tripped' } : a)) }, '1 tripped')).not.toMatch(/paused/i);
    expect(await card({ slide_paused_until: '2027-08-03', slide_paused_why: 'sold $100' }, '3 quiet')).not.toContain('$');
});
