import { render, screen, fireEvent } from '@testing-library/react';
import TodayCard from '../TodayCard';
import fixture from '../../lib/__tests__/own.fixture.json';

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
