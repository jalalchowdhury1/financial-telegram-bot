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
