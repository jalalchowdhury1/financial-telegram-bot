// The Ask panel with FAKE words and a FAKE passphrase; fetch is mocked, nothing leaves the test.
import { render, screen, fireEvent, act, waitFor } from '@testing-library/react';
import { webcrypto } from 'node:crypto';
import { TextEncoder, TextDecoder } from 'node:util';
import AskPanel from '../Ask';
import { seal, unwrap } from '../../lib/askSeal';

Object.assign(globalThis, { TextEncoder, TextDecoder });
Object.defineProperty(globalThis, 'crypto', { value: webcrypto, configurable: true });
const PASS = 'fake test pass';
const Q = 'FAKE question about nothing';
const ANSWER = 'FAKE intro line\n\n- first point\n- **bold point**\n\n| Col A | Col B |\n|---|---|\n| one | two |';
const ok = (body) => ({ ok: true, status: 200, json: async () => body });

function wire(answers, postRes = ok({ id: '0123456789abcdef' })) {
    global.fetch = jest.fn(async (url, init) => (init?.method === 'POST' ? postRes : ok(answers.length > 1 ? answers.shift() : answers[0])));
}
async function ask() {
    render(<AskPanel />);
    fireEvent.change(await screen.findByLabelText('Your question'), { target: { value: Q } });
    await act(async () => { fireEvent.keyDown(screen.getByLabelText('Your question'), { key: 'Enter' }); });
    await waitFor(() => expect(global.fetch).toHaveBeenCalled());
}

beforeEach(() => { sessionStorage.clear(); localStorage.setItem('algos:ask:woke', String(Date.now())); window.location.hash = '#ask'; global.fetch = jest.fn(); });
afterEach(() => { jest.useRealTimers(); window.location.hash = ''; });

test('closed: only the Ask button, nothing fetched', () => {
    window.location.hash = '';
    render(<AskPanel />);
    expect(screen.getByRole('button', { name: 'Ask a question' })).toBeInTheDocument();
    expect(global.fetch).not.toHaveBeenCalled();
});

test('a locked device gets the unlock line, no question box, nothing fetched', async () => {
    render(<AskPanel />);
    expect(await screen.findByText('Unlock with the passphrase to ask')).toBeInTheDocument();
    expect(screen.getByLabelText('Passphrase')).toBeInTheDocument();
    expect(screen.queryByLabelText('Your question')).toBeNull();
    expect(global.fetch).not.toHaveBeenCalled();
});

test('unlocked: sends only an envelope, then queued → working → the answer rendered', async () => {
    localStorage.setItem('algos:cp', PASS);
    const env = await seal({ text: ANSWER, t: 2 }, PASS);
    wire([{ state: 'queued' }, { state: 'working' }, { state: 'done', env }]);
    await ask();
    const [url, init] = global.fetch.mock.calls[0];
    expect(url).toBe('/api/ask');
    expect(init.body).not.toContain('FAKE question');
    expect(Object.keys(JSON.parse(init.body))).toEqual(['env']);
    expect(JSON.parse(init.body).env).toMatchObject({ enc: 'aes-256-gcm', v: 1, kdf: 'pbkdf2-sha256', iter: 600000 });
    expect(screen.getByText(Q)).toBeInTheDocument();
    expect(screen.getByText(/^Sent · waiting for your Mac/)).toBeInTheDocument();
    expect(await screen.findByText(/^Working on it… \d+s$/, {}, { timeout: 5000 })).toBeInTheDocument();
    expect(await screen.findByText('bold point', {}, { timeout: 5000 })).toBeInTheDocument();
    expect(screen.getByText('bold point').tagName).toBe('B');
    expect(screen.getByText('first point').tagName).toBe('LI');
    expect(screen.getByText('Col A').tagName).toBe('TH');
    expect(screen.getByText('two').tagName).toBe('TD');
    expect(global.fetch).toHaveBeenCalledWith('/api/ask?id=0123456789abcdef', { cache: 'no-store' });
    const kept = sessionStorage.getItem('algos:ask:log');   // only envelopes kept
    expect(JSON.parse(kept)).toHaveLength(2);
    expect(kept).toContain('aes-256-gcm');
    expect(kept).not.toMatch(/FAKE|point/);
}, 20000);

test.each([
    ['refused', [{ state: 'refused' }], undefined, 'Type the passphrase again.'],
    ['429', [], { ok: false, status: 429, json: async () => ({ error: 'limit' }) }, 'Daily limit reached (80).'],
    ['503', [], { ok: false, status: 503, json: async () => ({ error: 'store' }) }, 'Could not send. Try again.'],
])('%s says so plainly', async (_, answers, postRes, line) => {
    localStorage.setItem('algos:cp', PASS);
    wire(answers, postRes);
    await ask();
    expect(await screen.findByText(line, {}, { timeout: 5000 })).toBeInTheDocument();
}, 15000);

test('New chat makes a new thread id and clears the conversation', async () => {
    localStorage.setItem('algos:cp', PASS);
    render(<AskPanel />);
    await screen.findByLabelText('Your question');
    const before = sessionStorage.getItem('algos:ask:thread');
    expect(before).toMatch(/^[0-9a-f]{16}$/);
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
    expect(sessionStorage.getItem('algos:ask:thread')).toMatch(/^[0-9a-f]{16}$/);
    expect(sessionStorage.getItem('algos:ask:thread')).not.toBe(before);
});

test('opened with the passphrase: one sealed wake goes to the Mac, then none for 20 minutes', async () => {
    localStorage.setItem('algos:cp', PASS); localStorage.removeItem('algos:ask:woke');
    wire([{ state: 'queued' }]);
    const { unmount } = render(<AskPanel />);
    await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(1));
    const [url, init] = global.fetch.mock.calls[0];
    expect(url).toBe('/api/ask');
    expect(Object.keys(JSON.parse(init.body))).toEqual(['env']);
    expect(await unwrap(JSON.parse(init.body).env, PASS)).toMatchObject({ wake: true });
    unmount(); render(<AskPanel />);
    await screen.findByLabelText('Your question');
    await new Promise((r) => { setTimeout(r, 300); });
    expect(global.fetch).toHaveBeenCalledTimes(1);
});

test('minimise: the small button shows it is working, and the panel pops back with the answer', async () => {
    localStorage.setItem('algos:cp', PASS);
    wire([{ state: 'done', env: await seal({ text: ANSWER, t: 2 }, PASS) }]);
    await ask();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Minimise' })); });
    expect(screen.getByRole('button', { name: 'Ask: working on your question' })).toBeInTheDocument();
    expect(screen.queryByLabelText('Your question')).toBeNull();
    expect(await screen.findByText('first point', {}, { timeout: 5000 })).toBeInTheDocument();
    expect(screen.getByLabelText('Your question')).toBeInTheDocument();
});

test('closed with ×: no pop back, the small button says the answer is ready', async () => {
    localStorage.setItem('algos:cp', PASS);
    wire([{ state: 'done', env: await seal({ text: ANSWER, t: 2 }, PASS) }]);
    await ask();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Close' })); });
    expect(await screen.findByRole('button', { name: 'Ask: the answer is ready' }, { timeout: 5000 })).toBeInTheDocument();
    expect(screen.queryByLabelText('Your question')).toBeNull();
});

test('refused: the passphrase is forgotten and asked for again; typing one brings the question box back', async () => {
    localStorage.setItem('algos:cp', PASS);
    wire([{ state: 'refused' }]);
    await ask();
    expect(await screen.findByLabelText('Passphrase', {}, { timeout: 5000 })).toBeInTheDocument();
    expect(localStorage.getItem('algos:cp')).toBeNull();
    expect(screen.queryByLabelText('Your question')).toBeNull();
    fireEvent.change(screen.getByLabelText('Passphrase'), { target: { value: 'another fake pass' } });
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Unlock' })); });
    expect(screen.getByLabelText('Your question')).toBeInTheDocument();
    expect(localStorage.getItem('algos:cp')).toBe('another fake pass');
});
