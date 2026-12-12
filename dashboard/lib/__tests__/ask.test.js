/** @jest-environment node */
import { webcrypto } from 'node:crypto';
import { seal, unwrap, isEnvelope } from '../askSeal';
import { cleanEnv, blocks, pollDelay } from '../ask';

if (!globalThis.crypto?.subtle) Object.defineProperty(globalThis, 'crypto', { value: webcrypto, configurable: true });
const PASS = 'fake test pass';   // FAKE

test('seal makes the agreed envelope and unwrap opens it; the wrong passphrase does not', async () => {
    const env = await seal({ q: 'FAKE question', t: 1, thread: 'FAKE' }, PASS);
    expect(Object.keys(env).sort()).toEqual(['ct', 'enc', 'iter', 'iv', 'kdf', 'salt', 'v']);
    expect(env).toMatchObject({ enc: 'aes-256-gcm', v: 1, kdf: 'pbkdf2-sha256', iter: 600000 });
    expect(Buffer.from(env.salt, 'base64')).toHaveLength(16);
    expect(Buffer.from(env.iv, 'base64')).toHaveLength(12);
    expect(isEnvelope(env)).toBe(true);
    expect(JSON.stringify(env)).not.toContain('FAKE question');
    await expect(unwrap(env, PASS)).resolves.toEqual({ q: 'FAKE question', t: 1, thread: 'FAKE' });
    await expect(unwrap(env, 'not it')).rejects.toThrow('wrong passphrase');
});

test('cleanEnv keeps only a well-formed envelope, and only its own fields', async () => {
    const env = await seal({ q: 'FAKE' }, PASS);
    expect(cleanEnv({ ...env, q: 'FAKE plain' })).toEqual(env);
    expect(cleanEnv({ ...env, iter: 100000 })).toBeNull();
    expect(cleanEnv({ ...env, v: 2 })).toBeNull();
    expect(cleanEnv({ ...env, ct: 'A'.repeat(8004) })).toBeNull();
    expect(cleanEnv({ ...env, iv: 'not base64!' })).toBeNull();
    expect(cleanEnv(null)).toBeNull();
});

test('blocks: paragraphs, bullets and a pipe table', () => {
    expect(blocks('One line\nsame para\n\n- a\n- **b**\n\n| X | Y |\n|---|---|\n| 1 | 2 |')).toEqual([
        { t: 'p', text: 'One line same para' }, { t: 'ul', items: ['a', '**b**'] }, { t: 'table', rows: [['X', 'Y'], ['1', '2']] },
    ]);
});

test('polls every 2 s for a minute, then 5 s, gives up at 6 min', () => {
    expect([pollDelay(0), pollDelay(59e3), pollDelay(61e3), pollDelay(359e3), pollDelay(361e3)]).toEqual([2000, 2000, 5000, 5000, null]);
});
