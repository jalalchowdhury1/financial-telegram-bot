/**
 * Ask (components/Ask.js): seals a question with the passphrase in this browser (AES-256-GCM, PBKDF2-SHA256) and opens the
 * sealed answer. The passphrase is typed once per device and kept in this browser; the server only ever relays envelopes.
 */
const KEY = 'algos:cp';
export const isEnvelope = (raw) => !!(raw && typeof raw === 'object' && raw.enc === 'aes-256-gcm' && typeof raw.ct === 'string' && typeof raw.iv === 'string' && typeof raw.salt === 'string');
export const savedPass = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
export const savePass = (p) => { try { if (p) localStorage.setItem(KEY, p); else localStorage.removeItem(KEY); } catch { /* private mode */ } };

const b64 = (s) => Uint8Array.from(atob(String(s).replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

const b64of = (u) => btoa(Array.from(u, (c) => String.fromCharCode(c)).join(''));

/** The reverse of unwrap, for Ask (components/Ask.js): seals obj with the passphrase in this browser; only the envelope leaves it. */
export async function seal(obj, pass, iter = 600000) {
    const S = globalThis.crypto.subtle, salt = globalThis.crypto.getRandomValues(new Uint8Array(16)), iv = globalThis.crypto.getRandomValues(new Uint8Array(12));
    const km = await S.importKey('raw', new TextEncoder().encode(pass), 'PBKDF2', false, ['deriveKey']);
    const key = await S.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt, iterations: iter }, km, { name: 'AES-GCM', length: 256 }, false, ['encrypt']);
    const ct = new Uint8Array(await S.encrypt({ name: 'AES-GCM', iv }, key, new TextEncoder().encode(JSON.stringify(obj))));
    return { enc: 'aes-256-gcm', v: 1, kdf: 'pbkdf2-sha256', iter, salt: b64of(salt), iv: b64of(iv), ct: b64of(ct) };
}

/** Promise<feed>; rejects with Error('wrong passphrase') when the key does not open it. */
export async function unwrap(raw, pass) {
    const S = globalThis.crypto.subtle, iter = Number(raw.iter);
    if (!(iter >= 100000 && iter <= 5000000)) throw new Error('not read');
    const salt = b64(raw.salt), iv = b64(raw.iv), ct = b64(raw.ct); // a broken envelope is "not read", never "wrong passphrase"
    const km = await S.importKey('raw', new TextEncoder().encode(pass), 'PBKDF2', false, ['deriveKey']);
    const key = await S.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt, iterations: iter }, km, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
    let buf;
    try { buf = await S.decrypt({ name: 'AES-GCM', iv }, key, ct); } catch { throw new Error('wrong passphrase'); }
    return JSON.parse(new TextDecoder().decode(buf));
}
