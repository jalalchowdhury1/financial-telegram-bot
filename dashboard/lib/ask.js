/**
 * Ask (components/Ask.js, app/api/ask/route.js): his question goes to a Claude Code session on his Mac, sealed with the
 * passphrase in the browser. The server checks the envelope's shape and keeps it; it never sees a word of it.
 */
export const LIMIT = 80;          // questions a day (UTC), all devices together
export const ITER = 600000;
export const MAX_CT = 8000;       // base64 chars
export const MAX_Q = 2000;        // chars

const B64 = /^[A-Za-z0-9+/]+={0,2}$/;
/** The envelope, rebuilt from its own fields only (anything else he sent is dropped), or null when its shape is wrong. */
export function cleanEnv(e) {
    if (!e || typeof e !== 'object' || e.enc !== 'aes-256-gcm' || e.v !== 1 || e.kdf !== 'pbkdf2-sha256' || e.iter !== ITER) return null;
    const { salt, iv, ct } = e;
    if (![salt, iv, ct].every((s) => typeof s === 'string' && B64.test(s)) || salt.length !== 24 || iv.length !== 16 || ct.length > MAX_CT) return null;
    return { enc: e.enc, v: 1, kdf: e.kdf, iter: ITER, salt, iv, ct };
}

/** ms to the next look for the answer, or null once it is time to give up. */
export const pollDelay = (ms) => (ms < 60e3 ? 2000 : ms < 360e3 ? 5000 : null);

/** An answer's light markdown as blocks: paragraphs, "- " bullets, pipe tables. **bold** is left to the renderer. */
export function blocks(text) {
    const out = [];
    for (const raw of String(text).split('\n')) {
        const line = raw.trim(), last = out[out.length - 1];
        if (!line) { out.push(null); continue; }
        if (line.startsWith('- ')) { if (last?.t === 'ul') last.items.push(line.slice(2)); else out.push({ t: 'ul', items: [line.slice(2)] }); continue; }
        if (line.startsWith('|')) {
            if (/^\|[\s:|-]+\|?$/.test(line)) continue;   // the |---| line under a header
            const cells = line.replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
            if (last?.t === 'table') last.rows.push(cells); else out.push({ t: 'table', rows: [cells] });
            continue;
        }
        if (last?.t === 'p') last.text += ` ${line}`; else out.push({ t: 'p', text: line });
    }
    return out.filter(Boolean);
}
