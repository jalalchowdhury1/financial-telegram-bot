/**
 * The owner card's "Request contact" (his 19 Dec 2026): a visitor leaves an email, the owner's address is never on a page.
 * Each request is kept in KV (list contact:requests, newest first) and, once RESEND_API_KEY + OWNER_EMAIL are set, mailed to the owner.
 * Returns the HTTP status: 200 kept · 400 not an email · 429 too many today · 503 neither kept nor mailed.
 */
import { kvCall } from './kv';

// No control or invisible characters (NUL, bidi overrides, zero-width): they spoof how an address reads in the owner's mail.
export const okEmail = (e) => typeof e === 'string' && e.length <= 120 && !/[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2066-\u2069]/.test(e)
    && /^[^\s@<>"',;]+@[^\s@<>"',;]+\.[a-z0-9-]{2,}$/i.test(e);
const PER_IP = 3, PER_DAY = 40;   // a day: a public box that mails someone must not become a spam tap
// The TTL is set on every hit: one lost EXPIRE must not leave a key that lives forever.
const count = async (key) => {
    const d = await kvCall(`/incr/${encodeURIComponent(key)}`);
    if (d) await kvCall(`/expire/${encodeURIComponent(key)}/90000`);
    return d ? d.result : null;
};
/** One visitor = one IPv4 address or one IPv6 /64 (a single line holds 2^64 addresses). */
export const ipKey = (ip) => (String(ip).includes(':') ? String(ip).split(':').slice(0, 4).join(':') : String(ip));

export async function contact({ email, trap, ip, site, now = new Date() }) {
    if (trap) return 200;                                  // a bot filled the hidden box: looks sent, nothing kept
    if (!okEmail(email)) return 400;
    const day = now.toISOString().slice(0, 10);
    // The visitor's own count first: a refused request must not use up the day's shared 40 (red team 19 Dec: one IP
    // sending 40 posts shut the box for everyone until midnight UTC).
    const mine = await count(`contact:ip:${day}:${ipKey(ip)}`);
    if (mine === null) return 503;
    if (mine > PER_IP) return 429;
    const all = await count(`contact:n:${day}`);
    if (all === null) return 503;
    if (all > PER_DAY) return 429;
    const at = now.toISOString();
    const kept = !!await kvCall('/lpush/contact%3Arequests', { method: 'POST', body: JSON.stringify({ email, site, at }) });
    if (kept) await kvCall('/ltrim/contact%3Arequests/0/999');   // the list never grows without end
    const key = process.env.RESEND_API_KEY, to = process.env.OWNER_EMAIL;
    let sent = false;
    if (key && to) {
        try {
            const r = await fetch('https://api.resend.com/emails', {
                method: 'POST', headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' }, signal: AbortSignal.timeout(5000),
                body: JSON.stringify({ from: 'Contact request <onboarding@resend.dev>', to: [to], reply_to: email, subject: `Contact request · ${site}`, text: `${email} asked who owns ${site} and left this address.\n${at}` }),
            });
            sent = r.ok;
            if (!r.ok) console.warn(`[contact] mail not sent: Resend HTTP ${r.status}`);   // no address in the log
        } catch { /* kept in KV all the same */ }
    }
    return kept || sent ? 200 : 503;
}
