/**
 * The owner card's "Request contact" (his 19 Dec 2026): a visitor leaves an email, the owner's address is never on a page.
 * Each request is kept in KV (list contact:requests, newest first) and, once RESEND_API_KEY + OWNER_EMAIL are set, mailed to the owner.
 * Returns the HTTP status: 200 kept · 400 not an email · 429 too many today · 503 neither kept nor mailed.
 */
import { kvCall } from './kv';

export const okEmail = (e) => typeof e === 'string' && e.length <= 120 && /^[^\s@<>"',;]+@[^\s@<>"',;]+\.[a-z]{2,}$/i.test(e);
const PER_IP = 3, PER_DAY = 40;   // a day: a public box that mails someone must not become a spam tap
const count = async (key) => {
    const d = await kvCall(`/incr/${encodeURIComponent(key)}`);
    if (d?.result === 1) await kvCall(`/expire/${encodeURIComponent(key)}/90000`);
    return d ? d.result : null;
};

export async function contact({ email, trap, ip, site, now = new Date() }) {
    if (trap) return 200;                                  // a bot filled the hidden box: looks sent, nothing kept
    if (!okEmail(email)) return 400;
    const day = now.toISOString().slice(0, 10);
    const all = await count(`contact:n:${day}`), mine = await count(`contact:ip:${day}:${ip}`);
    if (all === null || mine === null) return 503;
    if (all > PER_DAY || mine > PER_IP) return 429;
    const at = now.toISOString();
    const kept = !!await kvCall('/lpush/contact%3Arequests', { method: 'POST', body: JSON.stringify({ email, site, at }) });
    const key = process.env.RESEND_API_KEY, to = process.env.OWNER_EMAIL;
    let sent = false;
    if (key && to) {
        try {
            const r = await fetch('https://api.resend.com/emails', {
                method: 'POST', headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' }, signal: AbortSignal.timeout(5000),
                body: JSON.stringify({ from: 'Contact request <onboarding@resend.dev>', to: [to], reply_to: email, subject: `Contact request · ${site}`, text: `${email} asked who owns ${site} and left this address.\n${at}` }),
            });
            sent = r.ok;
        } catch { /* kept in KV all the same */ }
    }
    return kept || sent ? 200 : 503;
}
