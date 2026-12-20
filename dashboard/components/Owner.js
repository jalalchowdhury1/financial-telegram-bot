'use client';
/**
 * A faint "i" (his 19 Dec 2026): who owns this site, by name only, and a box where a visitor leaves their email (POST /api/contact).
 * The owner's address is never on the page. Inline styles: the same file serves Algos and the finance dashboard. It sits at the end of the footer's one row, never on a line of its own.
 */
import { useState } from 'react';

const SAY = { ok: 'Sent. The owner decides whether to reply.', bad: 'Check the address.', many: 'Too many today. Try tomorrow.', down: 'Not sent. Try again.' };
const dim = 'rgba(160,160,170,.75)', box = { font: 'inherit', fontSize: 12.5, padding: '5px 9px', borderRadius: 8, border: '1px solid rgba(160,160,170,.25)', background: 'transparent', color: 'inherit', whiteSpace: 'nowrap' };

export default function Owner() {
    const [open, setOpen] = useState(false), [st, setSt] = useState(null);
    const send = async (e) => {
        e.preventDefault(); setSt('wait');
        const el = e.target.elements;
        try {
            const r = await fetch('/api/contact', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ email: el.email.value.trim(), trap: el.company.value }) });
            setSt(r.ok ? 'ok' : r.status === 400 ? 'bad' : r.status === 429 ? 'many' : 'down');
        } catch { setSt('down'); }
    };
    return (
        <div className="own" style={{ display: 'flex', flex: 'none', alignItems: 'center', gap: 10, fontSize: 12.5, color: dim, whiteSpace: 'nowrap' }}>
            <button type="button" aria-label="Who owns this site" aria-expanded={open} onClick={() => setOpen(!open)}
                style={{ flex: 'none', width: 18, height: 18, padding: 0, borderRadius: 999, border: `1px solid ${dim}`, background: 'transparent', color: dim, font: 'italic 600 11px Georgia, serif', cursor: 'pointer', opacity: open ? 1 : .45 }}>i</button>
            {open && (st === 'ok' ? <span>{SAY.ok}</span> : (
                <>
                    <span>Private dashboard · J. Chowdhury</span>
                    <form onSubmit={send} style={{ display: 'flex', gap: 6, flex: 'none' }}>
                        <input name="email" type="email" required maxLength={120} placeholder="Your email" aria-label="Your email" style={{ ...box, width: 170 }} />
                        <input name="company" tabIndex={-1} autoComplete="off" aria-hidden="true" style={{ position: 'absolute', left: -9999, width: 1 }} />
                        <button type="submit" disabled={st === 'wait'} style={{ ...box, cursor: 'pointer' }}>Request contact</button>
                    </form>
                    {SAY[st] && <span>{SAY[st]}</span>}
                </>
            ))}
        </div>
    );
}
