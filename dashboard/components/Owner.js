'use client';
/**
 * A faint "i" (his 19 Dec 2026): who owns this site, by name only, and a box where a visitor leaves their email (POST /api/contact).
 * The owner's address is never on the page. Inline styles: the same file serves Algos and the finance dashboard. It sits at the end of the footer's one row, never on a line of its own.
 */
import { useState, useRef, useEffect } from 'react';
import { createPortal } from 'react-dom';

const SAY = { ok: 'Received. The owner decides whether to reply.', bad: 'Check the address.', many: 'Too many today. Try tomorrow.', down: 'Not sent. Try again.' };
const dim = 'rgba(160,160,170,.75)', box = { font: 'inherit', fontSize: 12.5, padding: '5px 9px', borderRadius: 8, border: '1px solid rgba(160,160,170,.25)', background: 'transparent', color: 'inherit', whiteSpace: 'nowrap' };

const card = { position: 'fixed', right: 16, bottom: 72, zIndex: 60, width: 'min(300px, calc(100vw - 32px))', boxSizing: 'border-box', display: 'flex', flexDirection: 'column', gap: 8, padding: '12px 14px', borderRadius: 12, border: '1px solid rgba(160,160,170,.25)', background: 'var(--bg-secondary, #111827)', boxShadow: '0 8px 30px rgba(0,0,0,.45)', whiteSpace: 'nowrap', textAlign: 'left', fontSize: 12.5, color: dim };

export default function Owner({ who = 'Private dashboard · J. Chowdhury' }) {
    const [open, setOpen] = useState(false), [st, setSt] = useState(null), root = useRef(null), pop = useRef(null);
    // Open, the card floats above the page's bottom-right corner (clear of the round menu button): inside the footer's
    // sideways-scrolling row it was cut off, and off-screen on a phone (red team 19 Dec). Escape or a tap outside closes it.
    // It is drawn on the page, not in the row (29 Dec): the row's fade at its right edge (a mask) hid the whole card.
    useEffect(() => {
        if (!open) return undefined;
        pop.current?.querySelector('input[name=email]')?.focus({ preventScroll: true });
        const key = (e) => { if (e.key === 'Escape') setOpen(false); };
        const out = (e) => { if (!root.current?.contains(e.target) && !pop.current?.contains(e.target)) setOpen(false); };
        document.addEventListener('keydown', key); document.addEventListener('pointerdown', out);
        return () => { document.removeEventListener('keydown', key); document.removeEventListener('pointerdown', out); };
    }, [open]);
    const send = async (e) => {
        e.preventDefault(); setSt('wait');
        const el = e.target.elements;
        try {
            const r = await fetch('/api/contact', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ email: el.email.value.trim(), trap: el.hp_note.value }) });
            setSt(r.ok ? 'ok' : r.status === 400 ? 'bad' : r.status === 429 ? 'many' : 'down');
        } catch { setSt('down'); }
    };
    return (
        <div className="own" ref={root} style={{ display: 'flex', flex: 'none', alignItems: 'center', gap: 10, fontSize: 12.5, color: dim, whiteSpace: 'nowrap' }}>
            <button type="button" aria-label="Who owns this site" aria-expanded={open} onClick={() => setOpen(!open)}
                style={{ flex: 'none', width: 18, height: 18, padding: 0, borderRadius: 999, border: `1px solid ${dim}`, background: 'transparent', color: dim, font: 'italic 600 11px Georgia, serif', cursor: 'pointer', opacity: open ? 1 : .45 }}>i</button>
            {open && createPortal(<div ref={pop} style={card}>{st === 'ok' ? <span role="status">{SAY.ok}</span> : (
                <>
                    <span>{who}</span>
                    <form onSubmit={send} style={{ display: 'flex', gap: 6 }}>
                        <input name="email" type="email" required maxLength={120} placeholder="Your email" aria-label="Your email" style={{ ...box, flex: '1 1 0', minWidth: 0 }} />
                        <input name="hp_note" tabIndex={-1} autoComplete="off" aria-hidden="true" style={{ display: 'none' }} />
                        <button type="submit" disabled={st === 'wait'} style={{ ...box, cursor: 'pointer' }}>Request contact</button>
                    </form>
                    {SAY[st] && <span role="status">{SAY[st]}</span>}
                </>
            )}</div>, root.current.closest('.v2') || document.body)}
        </div>
    );
}
