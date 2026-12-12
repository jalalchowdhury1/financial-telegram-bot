'use client';
/**
 * Ask (his 12 Dec 2026: "a chat on the side, like a helper agent"): a question box on every screen whose answer comes from a
 * Claude Code session on his Mac. Each question is sealed here with the passphrase (lib/askSeal.js seal); the server
 * and this tab's storage only ever hold envelopes (lib/ask.js). The words live in this tab's memory only. The open panel is #ask.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { savedPass, savePass, seal, unwrap } from '../lib/askSeal';
import { MAX_Q, blocks, pollDelay } from '../lib/ask';

const CHIPS = ['How is the economy?', 'Outlook for the next 6 months?', 'Is a recession coming?', 'Which signals are live now?', 'What changed today?', 'How scared is the market right now?', 'Is SPY above its 200-day average?', 'Which signals are close to firing?', 'How expensive are stocks right now?'];
// each a line or two, every line short enough to stay one line on a 350 px phone
const SAY = { sending: 'Sending…', queued: 'Sent · waiting for your Mac', working: 'Working on it…' };
const NOTE = {
    refused: ['The Mac could not read this.', 'Type the passphrase again.'], limit: ['Daily limit reached (80).'], send: ['Could not send. Try again.'],
    failed: ['No answer came back. Try again.'], unread: ['The answer could not be read on this device.'],
};
const LOG = 'algos:ask:log', THREAD = 'algos:ask:thread', PEND = 'algos:ask:pending';   // sessionStorage: envelopes and random ids, never words
const WOKE = 'algos:ask:woke', WAKE_MS = 20 * 60e3;   // localStorage: when this device last woke the Mac's session
const WKEY = 'algos:ask:w', W0 = 400;   // localStorage: the width he dragged the panel to
const clampW = (w) => Math.max(340, Math.min(w, 900, window.innerWidth - 80));
const plain = new Map();   // an envelope's ct → its words, this tab's memory only
const hex = () => Array.from(globalThis.crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, '0')).join('');
const keep = (k, v) => { try { sessionStorage.setItem(k, v); } catch { /* private mode: memory only */ } };

let opened = false;   // this tab opened it, so Back is the way out
const openAsk = () => { opened = true; window.location.hash = 'ask'; };
function closeAsk() {
    if (opened) { opened = false; window.history.back(); return; }
    window.history.replaceState(window.history.state, '', window.location.pathname + window.location.search);
    window.dispatchEvent(new Event('hashchange'));
}

const Inline = ({ s }) => s.split(/\*\*(.+?)\*\*/g).map((x, i) => (i % 2 ? <b key={i}>{x}</b> : x));
function Answer({ text, fit }) {
    useEffect(() => { fit?.(); }, [text, fit]);   // a table wider than the panel: the panel grows to show it whole
    return blocks(text).map((b, i) => (b.t === 'p' ? <p key={i}><Inline s={b.text} /></p>
        : b.t === 'ul' ? <ul key={i}>{b.items.map((x, j) => <li key={j}><Inline s={x} /></li>)}</ul>
            : (
                <div key={i} className="ak-tw">
                    <table>
                        <thead><tr>{b.rows[0].map((c, j) => <th key={j}><Inline s={c} /></th>)}</tr></thead>
                        <tbody>{b.rows.slice(1).map((r, k) => <tr key={k}>{r.map((c, j) => <td key={j}><Inline s={c} /></td>)}</tr>)}</tbody>
                    </table>
                </div>
            )));
}

/** One message, opened from its envelope on render. */
function Msg({ m, fit }) {
    const [text, setText] = useState(() => plain.get(m.env.ct));
    useEffect(() => {
        if (text !== undefined) return undefined;
        let live = true;
        unwrap(m.env, savedPass()).then((o) => { const s = m.who === 'me' ? o.q : o.text; plain.set(m.env.ct, s); if (live) setText(s); }).catch(() => live && setText(null));
        return () => { live = false; };
    }, [m, text]);
    return (
        <div className={`ak-msg ak-${m.who}`}>
            {text === undefined ? <p className="ak-dim">…</p> : text === null ? <p className="ak-dim">Not readable on this device</p> : m.who === 'me' ? <p>{text}</p> : <Answer text={text} fit={fit} />}
        </div>
    );
}

export default function AskPanel() {
    const [open, setOpen] = useState(false), [pass, setPass] = useState(false);
    const [log, setLog] = useState([]), [thread, setThread] = useState(null);
    const [pending, setPending] = useState(null), [note, setNote] = useState(null), [q, setQ] = useState('');
    const [unread, setUnread] = useState(false), [slot, setSlot] = useState();   // slot: the full stop after "Markets" in the top bar (app/v2/page.js)
    const [w, setW] = useState(W0);
    const cur = useRef(null), boxRef = useRef(null), endRef = useRef(null), isOpen = useRef(false), pop = useRef(false);
    cur.current = pending?.id; isOpen.current = open;

    useEffect(() => {
        const read = () => setOpen(window.location.hash === '#ask');
        const hasPass = () => setPass(!!savedPass());
        read(); hasPass();
        try { const saved = +localStorage.getItem(WKEY); if (saved) setW(clampW(saved)); } catch { /* private mode */ }
        setSlot(document.getElementById('ak-slot'));
        try { setLog(JSON.parse(sessionStorage.getItem(LOG)) || []); } catch { /* none yet */ }
        let t = null;
        try { t = sessionStorage.getItem(THREAD); } catch { /* private mode */ }
        if (!t) { t = hex(); keep(THREAD, t); }
        setThread(t);
        try { const p = JSON.parse(sessionStorage.getItem(PEND)); if (p?.id) setPending(p); } catch { /* none out */ }   // a reload keeps waiting for the answer
        const slash = (e) => { if (e.key === '/' && !e.metaKey && !e.ctrlKey && !/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && window.location.hash !== '#ask') { e.preventDefault(); openAsk(); } };
        const seen = () => { if (!document.hidden) document.title = document.title.replace(/^● /, ''); };
        document.addEventListener('keydown', slash); document.addEventListener('visibilitychange', seen);
        window.addEventListener('hashchange', read); window.addEventListener('algos:cp', hasPass); window.addEventListener('storage', hasPass);
        return () => { document.removeEventListener('keydown', slash); document.removeEventListener('visibilitychange', seen); window.removeEventListener('hashchange', read); window.removeEventListener('algos:cp', hasPass); window.removeEventListener('storage', hasPass); };
    }, []);
    useEffect(() => { keep(PEND, pending?.id ? JSON.stringify({ id: pending.id, at: pending.at, state: 'queued' }) : ''); }, [pending?.id, pending?.at]);
    // opened with the passphrase: a sealed "wake" starts the Mac's session now, so the first question finds it ready (once per 20 min)
    useEffect(() => {
        if (!open || !pass) return;
        setUnread(false); pop.current = false;
        try { if (Date.now() - (+localStorage.getItem(WOKE) || 0) < WAKE_MS) return; localStorage.setItem(WOKE, String(Date.now())); } catch { return; }
        seal({ wake: true, t: Date.now() }, savedPass()).then((env) => fetch('/api/ask', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ env }) })).catch(() => {});
    }, [open, pass]);
    useEffect(() => {
        if (!open) return undefined;
        boxRef.current?.focus?.({ preventScroll: true });
        const k = (e) => { if (e.key === 'Escape') closeAsk(); };
        document.addEventListener('keydown', k);
        return () => document.removeEventListener('keydown', k);
    }, [open, pass]);
    useEffect(() => { endRef.current?.scrollIntoView?.({ block: 'end' }); }, [log, pending, note, open]);

    // on a wide screen the page moves over to make room (it always keeps 1100 px); on a narrower one the panel lies over it
    useEffect(() => {
        const el = document.documentElement;
        const set = () => el.style.setProperty('--ak-push', `${open && window.innerWidth > 640 ? Math.min(w, Math.max(0, window.innerWidth - 1100)) : 0}px`);
        set(); window.addEventListener('resize', set);
        return () => { window.removeEventListener('resize', set); el.style.setProperty('--ak-push', '0px'); };
    }, [open, w]);
    const fit = useCallback(() => {
        const p = boxRef.current; let over = 0;
        if (!p || window.innerWidth <= 640) return;
        p.querySelectorAll('.ak-tw').forEach((t) => { over = Math.max(over, t.scrollWidth - t.clientWidth); });
        if (over > 0) setW((x) => clampW(x + over + 2));
    }, []);
    const drag = (e) => {
        e.preventDefault();
        const el = document.documentElement; let last = w;
        el.classList.add('ak-drag');
        const mv = (ev) => { last = clampW(window.innerWidth - ev.clientX); setW(last); };
        const up = () => { window.removeEventListener('pointermove', mv); window.removeEventListener('pointerup', up); el.classList.remove('ak-drag'); try { localStorage.setItem(WKEY, String(last)); } catch { /* private mode */ } };
        window.addEventListener('pointermove', mv); window.addEventListener('pointerup', up);
    };
    const resetW = () => { setW(W0); try { localStorage.removeItem(WKEY); } catch { /* private mode */ } };

    const add = (m) => setLog((l) => { const n = [...l, m]; keep(LOG, JSON.stringify(n)); return n; });
    // the answer (or a failure) is in: minimised → the panel pops back; closed with × → the button lights; another tab → a dot in its title
    const landed = () => {
        if (document.hidden && !document.title.startsWith('● ')) document.title = `● ${document.title}`;
        if (isOpen.current) return;
        if (pop.current) { pop.current = false; openAsk(); } else setUnread(true);
    };
    const finish = (n) => { setPending(null); setNote(n); landed(); };
    const minimise = () => { pop.current = true; closeAsk(); };

    // the answer: every 2 s for a minute, then every 5 s, given up at 6 min; only while a question is out
    useEffect(() => {
        if (!pending?.id) return undefined;
        const wait = pollDelay(Date.now() - pending.at), id = pending.id;
        if (wait === null) { finish(NOTE.failed); return undefined; }
        const t = setTimeout(async () => {
            let r = null;
            try { const res = await fetch(`/api/ask?id=${id}`, { cache: 'no-store' }); if (res.ok) r = await res.json(); } catch { /* look again */ }
            if (cur.current !== id) return;
            if (r?.state === 'done') {
                try { const o = await unwrap(r.env, savedPass()); plain.set(r.env.ct, o.text); add({ who: 'mac', env: r.env }); setPending(null); landed(); } catch { finish(NOTE.unread); }
            } else if (r?.state === 'refused') { savePass(null); setPass(false); finish(NOTE.refused); }   // nothing here can check a passphrase: a refusal asks for it again
            else if (r?.state === 'failed') finish(NOTE.failed);
            else setPending((p) => (p?.id === id ? { ...p, state: r?.state === 'working' ? 'working' : p.state, n: (p.n || 0) + 1 } : p));
        }, wait);
        return () => clearTimeout(t);
    }, [pending]);

    const send = async (text) => {
        const words = text.trim().slice(0, MAX_Q), p = savedPass();
        if (!words || !p || pending) return;
        setNote(null); setPending({ state: 'sending' });
        const env = await seal({ q: words, t: Date.now(), thread }, p);
        plain.set(env.ct, words); add({ who: 'me', env }); setQ('');
        let res = null;
        try { res = await fetch('/api/ask', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ env }) }); } catch { /* below */ }
        if (res?.ok) setPending({ id: (await res.json()).id, at: Date.now(), state: 'queued' });
        else finish(res?.status === 429 ? NOTE.limit : NOTE.send);
        try { localStorage.setItem(WOKE, String(Date.now())); } catch { /* private mode */ }
    };
    const newChat = () => { const t = hex(); keep(THREAD, t); keep(LOG, '[]'); setThread(t); setLog([]); setPending(null); setNote(null); setQ(''); };
    const unlock = (p) => { if (!p) return; savePass(p); setNote(null); setPass(true); };

    if (!open) {
        if (slot === undefined) return null;
        const dot = <button type="button" className={`ak-fab${pending ? ' is-busy' : unread ? ' is-new' : ''}`} onClick={openAsk} aria-label={pending ? 'Ask: working on your question' : unread ? 'Ask: the answer is ready' : 'Ask a question'} />;
        return slot ? createPortal(dot, slot) : dot;
    }
    const secs = pending?.at ? Math.round((Date.now() - pending.at) / 1000) : 0;
    return (
        <aside className="ak-panel" role="dialog" aria-label="Ask" ref={boxRef} tabIndex={-1} style={{ '--ak-w': `${w}px` }}>
            <div className="ak-grip" role="separator" aria-orientation="vertical" aria-label="Drag to resize" title="Drag to resize · double-click to reset" onPointerDown={drag} onDoubleClick={resetW} />
            <div className="ak-head">
                <b>Ask</b>
                <span className="ak-sub">Claude on your Mac</span>
                {pass && <button type="button" className="ak-new" onClick={newChat}>New chat</button>}
                <button type="button" className="v2-aa-close sheet-x" onClick={minimise} aria-label="Minimise" title="Minimise: it pops back with the answer">–</button>
                <button type="button" className="v2-aa-close sheet-x" onClick={closeAsk} aria-label="Close">×</button>
            </div>
            {!pass ? (
                <div className="ak-locked">
                    <p className="ak-one">Unlock with the passphrase to ask</p>
                    {note && <div className="ak-status is-note" role="status">{note.map((x) => <p key={x}>{x}</p>)}</div>}
                    <form className="ak-unlock" onSubmit={(e) => { e.preventDefault(); unlock(e.currentTarget.elements.p.value.trim()); }}>
                        <input name="p" type="password" placeholder="Passphrase" aria-label="Passphrase" autoComplete="off" />
                        <button type="submit">Unlock</button>
                    </form>
                </div>
            ) : (
                <>
                    <div className="ak-log">
                        {!log.length && <p className="ak-dim ak-one">Ask anything about the algos</p>}
                        {log.map((m) => <Msg key={m.env.ct} m={m} fit={fit} />)}
                        {(pending || note) && <div className={`ak-status${note ? ' is-note' : ''}`} role="status">{(note || [SAY[pending.state] + (secs ? ` ${secs}s` : ''), 'Minimise (–) · it pops back with the answer']).map((x) => <p key={x}>{x}</p>)}</div>}
                        <i ref={endRef} />
                    </div>
                    <div className="ak-chips">
                        {CHIPS.map((c) => <button key={c} type="button" onClick={() => setQ(c)}>{c}</button>)}
                    </div>
                    <form className="ak-form" onSubmit={(e) => { e.preventDefault(); send(q); }}>
                        <textarea value={q} maxLength={MAX_Q} rows={2} placeholder="Ask a question" aria-label="Your question" onChange={(e) => setQ(e.target.value)}
                            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(q); } }} />
                        <button type="submit" disabled={!!pending || !q.trim()}>Send</button>
                    </form>
                </>
            )}
        </aside>
    );
}
