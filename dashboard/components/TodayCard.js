'use client';
/**
 * Today: one slim card under the /v2 top line that answers "do I need to do anything today?". A verdict, five
 * one-line cells (each taps to a plain-words sheet) and four links out. It reports; it never advises.
 *
 * It reads the Signals card's split and Centred states plus one small relay, /api/own: what Main held at the last close,
 * its nearest top dip / hot rule, the morning alarms and the race. Main comes ONLY from own.json, never the FrontRunner sheet (a
 * different algo: on 28 Nov the sheet said cash while Main held bonds 50 / cash 50). "Nothing to do" only when every source was read.
 */
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import useSheetLock, { useSheetFocus } from './useSheetLock';
import { getJson } from '../lib/loadJson';
import { publicOwn, alarmsNow } from '../lib/own';
import { ownStale } from '../lib/servedFreshness';
import { jumpToCard } from './WhatMoved';
import { SplitChart } from './SplitHistory';
import { day as dayYear } from './SignalStudy';
import { day, KIND, NearCharts, HoldsCharts, SplitZone, AlarmCharts, RaceCharts } from './TodayCharts';

export const TODAY_LINKS = [
    ['NUTS', 'https://nuts-sooty.vercel.app'],
    ['Radar', 'https://nuts-radar.vercel.app'],
    ['Night Shift', 'https://nightshift-jalal.vercel.app'],
    ['Wayback', 'https://wayback-backtester.vercel.app'],
];
const pts = (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)}`;
/** Main's holding as the cell says it: one kind = its label; more = "Bonds 50 · Cash 50", top 3 then "+N"; null = not read. */
export const holdsText = (h) => (!h ? null : h.length === 1 ? KIND[h[0].kind]
    : h.slice(0, 3).map((x) => `${KIND[x.kind]} ${x.pct}`).join(' · ') + (h.length > 3 ? ` +${h.length - 3}` : ''));

/** The own feed as the card reads it: undefined = loading, null = unread (missing, broken, v != 1 or over 30 h old). */
export const ownRead = (own, now = Date.now()) => (own === undefined ? undefined : own && !ownStale(own, now) ? own : null);

/**
 * The verdict: the things that want a look (amber), most important first, then what could not be read (grey).
 * sig = the Signals card's states ({ split, centred }; undefined = loading, null = unread).
 * -> null while loading with nothing to say yet, else { quiet, parts: [{ text, tone, cell }] }.
 */
export function todayVerdict(sig, own) {
    const s = sig || {}, look = [], unread = [];
    const loading = sig === undefined || own === undefined || (!!sig && (s.split === undefined || s.centred === undefined));
    if (s.split?.flag) look.push({ text: 'Split not confirmed', cell: 'split' });
    else if (s.split?.out) look.push({ text: `Split ${s.split.main} / ${100 - s.split.main}`, cell: 'split' });
    (own?.alarms || []).filter((a) => a.state === 'tripped').forEach((a) => look.push({ text: a.name, cell: 'alarms' }));
    if (own?.near?.gap === 0) look.push({ text: own.near.side === 'dip' ? 'Dip day' : 'Hot day', cell: 'near' });
    if (s.centred?.off > 0) look.push({ text: `${s.centred.off} off centre`, cell: 'centred' });
    if (s.split?.totalsOld) look.push({ text: 'Split totals old', cell: 'split' });
    if (own === null) unread.push({ text: 'Own feed unread', cell: 'alarms' });
    const n = own ? own.alarms.filter((a) => a.state === 'unread').length : 0;
    if (n) unread.push({ text: `${n} alarm${n > 1 ? 's' : ''} unread`, cell: 'alarms' });
    if (own && !own.holds) unread.push({ text: 'Holds unread', cell: 'holds' });
    if (own && !own.near) unread.push({ text: 'Dip/hot unread', cell: 'near' });
    if (own && !own.race) unread.push({ text: 'Race unread', cell: 'race' });
    if (sig === null || s.split === null) unread.push({ text: 'Split unread', cell: 'split' });
    if (sig === null || s.centred === null) unread.push({ text: 'Centred unread', cell: 'centred' });
    if (loading && !look.length && !unread.length) return null;
    const parts = [...look.map((p) => ({ ...p, tone: 'warn' })), ...unread.map((p) => ({ ...p, tone: 'unread' }))];
    return { quiet: !parts.length, parts };
}

/** Main's nearest top dip / hot rule (NOT its closest change: other rules can flip first) as its sheet says it, before the close date: "11.1 pts · hot side", "on · dip side" at 0; null = not read. */
const gapText = (n) => (n.gap === 0 ? 'on' : `${n.gap.toFixed(1)} pts`);
export const nearText = (n) => (n ? `${gapText(n)} · ${n.side} side` : null);
/** The close own.near was read at, "Dec 23": asof, unless its own chart reads another gap there (the price pack can be a close ahead of asof): then null, no date. */
export const nearDay = ({ near, asof, charts }) => {
    const c = charts?.near, i = c ? c.gap.length - 1 : 0;
    return c && !(c.side[i] === near.side[0] && Math.abs(c.gap[i] - near.gap) < 0.11) ? null : day(asof); // 0.11: the two are rounded apart
};

function Sheet({ title, head, onClose, children }) {
    const sheetRef = useRef(null), backRef = useRef(null);
    useSheetLock(true);
    useSheetFocus(true, sheetRef);
    useEffect(() => {
        const k = (e) => { if (e.key === 'Escape') onClose(); };
        document.addEventListener('keydown', k);
        return () => document.removeEventListener('keydown', k);
    }, [onClose]);
    if (typeof document === 'undefined') return null;
    return createPortal(
        <div ref={backRef} className="v2-aa-back" role="dialog" aria-modal="true" aria-labelledby="v2-tc-title"
            onClick={(e) => { if (e.target === backRef.current) onClose(); }}>
            <div className="v2-aa v2-tc-sheet" ref={sheetRef} data-sheet-scroll="">
                <div className="v2-aa-head">
                    <div className="v2-aa-title"><h2 id="v2-tc-title">{title}</h2><p>{head}</p></div>
                    <button type="button" className="v2-aa-close sheet-x" onClick={onClose} aria-label="Close">×</button>
                </div>
                {children}
            </div>
        </div>,
        document.querySelector('.v2') || document.body,
    );
}

const Say = ({ lines }) => lines.filter(Boolean).map((l, i) => <p key={i} className="v2-aa-foot">{l}</p>);
const Nuts = ({ say }) => <p className="v2-aa-foot">{say} <a href={TODAY_LINKS[0][1]} target="_blank" rel="noopener noreferrer">NUTS</a>.</p>;

export default function TodayCard({ sig, tick, bust }) {
    const [raw, setRaw] = useState(undefined);
    useEffect(() => { getJson('/api/own', { bust }).then((j) => setRaw((had) => publicOwn(j) || (had ?? null))); }, [tick]); // eslint-disable-line react-hooks/exhaustive-deps -- a failed refresh keeps what it had; the refresh button busts the edge copy
    const [, setMinute] = useState(0);
    useEffect(() => { const t = setInterval(() => setMinute(Date.now()), 60e3); return () => clearInterval(t); }, []); // the 30 h unread mark goes on by itself
    const own = ownRead(raw);
    const [open, setOpen] = useState(null);
    const cardRef = useRef(null), shut = useRef(null);
    const close = () => { shut.current = open; setOpen(null); };
    useEffect(() => { // the sheet gives focus back to its opener; a verdict part gone meanwhile leaves it nowhere, so the cell takes it
        if (open || !shut.current || (document.activeElement && document.activeElement !== document.body)) return;
        cardRef.current?.querySelector(`.v2-tc-cell.is-${shut.current}`)?.focus();
    }, [open]);
    const v = todayVerdict(sig, own);
    const s = sig || {}, near = own?.near, nearAt = near ? nearDay(own) : null, held = holdsText(own?.holds);
    const tripped = own ? own.alarms.filter((a) => a.state === 'tripped').length : 0;
    const unreadN = own ? own.alarms.filter((a) => a.state === 'unread').length : 0;
    const alarms = own ? alarmsNow(own) : [], pausedN = alarms.filter((a) => a.state === 'paused').length;
    const quiet = `${alarms.length - unreadN - pausedN} quiet${pausedN ? ` · ${pausedN} paused` : ''}`;
    const ahead = own?.race ? own.race.rows.filter((r) => r.vs > 0).length : 0;
    const wait = (x) => (x === undefined ? '…' : 'N/A');
    const ch = own?.charts || {};
    const bk = own?.src === 'backup' ? ' · backup numbers' : '';

    const cells = [
        { k: 'holds', label: 'Holds', value: held || (own === undefined ? '…' : 'N/A') },
        { k: 'near', label: near ? (near.side === 'dip' ? 'Dip rule' : 'Hot rule') : 'Dip/hot rule', value: near ? `${gapText(near)} · ${nearAt || `${near.side} side`}` : own === undefined ? '…' : 'N/A', tone: near?.gap === 0 ? 'warn' : '' },
        { k: 'split', label: 'Split', value: s.split ? `${s.split.main} / ${100 - s.split.main}` : wait(s.split), tone: s.split?.out ? 'warn' : '' },
        { k: 'alarms', label: 'Alarms', value: own ? (tripped ? `${tripped} tripped${unreadN ? ` · ${unreadN} unread` : ''}` : unreadN ? `${unreadN} unread` : quiet.split(' · ')[0]) : own === undefined ? '…' : 'unread', tone: tripped ? 'warn' : '' },
        { k: 'race', label: 'Race', value: own?.race ? `day ${own.race.day} · ${ahead} of ${own.race.rows.length} ahead` : own === undefined ? '…' : 'N/A' },
    ];

    return (
        <div ref={cardRef} className={`v2-tc${v?.quiet ? ' is-quiet' : v?.parts.some((p) => p.tone === 'warn') ? ' is-warn' : ''}`} role="group" aria-label="Today">
            <span className="v2-tc-verdict">
                <i className="v2-today-dot" aria-hidden="true" />
                {!v ? <span className="v2-tc-v">…</span> : v.quiet ? <span className="v2-tc-v">Nothing to do</span>
                    : v.parts.map((p, i) => (
                        <button key={i} type="button" className={`v2-tc-v is-${p.tone}`} onClick={() => (p.cell === 'centred' ? jumpToCard('Indicators') : setOpen(p.cell))}>{p.text}</button>
                    ))}
            </span>
            <span className="v2-tc-cells">
                {cells.map((c) => (
                    <button key={c.k} type="button" className={`v2-tc-cell is-${c.k}${c.tone ? ` is-${c.tone}` : ''}`} onClick={() => setOpen(c.k)} aria-haspopup="dialog">
                        <em>{c.label}</em>{c.value}
                    </button>
                ))}
            </span>
            <span className="v2-tc-links">
                {TODAY_LINKS.map(([t, href]) => <a key={t} href={href} target="_blank" rel="noopener noreferrer">{t} ↗</a>)}
            </span>

            {open === 'holds' && (
                <Sheet title="Holds" head={own?.holds ? `As of ${day(own.asof)}` : 'Not read today'} onClose={close}>
                    {ch.holds ? (
                        <>
                            <HoldsCharts holds={own.holds} charts={ch} />
                            <Say lines={["What Main held each close, on Composer's own numbers."]} />
                            <Nuts say="Tickers are on" />
                        </>
                    ) : (
                        <>
                            {own?.holds?.map((x) => <div key={x.kind} className="v2-sh-row"><span>{KIND[x.kind]}</span><span>{x.pct}%</span></div>)}
                            <Say lines={['What Main held at the last close.', "From Composer's own numbers.", 'Tickers are on NUTS.']} />
                        </>
                    )}
                </Sheet>
            )}
            {open === 'near' && (
                <Sheet title="Dip/hot rule" head={near ? `${nearText(near)}${nearAt ? ` · ${nearAt} close` : ''}` : 'Not read today'} onClose={close}>
                    {ch.rules || ch.near || ch.on ? (
                        <>
                            <NearCharts charts={ch} side={near?.side} />
                            <Say lines={['Dip rule: Main buys the dip · Hot rule: Main steps aside.', "Main's other rules can change it sooner."]} />
                            <Nuts say="Live readings are on" />
                        </>
                    ) : <Say lines={["Main's closest top dip or hot rule, at the last close.", "Main's other rules can change it sooner.", 'Dip side: a buy-the-dip rule.', 'Hot side: a step-aside rule.', 'Live readings are on NUTS.']} />}
                </Sheet>
            )}
            {open === 'split' && (
                <Sheet title="Split" head={s.split ? `Main ${s.split.main} / ${s.split.other} ${100 - s.split.main}` : 'Not read today'} onClose={close}>
                    {s.split && (
                        <>
                            <SplitZone main={s.split.main} target={s.split.target} band={s.split.band} out={s.split.out} />
                            {s.split.history?.length > 1 && <SplitChart split={s.split} />}
                            <div className="v2-sh-row"><span>Target</span><span>{s.split.target} / {100 - s.split.target}</span></div>
                            <div className="v2-sh-row"><span>Fine zone</span><span>Main above {s.split.target - s.split.band} and below {s.split.target + s.split.band}</span></div>
                            <div className="v2-sh-row"><span>As of</span><span>{day(s.split.asOf)}</span></div>
                        </>
                    )}
                    <Say lines={[
                        s.split ? 'An estimate: your last totals, rolled on.' : 'Missing or not the newest close.',
                        s.split?.out ? 'Out of the fine zone today.' : s.split ? 'Inside the fine zone.' : null,
                        s.split?.flag ? `Not confirmed · ${s.split.flag}.` : null,
                        s.split?.totalsOld ? 'Your totals are over a month old.' : null,
                    ]} />
                </Sheet>
            )}
            {open === 'alarms' && (
                <Sheet title="Alarms" head={own ? `${tripped ? `${tripped} tripped` : quiet}${unreadN ? ` · ${unreadN} unread` : ''} · as of ${day(own.asof)}${bk}` : 'Unread'} onClose={close}>
                    {own && (ch.slide || ch.fall || ch.book || ch.dips) ? <AlarmCharts alarms={alarms} charts={ch} /> : own ? alarms.map((a) => (
                        <div key={a.id} className={`v2-sh-row v2-tc-row is-${a.state}`}><span>{a.name}</span><span><b>{a.state === 'ok' ? 'quiet' : a.state}</b>{a.note}</span></div>
                    )) : null}
                    <Say lines={own ? ['Checked each morning on what you own.', pausedN > 0 && `Ballast slide paused to about ${dayYear(own.slide_paused_until)}.`, pausedN > 0 && own.slide_paused_why && `Paused: ${own.slide_paused_why}.`, bk && 'Composer was not read today.', bk && 'Its saved numbers, moved on by our own engine.', ...(!ch.dips && own.alarms.some((a) => a.id === 'dip' && a.state === 'tripped')
                        ? ['Dip engine: the dip buys added up to a loss.', 'Normal only in a crash like 2001 or 2008.', 'Stays lit about 2 months after.'] : [])]
                        : ['The morning check could not be read.', 'Missing, broken or over 30 h old.']} />
                </Sheet>
            )}
            {open === 'race' && (
                <Sheet title="Race" head={own?.race ? `Day ${own.race.day} since ${day(own.race.start)}${bk}` : 'Not read today'} onClose={close}>
                    {own?.race && ch.race && <RaceCharts race={own.race} asof={own.asof} charts={ch} />}
                    {own?.race && !ch.race && (
                        <>
                            <div className="v2-sh-row v2-tc-row is-head"><span>v Main, points</span><span><b>return</b><b>fall</b></span></div>
                            {own.race.rows.map((r) => (
                                <div key={r.id} className="v2-sh-row v2-tc-row"><span>{r.name}</span><span><b>{pts(r.vs)}</b><b>{pts(r.fall)}</b></span></div>
                            ))}
                        </>
                    )}
                    <Say lines={['A watch, not evidence. Quarterly check.']} />
                </Sheet>
            )}
        </div>
    );
}
