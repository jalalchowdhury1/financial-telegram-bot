'use client';
/**
 * The v2 Lead combos card's "Track record": every time a pair fired (first day past both lines after 3 quiet
 * months) and what SPY did in the 6 months after, newest first. Fires after COMBOS_PICKED come first: the pairs
 * were chosen that day, so only those are out of sample; the older ones chose the lines and sit dimmed below.
 * A fire newer than SPY's last close has no start price yet: it reads "new". Tap a row for that pair's proof. `rows` = LeadCombos' rows ({c, eps, now}).
 */
import { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import useSheetLock, { useSheetFocus } from './useSheetLock';
import { pct, day } from './SignalStudy';
import { COMBOS_PICKED } from '../lib/signalStudy';

export default function ComboRecord({ rows, onPick, onClose }) {
    const backRef = useRef(null), sheetRef = useRef(null);
    useSheetLock(true);
    useSheetFocus(true, sheetRef);
    useEffect(() => {
        const k = (e) => { if (e.key === 'Escape') onClose(); };
        document.addEventListener('keydown', k);
        return () => document.removeEventListener('keydown', k);
    }, [onClose]);

    const all = rows.flatMap((r) => r.eps.map((e) => ({ ...e, c: r.c, can: !!r.now }))).sort((a, b) => (a.date < b.date ? 1 : -1));
    const fresh = all.filter((e) => e.date > COMBOS_PICKED), old = all.filter((e) => e.date <= COMBOS_PICKED);
    const done = fresh.filter((e) => !e.live);
    const line = (e, cls) => (
        <button key={`${e.c.id}-${e.date}`} type="button" className={`v2-cr-row${cls}`} disabled={!e.can} onClick={() => onPick(e.c.id)}>
            <span>{day(e.date)}</span>
            <span className="v2-cr-name">{e.c.name}</span>
            <span>{e.p0 ? `$${e.p0.toFixed(0)}` : '—'}</span>
            <span>{day(e.end)}</span>
            <b className={e.live ? 'is-live' : `tone-${e.ret >= 0 ? 'good' : 'bad'}`}>{e.p0 ? `${pct(e.ret)}${e.live ? ' so far' : ''}` : 'new'}</b>
        </button>
    );

    if (typeof document === 'undefined') return null;
    return createPortal(
        <div ref={backRef} className="v2-aa-back" role="dialog" aria-modal="true" aria-labelledby="v2-cr-title"
            onClick={(e) => { if (e.target === backRef.current) onClose(); }}>
            <div className="v2-aa" ref={sheetRef} data-sheet-scroll="">
                <div className="v2-aa-head">
                    <div className="v2-aa-title">
                        <h2 id="v2-cr-title">Track record</h2>
                        <p>Since picked {day(COMBOS_PICKED)} · {fresh.length} fired · {done.length} finished{done.length ? ` · ${done.filter((e) => e.ret > 0).length} rose` : ''}</p>
                    </div>
                    <button type="button" className="v2-aa-close sheet-x" onClick={onClose} aria-label="Close">×</button>
                </div>
                <div className="v2-cr-scroll">
                    <div className="v2-cr-head"><span>Fired</span><span>Pair</span><span>SPY then</span><span>6M ends</span><span>SPY after</span></div>
                    {fresh.length ? fresh.map((e) => line(e, '')) : <div className="v2-cr-cut">Nothing has fired since {day(COMBOS_PICKED)}</div>}
                    {old.length > 0 && <div className="v2-cr-cut">Before {day(COMBOS_PICKED)} · chose the lines, not proof</div>}
                    {old.map((e) => line(e, ' is-old'))}
                </div>
                <p className="v2-aa-foot">SPY price only · a row = first day past both lines after 3 quiet months</p>
            </div>
        </div>,
        document.querySelector('.v2') || document.body,
    );
}
