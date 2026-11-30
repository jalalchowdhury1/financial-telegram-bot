'use client';
/**
 * The Today card's pop-up charts, drawn from own.json's optional `charts` block (lib/own.js rebuilds it part by part).
 * Kinds, points and percent only: no ticker, fund, rule name or rule level ever. The slide / fall lines are the watch's
 * own tripwires, read from the feed. Grey hairlines, one lit mark per chart, amber only where something wants a look.
 * Moving over a chart reads that day in the one line above it; by default (and for the keyboard) the latest day.
 */
import { useState } from 'react';

export const day = (iso) => new Date(`${iso}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
export const KIND = { stocks: 'Stocks 3x', bonds: 'Bonds', cash: 'Cash', fear: 'Fear fund', short: 'Short', other: 'Other' };
const sg = (v, d = 1) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(d)}`;
const r1 = (v) => Math.round(v * 10) / 10;
const W = 320;

/** "N of 2 strikes" → N; any other note → null (no pips). */
export const strikes = (note) => (/^([0-2]) of 2 strikes$/.exec(note || '') ? Number(note[0]) : null);
/** Holds over the window: the day today's mix began and its closes, closes held per kind, and how often the mix changed. */
export function holdStats(h, cal) {
    const n = cal.length, same = (a, b) => a.every((v, j) => v === b[j]);
    let i = n - 1;
    while (i > 0 && same(h.pct[i - 1], h.pct[n - 1])) i--;
    return { since: cal[i], n: n - i, held: h.kinds.map((k, j) => [k, h.pct.filter((p) => p[j] > 0).length]), switches: h.pct.filter((p, j) => j && !same(p, h.pct[j - 1])).length };
}
/** One day's mix, biggest first; equal shares keep the order the card shows (today's `holds`), then the lanes' order. */
export function mixOf(h, k, holds) {
    const rank = (kd) => { const i = (holds || []).findIndex((x) => x.kind === kd); return i < 0 ? 9 : i; };
    return h.kinds.map((kd, j) => [kd, h.pct[k][j]]).filter((x) => x[1]).sort((a, b) => b[1] - a[1] || rank(a[0]) - rank(b[0]));
}
/** The smallest gap in the window (the latest day on a tie); null days skipped. */
export const closest = (gap, cal) => gap.reduce((b, g, i) => (g !== null && (!b || g <= b.gap) ? { gap: g, date: cal[i] } : b), null);
export const dipStats = (dips) => ({ won: dips.filter((d) => d[1] > 0).length, n: dips.length, total: r1(dips.reduce((t, d) => t + d[1], 0)), last: dips[dips.length - 1][0] });

/** Index of the first cal day the ballast was live (0 = all counted: no live day, or not after cal[0]; n = none counted yet). */
export const liveFrom = (c) => (c.cal && c.live && c.live > c.cal[0] ? c.cal.filter((d) => d < c.live).length : 0);
/** [from, to, value] for each stretch of equal values. */
const runs = (vs) => vs.reduce((o, v, i) => (i && vs[i - 1] === v ? (o[o.length - 1][1] = i + 1, o) : [...o, [i, i + 1, v]]), []);
const lastAt = (vals) => vals.reduce((k, v, i) => (v !== null ? i : k), -1);
const span = (vals, more = []) => {
    const v = [...vals.filter((x) => x !== null), ...more], lo = Math.min(...v), hi = Math.max(...v), pad = (hi - lo) * 0.1 || 1;
    return [lo - pad, hi + pad];
};
/** The day under the pointer (null = none: the readout shows the default day). */
function useRead(n, bars) {
    const [at, setAt] = useState(null);
    const read = (e) => {
        const b = e.currentTarget.getBoundingClientRect(), f = Math.min(1, Math.max(0, (e.clientX - b.left) / b.width));
        setAt(bars ? Math.min(n - 1, Math.floor(f * n)) : Math.round(f * (n - 1)));
    };
    return [at, { onPointerMove: read, onPointerDown: read, onPointerLeave: () => setAt(null) }];
}

/**
 * One small chart: a line (null = a gap) or bars from zero, hairlines at `lines` ({ v, tag, dash }), amber ticks on the
 * baseline at `ticks`, the readout `say(i)` above it.
 */
function Plot({ label, vals, say, lo, hi, lines = [], ticks = [], bars, warn, h = 64, xs, note, from = 0, fromTag }) {
    const n = vals.length, last = lastAt(vals), [at, on] = useRead(n, bars);
    if (last < 0) return null;
    const k = at ?? last, P = 4;
    const y = (v) => P + (1 - (v - lo) / (hi - lo)) * (h - 2 * P);
    const x = (i) => (bars ? ((i + 0.5) / n) * W : n > 1 ? (i / (n - 1)) * W : W / 2);
    const d = (a, b) => vals.slice(a, b).map((v, j, s) => (v === null ? '' : `${j && s[j - 1] !== null ? 'L' : 'M'}${x(a + j).toFixed(1)} ${y(v).toFixed(1)}`)).join('');
    const bw = Math.max(1, (W / n) * 0.62);
    return (
        <div className={`v2-tcc-plot${warn ? ' is-warn' : ''}`}>
            <div className="v2-tcc-read">{say(k)}</div>
            {(note || (from > 0 && from < n)) && (
                <div className="v2-tcc-marks">
                    {note && <span>{note}</span>}
                    {from > 0 && from < n && <span className={`is-live${from / n > 0.7 ? ' is-left' : ''}`} style={{ left: `${(x(from) / W) * 100}%` }}>{fromTag}</span>}
                </div>
            )}
            <div className="v2-tcc-box" {...on}>
                <svg viewBox={`0 0 ${W} ${h}`} preserveAspectRatio="none" role="img" aria-label={label} style={{ height: h }}>
                    {lines.map((l) => <line key={l.v} className={`v2-tcc-rule${l.dash ? ' is-dash' : ''}`} x1="0" x2={W} y1={y(l.v)} y2={y(l.v)} vectorEffect="non-scaling-stroke" />)}
                    {ticks.map((i) => <line key={i} className="v2-tcc-tick" x1={x(i)} x2={x(i)} y1={y(lo) + P} y2={y(lo) - 3} vectorEffect="non-scaling-stroke" />)}
                    {bars ? vals.map((v, i) => (
                        <rect key={i} className={`v2-tcc-bar ${v >= 0 ? 'is-up' : 'is-down'}${i === k ? ' is-on' : ''}`} x={x(i) - bw / 2} width={bw}
                            y={Math.min(y(0), y(v))} height={Math.max(1, Math.abs(y(v) - y(0)))} />
                    )) : <>
                        {from > 0 && <path className="v2-tcc-line is-guess" d={d(0, from + 1)} vectorEffect="non-scaling-stroke" />}
                        {from < n && <path className="v2-tcc-line" d={d(from, n)} vectorEffect="non-scaling-stroke" />}
                        {from > 0 && from < n && <line className="v2-tcc-live" x1={x(from)} x2={x(from)} y1="-6" y2={h} vectorEffect="non-scaling-stroke" />}
                    </>}
                </svg>
                {lines.filter((l) => l.tag).map((l) => <span key={l.v} className="v2-tcc-tag" style={{ top: `${(y(l.v) / h) * 100}%` }}>{l.tag}</span>)}
                {!bars && vals[k] !== null && <i className="v2-tcc-dot" style={{ left: `${(x(k) / W) * 100}%`, top: `${(y(vals[k]) / h) * 100}%` }} />}
            </div>
            {xs && <div className="v2-tcc-xs"><span>{xs[0]}</span><span>{xs[1]}</span></div>}
        </div>
    );
}

const Row = ({ k, v, children }) => <div className="v2-sh-row"><span>{k}</span><span>{v}{children}</span></div>;
const Cap = ({ children }) => <p className="v2-tcc-cap">{children}</p>;
const Pips = ({ n }) => (n === null ? null : <i className="v2-tcc-pips" aria-label={`${n} of 2 strikes`}>{[0, 1].map((j) => <i key={j} className={j < n ? 'is-on' : ''} />)}</i>);

/** Nearest rule: every top rule on one ruler, the nearest over the window, and when a side was last on. */
export function NearCharts({ charts: c, side }) {
    const { cal, rules, near, on } = c;
    let ruler = null;
    if (rules) {
        const all = [...rules.dip, ...rules.hot], min = Math.min(...all), max = Math.max(10, Math.ceil(Math.max(...all) / 10) * 10);
        const litSide = rules[side]?.includes(min) ? side : rules.dip.includes(min) ? 'dip' : 'hot';
        ruler = (
            <>
                <Cap>Every top rule, points from firing</Cap>
                <div className="v2-tcc-rules" role="img" aria-label={`Main's top rules, points from firing: dip ${rules.dip.join(', ')}; hot ${rules.hot.join(', ')}. Nearest ${min} on the ${litSide} side.`}>
                    {[['dip', 'Dip'], ['hot', 'Hot']].map(([s, name]) => (
                        <div key={s} className="v2-tcc-lane"><span>{name}</span><div>
                            {rules[s].map((v, j) => {
                                const lit = s === litSide && v === min && rules[s].indexOf(v) === j;
                                return <i key={j} className={v === 0 ? 'is-on' : lit ? 'is-lit' : ''} style={{ left: `${(v / max) * 100}%` }} />;
                            })}
                            {rules[litSide] === rules[s] && <b style={{ left: `${(min / max) * 100}%` }} className={min === 0 ? 'is-on' : ''}>{min === 0 ? 'on' : min.toFixed(1)}</b>}
                        </div></div>
                    ))}
                    <div className="v2-tcc-lane is-axis"><span /><div><em>fires</em><em style={{ left: '50%' }}>{max / 2}</em><em style={{ left: '100%' }}>{max} pts</em></div></div>
                </div>
            </>
        );
    }
    const zero = near ? near.gap.map((g, i) => (g === 0 ? i : -1)).filter((i) => i >= 0) : [];
    const best = near && closest(near.gap, cal);
    return (
        <>
            {ruler}
            {near && (
                <>
                    <Cap>Nearest, last {cal.length} closes · bottom = fires</Cap>
                    <Plot label={`Main's nearest rule over the last ${cal.length} closes, in points from firing; on ${zero.length} of them`} vals={near.gap}
                        lo={0} hi={Math.max(1, ...near.gap.filter((g) => g !== null)) * 1.08} lines={[{ v: 0 }]} ticks={zero} h={72}
                        xs={[day(cal[0]), day(cal[cal.length - 1])]}
                        say={(i) => (near.gap[i] === null ? `${day(cal[i])} · not read` : `${day(cal[i])} · ${near.gap[i] === 0 ? 'on' : `${near.gap[i].toFixed(1)} pts`} · ${near.side[i] === 'd' ? 'dip' : 'hot'} side`)} />
                    {best && <Row k={`Closest in ${cal.length} closes`} v={`${best.gap === 0 ? 'on' : `${best.gap.toFixed(1)} pts`} · ${day(best.date)}`} />}
                </>
            )}
            {on && (
                <>
                    <Row k="Last dip day" v={on.dip.last ? day(on.dip.last) : 'none'} />
                    <Row k="Last hot day" v={on.hot.last ? day(on.hot.last) : 'none'} />
                    <Row k="On, last year" v={`dip ${on.dip.year} · hot ${on.hot.year} days`} />
                </>
            )}
        </>
    );
}

/** Holds: today's mix as one bar, then one lane per kind over the window. */
export function HoldsCharts({ holds, charts: c }) {
    const { cal, holds: h } = c, n = cal.length, [at, on] = useRead(n, true), k = at ?? n - 1, st = holdStats(h, cal);
    const now = h.pct[n - 1];
    return (
        <>
            {holds && (
                <div className="v2-tcc-mix" role="img" aria-label={`Today: ${holds.map((x) => `${KIND[x.kind]} ${x.pct}%`).join(', ')}`}>
                    <div className="v2-tcc-mixtags">{holds.map((x) => <span key={x.kind} style={{ flexGrow: x.pct }}>{KIND[x.kind]} {x.pct}</span>)}</div>
                    <div className="v2-tcc-mixbar">{holds.map((x, j) => <i key={x.kind} className={j ? '' : 'is-lit'} style={{ flexGrow: x.pct }} />)}</div>
                </div>
            )}
            <Cap>Held, last {n} closes</Cap>
            <div className="v2-tcc-read">{day(cal[k])} · {mixOf(h, k, holds).map(([kd, p]) => `${KIND[kd]} ${p}`).join(' · ')}</div>
            <div className="v2-tcc-lanes">
                <div className="v2-tcc-lanenames">{h.kinds.map((kd, j) => <span key={kd} className={now[j] ? 'is-lit' : ''}>{KIND[kd]}</span>)}</div>
                <div className="v2-tcc-box" {...on}>
                    <svg viewBox={`0 0 ${W} ${h.kinds.length * 14}`} preserveAspectRatio="none" role="img" style={{ height: h.kinds.length * 14 }}
                        aria-label={`What Main held over the last ${n} closes: ${st.held.map(([kd, c2]) => `${KIND[kd]} on ${c2}`).join(', ')}`}>
                        {h.kinds.map((kd, j) => (
                            <g key={kd} className={now[j] ? 'is-lit' : ''}>
                                <rect className="v2-tcc-lanebg" x="0" width={W} y={j * 14 + 6} height="1" />
                                {runs(h.pct.map((p) => p[j])).map(([a, b, v]) => (v ? <rect key={a} x={(a / n) * W} width={((b - a) / n) * W} y={j * 14 + 2} height="10" opacity={0.25 + (0.75 * v) / 100} /> : null))}
                            </g>
                        ))}
                    </svg>
                    <i className="v2-tcc-cursor" style={{ left: `${((k + 0.5) / n) * 100}%` }} />
                </div>
            </div>
            <div className="v2-tcc-xs is-lanes"><span>{day(cal[0])}</span><span>{day(cal[n - 1])}</span></div>
            <Row k="This mix since" v={`${day(st.since)} · ${st.n} closes`} />
            {st.held.map(([kd, c2]) => <Row key={kd} k={KIND[kd]} v={`${c2} of ${n} closes`} />)}
            <Row k="Switches" v={String(st.switches)} />
        </>
    );
}

/** Split: the fine zone on a 0..100 ruler, today's split as the lit mark. */
export function SplitZone({ main, target, band, out }) {
    return (
        <div className="v2-tcc-zone" role="img" aria-label={`Main ${main}%: ${out ? 'outside' : 'inside'} the fine zone, ${target - band} to ${target + band}%`}>
            <div className="v2-tcc-zonebar">
                <span className="v2-tcc-band" style={{ left: `${target - band}%`, width: `${2 * band}%` }} />
                <i className={out ? 'is-warn' : ''} style={{ left: `${main}%` }} />
                <b className={out ? 'is-warn' : ''} style={{ left: `${Math.min(92, Math.max(8, main))}%` }}>Main {main}</b>
            </div>
            <div className="v2-tcc-zonexs"><em>0</em><em style={{ left: `${target - band}%` }}>{target - band}</em><em style={{ left: `${target + band}%` }}>{target + band}</em><em style={{ left: '100%' }}>100</em></div>
        </div>
    );
}

const DIP_WHY = ['Trips when the last 40 dip days add up to a loss.', 'Normal only in a crash like 2001 or 2008.', 'Stays lit about 2 months after.'];
/** Alarms: the four rows, each with a slim chart of what it watches (when read) and, on a tap, what trips it. */
export function AlarmCharts({ alarms, charts: c }) {
    const [open, setOpen] = useState(() => alarms.filter((a) => a.state === 'tripped').map((a) => a.id));
    const { cal } = c, n = cal?.length;
    const from = liveFrom(c), lv = { from, fromTag: c.live && `counted from ${day(c.live)}` };
    const body = (a) => {
        const warn = a.state === 'tripped', pips = <Pips n={strikes(a.note)} />;
        if (a.id === 'ballast1' && c.slide) {
            const s = c.slide;
            return [<Plot key="p" {...lv} warn={warn} vals={s.r6} lo={span(s.r6, [s.line, 0])[0]} hi={span(s.r6, [s.line, 0])[1]} lines={[{ v: 0 }, { v: s.line, tag: `${sg(s.line, 0)}%`, dash: true }]}
                label={`Ballast 6-month return over the last ${n} closes, tripwire ${s.line}%`} say={(i) => (s.r6[i] === null ? `${day(cal[i])} · not read` : `${day(cal[i])} · 6 months ${sg(s.r6[i])}%`)} />,
                s.r12 !== null && <Row key="r" k="12 months" v={`${sg(s.r12, 0)}% · line ${sg(s.line12, 0)}%`} />,
                [`Trips when the ballast is down ${-s.line}%+ in 6 months or ${-s.line12}%+ in 12.`]];
        }
        if (a.id === 'ballast2' && c.fall) {
            const f = c.fall, m = f.main[n - 1];
            return [<Plot key="p" {...lv} warn={warn} vals={f.main} lo={Math.min(...f.main, f.line) * 1.12 - 1} hi={0.5} lines={[{ v: 0 }, { v: f.line, tag: `${sg(f.line, 0)}%`, dash: true }]}
                label={`Main, percent below its high over the last ${n} closes, strike line ${f.line}%`} say={(i) => `${day(cal[i])} · Main ${sg(f.main[i])}% off its high`} />,
                <Row key="r" k="Main now" v={`${sg(m)}% off its high`}>{pips}</Row>,
                [`A strike: Main falls ${-f.line}%+ and the ballast loses 5%+ in it.`, 'Two strikes inside 3 years trips it.']];
        }
        if (a.id === 'ballast3' && c.book) {
            const b = c.book.vs;
            return [<Plot key="p" {...lv} warn={warn} vals={b} lo={span(b, [0])[0]} hi={span(b, [0])[1]} lines={[{ v: 0 }]} note="↑ new ballast ahead"
                label={`Your book minus the same book with the old ballast, points since ${day(cal[0])}: now ${sg(b[n - 1])}`} say={(i) => `${day(cal[i])} · ${sg(b[i])} pts`} />,
                <Row key="r" k={`Since ${day(cal[0])}`} v={`${sg(b[n - 1])} pts`}>{pips}</Row>,
                ['A strike: in a Main fall, your book ends', "3+ pts behind the old ballast's.", 'Two strikes inside 3 years trips it.']];
        }
        if (a.id === 'dip' && c.dips) {
            const v = c.dips.map((x) => x[1]), st = dipStats(c.dips);
            return [<Plot key="p" warn={warn} bars vals={v} lo={Math.min(0, ...v) * 1.08} hi={Math.max(0, ...v) * 1.08 || 1} lines={[{ v: 0 }]}
                label={`The last ${st.n} dip days, what each dip buy made the next day: ${st.won} won, total ${sg(st.total)} points`} say={(i) => `${day(c.dips[i][0])} · ${sg(v[i])}`} />,
                <Row key="w" k="Won" v={`${st.won} of ${st.n}`} />, <Row key="t" k="Total" v={`${sg(st.total)} pts`} />, <Row key="l" k="Last dip day" v={day(st.last)} />,
                DIP_WHY];
        }
        return null;
    };
    const rows = alarms.map((a) => {
        const b = a.state === 'unread' ? null : body(a), shown = b && open.includes(a.id);
        const row = <><span>{a.name}</span><span><b>{a.state === 'ok' ? 'quiet' : a.state}</b>{a.note}</span></>;
        return (
            <div key={a.id} className={`v2-tcc-alarm is-${a.state}`}>
                {b ? <button type="button" className={`v2-sh-row v2-tc-row v2-tcc-btn is-${a.state}`} aria-expanded={!!shown}
                    onClick={() => setOpen((o) => (o.includes(a.id) ? o.filter((x) => x !== a.id) : [...o, a.id]))}>{row}</button>
                    : <div className={`v2-sh-row v2-tc-row is-${a.state}`}>{row}</div>}
                {b && b.slice(0, -1)}
                {shown && b[b.length - 1].map((l) => <p key={l} className="v2-tcc-why">{l}</p>)}
            </div>
        );
    });
    const dashed = from > 0 && alarms.some((a) => a.state !== 'unread' && { ballast1: c.slide, ballast2: c.fall, ballast3: c.book }[a.id]);
    return <>{rows}{dashed && <p className="v2-aa-foot">Dashed = before the ballast went live · not counted</p>}</>;
}

const WHAT = { r1: 'Main with a quicker dip rule.', r2: 'Main with one hot rule off.', r3: 'A different tree, built from scratch.', r4: "Main's top rules on a simple body." };
/** Race: how far into the watch we are, then each runner's lead over Main since the start (Main = the zero line). */
export function RaceCharts({ race, asof, charts: c }) {
    const [open, setOpen] = useState(null);
    const r = c.race, t = (s) => Date.parse(`${s}T12:00:00Z`), m = r.days.length;
    const done = Math.min(1, Math.max(0, (t(asof) - t(race.start)) / (t(r.check) - t(race.start))));
    const top = Math.max(1, ...race.rows.flatMap((x) => [Math.abs(x.vs), ...r.lead[x.id].map(Math.abs)]));
    const bar = Math.max(1, ...race.rows.map((x) => Math.abs(x.vs)));
    return (
        <>
            <div className="v2-tcc-prog" role="img" aria-label={`Day ${race.day} of the watch; the check is on ${day(r.check)}`}>
                <div className="v2-tcc-progbar"><i style={{ width: `${done * 100}%` }} /></div>
                <div className="v2-tcc-xs"><span>Day 0</span><span>Check {day(r.check)}</span></div>
            </div>
            {m < 2 && <p className="v2-tcc-read">No close since {day(race.start)} yet · numbers start after the next</p>}
            {m < 2 && race.rows.map((x) => <div key={x.id} className="v2-tcc-race is-what"><span>{x.name}</span><span>{WHAT[x.id]}</span></div>)}
            {m > 1 && <div className="v2-tcc-race is-head"><span>v Main, points</span><span /><span>return</span><span>fall</span></div>}
            {m > 1 && race.rows.map((x) => {
                const v = r.lead[x.id], y = (p) => 12 - (p / top) * 10;
                const d = v.map((p, i) => `${i ? 'L' : 'M'}${((i / (m - 1)) * 100).toFixed(1)} ${y(p).toFixed(1)}`).join('');
                const w = (Math.abs(x.vs) / bar) * 50;
                return (
                    <div key={x.id}>
                        <button type="button" className="v2-tcc-race v2-tcc-btn" aria-expanded={open === x.id} onClick={() => setOpen((o) => (o === x.id ? null : x.id))}>
                            <span>{x.name}</span>
                            <svg viewBox="0 0 100 24" preserveAspectRatio="none" role="img" aria-label={`${x.name}: lead over Main since ${day(race.start)}, now ${sg(x.vs)} points`}>
                                <line className="v2-tcc-rule" x1="0" x2="100" y1="12" y2="12" vectorEffect="non-scaling-stroke" />
                                <path className="v2-tcc-line" d={d} vectorEffect="non-scaling-stroke" />
                            </svg>
                            <span className="v2-tcc-div"><em><i style={{ left: x.vs < 0 ? `${50 - w}%` : '50%', width: `${w}%` }} className={x.vs < 0 ? 'is-down' : 'is-up'} /></em><b>{sg(x.vs)}</b></span>
                            <span>{sg(x.fall)}</span>
                        </button>
                        {open === x.id && <p className="v2-tcc-why">{WHAT[x.id]}</p>}
                    </div>
                );
            })}
            <p className="v2-tcc-why">A runner counts at the check only with all three:</p>
            <p className="v2-tcc-why">ahead on return · fall no bigger · 6+ dip days</p>
        </>
    );
}
