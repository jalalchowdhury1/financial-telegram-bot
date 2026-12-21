'use client';
import ErrorBoundary from './ErrorBoundary';
import Skeleton from './Skeleton';
import Delta from './Delta';
import { useMark } from './MarkProvider';
import { marketWindow, spotLabel } from '../lib/marketWindow';

function Sparkline({ data, color }) {
    if (!data || data.length < 2) return null;
    const values = data.map(d => d.value ?? d.price).filter(v => v != null && !isNaN(v));
    if (values.length < 2) return null;
    const min = Math.min(...values), max = Math.max(...values);
    const range = max - min || 1;
    const w = 56, h = 22;
    const pts = values.map((v, i) =>
        `${((i / (values.length - 1)) * w).toFixed(1)},${(h - ((v - min) / range) * h).toFixed(1)}`
    ).join(' ');
    return (
        <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} style={{ overflow: 'visible', flexShrink: 0 }}>
            <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" />
        </svg>
    );
}

/** Rows with no markKey still have a history-sheet column: tap → 90-day chart (lib/marks.js keys). */
const CHART_KEYS = {
    TNX: 'tnx', T2Y: 't2y', DXY: 'dxy', CL: 'cl', GOLD: 'gold', BTC: 'btc',
    'USD/BDT': 'usdbdt', 'USD/CAD': 'usdcad', 'USD/INR': 'usdinr', 'INR/BDT': 'inrbdt', 'CAD/INR': 'cadinr', 'CAD/BDT': 'cadbdt',
};

/** Yield / rate rows: their change prints in basis points, like What moved. */
const RATE_TICKERS = new Set(['TNX', 'T2Y', 'MORT30']);

function MarketRow({ item }) {
    // Hooks must run unconditionally, so this sits above the early return.
    // markKey is undefined for every FX / commodity / crypto row, and useMark
    // returns null for an unclassified key — those rows are never marked.
    const mark = useMark(item?.markKey, item?.data?.stale ? undefined : item?.data?.current);
    if (!item?.data) return null;
    const d = item.data;
    const val = d.current;
    // Change over the row's own last two history bars, tagged with the window it covers
    // ("−5bp · Thu", "+0.23% · 1mo"); rate rows in bp. null -> show no number at all.
    const win = marketWindow(d, { rate: RATE_TICKERS.has(item.ticker), ticker: item.ticker });
    const spot = !(d.history?.length > 1) ? spotLabel(item.ticker) : null;
    const color = !win || win.dir === 0 ? 'var(--text-muted)' : win.dir > 0 ? 'var(--green)' : 'var(--red)';
    /** Render any value for this row the same way — used for the tile and its "was" popover. */
    const fmtOne = (v) => (item.format
        ? item.format(v)
        : `${item.prefix ?? ''}${v != null ? v.toFixed(item.decimals ?? 2) : 'N/A'}${item.suffix ?? ''}`);
    const displayVal = fmtOne(val);

    return (
        <div style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            padding: '8px 0', borderBottom: '1px solid rgba(255,255,255,0.05)'
        }}>
            <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '6px', marginBottom: '1px' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-secondary)', fontFamily: "'JetBrains Mono', monospace" }}>
                        {item.ticker}
                    </span>
                    <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {item.name}
                    </span>
                    {/* market-extra filled this row from the last-known-good copy: say so on the tile */}
                    {d.stale && (
                        <span className="mkt-stale" data-testid={`mkt-stale-${item.ticker}`}
                            title={`Live sources failed — showing the last good value${d.savedAt ? ` from ${d.savedAt}` : ''}`}
                            style={{ fontSize: '0.58rem', fontWeight: 700, color: 'var(--orange)', whiteSpace: 'nowrap' }}>
                            🕐 {staleLabel(d.savedAt)}
                        </span>
                    )}
                </div>
                <Delta mark={mark} format={fmtOne} chartKey={item.markKey || CHART_KEYS[item.ticker]} raw={d.current}
                    className="market-row-value"
                    >
                    <span style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: "'JetBrains Mono', monospace" }}>
                        {displayVal}
                    </span>
                </Delta>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '4px', paddingLeft: '10px', flexShrink: 0 }}>
                {win ? (
                    <span className="mkt-chg" data-testid={`mkt-chg-${item.ticker}`}
                        style={{ fontSize: '0.68rem', fontWeight: 600, color, fontFamily: "'JetBrains Mono', monospace" }}>
                        {win.text}{win.tag && <span className="mkt-win"> · {win.tag}</span>}
                    </span>
                ) : spot ? (
                    <span className="mkt-spot" data-testid={`mkt-spot-${item.ticker}`}
                        style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>{spot}</span>
                ) : null}
                <Sparkline data={d.history} color={color} />
            </div>
        </div>
    );
}

export function staleLabel(savedAt) {
    const t = Date.parse(savedAt);
    if (!Number.isFinite(t)) return 'old';
    return new Date(t).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'America/New_York' });
}

function Column({ title, items }) {
    return (
        <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{
                fontSize: '0.62rem', fontWeight: 700, letterSpacing: '0.09em',
                textTransform: 'uppercase', color: 'var(--text-muted)',
                paddingBottom: '8px', marginBottom: '2px',
                borderBottom: '1px solid rgba(255,255,255,0.08)'
            }}>
                {title}
            </div>
            {items.filter(Boolean).map((item, i) => <MarketRow key={i} item={item} />)}
        </div>
    );
}

export default function ExtraMarketsGrid({ data, loading, onRetry }) {
    if (loading) return (
        <div style={{ gridColumn: '1 / -1' }}>
            <div className="card"><Skeleton count={7} /></div>
        </div>
    );
    if (!data || data.error) return (
        <div style={{ gridColumn: '1 / -1' }}>
            <div className="card"><button type="button" className="card-unavailable" onClick={onRetry}>Markets unavailable · tap ↻</button></div>
        </div>
    );

    const { fx, commodities, rates, realEstate } = data;

    // ---- LEFT: Real Estate + Rates (7 items) ----
    const left = [
        realEstate?.rentIndex ? {
            ticker: 'CPI', name: 'US Rent · CPI estimate', markKey: 'rentIndex',   // CPI rent index × 4.41 (bot/fetchers.py), not a median or Zillow's ZRI
            data: realEstate.rentIndex, prefix: '$', suffix: '', decimals: 0
        } : null,
        realEstate?.mortgagePayment ? {
            ticker: 'MTGPMT', name: 'Estimated Monthly Mortgage', markKey: 'mortgagePayment',
            data: realEstate.mortgagePayment, prefix: '$', suffix: '', decimals: 0
        } : null,
        rates?.mortgageRate ? {
            ticker: 'MORT30', name: '30-Year Fixed Mortgage Rate', markKey: 'mortgageRate',
            data: rates.mortgageRate, prefix: '', suffix: '%', decimals: 2
        } : null,
        rates?.tnx ? {
            ticker: 'TNX', name: '10-Year Treasury Yield',
            data: rates.tnx, prefix: '', suffix: '%', decimals: 2
        } : null,
        rates?.t2y ? {
            ticker: 'T2Y', name: '2-Year Treasury Yield',
            data: rates.t2y, prefix: '', suffix: '%', decimals: 2
        } : null,
        fx?.dxy ? {
            ticker: 'DXY', name: 'US Dollar Index',
            data: fx.dxy, prefix: '', suffix: '', decimals: 2
        } : null,
        commodities?.cl ? {
            ticker: 'CL', name: 'Crude Oil WTI ($/bbl)',
            data: commodities.cl, prefix: '$', suffix: '', decimals: 2
        } : null,
        realEstate?.atnhpi ? {
            ticker: 'ATNHPI', name: 'Providence House Price Index', markKey: 'atnhpi',
            data: realEstate.atnhpi, prefix: '', suffix: '', decimals: 2
        } : null,
    ].filter(Boolean);

    // ---- RIGHT: FX + Commodities + Crypto (8 items) ----
    const right = [
        fx?.usdbdt ? {
            ticker: 'USD/BDT', name: 'US Dollar to Bangladeshi Taka',
            data: fx.usdbdt, prefix: '', suffix: '', decimals: 2
        } : null,
        fx?.usdcad ? {
            ticker: 'USD/CAD', name: 'US Dollar to Canadian Dollar',
            data: fx.usdcad, prefix: '', suffix: '', decimals: 4
        } : null,
        commodities?.gc ? {
            ticker: 'GOLD', name: 'Gold Spot (USD/oz)',
            data: commodities.gc,
            format: v => `$${v ? v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : 'N/A'}`
        } : null,
        commodities?.btc ? {
            ticker: 'BTC', name: 'Bitcoin / US Dollar',
            data: commodities.btc,
            format: v => `$${v ? v.toLocaleString(undefined, { maximumFractionDigits: 0 }) : 'N/A'}`
        } : null,
        fx?.cadbdt ? {
            ticker: 'CAD/BDT', name: 'Canadian Dollar to Bangladeshi Taka',
            data: fx.cadbdt, prefix: '', suffix: '', decimals: 2
        } : null,
        fx?.usdinr ? {
            ticker: 'USD/INR', name: 'US Dollar to Indian Rupee',
            data: fx.usdinr, prefix: '', suffix: '', decimals: 2
        } : null,
        fx?.inrbdt ? {
            ticker: 'INR/BDT', name: 'Indian Rupee to Bangladeshi Taka',
            data: fx.inrbdt, prefix: '', suffix: '', decimals: 4
        } : null,
        fx?.cadinr ? {
            ticker: 'CAD/INR', name: 'Canadian Dollar to Indian Rupee',
            data: fx.cadinr, prefix: '', suffix: '', decimals: 2
        } : null,
    ].filter(Boolean);

    return (
        <div style={{ gridColumn: '1 / -1' }}>
            <div className="card" style={{ animationDelay: '0.6s' }}>
                <div className="card-header" style={{ marginBottom: '16px' }}>
                    <h2>🌐 Global Markets</h2>
                    <span className="badge badge-blue">FX · Commodities · Real Estate · Rates</span>
                </div>
                <ErrorBoundary>
                    <div className="extra-markets-grid">
                        <Column title="🏠 Real Estate & Rates" items={left} />
                        <Column title="💱 FX, Commodities & Crypto" items={right} />
                    </div>
                </ErrorBoundary>
            </div>
        </div>
    );
}
