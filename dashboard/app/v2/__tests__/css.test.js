/** Stylesheet guards: things jsdom cannot see but a real browser broke on. */
import fs from 'fs';
import path from 'path';

const css = fs.readFileSync(path.join(__dirname, '..', 'v2.css'), 'utf8');

it('the hero / section rise-in never keeps its layer (14 Nov 2026: `both` put the hero on top of the top line\'s links)', () => {
    const rule = css.match(/\.v2-hero, \.v2-section \{ animation:[^}]*\}/)?.[0];
    expect(rule).toMatch(/backwards/);
    expect(rule).not.toMatch(/\b(both|forwards)\b/);
});

it('the chart draw-in is switched on the chart\'s box, never on the svg it clips (the observer looped)', () => {
    expect(css).toMatch(/\)\.is-drawn > svg \{ animation: v2-draw/);
    expect(css).not.toMatch(/svg[^{,]*\.is-drawn\s*\{/);
});

it('the Today card never widens the page: a long verdict scrolls inside the card, cells wrap whole below 1080 px, buttons show focus', () => {
    const verdict = css.match(/\.v2-tc-verdict \{[^}]*\}/)?.[0];
    expect(verdict).toMatch(/min-width: 0/);
    expect(verdict).toMatch(/overflow-x: auto/);
    expect(css.match(/@media \(max-width: 1080px\) \{\n  \.v2-tc \{[\s\S]*?\n\}/)?.[0]).toMatch(/\.v2-tc-cells \{ flex-wrap: wrap;/);
    expect(css).toMatch(/\.v2-tc button \{ all: unset; cursor: pointer; white-space: nowrap; \}/);   // a cell's own text never wraps
    expect(css).toMatch(/\.v2-tc button:focus-visible \{ outline: 1px solid var\(--line-2\); \}/);
});

it('below 1080 px the Today verdict stacks one part per line (no amber part hidden off to the side); on phones the Holds value and links scroll inside, taps are 32 px', () => {
    const tablet = css.match(/@media \(max-width: 1080px\) \{\n  \.v2-tc \{[\s\S]*?\n\}/)?.[0];
    expect(tablet).toMatch(/\.v2-tc-verdict \{ display: grid; grid-template-columns: auto minmax\(0, 1fr\);/);
    expect(tablet).toMatch(/\.v2-tc-verdict \.v2-tc-v \{ grid-column: 2; display: block; min-width: 0; overflow: hidden; text-overflow: ellipsis; \}/);
    expect(tablet).toMatch(/\.v2-tc-links \{[^}]*overflow-x: auto;/);
    const phone = css.match(/@media \(max-width: 640px\) \{\n  \.v2-tc \{[\s\S]*?\n\}/)?.[0];
    expect(phone).toMatch(/\.v2-tc \.v2-tc-cell \{ min-width: 0; max-width: 100%; overflow-x: auto; \}/);
    expect(phone).toMatch(/\.v2-tc \.v2-tc-v, \.v2-tc \.v2-tc-cell, \.v2-tc-links a \{ line-height: 32px; \}/);
});

it('on phones the fresh-print chip hides a fresh "updated ago", never an old amber one (refreshes failing)', () => {
    expect(css).toMatch(/\.v2-top-right:has\(\.mark-chip\) \.v2-updated:not\(\.is-saved\):not\(:has\(\.is-old\)\) \{ display: none; \}/);
});

it('a Signals tile tip is let out of the strip while it shows, and the corner tiles keep the strip round (the VIX tip is four lines)', () => {
    expect(css).toMatch(/\.v2-signals:has\(\.tooltip-trigger:hover, \.tooltip-open\) \{ overflow: visible; \}/);
    expect(css).toMatch(/\.v2-signals > \.v2-signal:nth-child\(4\) \{ border-radius: 0 calc\(var\(--r\) - 1px\) calc\(var\(--r\) - 1px\) 0; \}/);
});

it('phone tap strips: USD/BDT ranges, the top line and Track record grow see-through, and the range chips show a focus ring', () => {
    expect(css).toMatch(/\.v2-taka-tfs button \{[^}]*border: 7px solid transparent; border-inline: 0; background-clip: padding-box;/);
    expect(css).toMatch(/\.v2-taka-tfs button\.is-on \{[^}]*background: var\(--surface-2\) padding-box;/);   // the shorthand would reset the clip
    expect(css).toMatch(/\.v2-today button \{ flex: none; padding: 8px 0; margin: -8px 0;/);
    expect(css).toMatch(/\.v2-cb-recbtn \{[^}]*border: 4px solid transparent;[^}]*margin: -4px 0;/);
    expect(css).toMatch(/\.v2-taka-tfs button:focus-visible, \.v2-aa-tfs button:focus-visible \{ outline: 1px solid var\(--line-2\); \}/);
});

it('the top line\'s last part ends in … when it does not fit on a phone, never cut mid-word bare (27 Dec 2026)', () => {
    expect(css).toMatch(/\.v2-today > button:last-child \{ flex: 0 1 auto; min-width: 3em; overflow: hidden; text-overflow: ellipsis; \}/);
});
