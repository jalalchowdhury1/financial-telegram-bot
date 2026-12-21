import { render } from '@testing-library/react';
import Gauge from '../Gauge';

// The needle and labels put 0 on the left; the colour bands must too (Fear red on the left, RSI oversold green).
it('draws a 0-25 band at the left end of the arc and a 75-100 band at the right, where the needle points', () => {
    const { container } = render(<Gauge score={10} size={240} segments={[{ start: 0, end: 25, color: 'red' }, { start: 75, end: 100, color: 'green' }]} />);
    const cx = 120;
    const xs = (d) => d.match(/[-\d.]+(?=,)/g).map(Number); // the x of each point in "M x,y A r,r 0 s 0 x,y"
    const [, low, high] = [...container.querySelectorAll('path')].map((p) => xs(p.getAttribute('d')));
    expect(Math.max(...low.filter((_, i) => i !== 1))).toBeLessThan(cx);
    expect(Math.min(...high.filter((_, i) => i !== 1))).toBeGreaterThan(cx);
    const needle = container.querySelector('line');
    expect(+needle.getAttribute('x2')).toBeLessThan(cx); // score 10 points into the 0-25 band
});
