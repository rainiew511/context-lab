import { describe, expect, it } from 'vitest';
import { HEADROOM, arcPath, arcStroke, readingParts, shareLabels, type Anchor } from './ReadingView';

const anchor = (x: number, top: number): Anchor => ({ x, top, bottom: top + 24 });

/** The numbers in a path, in order. */
const numbersOf = (path: string) => path.split(' ').filter((part) => !/^[MC]$/.test(part)).map(Number);

describe('arcPath', () => {
  it('runs from the focus token to the other token, arching above both, higher for tokens further apart', () => {
    const near = numbersOf(arcPath(anchor(300, 200), anchor(260, 200), false));
    const far = numbersOf(arcPath(anchor(300, 200), anchor(20, 200), false));
    expect([near[0], near[1], near[6], near[7]]).toEqual([300, 200, 260, 200]);
    expect(near[3]).toBeLessThan(200);
    expect(far[3] as number).toBeLessThan(near[3] as number);
  });

  it('rises to the bottom of a token on an earlier line, without arching over that line', () => {
    const path = numbersOf(arcPath(anchor(300, 200), anchor(40, 100), false));
    expect([path[0], path[1], path[6], path[7]]).toEqual([300, 200, 40, 124]);
    expect(Math.min(path[3] as number, path[5] as number)).toBeGreaterThan(124);
  });

  it('stays inside the space above the first line', () => {
    const path = numbersOf(arcPath(anchor(900, HEADROOM), anchor(10, HEADROOM), false));
    expect(Math.min(path[3] as number, path[5] as number)).toBeGreaterThanOrEqual(4);
  });

  it('draws a small loop from the focus token to itself, with the same commands so one can glide into the other', () => {
    const loop = arcPath(anchor(100, 50), anchor(100, 50), true);
    const arc = arcPath(anchor(100, 50), anchor(40, 50), false);
    expect(loop.replace(/[\d.-]+/g, 'n')).toBe(arc.replace(/[\d.-]+/g, 'n'));
    expect(numbersOf(loop)[0]).toBe(95);
  });
});

describe('arcStroke', () => {
  it('draws nothing for very little attention, and thicker, stronger lines for more', () => {
    expect(arcStroke(0.004)).toEqual({ width: 0, opacity: 0 });
    expect(arcStroke(Number.NaN)).toEqual({ width: 0, opacity: 0 });
    const weak = arcStroke(0.02);
    const strong = arcStroke(0.7);
    expect(strong.width).toBeGreaterThan(weak.width);
    expect(strong.opacity).toBeGreaterThan(weak.opacity);
    expect(strong.opacity).toBeLessThanOrEqual(1);
    expect(arcStroke(1).width, 'even all of the attention draws a medium line').toBeLessThanOrEqual(5);
  });
});

describe('readingParts', () => {
  it('keeps spaces, marks newlines, and breaks the line after a token that ends with newlines', () => {
    expect(readingParts(' Tower')).toEqual({ label: ' Tower', lineBreaks: '' });
    expect(readingParts('\n')).toEqual({ label: '⏎', lineBreaks: '\n' });
    expect(readingParts('.\n\n')).toEqual({ label: '.⏎⏎', lineBreaks: '\n\n' });
    expect(readingParts('\r\n')).toEqual({ label: '␍⏎', lineBreaks: '\n' });
    expect(readingParts('a\tb')).toEqual({ label: 'a⇥b', lineBreaks: '' });
  });
});

describe('shareLabels', () => {
  it('labels the most-attended tokens with whole percentages, largest first, skipping one that would overlap a larger one', () => {
    const row = [0.5, 0.2, 0.15, 0.1, 0.05];
    const anchors = [anchor(10, 100), anchor(100, 100), anchor(110, 100), anchor(200, 140), anchor(300, 100)];
    expect(shareLabels(row, anchors).map((label) => [label.position, label.text])).toEqual([
      [0, '50%'],
      [1, '20%'],
      [3, '10%'],
      [4, '5%'],
    ]);
  });

  it('labels at most five tokens, and none under 1%', () => {
    const row = [0.2, 0.2, 0.2, 0.15, 0.15, 0.09, 0.009];
    const anchors = row.map((_, index) => anchor(index * 100, 100));
    expect(shareLabels(row, anchors).map((label) => label.position)).toEqual([0, 1, 2, 3, 4]);
    expect(shareLabels([0.009], [anchor(0, 100)])).toEqual([]);
  });
});
