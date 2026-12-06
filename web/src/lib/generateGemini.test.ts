import { describe, expect, it } from 'vitest';
import { parseCitations } from './generateGemini';

const src = [1, 2, 3].map((d) => ({ doc: d, title: `t${d}`, text: '' }));

describe('parseCitations', () => {
  it('splits text at [n] markers and maps them to 0-based sources', () => {
    const p = parseCitations('A is true [1]. B too [2, 3]. Done.', src);
    expect(p.map((x) => x.text)).toEqual(['A is true', '. B too', '. Done.']);
    expect(p[0].citations.map((c) => c.sourceIndex)).toEqual([0]);
    expect(p[1].citations.map((c) => c.sourceIndex)).toEqual([1, 2]);
    expect(p[2].citations).toEqual([]);
  });
  it('keeps brackets that are not valid source numbers as text', () => {
    const p = parseCitations('In [2020] and [9] nothing.', src);
    expect(p.map((x) => x.text).join('')).toBe('In [2020] and [9] nothing.');
    expect(p.every((x) => x.citations.length === 0)).toBe(true);
  });
  it('accepts ranges like [1-3]', () => {
    expect(parseCitations('X [1-3]', src)[0].citations.map((c) => c.sourceIndex)).toEqual([0, 1, 2]);
  });
});
