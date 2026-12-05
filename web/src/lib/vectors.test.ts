import { describe, expect, it } from 'vitest';
import { Int8VectorStore } from './vectors';

describe('Int8VectorStore', () => {
  it('dequantises with the per-vector scale', () => {
    const store = new Int8VectorStore(new Int8Array([127, 0, 0, -127]), new Float32Array([0.5 / 127, 1 / 127]), 2);
    const s = store.scores(new Float32Array([1, 1]));
    expect(s[0]).toBeCloseTo(0.5);
    expect(s[1]).toBeCloseTo(-1);
    expect(Array.from(store.vector(1))).toEqual([0, -1]);
  });
});
