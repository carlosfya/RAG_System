import { describe, expect, it } from 'vitest';
import { BM25 } from './bm25';
import { mrrAtK, ndcgAtK, recallAtK } from './metrics';

describe('BM25.explainDoc', () => {
  const docs = ['the cat sat on the mat', 'dogs and cats are pets', 'a cat and a cat and a dog', 'nothing relevant here at all'];
  const bm = new BM25(docs);
  it('per-term breakdown sums to the document score', () => {
    const q = 'cat dog mat';
    const s = bm.scores(q);
    docs.forEach((_, i) => expect(bm.explainDoc(q, i).total).toBeCloseTo(s[i], 10));
  });
  it('reports term frequencies and postings', () => {
    const e = bm.explainDoc('cat', 2);
    expect(e.terms[0].tf).toBe(2);
    expect(Array.from(bm.postings('cat'))).toEqual([0, 2]);
  });
});

describe('metrics', () => {
  const rel = new Set([3, 7]);
  const ranking = [3, 1, 2, 7, 5];
  it('nDCG, recall and MRR match hand-computed values', () => {
    const dcg = 1 + 1 / Math.log2(5);
    const idcg = 1 + 1 / Math.log2(3);
    expect(ndcgAtK(ranking, rel, 10)).toBeCloseTo(dcg / idcg, 10);
    expect(recallAtK(ranking, rel, 3)).toBe(0.5);
    expect(mrrAtK([1, 7, 3], rel, 10)).toBe(0.5);
  });
});
