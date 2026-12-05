// Guarantees the browser retrieval code reproduces the Python pipeline exactly,
// so the offline evaluation numbers describe what the playground actually does.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BM25 } from './bm25';
import { blend, convex, rankingFrom, rrf, topK } from './fusion';
import { tokenize } from './tokenizer';

const root = new URL('../../', import.meta.url);
const parity = JSON.parse(readFileSync(new URL('src/lib/__fixtures__/parity.json', root), 'utf8'));
const corpus = JSON.parse(readFileSync(new URL('public/data/corpus.json', root), 'utf8'));
const manifest = JSON.parse(readFileSync(new URL('public/data/manifest.json', root), 'utf8'));

describe('tokenizer parity with pipeline/rag/tokenizer.py', () => {
  it.each(parity.tokenizer as { text: string; tokens: string[] }[])('$text', ({ text, tokens }) => {
    expect(tokenize(text)).toEqual(tokens);
  });
  it('uses the same stopword list', async () => {
    const { STOPWORDS } = await import('./tokenizer');
    expect([...STOPWORDS].sort()).toEqual(manifest.stopwords);
  });
});

describe('BM25 parity on the real SciFact corpus', () => {
  const docs = corpus.ids.map((_: string, i: number) =>
    corpus.titles[i] ? `${corpus.titles[i]}. ${corpus.texts[i]}` : corpus.texts[i],
  );
  const bm25 = new BM25(docs, manifest.bm25.k1, manifest.bm25.b);
  it.each(parity.bm25 as { query: string; top: number[]; scores: number[] }[])('$query', ({ query, top, scores }) => {
    const s = bm25.scores(query);
    const mine = topK(s, 10);
    expect(mine).toEqual(top);
    mine.forEach((d, i) => expect(s[d]).toBeCloseTo(scores[i], 4));
  });
});

describe('fusion', () => {
  it.each(parity.rrf as { bm25: number[]; dense: number[]; fused: number[] }[])('RRF matches Python', (c) => {
    expect(rankingFrom(rrf([c.bm25, c.dense], manifest.rrf_k, 100)).slice(0, 20)).toEqual(c.fused);
  });
  it('convex combination hits both extremes', () => {
    expect(Array.from(convex([0, 10], [1, 0], 1))).toEqual([1, 0]);
    expect(Array.from(convex([0, 10], [1, 0], 0))).toEqual([0, 1]);
  });
  it('topK is stable on ties', () => {
    expect(topK([1, 3, 3, 2], 3)).toEqual([1, 2, 3]);
  });
});

describe('cross-encoder score blending matches build.py', () => {
  it.each(parity.blend as { head: number[]; first: number[]; ce: number[]; beta: number; expected: number[] }[])(
    'blend #%#',
    ({ head, first, ce, beta, expected }) => {
      const rows = blend(head.map((doc, i) => ({ doc, score: first[i] })), ce, beta);
      expect(rows.map((r) => r.doc)).toEqual(expected);
    },
  );
});
