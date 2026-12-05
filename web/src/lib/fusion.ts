// Rank fusion, top-k helpers and score blending. Mirror of pipeline/rag/fusion.py and rerank() in build.py.
import type { RankedDoc, RerankRow } from './types';


/** Indices of the k highest scores, best first; ties broken by lower index (stable). */
export function topK(scores: ArrayLike<number>, k: number): number[] {
  const idx = Array.from({ length: scores.length }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a] || a - b);
  return idx.slice(0, k);
}

/** Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank_i(d)). */
export function rrf(rankings: number[][], k = 60, depth = 100): Map<number, number> {
  const fused = new Map<number, number>();
  for (const ranking of rankings) {
    ranking.slice(0, depth).forEach((doc, r) => fused.set(doc, (fused.get(doc) ?? 0) + 1 / (k + r + 1)));
  }
  return fused;
}

export function rankingFrom(scores: Map<number, number>): number[] {
  return [...scores.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([d]) => d);
}

export function minmax(x: ArrayLike<number>): Float64Array {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < x.length; i++) {
    if (x[i] < lo) lo = x[i];
    if (x[i] > hi) hi = x[i];
  }
  const out = new Float64Array(x.length);
  if (hi === lo) return out;
  for (let i = 0; i < x.length; i++) out[i] = (x[i] - lo) / (hi - lo);
  return out;
}

/** alpha · dense + (1 − alpha) · bm25, each min-max normalised. */
export function convex(bm25: ArrayLike<number>, dense: ArrayLike<number>, alpha: number): Float64Array {
  const b = minmax(bm25);
  const d = minmax(dense);
  return b.map((v, i) => alpha * d[i] + (1 - alpha) * v);
}

/** beta · minmax(cross-encoder) + (1 − beta) · minmax(first stage) over the reranked head.
 *  Mirror of rerank() in pipeline/build.py; beta = 1 is plain cross-encoder reranking. */
export function blend(cands: RankedDoc[], ce: number[], beta: number): RerankRow[] {
  const c = minmax(ce);
  const a = minmax(cands.map((x) => x.score));
  const rows = cands.map((x, i) => ({
    doc: x.doc,
    before: i + 1,
    ce: ce[i],
    first: x.score,
    blended: beta * c[i] + (1 - beta) * a[i],
    after: 0,
  }));
  const order = [...rows].sort((p, q) => q.blended - p.blended || p.before - q.before);
  order.forEach((r, i) => (r.after = i + 1));
  return order;
}
