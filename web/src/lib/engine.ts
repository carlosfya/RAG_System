// The online RAG pipeline: query -> (BM25 ‖ dense) -> fusion -> cross-encoder rerank -> top-k.
import type { AppData } from './data';
import { blend, minmax, rankingFrom, rrf, topK } from './fusion';
import { models } from './models';
import type { RankedDoc, SearchRun, SearchSettings } from './types';

const DEPTH = 100;

export async function search(
  data: AppData,
  query: string,
  settings: SearchSettings,
  onStage?: (run: Partial<SearchRun>, stage: string) => void,
  onRerankProgress?: (done: number, total: number) => void,
): Promise<SearchRun> {
  const timings: Record<string, number> = {};
  const { manifest, bm25, store } = data;

  let t = performance.now();
  const bm25Scores = bm25.scores(query);
  const bm25Top = topK(bm25Scores, DEPTH).map((doc) => ({ doc, score: bm25Scores[doc] }));
  timings.bm25 = performance.now() - t;

  const { vector, ms } = await models.embed(manifest.embedder.query_prefix + query, manifest.embedder.pooling);
  timings.embed = ms;
  t = performance.now();
  const denseScores = store.scores(vector);
  const denseTop = topK(denseScores, DEPTH).map((doc) => ({ doc, score: denseScores[doc] }));
  timings.dense = performance.now() - t;

  t = performance.now();
  let fused: RankedDoc[];
  let rrfParts: SearchRun['rrfParts'];
  if (settings.mode === 'bm25') fused = bm25Top;
  else if (settings.mode === 'dense') fused = denseTop;
  else if (settings.mode === 'rrf') {
    const k = manifest.rrf_k;
    const map = rrf([bm25Top.map((d) => d.doc), denseTop.map((d) => d.doc)], k, DEPTH);
    rrfParts = new Map();
    bm25Top.forEach(({ doc }, r) => rrfParts!.set(doc, { ...rrfParts!.get(doc), bm25: 1 / (k + r + 1) }));
    denseTop.forEach(({ doc }, r) => rrfParts!.set(doc, { ...rrfParts!.get(doc), dense: 1 / (k + r + 1) }));
    fused = rankingFrom(map)
      .slice(0, DEPTH)
      .map((doc) => ({ doc, score: map.get(doc)! }));
  } else {
    const a = settings.alpha;
    const nb = minmax(bm25Scores);
    const nd = minmax(denseScores);
    const c = nb.map((v, i) => a * nd[i] + (1 - a) * v);
    fused = topK(c, DEPTH).map((doc) => ({ doc, score: c[doc] }));
    rrfParts = new Map(fused.map(({ doc }) => [doc, { bm25: (1 - a) * nb[doc], dense: a * nd[doc] }]));
  }
  timings.fuse = performance.now() - t;

  const partial: Partial<SearchRun> = {
    query,
    settings,
    terms: bm25.explain(query),
    queryVec: vector,
    bm25: bm25Top,
    dense: denseTop,
    fused,
    rrfParts,
    timings,
  };
  onStage?.(partial, 'retrieved');

  let final = fused.slice(0, settings.k);
  let rerank: SearchRun['rerank'];
  if (settings.rerank) {
    const cands = fused.slice(0, settings.rerankDepth);
    const res = await models.rerank(
      query,
      cands.map((c) => data.docText(c.doc)),
      onRerankProgress,
    );
    timings.rerank = res.ms;
    rerank = blend(cands, res.scores, settings.beta);
    final = rerank.slice(0, settings.k).map((r) => ({ doc: r.doc, score: r.blended }));
  }
  return { ...(partial as SearchRun), rerank, final, timings };
}

