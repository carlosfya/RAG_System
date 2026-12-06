// Runs the real pipeline for the walkthrough's query and gathers every intermediate number a scene
// needs: raw tokenisation, postings, a full BM25 breakdown, real WordPiece tokens, the query's exact
// position in the 3-D PCA space, cross-encoder inputs, and ground-truth metrics when available.
import type { DocExplanation } from '../lib/bm25';
import type { AppData } from '../lib/data';
import { search } from '../lib/engine';
import { mrrAtK, ndcgAtK, recallAtK } from '../lib/metrics';
import { models } from '../lib/models';
import { STOPWORDS } from '../lib/tokenizer';
import type { SearchRun } from '../lib/types';

export interface Pca {
  mean: number[];
  components: number[][];
  scale: number;
  explained: number[];
  coords: number[];
}

let pcaPromise: Promise<Pca> | null = null;
export function loadPca(): Promise<Pca> {
  pcaPromise ??= fetch(`${import.meta.env.BASE_URL}data/pca.json`).then((r) => {
    if (!r.ok) throw new Error('Failed to load pca.json');
    return r.json();
  });
  return pcaPromise;
}

export interface RawWord {
  original: string; // as typed, including punctuation
  lower: string;
  pieces: { text: string; kept: boolean; reason?: 'stopword' | 'short' }[];
}

export interface ExplainData {
  data: AppData;
  query: string;
  run: SearchRun;
  words: RawWord[];
  terms: { term: string; idf: number; df: number }[]; // unique kept terms, in query order
  postings: Int32Array[]; // per unique term
  bm25Doc: DocExplanation; // breakdown for the #1 BM25 document
  bm25Positive: number; // docs with a non-zero BM25 score
  wp: { tokens: string[]; ids: number[] };
  ce: { tokens: string[]; ids: number[]; doc: number };
  qVec: Float32Array;
  denseDocVec: Float32Array; // #1 dense document's vector (dequantised int8)
  pca: Pca;
  qPca: [number, number, number];
  relevant: Set<number> | null;
  metrics: { ndcg: number; recall: number; mrr: number; ranks: number[] } | null;
  timings: Record<string, number>;
  corpusWords: number;
  farDoc: { doc: number; score: number }; // the least similar document, for contrast
}

let corpusWordsCache = 0;

export async function prepareExplain(data: AppData, query: string, onStatus: (s: string) => void): Promise<ExplainData> {
  const { manifest } = data;
  onStatus('Running BM25, the embedding model and fusion…');
  const pca = await loadPca();
  const settings = {
    mode: 'convex' as const,
    alpha: manifest.best_alpha,
    rerank: true,
    rerankDepth: manifest.rerank_depth,
    beta: manifest.best_beta,
    k: 10,
  };
  const run = await search(data, query, settings, (_p, stage) => {
    if (stage === 'retrieved') onStatus('Cross-encoder rereading the top 20 candidates…');
  });

  const words: RawWord[] = query
    .split(/\s+/)
    .filter(Boolean)
    .map((original) => {
      const lower = original.toLowerCase();
      const pieces = lower
        .split(/[^a-z0-9]+/)
        .filter(Boolean)
        .map((text) => {
          if (text.length <= 1) return { text, kept: false, reason: 'short' as const };
          if (STOPWORDS.has(text)) return { text, kept: false, reason: 'stopword' as const };
          return { text, kept: true };
        });
      return { original, lower, pieces };
    });

  const seen = new Set<string>();
  const terms = run.terms.filter((t) => (seen.has(t.term) ? false : (seen.add(t.term), true)));
  const postings = terms.map((t) => data.bm25.postings(t.term));
  const bm25Doc = data.bm25.explainDoc(query, run.bm25[0]?.doc ?? 0);
  const all = data.bm25.scores(query);
  let bm25Positive = 0;
  for (const v of all) if (v > 0) bm25Positive++;

  onStatus('Tokenising with the real WordPiece vocabularies…');
  const wp = await models.tokenize('embedder', manifest.embedder.query_prefix + query);
  const ceDoc = run.rerank?.[0]?.doc ?? run.fused[0].doc;
  const ce = await models.tokenize('reranker', query, data.docText(ceDoc));

  const qVec = run.queryVec;
  const dense = data.store.scores(qVec);
  let far = 0;
  for (let i = 1; i < dense.length; i++) if (dense[i] < dense[far]) far = i;
  if (!corpusWordsCache) for (let i = 0; i < data.corpus.texts.length; i++) corpusWordsCache += data.docText(i).split(/\s+/).length;
  const qPca = pca.components.map((c) => {
    let s = 0;
    for (let j = 0; j < c.length; j++) s += (qVec[j] - pca.mean[j]) * c[j];
    return s / pca.scale;
  }) as [number, number, number];

  const match = data.queries.find((q) => q.text.trim().toLowerCase() === query.trim().toLowerCase());
  const relevant = match ? new Set(match.relevant) : null;
  const finalIds = run.final.map((f) => f.doc);
  const metrics = relevant
    ? {
        ndcg: ndcgAtK(finalIds, relevant, 10),
        recall: recallAtK(finalIds, relevant, 10),
        mrr: mrrAtK(finalIds, relevant, 10),
        ranks: finalIds.map((d, i) => (relevant.has(d) ? i + 1 : 0)).filter(Boolean),
      }
    : null;

  return {
    data,
    query,
    run: { ...run, relevant: relevant ?? undefined },
    words,
    terms,
    postings,
    bm25Doc,
    bm25Positive,
    wp,
    ce: { ...ce, doc: ceDoc },
    qVec,
    denseDocVec: data.store.vector(run.dense[0].doc),
    pca,
    qPca,
    relevant,
    metrics,
    timings: run.timings,
    corpusWords: corpusWordsCache,
    farDoc: { doc: far, score: dense[far] },
  };
}
