// Runs the real pipeline for the walkthrough's query and gathers every intermediate number a scene
// needs: raw tokenisation, postings, a full BM25 breakdown, real WordPiece tokens, the query's exact
// position in the 3-D PCA space, cross-encoder inputs, and ground-truth metrics when available.
import { answerFor, type StoredAnswer } from '../lib/answerCache';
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
  wp: { tokens: string[]; ids: number[]; prefix: number }; // prefix = tokens of the instruction prefix after [CLS]
  ce: { tokens: string[]; ids: number[]; doc: number };
  qVec: Float32Array;
  // Real self-attention of the embedder on prefix+query, averaged over heads:
  // data[l*seq*seq + i*seq + j] = how much token i attends to token j in layer l+1.
  attn: { layers: number; seq: number; data: Float32Array } | null;
  denseDocVec: Float32Array; // #1 dense document's vector (dequantised int8)
  pca: Pca;
  qPca: [number, number, number];
  relevant: Set<number> | null;
  metrics: { ndcg: number; recall: number; mrr: number; ranks: number[] } | null;
  // What the evaluation scene grades, always with real labels. For a benchmark claim it is this run;
  // for a custom query (no labels) it is a real run of the labelled claim closest to it, named in `claim`.
  grade: { claim: string | null; finalIds: number[]; relevant: Set<number>; ranks: number[] };
  timings: Record<string, number>;
  corpusWords: number;
  farDoc: { doc: number; score: number }; // the least similar document, for contrast
  // Real answer for the final scene: cached, generated with the visitor's key, or null (no key).
  answer: () => Promise<StoredAnswer | null>; // lazy: the API is only called when the final scene is reached
}

let corpusWordsCache = 0;

function once<T>(f: () => T): () => T {
  let v: { r: T } | null = null;
  return () => (v ??= { r: f() }).r;
}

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
  const wpRaw = await models.tokenize('embedder', manifest.embedder.query_prefix + query);
  const wpPre = await models.tokenize('embedder', manifest.embedder.query_prefix.trim());
  const wp = { ...wpRaw, prefix: wpPre.tokens.length - 2 };
  const ceDoc = run.rerank?.[0]?.doc ?? run.fused[0].doc;
  const ce = await models.tokenize('reranker', query, data.docText(ceDoc));
  onStatus('Reading the real attention weights of the embedding model…');
  const attn = await models.attention(manifest.embedder.query_prefix + query).catch(() => null);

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

  let grade: ExplainData['grade'];
  if (relevant) grade = { claim: null, finalIds, relevant, ranks: metrics!.ranks };
  else {
    // Closest labelled claim = the one whose relevant abstracts are most similar to this query.
    let best = data.queries[0];
    let bestS = -Infinity;
    for (const q of data.queries) for (const d of q.relevant) if (dense[d] > bestS) [bestS, best] = [dense[d], q];
    onStatus('Grading: running the closest labelled benchmark claim…');
    const r2 = await search(data, best.text, settings);
    const ids = r2.final.map((f) => f.doc);
    const rel = new Set(best.relevant);
    grade = { claim: best.text, finalIds: ids, relevant: rel, ranks: ids.map((d, i) => (rel.has(d) ? i + 1 : 0)).filter(Boolean) };
  }

  return {
    grade,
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
    attn: attn && attn.seq === wp.tokens.length ? attn : null,
    denseDocVec: data.store.vector(run.dense[0].doc),
    pca,
    qPca,
    relevant,
    metrics,
    timings: run.timings,
    corpusWords: corpusWordsCache,
    farDoc: { doc: far, score: dense[far] },
    // Requested the first time the final scene is shown; a failed call falls back to the placeholder.
    answer: once(() => answerFor(run, data).catch(() => null)),
  };
}
