export interface Manifest {
  dim: number;
  count: number;
  embedder: { python: string; browser: string; query_prefix: string; pooling: 'cls' | 'mean' };
  reranker: { python: string; browser: string };
  bm25: { k1: number; b: number };
  rrf_k: number;
  best_alpha: number;
  best_beta: number;
  rerank_depth: number;
}

export interface Corpus {
  ids: string[];
  titles: string[];
  texts: string[];
}

export interface MapData {
  x: number[];
  y: number[];
  cluster: number[];
  clusters: { id: number; terms: string[]; size: number; x: number; y: number }[];
}

export type Metrics = Record<string, number>;

export interface EvalConfig {
  id: string;
  label: string;
  metrics: Metrics;
  recall_curve: number[];
}

export interface EvalData {
  dataset: { name: string; docs: number; queries: number; dev_queries: number; qrels: number };
  settings: {
    first_stage_depth: number;
    rerank_depth: number;
    rrf_k: number;
    bm25: { k1: number; b: number };
    best_alpha: number;
    best_beta: number;
    embedders: Record<string, string>;
    reranker: string;
  };
  configs: EvalConfig[];
  alpha_sweep: Record<'dev' | 'test', { alpha: number; 'ndcg@10': number; 'recall@10': number; 'recall@100': number }[]>;
  beta_sweep: Record<'dev' | 'test', { beta: number; 'ndcg@10': number; 'mrr@10': number }[]>;
  rerank_depth_sweep: {
    depth: number;
    'ce_ndcg@10': number;
    'ce_mrr@10': number;
    'mix_ndcg@10': number;
    'mix_mrr@10': number;
  }[];
  quantization: { fp32_bytes: number; int8_bytes: number; fp32: Metrics; int8: Metrics };
}

export interface TestQuery {
  id: string;
  text: string;
  relevant: number[];
  results: Record<string, { 'ndcg@10': number; first: number | null }>;
}

export type RetrievalMode = 'bm25' | 'dense' | 'rrf' | 'convex';

export interface SearchSettings {
  mode: RetrievalMode;
  alpha: number;
  rerank: boolean;
  rerankDepth: number;
  beta: number; // weight of the cross-encoder when blending with the first-stage score (1 = pure CE)
  k: number;
}

export interface RankedDoc {
  doc: number;
  score: number;
}

export interface RerankRow {
  doc: number;
  before: number; // 1-based rank before the cross-encoder
  after: number; // 1-based rank after
  ce: number; // cross-encoder logit
  first: number; // first-stage score
  blended: number; // beta * minmax(ce) + (1 - beta) * minmax(first)
}

export interface SearchRun {
  query: string;
  settings: SearchSettings;
  terms: { term: string; idf: number; df: number }[];
  queryVec: Float32Array;
  bm25: RankedDoc[];
  dense: RankedDoc[];
  fused: RankedDoc[]; // first-stage ranking actually used (depends on mode)
  rrfParts?: Map<number, { bm25?: number; dense?: number }>; // per-doc contribution of each signal to the fused score
  rerank?: RerankRow[];
  final: RankedDoc[];
  timings: Record<string, number>;
  relevant?: Set<number>;
}
