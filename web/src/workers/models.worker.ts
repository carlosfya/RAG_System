/// <reference lib="webworker" />
// Runs both neural models off the main thread with transformers.js (ONNX Runtime Web, WASM).
import {
  AutoModelForSequenceClassification,
  AutoTokenizer,
  env,
  pipeline,
  type FeatureExtractionPipeline,
  type PreTrainedModel,
  type PreTrainedTokenizer,
} from '@huggingface/transformers';

env.allowLocalModels = false;

type Req =
  | { id: number; type: 'load'; embedder: string; reranker: string }
  | { id: number; type: 'embed'; text: string; pooling: 'cls' | 'mean' }
  | { id: number; type: 'rerank'; query: string; docs: string[] }
  | { id: number; type: 'tokenize'; model: 'embedder' | 'reranker'; text: string; pair?: string };

let embedder: FeatureExtractionPipeline | null = null;
let ceTok: PreTrainedTokenizer | null = null;
let ceModel: PreTrainedModel | null = null;

const post = (msg: unknown) => (self as DedicatedWorkerGlobalScope).postMessage(msg);

function progress(id: number, model: string) {
  return (p: { status: string; file?: string; progress?: number; loaded?: number; total?: number }) => {
    if (p.status === 'progress' || p.status === 'done') {
      post({ id, type: 'progress', model, file: p.file, loaded: p.loaded ?? 0, total: p.total ?? 0, status: p.status });
    }
  };
}

self.onmessage = async (e: MessageEvent<Req>) => {
  const req = e.data;
  try {
    if (req.type === 'load') {
      const [emb, tok, model] = await Promise.all([
        embedder ??
          (pipeline('feature-extraction', req.embedder, {
            dtype: 'q8',
            progress_callback: progress(req.id, 'embedder'),
          }) as Promise<FeatureExtractionPipeline>),
        ceTok ?? AutoTokenizer.from_pretrained(req.reranker),
        ceModel ??
          AutoModelForSequenceClassification.from_pretrained(req.reranker, {
            dtype: 'q8',
            progress_callback: progress(req.id, 'reranker'),
          }),
      ]);
      embedder = emb;
      ceTok = tok;
      ceModel = model;
      post({ id: req.id, type: 'done' });
    } else if (req.type === 'embed') {
      const t0 = performance.now();
      const out = await embedder!(req.text, { pooling: req.pooling, normalize: true });
      post({ id: req.id, type: 'done', vector: new Float32Array(out.data as Float32Array), ms: performance.now() - t0 });
    } else if (req.type === 'tokenize') {
      // Real sub-word pieces + ids, so the walkthrough shows exactly what the transformer receives.
      const tok = req.model === 'embedder' ? embedder!.tokenizer : ceTok!;
      const tokens = tok.tokenize(req.text, { pair: req.pair ?? null, add_special_tokens: true });
      const ids = tok.encode(req.text, { text_pair: req.pair ?? null });
      post({ id: req.id, type: 'done', ids, tokens });
    } else if (req.type === 'rerank') {
      const t0 = performance.now();
      const scores: number[] = [];
      const batch = 8;
      for (let i = 0; i < req.docs.length; i += batch) {
        const docs = req.docs.slice(i, i + batch);
        const inputs = ceTok!(Array(docs.length).fill(req.query), { text_pair: docs, padding: true, truncation: true });
        const { logits } = await ceModel!(inputs);
        scores.push(...(logits.data as Float32Array));
        post({ id: req.id, type: 'rerank-progress', done: Math.min(i + batch, req.docs.length), total: req.docs.length });
      }
      post({ id: req.id, type: 'done', scores, ms: performance.now() - t0 });
    }
  } catch (err) {
    post({ id: req.id, type: 'error', error: String((err as Error)?.message ?? err) });
  }
};
