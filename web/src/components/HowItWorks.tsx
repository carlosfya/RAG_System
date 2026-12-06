import type { EvalData, Manifest } from '../lib/types';

export default function HowItWorks({ manifest, evalData }: { manifest: Manifest; evalData: EvalData }) {
  return (
    <section id="how">
      <div className="section-head">
        <span className="eyebrow">03 · Architecture</span>
        <h2>How it is built</h2>
        <p className="muted">
          Heavy work happens once, offline, in Python. The browser only embeds the query, searches pre-computed int8
          vectors and reranks a few dozen candidates — so the whole system is a static site that runs on GitHub Pages.
        </p>
      </div>
      <div className="arch">
        <div className="card">
          <h3>Offline · Python pipeline</h3>
          <p className="sub">
            <code>pipeline/build.py</code> — sentence-transformers, UMAP, scikit-learn
          </p>
          <div className="flow">
            <div className="node">
              <b>Load corpus & relevance judgements</b>BEIR SciFact: {evalData.dataset.docs.toLocaleString()} abstracts,{' '}
              {evalData.dataset.queries} test claims
            </div>
            <div className="arrow">↓</div>
            <div className="node">
              <b>Embed every document</b>
              {manifest.embedder.python} (384-d, CLS pooling, L2-normalised) · baseline {evalData.settings.embedders.minilm}
            </div>
            <div className="arrow">↓</div>
            <div className="node">
              <b>Quantise to int8</b>per-vector symmetric scale — {(evalData.quantization.fp32_bytes / 1e6).toFixed(1)} MB →{' '}
              {(evalData.quantization.int8_bytes / 1e6).toFixed(1)} MB
            </div>
            <div className="arrow">↓</div>
            <div className="node">
              <b>Tune on dev, evaluate on test</b>α (fusion) and β (rerank blend) chosen on {evalData.dataset.dev_queries}{' '}
              training claims; {evalData.configs.length} pipelines then scored on the {evalData.dataset.queries} test claims →
              Recall@k, MRR, nDCG, MAP
            </div>
            <div className="arrow">↓</div>
            <div className="node">
              <b>Project & label</b>UMAP (cosine, 15 neighbours) · k-means topics named with c-TF-IDF
            </div>
          </div>
        </div>
        <div className="card">
          <h3>Online · in your browser</h3>
          <p className="sub">React + TypeScript · transformers.js (ONNX Runtime Web) in a Web Worker</p>
          <div className="flow">
            <div className="node">
              <b>Query</b>“{manifest.embedder.query_prefix.trim()} …” instruction prefix, as bge expects
            </div>
            <div className="arrow">↓ in parallel</div>
            <div className="node" style={{ borderLeftColor: 'var(--series-1)' }}>
              <b>BM25 (k1 = {manifest.bm25.k1}, b = {manifest.bm25.b})</b>inverted index built on page load; same tokenizer as
              the Python side, verified by parity tests
            </div>
            <div className="node" style={{ borderLeftColor: 'var(--series-2)' }}>
              <b>Dense retrieval</b>
              {manifest.embedder.browser} (q8) → exact inner-product search over {manifest.count.toLocaleString()} int8
              vectors
            </div>
            <div className="arrow">↓</div>
            <div className="node" style={{ borderLeftColor: 'var(--series-3)' }}>
              <b>Fusion</b>min-max convex combination (α = {manifest.best_alpha}) or Reciprocal Rank Fusion (k ={' '}
              {manifest.rrf_k})
            </div>
            <div className="arrow">↓</div>
            <div className="node" style={{ borderLeftColor: 'var(--series-4)' }}>
              <b>Rerank</b>
              {manifest.reranker.browser} cross-encoder (q8) on the top {manifest.rerank_depth}, blended with the first-stage
              score (β = {manifest.best_beta})
            </div>
            <div className="arrow">↓</div>
            <div className="node">
              <b>Generate (optional)</b>Claude (native citations) or Gemini, bring-your-own key
            </div>
          </div>
        </div>
      </div>

      <h3 style={{ margin: '32px 0 12px' }}>The metrics, briefly</h3>
      <div className="metric-defs">
        <div className="card">
          <h3>Recall@k</h3>
          <code>|relevant ∩ top-k| / |relevant|</code>
          <p className="muted small">Did we find it at all? Sets the ceiling for everything downstream.</p>
        </div>
        <div className="card">
          <h3>MRR@10</h3>
          <code>mean(1 / rank of first relevant)</code>
          <p className="muted small">How soon is the first good passage? Matters when the LLM reads only a few.</p>
        </div>
        <div className="card">
          <h3>nDCG@10</h3>
          <code>Σ rel_i / log₂(i+1) ÷ ideal</code>
          <p className="muted small">Rewards relevant documents near the top, normalised to [0, 1]. BEIR's headline metric.</p>
        </div>
        <div className="card">
          <h3>MAP@100</h3>
          <code>mean over queries of avg. precision</code>
          <p className="muted small">Precision averaged at every relevant hit — sensitive to the whole ranking.</p>
        </div>
      </div>
    </section>
  );
}
