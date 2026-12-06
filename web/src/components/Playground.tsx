import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { AppData } from '../lib/data';
import { search } from '../lib/engine';
import type { RetrievalMode, SearchRun, SearchSettings } from '../lib/types';
import { Answer } from './Answer';
import EmbeddingMap from './EmbeddingMap';
import { Results } from './Results';
import { FusionBars, RerankSlope, RetrieverCompare, TermsPanel, VectorStrip } from './stages';

const MODES: { id: RetrievalMode; label: string }[] = [
  { id: 'bm25', label: 'BM25' },
  { id: 'dense', label: 'Dense' },
  { id: 'rrf', label: 'Hybrid · RRF' },
  { id: 'convex', label: 'Hybrid · α' },
];

interface Props {
  data: AppData;
  modelsReady: boolean;
  dark: boolean;
  pendingQuery: string | null;
  clearPending: () => void;
}

export default function Playground({ data, modelsReady, dark, pendingQuery, clearPending }: Props) {
  const [query, setQuery] = useState('');
  const [settings, setSettings] = useState<SearchSettings>({
    mode: 'convex',
    alpha: data.manifest.best_alpha,
    rerank: true,
    rerankDepth: data.manifest.rerank_depth,
    beta: data.manifest.best_beta,
    k: 10,
  });
  const [run, setRun] = useState<SearchRun | null>(null);
  const [stage, setStage] = useState<'idle' | 'embedding' | 'reranking' | 'done'>('idle');
  const [rr, setRr] = useState({ done: 0, total: 0 });
  const [hovered, setHovered] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);

  // Showcase queries: test queries where reranking helps the most, so the slope chart has a story to tell.
  const examples = useMemo(() => {
    const gain = data.queries
      .map((q) => ({
        q,
        g: q.results['hybrid_convex+ce_mix']['ndcg@10'] - q.results['hybrid_convex']['ndcg@10'],
      }))
      .filter((x) => x.q.text.length < 90)
      .sort((a, b) => b.g - a.g);
    return gain.slice(0, 5).map((x) => x.q.text);
  }, [data]);

  const queryIndex = useMemo(() => new Map(data.queries.map((q) => [q.text.trim().toLowerCase(), q])), [data]);

  const runSearch = useCallback(
    async (q: string, s: SearchSettings) => {
      if (!q.trim() || !modelsReady) return;
      const my = ++seq.current;
      setError(null);
      setStage('embedding');
      setRr({ done: 0, total: s.rerank ? s.rerankDepth : 0 });
      const test = queryIndex.get(q.trim().toLowerCase());
      const relevant = test ? new Set(test.relevant) : undefined;
      try {
        const result = await search(
          data,
          q.trim(),
          s,
          (partial) => {
            if (my !== seq.current) return;
            setRun({ ...(partial as SearchRun), final: partial.fused!.slice(0, s.k), relevant, rerank: undefined });
            if (s.rerank) setStage('reranking');
          },
          (done, total) => my === seq.current && setRr({ done, total }),
        );
        if (my !== seq.current) return;
        setRun({ ...result, relevant });
        setStage('done');
      } catch (e) {
        setError((e as Error).message);
        setStage('idle');
      }
    },
    [data, modelsReady, queryIndex],
  );

  // Re-run when settings change (debounced for sliders).
  useEffect(() => {
    if (!run) return;
    const h = setTimeout(() => runSearch(run.query, settings), 250);
    return () => clearTimeout(h);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings]);

  // A query sent from elsewhere (e.g. clicking a dot in the evaluation scatter).
  useEffect(() => {
    if (pendingQuery && modelsReady) {
      setQuery(pendingQuery);
      runSearch(pendingQuery, settings);
      clearPending();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingQuery, modelsReady]);

  // Run a first example as soon as the models are ready, so the page is never empty.
  useEffect(() => {
    if (modelsReady && !run && !pendingQuery && examples[0]) {
      setQuery(examples[0]);
      runSearch(examples[0], settings);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelsReady]);

  const pick = (q: string) => {
    setQuery(q);
    runSearch(q, settings);
  };
  const random = () => pick(data.queries[Math.floor(Math.random() * data.queries.length)].text);
  const set = <K extends keyof SearchSettings>(k: K, v: SearchSettings[K]) => setSettings((s) => ({ ...s, [k]: v }));
  const t = run?.timings ?? {};
  const fmt = (ms?: number) => (ms === undefined ? '—' : ms < 1 ? '<1 ms' : `${ms.toFixed(0)} ms`);
  const hybrid = settings.mode === 'rrf' || settings.mode === 'convex';

  return (
    <section id="playground">
      <div className="section-head">
        <span className="eyebrow">01 · Playground</span>
        <h2>Ask a scientific question and watch every stage of retrieval</h2>
        <p className="muted">
          Everything below runs in your browser: a quantised <b>bge-small</b> embedding model, a BM25 index built on
          page load, rank fusion and an <b>MS MARCO MiniLM cross-encoder</b> reranker — no server involved. Pick a
          SciFact test claim to see ground-truth relevance, or type your own (English works best).
        </p>
      </div>

      <form
        className="searchbar"
        onSubmit={(e) => {
          e.preventDefault();
          runSearch(query, settings);
        }}
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={modelsReady ? 'e.g. Vitamin D deficiency increases the risk of multiple sclerosis' : 'Loading models…'}
          aria-label="Query"
        />
        <button className="btn" disabled={!modelsReady || stage === 'embedding'}>
          Search
        </button>
      </form>
      <div className="examples">
        {examples.map((q) => (
          <button key={q} className="chip" onClick={() => pick(q)} disabled={!modelsReady}>
            {q}
          </button>
        ))}
        <button className="chip" onClick={random} disabled={!modelsReady}>
          🎲 random test query
        </button>
      </div>

      <div className="controls">
        <div className="control">
          <label>Retrieval</label>
          <div className="segmented" role="radiogroup">
            {MODES.map((m) => (
              <button key={m.id} className={settings.mode === m.id ? 'on' : ''} onClick={() => set('mode', m.id)} role="radio" aria-checked={settings.mode === m.id}>
                {m.label}
              </button>
            ))}
          </div>
        </div>
        {settings.mode === 'convex' && (
          <div className="control">
            <label htmlFor="alpha">α (dense weight)</label>
            <input id="alpha" type="range" min={0} max={1} step={0.05} value={settings.alpha} onChange={(e) => set('alpha', +e.target.value)} />
            <span className="num">{settings.alpha.toFixed(2)}</span>
          </div>
        )}
        <div className="control">
          <label className="toggle">
            <input type="checkbox" checked={settings.rerank} onChange={(e) => set('rerank', e.target.checked)} />
            Cross-encoder rerank
          </label>
        </div>
        {settings.rerank && (
          <div className="control">
            <label htmlFor="depth">candidates</label>
            <input id="depth" type="range" min={10} max={50} step={5} value={settings.rerankDepth} onChange={(e) => set('rerankDepth', +e.target.value)} />
            <span className="num">{settings.rerankDepth}</span>
          </div>
        )}
        {settings.rerank && (
          <div className="control" title="Final score = β·cross-encoder + (1−β)·first stage (both min-max normalised). β = 1 is pure reranking.">
            <label htmlFor="beta">β (CE weight)</label>
            <input id="beta" type="range" min={0} max={1} step={0.1} value={settings.beta} onChange={(e) => set('beta', +e.target.value)} />
            <span className="num">{settings.beta.toFixed(1)}</span>
          </div>
        )}
        <div className="control">
          <label htmlFor="k">top-k</label>
          <input id="k" type="range" min={3} max={10} step={1} value={settings.k} onChange={(e) => set('k', +e.target.value)} />
          <span className="num">{settings.k}</span>
        </div>
      </div>

      <div className="pipeline" aria-label="Pipeline progress">
        <Stage n={1} title="Embed query" ms={fmt(t.embed)} state={stage === 'embedding' ? 'active' : run ? 'done' : 'idle'} />
        <Stage n={2} title="BM25 ‖ vector search" ms={`${fmt(t.bm25)} · ${fmt(t.dense)}`} state={run ? 'done' : 'idle'} />
        <Stage n={3} title="Rank fusion" ms={hybrid ? fmt(t.fuse) : 'skipped'} state={!hybrid ? 'skipped' : run ? 'done' : 'idle'} />
        <Stage
          n={4}
          title="Cross-encoder rerank"
          ms={!settings.rerank ? 'skipped' : stage === 'reranking' ? `${rr.done}/${rr.total} pairs` : fmt(t.rerank)}
          state={!settings.rerank ? 'skipped' : stage === 'reranking' ? 'active' : run?.rerank ? 'done' : 'idle'}
          progress={stage === 'reranking' && rr.total ? rr.done / rr.total : undefined}
        />
        <Stage n={5} title="Generate (optional)" ms="Claude or Gemini · your key" state="idle" />
      </div>
      {error && <p style={{ color: 'var(--down)' }}>{error}</p>}

      {run && (
        <>
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="card">
                <h3>1 · How the query is represented</h3>
                <p className="sub">Sparse view (BM25 terms, weighted by rarity) and dense view (a 384-d unit vector).</p>
                <TermsPanel run={run} />
                <div style={{ height: 16 }} />
                <VectorStrip vec={run.queryVec} dark={dark} />
              </div>
              <div className="card">
                <h3>2 · Two retrievers, two opinions</h3>
                <p className="sub">Top 10 of 100 candidates from each first-stage retriever.</p>
                <RetrieverCompare run={run} data={data} hovered={hovered} setHovered={setHovered} />
              </div>
            </div>
            <div className="card" style={{ position: 'sticky', top: 76 }}>
              <h3>Embedding space</h3>
              <p className="sub">
                All 5,183 abstracts projected from 384-d to 2-D with UMAP; nearby points are semantically similar.
                Topic labels come from c-TF-IDF over k-means clusters.
              </p>
              <EmbeddingMap data={data} run={run} hovered={hovered} setHovered={setHovered} dark={dark} />
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h3>3 · Rank fusion</h3>
            <p className="sub">How much of each fused score comes from the lexical and the semantic signal.</p>
            <FusionBars run={run} data={data} />
          </div>

          <div className="grid-2" style={{ marginTop: 16, alignItems: 'start' }}>
            <div className="card">
              <h3>4 · Reranking with a cross-encoder</h3>
              <p className="sub">
                The bi-encoder embeds query and document separately; the cross-encoder reads them <i>together</i> with
                full attention — slower, so it only sees the top {settings.rerankDepth}. Its score is blended with the
                first-stage score (β = {settings.beta.toFixed(1)}, tuned on a held-out dev split), because on its own this
                web-search-trained model is not better than our in-domain retriever — see the evaluation below.
              </p>
              {run.rerank ? (
                <RerankSlope run={run} data={data} hovered={hovered} setHovered={setHovered} />
              ) : (
                <p className="muted small">
                  {settings.rerank ? `Scoring ${rr.done}/${rr.total} query–document pairs…` : 'Reranking is off.'}
                </p>
              )}
            </div>
            <div className="card">
              <h3>Final top {settings.k}</h3>
              <p className="sub">What would be passed to the language model as context. Click a result to expand it.</p>
              <Results run={run} data={data} hovered={hovered} setHovered={setHovered} />
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h3>5 · Generate a grounded answer</h3>
            <p className="sub">The “G” in RAG — Claude or Gemini answers using only the retrieved passages, with citations.</p>
            <Answer run={run} data={data} />
          </div>
        </>
      )}
    </section>
  );
}

function Stage({
  n,
  title,
  ms,
  state,
  progress,
}: {
  n: number;
  title: string;
  ms: string;
  state: 'idle' | 'active' | 'done' | 'skipped';
  progress?: number;
}) {
  return (
    <div className={`stage ${state}`}>
      <div className="n">STEP {n}</div>
      <div className="t">{title}</div>
      <div className="ms">{ms}</div>
      <div className="bar">
        <div style={{ width: `${state === 'done' ? 100 : state === 'active' ? (progress ?? 0.35) * 100 : 0}%` }} />
      </div>
    </div>
  );
}
