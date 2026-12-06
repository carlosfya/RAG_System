import { useEffect, useState } from 'react';
import Evaluation from './components/Evaluation';
import { lazy, Suspense } from 'react';
import HowItWorks from './components/HowItWorks';
import Playground from './components/Playground';
const Explainer = lazy(() => import('./explainer/Explainer'));
import { loadData, type AppData } from './lib/data';
import { models, type LoadProgress } from './lib/models';

type Theme = 'light' | 'dark';

function initialTheme(): Theme {
  const saved = localStorage.getItem('theme');
  if (saved === 'light' || saved === 'dark') return saved;
  return matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}

export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [status, setStatus] = useState('Starting…');
  const [error, setError] = useState<string | null>(null);
  const [modelsReady, setModelsReady] = useState(false);
  const [dl, setDl] = useState<Record<string, LoadProgress>>({});
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [pendingQuery, setPendingQuery] = useState<string | null>(null);
  const [route, setRoute] = useState(() => (location.hash.startsWith('#/explain') ? 'explain' : 'main'));

  useEffect(() => {
    const onHash = () => {
      const next = location.hash.startsWith('#/explain') ? 'explain' : 'main';
      setRoute(next);
      if (next === 'explain') window.scrollTo({ top: 0 });
      else {
        const id = location.hash.slice(1);
        // the main sections mount on the next frame when coming back from the walkthrough
        requestAnimationFrame(() => (id ? document.getElementById(id)?.scrollIntoView() : window.scrollTo({ top: 0 })));
      }
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('theme', theme);
  }, [theme]);

  useEffect(() => {
    loadData(setStatus)
      .then((d) => {
        setData(d);
        return models.load(d.manifest.embedder.browser, d.manifest.reranker.browser, (p) =>
          setDl((prev) => ({ ...prev, [`${p.model}/${p.file}`]: p })),
        );
      })
      .then(() => setModelsReady(true))
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  if (error) {
    return (
      <div className="loader">
        <h2>Something went wrong</h2>
        <p className="muted">{error}</p>
      </div>
    );
  }
  if (!data) {
    return (
      <div className="loader">
        <h2>RAG, visualised</h2>
        <p className="muted">{status}</p>
        <div className="progress">
          <div style={{ width: '40%' }} />
        </div>
      </div>
    );
  }

  const loaded = Object.values(dl).reduce((a, p) => a + p.loaded, 0);
  const total = Object.values(dl).reduce((a, p) => a + p.total, 0);
  const by = Object.fromEntries(data.evalData.configs.map((c) => [c.id, c.metrics]));

  return (
    <>
      <nav className="nav">
        <span className="brand">
          <svg width="20" height="20" viewBox="0 0 32 32" aria-hidden>
            <circle cx="9" cy="16" r="5" fill="var(--series-1)" />
            <circle cx="22" cy="9" r="4" fill="var(--series-2)" />
            <circle cx="22" cy="23" r="4" fill="var(--series-3)" />
          </svg>
          RAG, visualised
        </span>
        <div className="links">
          <a href="#/explain" className={route === 'explain' ? 'active' : ''}>
            ▶ Walkthrough
          </a>
          <a href="#playground">Playground</a>
          <a href="#evaluation">Evaluation</a>
          <a href="#how">Architecture</a>
          <a href="https://github.com/carlosfya/RAG_System" target="_blank" rel="noreferrer">
            GitHub
          </a>
        </div>
        <button className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle colour theme">
          {theme === 'dark' ? '☀︎ Light' : '☾ Dark'}
        </button>
      </nav>
      {route === 'explain' ? (
        <main>
          <Suspense fallback={<div className="loader">Loading the walkthrough…</div>}>
            <Explainer data={data} modelsReady={modelsReady} dark={theme === 'dark'} />
          </Suspense>
        </main>
      ) : (
      <main>
        <header className="hero">
          <div>
            <span className="eyebrow">Retrieval-Augmented Generation · end to end</span>
            <h1>
              See what happens <span>between the question and the answer</span>
            </h1>
            <p className="lead">
              An interactive RAG system over {data.evalData.dataset.docs.toLocaleString()} biomedical abstracts. Vector
              embeddings, hybrid lexical + semantic search, cross-encoder reranking and a rigorous retrieval evaluation —
              each step made visible, all of it running locally in your browser.
            </p>
            <div className="pills">
              {['Vector embeddings', 'BM25', 'Hybrid search', 'Cross-encoder reranking', 'Recall@k · MRR · nDCG', 'UMAP', 'transformers.js', 'int8 quantisation'].map(
                (p) => (
                  <span className="pill" key={p}>
                    {p}
                  </span>
                ),
              )}
            </div>
            <a className="btn primary hero-cta" href="#/explain">
              ▶ Watch the animated walkthrough
            </a>
            {!modelsReady && (
              <div style={{ marginTop: 20, maxWidth: 520 }}>
                <div className="small muted">
                  Downloading the embedding model and reranker (~{total ? (total / 1e6).toFixed(0) : '…'} MB, cached after the
                  first visit)…
                </div>
                <div className="progress">
                  <div style={{ width: `${total ? (loaded / total) * 100 : 5}%` }} />
                </div>
              </div>
            )}
          </div>
          <div className="stat-row">
            <div className="stat">
              <div className="value">{by['hybrid_convex+ce_mix']['ndcg@10'].toFixed(3)}</div>
              <div className="label">nDCG@10 · hybrid + rerank (final)</div>
            </div>
            <div className="stat">
              <div className="value">{by['bm25']['ndcg@10'].toFixed(3)}</div>
              <div className="label">nDCG@10 · BM25 baseline</div>
            </div>
            <div className="stat">
              <div className="value">{by['hybrid_convex']['recall@100'].toFixed(3)}</div>
              <div className="label">Recall@100 · hybrid first stage</div>
            </div>
            <div className="stat">
              <div className="value">0 servers</div>
              <div className="label">static site · models run client-side</div>
            </div>
          </div>
        </header>

        <Playground
          data={data}
          modelsReady={modelsReady}
          dark={theme === 'dark'}
          pendingQuery={pendingQuery}
          clearPending={() => setPendingQuery(null)}
        />
        <Evaluation
          evalData={data.evalData}
          queries={data.queries}
          onPickQuery={(q) => {
            setPendingQuery(q);
            document.getElementById('playground')?.scrollIntoView({ behavior: 'smooth' });
          }}
        />
        <HowItWorks manifest={data.manifest} evalData={data.evalData} />
      </main>
      )}
      <footer>
        Built by Carlos Fernández-Yáñez · Data: BEIR SciFact (CC BY-NC 2.0) · Models: BAAI bge-small-en-v1.5,
        cross-encoder/ms-marco-MiniLM-L-6-v2
      </footer>
    </>
  );
}
