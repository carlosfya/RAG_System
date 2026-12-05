import { scaleLinear } from 'd3-scale';
import { useMemo, useState } from 'react';
import type { EvalData, TestQuery } from '../lib/types';
import { LineChart, SERIES, Tooltip, useWidth } from './charts';

const COLS: { key: string; label: string }[] = [
  { key: 'ndcg@10', label: 'nDCG@10' },
  { key: 'mrr@10', label: 'MRR@10' },
  { key: 'recall@1', label: 'R@1' },
  { key: 'recall@5', label: 'R@5' },
  { key: 'recall@10', label: 'R@10' },
  { key: 'recall@100', label: 'R@100' },
  { key: 'precision@1', label: 'P@1' },
  { key: 'map@100', label: 'MAP' },
];

export default function Evaluation({
  evalData,
  queries,
  onPickQuery,
}: {
  evalData: EvalData;
  queries: TestQuery[];
  onPickQuery: (q: string) => void;
}) {
  const by = Object.fromEntries(evalData.configs.map((c) => [c.id, c]));
  const final = by['hybrid_convex+ce_mix'].metrics;
  const bm25 = by['bm25'].metrics;
  const dense = by['dense_bge'].metrics;
  const hyb = by['hybrid_convex'].metrics;
  const pureCe = by['hybrid_convex+ce'].metrics;
  const q = evalData.quantization;
  const { best_alpha: alpha, best_beta: beta } = evalData.settings;
  const pct = (a: number, b: number) => `${a >= b ? '+' : ''}${(((a - b) / b) * 100).toFixed(1)}%`;
  const devTest = <T extends Record<string, number>>(
    sweep: Record<'dev' | 'test', T[]>,
    x: keyof T,
    y: keyof T,
    color: string,
    label: string,
  ) => [
    { id: `${label}-test`, label: `${label} · test`, color, values: sweep.test.map((p) => ({ x: p[x], y: p[y] })) },
    { id: `${label}-dev`, label: `${label} · dev (tuning)`, color, dashed: true, values: sweep.dev.map((p) => ({ x: p[x], y: p[y] })) },
  ];

  return (
    <section id="evaluation">
      <div className="section-head">
        <span className="eyebrow">02 · Retrieval evaluation</span>
        <h2>Measured, not guessed: {evalData.configs.length} pipelines on {evalData.dataset.queries} held-out queries</h2>
        <p className="muted">
          Offline evaluation on <b>{evalData.dataset.name}</b> ({evalData.dataset.docs.toLocaleString()} abstracts,{' '}
          {evalData.dataset.qrels} expert relevance judgements). Hyper-parameters (fusion weight α, reranker blend β) are
          tuned on a separate dev split of {evalData.dataset.dev_queries} training claims and only then scored on the test
          set — so the numbers are not overfitted. Produced by <code>pipeline/build.py</code> with the same models that run
          in the playground.
        </p>
      </div>

      <div className="grid-3" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))' }}>
        <div className="stat">
          <div className="label">Final pipeline nDCG@10</div>
          <div className="value">{final['ndcg@10'].toFixed(3)}</div>
          <div className="small">
            <span className="delta-up">{pct(final['ndcg@10'], bm25['ndcg@10'])}</span> <span className="muted">vs. BM25 · </span>
            <span className="delta-up">{pct(final['ndcg@10'], dense['ndcg@10'])}</span> <span className="muted">vs. dense</span>
          </div>
        </div>
        <div className="stat">
          <div className="label">Hybrid recall ceiling (R@100)</div>
          <div className="value">{hyb['recall@100'].toFixed(3)}</div>
          <div className="small muted">
            vs. {bm25['recall@100'].toFixed(3)} BM25 · {dense['recall@100'].toFixed(3)} dense
          </div>
        </div>
        <div className="stat">
          <div className="label">Cross-encoder alone vs. blended</div>
          <div className="value">
            {pureCe['ndcg@10'].toFixed(3)} → {final['ndcg@10'].toFixed(3)}
          </div>
          <div className="small muted">
            plain reranking {pureCe['ndcg@10'] < hyb['ndcg@10'] ? 'hurts' : 'helps'} ({pct(pureCe['ndcg@10'], hyb['ndcg@10'])}); blending
            fixes it
          </div>
        </div>
        <div className="stat">
          <div className="label">int8 vectors: size vs. quality</div>
          <div className="value">{(q.fp32_bytes / q.int8_bytes).toFixed(1)}× smaller</div>
          <div className="small muted">
            nDCG@10 {q.fp32['ndcg@10'].toFixed(3)} → {q.int8['ndcg@10'].toFixed(3)} ({(q.int8_bytes / 1e6).toFixed(1)} MB shipped)
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h3>Leaderboard</h3>
        <p className="sub">
          Click a column to sort (nDCG@10 is BEIR's headline metric); the best value of each column is in bold. Rerankers score the top{' '}
          {evalData.settings.rerank_depth} candidates.
        </p>
        <Leaderboard evalData={evalData} />
      </div>

      <div className="grid-2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Recall@k — how much of the answer is in the candidate pool?</h3>
          <p className="sub">
            Recall at depth k bounds what any reranker or LLM can do: a document that is not retrieved can never be used.
          </p>
          <LineChart
            xLabel="k (documents retrieved, log scale)"
            yLabel="Recall@k"
            xLog
            xTicks={[1, 2, 5, 10, 20, 50, 100]}
            formatY={(v) => v.toFixed(2)}
            series={['bm25', 'dense_bge', 'hybrid_convex', 'hybrid_convex+ce_mix'].map((id, i) => ({
              id,
              label: by[id].label,
              color: SERIES[i],
              values: by[id].recall_curve.map((y, k) => ({ x: k + 1, y })),
            }))}
          />
        </div>
        <div className="card">
          <h3>Per-query effect of reranking</h3>
          <p className="sub">
            Each dot is one test query: nDCG@10 of the hybrid retriever (x) and after the blended reranker (y). Above the
            diagonal = helped. Click a dot to replay that query in the playground.
          </p>
          <PerQueryScatter queries={queries} onPick={onPickQuery} />
        </div>
      </div>

      <div className="grid-3" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Fusion weight α</h3>
          <p className="sub">
            α·dense + (1−α)·BM25. Tuned on dev (dashed) → α = {alpha}; the test curve (solid) peaks in the same place.
          </p>
          <LineChart
            xLabel="α (weight of the dense score)"
            yLabel="nDCG@10"
            formatX={(v) => v.toFixed(1)}
            highlightX={alpha}
            series={devTest(evalData.alpha_sweep, 'alpha', 'ndcg@10', SERIES[0], 'nDCG@10')}
          />
        </div>
        <div className="card">
          <h3>Reranker blend β</h3>
          <p className="sub">
            β·cross-encoder + (1−β)·first stage. β = 1 (pure reranking) is worse than β = {beta}: the MS MARCO model adds
            a complementary signal but should not override an in-domain retriever.
          </p>
          <LineChart
            xLabel="β (weight of the cross-encoder)"
            yLabel="nDCG@10"
            formatX={(v) => v.toFixed(1)}
            highlightX={beta}
            series={devTest(evalData.beta_sweep, 'beta', 'ndcg@10', SERIES[1], 'nDCG@10')}
          />
        </div>
        <div className="card">
          <h3>Rerank depth</h3>
          <p className="sub">
            Cost grows linearly with the candidates scored (one transformer pass each). The pure cross-encoder gets
            worse the more it sees; the blend stays above the no-rerank baseline at every depth.
          </p>
          <LineChart
            xLabel="candidates reranked"
            yLabel="nDCG@10"
            xTicks={evalData.rerank_depth_sweep.map((d) => d.depth)}
            reference={{ y: hyb['ndcg@10'], label: 'no rerank' }}
            series={[
              {
                id: 'mix',
                label: `blend β=${beta}`,
                color: SERIES[2],
                values: evalData.rerank_depth_sweep.map((d) => ({ x: d.depth, y: d['mix_ndcg@10'] })),
              },
              {
                id: 'ce',
                label: 'pure cross-encoder',
                color: SERIES[3],
                values: evalData.rerank_depth_sweep.map((d) => ({ x: d.depth, y: d['ce_ndcg@10'] })),
              },
            ]}
          />
        </div>
      </div>
    </section>
  );
}

function Leaderboard({ evalData }: { evalData: EvalData }) {
  const [sort, setSort] = useState('ndcg@10');
  const rows = [...evalData.configs].sort((a, b) => b.metrics[sort] - a.metrics[sort]);
  const max = Math.max(...evalData.configs.map((c) => c.metrics['ndcg@10']));
  const colMax = Object.fromEntries(COLS.map((c) => [c.key, Math.max(...evalData.configs.map((r) => r.metrics[c.key]))]));
  return (
    <div className="table-scroll">
      <table className="board">
        <thead>
          <tr>
            <th>Pipeline</th>
            {COLS.map((c) => (
              <th key={c.key} className={sort === c.key ? 'sorted' : ''} onClick={() => setSort(c.key)} aria-sort={sort === c.key ? 'descending' : 'none'}>
                {c.label}
                {sort === c.key ? ' ↓' : ''}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className={r.metrics['ndcg@10'] === max ? 'best' : ''}>
              <td>{r.label}</td>
              {COLS.map((c) => (
                <td key={c.key} className="cell" style={c.key === sort ? undefined : undefined}>
                  <span style={{ fontWeight: r.metrics[c.key] === colMax[c.key] ? 700 : 400 }}>{r.metrics[c.key].toFixed(3)}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PerQueryScatter({ queries, onPick }: { queries: TestQuery[]; onPick: (q: string) => void }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const height = 300;
  const m = { t: 10, r: 14, b: 40, l: 46 };
  const size = Math.min(width - m.l - m.r, height - m.t - m.b);
  const x = scaleLinear().domain([0, 1]).range([m.l, m.l + size]);
  const y = scaleLinear().domain([0, 1]).range([m.t + size, m.t]);
  const pts = useMemo(
    () =>
      queries.map((q, i) => {
        const a = q.results['hybrid_convex']['ndcg@10'];
        const b = q.results['hybrid_convex+ce_mix']['ndcg@10'];
        // deterministic jitter so identical scores (many 0s and 1s) do not hide each other
        const j = ((i * 7919) % 97) / 97 - 0.5;
        const k = ((i * 104729) % 89) / 89 - 0.5;
        return { q, a, b, jx: j * 0.025, jy: k * 0.025 };
      }),
    [queries],
  );
  const up = pts.filter((p) => p.b > p.a + 1e-9).length;
  const down = pts.filter((p) => p.b < p.a - 1e-9).length;
  const h = hover !== null ? pts[hover] : null;
  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        <span>
          <i className="swatch" style={{ background: 'var(--up)', borderRadius: '50%' }} /> improved · {up}
        </span>
        <span>
          <i className="swatch" style={{ background: 'var(--down)', borderRadius: '50%' }} /> hurt · {down}
        </span>
        <span>
          <i className="swatch" style={{ background: 'var(--flat)', borderRadius: '50%' }} /> unchanged · {pts.length - up - down}
        </span>
      </div>
      <svg height={height}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line className="gridline" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
            <text x={x(0) - 8} y={y(t)} dy="0.32em" textAnchor="end">
              {t}
            </text>
            <text x={x(t)} y={y(0) + 16} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--axis)" strokeDasharray="4 4" />
        <text x={x(0.5)} y={height - 4} textAnchor="middle">
          nDCG@10 · hybrid
        </text>
        <text transform={`translate(12 ${m.t + size / 2}) rotate(-90)`} textAnchor="middle">
          nDCG@10 · + rerank
        </text>
        {pts.map((p, i) => (
          <circle
            key={p.q.id}
            cx={x(Math.min(1, Math.max(0, p.a + p.jx)))}
            cy={y(Math.min(1, Math.max(0, p.b + p.jy)))}
            r={hover === i ? 6 : 4}
            fill={p.b > p.a + 1e-9 ? 'var(--up)' : p.b < p.a - 1e-9 ? 'var(--down)' : 'var(--flat)'}
            stroke="var(--surface-1)"
            strokeWidth={1.5}
            opacity={0.85}
            style={{ cursor: 'pointer' }}
            onPointerEnter={() => setHover(i)}
            onPointerLeave={() => setHover(null)}
            onClick={() => onPick(p.q.text)}
          />
        ))}
      </svg>
      {h && (
        <Tooltip x={x(h.a)} y={y(h.b)} containerWidth={width}>
          <div className="tt-title">{h.q.text}</div>
          <div className="tt-row">
            <span>nDCG@10</span>
            <span className="num">
              {h.a.toFixed(3)} → {h.b.toFixed(3)}
            </span>
          </div>
          <div className="muted">click to open in the playground</div>
        </Tooltip>
      )}
    </div>
  );
}
