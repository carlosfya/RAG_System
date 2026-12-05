// Visual panels for each stage of the online pipeline.
import { scaleLinear } from 'd3-scale';
import { useState } from 'react';
import type { AppData } from '../lib/data';
import type { RankedDoc, SearchRun } from '../lib/types';
import { Tooltip, diverging, useWidth } from './charts';

/* ---------------------------------------------------------------- query → tokens */
export function TermsPanel({ run }: { run: SearchRun }) {
  const maxIdf = Math.max(1, ...run.terms.map((t) => t.idf));
  if (!run.terms.length) return <p className="muted small">No indexable terms (every word is a stopword).</p>;
  return (
    <div className="tokens">
      {run.terms.map((t, i) => (
        <div className="token" key={i} title={`appears in ${t.df} documents`}>
          <span>{t.term}</span>
          <div className="idf" style={{ width: `${Math.max(4, (t.idf / maxIdf) * 100)}%`, opacity: t.df ? 1 : 0.25 }} />
          <small className="num">{t.df ? `idf ${t.idf.toFixed(2)} · df ${t.df}` : 'not in corpus'}</small>
        </div>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- query → vector */
export function VectorStrip({ vec, dark }: { vec: Float32Array; dark: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, width] = useWidth<HTMLDivElement>();
  const cols = 48;
  const rows = Math.ceil(vec.length / cols);
  const cell = Math.max(5, Math.floor(width / cols));
  let maxAbs = 0;
  for (const v of vec) maxAbs = Math.max(maxAbs, Math.abs(v));
  return (
    <div className="chart" ref={ref}>
      <svg height={rows * cell} role="img" aria-label={`${vec.length}-dimensional query embedding`}>
        {Array.from(vec, (v, i) => (
          <rect
            key={i}
            x={(i % cols) * cell}
            y={Math.floor(i / cols) * cell}
            width={cell - 1}
            height={cell - 1}
            rx={1.5}
            fill={diverging(v / maxAbs, dark)}
            onPointerEnter={() => setHover(i)}
            onPointerLeave={() => setHover(null)}
          />
        ))}
      </svg>
      {hover !== null && (
        <Tooltip x={(hover % cols) * cell} y={Math.floor(hover / cols) * cell} containerWidth={width}>
          dim <b className="num">{hover}</b> = <span className="num">{vec[hover].toFixed(4)}</span>
        </Tooltip>
      )}
      <div className="legend" style={{ marginTop: 8 }}>
        <span>
          <i className="swatch" style={{ background: diverging(-1, dark) }} /> negative
        </span>
        <span>
          <i className="swatch" style={{ background: diverging(0, dark) }} /> ≈ 0
        </span>
        <span>
          <i className="swatch" style={{ background: diverging(1, dark) }} /> positive
        </span>
        <span>‖v‖ = 1 · cosine similarity = dot product</span>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- two retrievers side by side */
export function RetrieverCompare({
  run,
  data,
  hovered,
  setHovered,
}: {
  run: SearchRun;
  data: AppData;
  hovered: number | null;
  setHovered: (d: number | null) => void;
}) {
  const n = 10;
  const b = run.bm25.slice(0, n);
  const d = run.dense.slice(0, n);
  const bSet = new Set(b.map((x) => x.doc));
  const dSet = new Set(d.map((x) => x.doc));
  const overlap = b.filter((x) => dSet.has(x.doc)).length;
  const list = (items: RankedDoc[], other: Set<number>, fmt: (s: number) => string) => (
    <ol className="ranklist">
      {items.map((it, i) => (
        <li
          key={it.doc}
          className={hovered === it.doc ? 'hl' : ''}
          onPointerEnter={() => setHovered(it.doc)}
          onPointerLeave={() => setHovered(null)}
        >
          <span className="r">{i + 1}</span>
          <span className="title" title={data.corpus.titles[it.doc]}>
            {run.relevant?.has(it.doc) && <span className="check" aria-label="relevant">✓ </span>}
            {data.corpus.titles[it.doc] || data.corpus.texts[it.doc].slice(0, 80)}
            {other.has(it.doc) && <span className="shared-badge">BOTH</span>}
          </span>
          <span className="num muted">{fmt(it.score)}</span>
        </li>
      ))}
    </ol>
  );
  return (
    <>
      <p className="muted small" style={{ marginTop: 0 }}>
        The two retrievers agree on <b>{overlap}</b> of their top {n}. Lexical search rewards exact term overlap;
        dense search matches meaning, even with different words. <span className="check">✓</span> = judged relevant by
        SciFact annotators.
      </p>
      <div className="grid-2">
        <div>
          <h4 style={{ marginBottom: 8, color: 'var(--series-1)' }}>BM25 · lexical</h4>
          {list(b, dSet, (s) => s.toFixed(2))}
        </div>
        <div>
          <h4 style={{ marginBottom: 8, color: 'var(--series-2)' }}>Dense · bge-small cosine</h4>
          {list(d, bSet, (s) => s.toFixed(3))}
        </div>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- fusion contributions */
export function FusionBars({ run, data }: { run: SearchRun; data: AppData }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const items = run.fused.slice(0, 12);
  const rowH = 26;
  const labelW = Math.min(320, width * 0.48);
  const max = Math.max(...items.map((i) => i.score));
  const x = scaleLinear().domain([0, max]).range([0, width - labelW - 60]);
  const mode = run.settings.mode;
  if (mode === 'bm25' || mode === 'dense') {
    return (
      <p className="muted small">
        Fusion is off: the {mode === 'bm25' ? 'BM25' : 'dense'} ranking goes straight to the next stage. Switch the
        retrieval mode to <b>Hybrid</b> to see how both signals are combined.
      </p>
    );
  }
  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        <span>
          <i className="swatch" style={{ background: 'var(--series-1)' }} /> from BM25
        </span>
        <span>
          <i className="swatch" style={{ background: 'var(--series-2)' }} /> from dense
        </span>
        <span>
          {mode === 'rrf'
            ? `RRF: score = Σ 1 / (${data.manifest.rrf_k} + rank)`
            : `convex: α·dense + (1−α)·bm25, both min-max normalised (α = ${run.settings.alpha})`}
        </span>
      </div>
      <svg height={items.length * rowH}>
        {items.map((it, i) => {
          const p = run.rrfParts?.get(it.doc) ?? {};
          const bPart = p.bm25 ?? 0;
          const dPart = p.dense ?? 0;
          const y = i * rowH;
          const w1 = x(bPart);
          const w2 = x(dPart);
          return (
            <g key={it.doc} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)}>
              <rect x={0} y={y} width={width} height={rowH} fill={hover === i ? 'var(--surface-2)' : 'transparent'} />
              <text x={0} y={y + rowH / 2} dy="0.32em" style={{ fill: 'var(--text-primary)', fontSize: 12 }}>
                {i + 1}. {run.relevant?.has(it.doc) ? '✓ ' : ''}
                {truncate(data.corpus.titles[it.doc] || data.corpus.texts[it.doc], Math.floor(labelW / 6.4))}
              </text>
              {w1 > 0 && <rect x={labelW} y={y + 6} width={Math.max(0, w1 - (w2 > 0 ? 2 : 0))} height={rowH - 12} fill="var(--series-1)" rx={w2 > 0 ? 0 : 3} />}
              {w2 > 0 && <rect x={labelW + w1} y={y + 6} width={w2} height={rowH - 12} fill="var(--series-2)" rx={3} />}
              <text x={labelW + w1 + w2 + 6} y={y + rowH / 2} dy="0.32em" className="num">
                {it.score.toFixed(mode === 'rrf' ? 4 : 3)}
              </text>
            </g>
          );
        })}
      </svg>
      {hover !== null && (
        <Tooltip x={labelW} y={hover * rowH + 30} containerWidth={width}>
          <div className="tt-title">{truncate(data.corpus.titles[items[hover].doc], 80)}</div>
          <div className="tt-row">
            <span>BM25 rank</span>
            <span className="num">{rankOf(run.bm25, items[hover].doc)}</span>
          </div>
          <div className="tt-row">
            <span>Dense rank</span>
            <span className="num">{rankOf(run.dense, items[hover].doc)}</span>
          </div>
          <div className="tt-row">
            <span>Fused score</span>
            <span className="num">{items[hover].score.toFixed(4)}</span>
          </div>
        </Tooltip>
      )}
    </div>
  );
}

const rankOf = (list: RankedDoc[], doc: number) => {
  const i = list.findIndex((d) => d.doc === doc);
  return i < 0 ? '> 100' : String(i + 1);
};

export const truncate = (s: string, n: number) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

/* ---------------------------------------------------------------- rerank slope chart */
export function RerankSlope({
  run,
  data,
  hovered,
  setHovered,
}: {
  run: SearchRun;
  data: AppData;
  hovered: number | null;
  setHovered: (d: number | null) => void;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const rows = run.rerank ?? [];
  const n = rows.length;
  const rowH = n > 30 ? 12 : n > 20 ? 16 : 22;
  const height = n * rowH + 40;
  const xL = 70;
  const xR = width - 70;
  const y = (r: number) => 28 + (r - 1) * rowH;
  const k = run.settings.k;
  const moved = rows.filter((r) => r.after <= k && r.before > k).length;
  const active = rows.find((r) => r.doc === hovered);
  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        <span>
          <i className="swatch line" style={{ background: 'var(--up)' }} /> promoted
        </span>
        <span>
          <i className="swatch line" style={{ background: 'var(--down)' }} /> demoted
        </span>
        <span>
          <i className="swatch line" style={{ background: 'var(--flat)' }} /> unchanged
        </span>
        <span>
          <i className="swatch ring" style={{ borderColor: 'var(--good)' }} /> ✓ relevant
        </span>
        <span>
          <b>{moved}</b> document{moved === 1 ? '' : 's'} entered the top {k} after reranking
        </span>
      </div>
      <svg height={height}>
        <text x={xL} y={12} textAnchor="middle" style={{ fontWeight: 600 }}>
          first stage
        </text>
        <text x={xR} y={12} textAnchor="middle" style={{ fontWeight: 600 }}>
          {run.settings.beta === 1 ? 'cross-encoder' : 'blended rerank'}
        </text>
        <rect x={xL - 30} y={y(1) - rowH / 2} width={xR - xL + 60} height={k * rowH} fill="var(--surface-2)" rx={6} />
        <text x={(xL + xR) / 2} y={y(k) + rowH / 2 + 12} textAnchor="middle">
          ↑ top {k} shown to the user / LLM
        </text>
        {rows.map((r) => {
          const color = r.after < r.before ? 'var(--up)' : r.after > r.before ? 'var(--down)' : 'var(--flat)';
          const dim = hovered !== null && hovered !== r.doc;
          const rel = run.relevant?.has(r.doc);
          return (
            <g
              key={r.doc}
              opacity={dim ? 0.18 : 1}
              onPointerEnter={() => setHovered(r.doc)}
              onPointerLeave={() => setHovered(null)}
              style={{ cursor: 'default' }}
            >
              <line x1={xL} x2={xR} y1={y(r.before)} y2={y(r.after)} stroke="transparent" strokeWidth={10} />
              <line x1={xL} x2={xR} y1={y(r.before)} y2={y(r.after)} stroke={color} strokeWidth={hovered === r.doc ? 3 : 1.6} />
              <circle cx={xL} cy={y(r.before)} r={rowH > 14 ? 4.5 : 3} fill={color} stroke={rel ? 'var(--good)' : 'var(--surface-1)'} strokeWidth={rel ? 2.5 : 1.5} />
              <circle cx={xR} cy={y(r.after)} r={rowH > 14 ? 4.5 : 3} fill={color} stroke={rel ? 'var(--good)' : 'var(--surface-1)'} strokeWidth={rel ? 2.5 : 1.5} />
              {(rowH > 14 || r.before <= 5) && (
                <text x={xL - 12} y={y(r.before)} dy="0.32em" textAnchor="end" className="num">
                  {r.before}
                </text>
              )}
              {(rowH > 14 || r.after <= 5) && (
                <text x={xR + 12} y={y(r.after)} dy="0.32em" className="num">
                  {r.after}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {active && (
        <Tooltip x={(xL + xR) / 2} y={y(Math.min(active.before, active.after))} containerWidth={width}>
          <div className="tt-title">{truncate(data.corpus.titles[active.doc] || data.corpus.texts[active.doc], 90)}</div>
          <div className="tt-row">
            <span>rank</span>
            <span className="num">
              {active.before} → {active.after}
            </span>
          </div>
          <div className="tt-row">
            <span>cross-encoder logit</span>
            <span className="num">{active.ce.toFixed(2)}</span>
          </div>
          <div className="tt-row">
            <span>first-stage score</span>
            <span className="num">{active.first.toFixed(3)}</span>
          </div>
          <div className="tt-row">
            <span>blended score (β = {run.settings.beta.toFixed(1)})</span>
            <span className="num">{active.blended.toFixed(3)}</span>
          </div>
          {run.relevant?.has(active.doc) && <div className="check">✓ judged relevant</div>}
        </Tooltip>
      )}
    </div>
  );
}
