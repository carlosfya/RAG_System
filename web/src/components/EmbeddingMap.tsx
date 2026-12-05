// Canvas scatter of all 5,183 document embeddings (UMAP → 2-D), with the live query projected in.
import { select } from 'd3-selection';
import { zoom, zoomIdentity, type ZoomTransform } from 'd3-zoom';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { AppData } from '../lib/data';
import type { SearchRun } from '../lib/types';
import { Tooltip } from './charts';
import { truncate as truncateText } from './stages';

interface Props {
  data: AppData;
  run: SearchRun | null;
  hovered: number | null;
  setHovered: (d: number | null) => void;
  dark: boolean;
}

function css(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** UMAP has no cheap inverse for new points, so we place the query at the similarity-weighted
 *  centroid of its nearest dense neighbours — a standard trick that is faithful locally. */
export function projectQuery(data: AppData, run: SearchRun): [number, number] {
  const nn = run.dense.slice(0, 8);
  let wx = 0;
  let wy = 0;
  let ws = 0;
  for (const { doc, score } of nn) {
    const w = Math.exp(score * 20);
    wx += data.map.x[doc] * w;
    wy += data.map.y[doc] * w;
    ws += w;
  }
  return [wx / ws, wy / ws];
}

export default function EmbeddingMap({ data, run, hovered, setHovered, dark }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 800, h: 560 });
  const [t, setT] = useState<ZoomTransform>(zoomIdentity);
  const [tip, setTip] = useState<{ doc: number; x: number; y: number } | null>(null);
  const [showClusters, setShowClusters] = useState(true);
  const zoomRef = useRef<ReturnType<typeof zoom<HTMLCanvasElement, unknown>> | null>(null);

  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.floor(e.contentRect.width), h: Math.floor(e.contentRect.height) }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const pad = 24;
  const sx = (v: number) => pad + v * (size.w - 2 * pad);
  const sy = (v: number) => pad + (1 - v) * (size.h - 2 * pad);

  const qpos = useMemo(() => (run ? projectQuery(data, run) : null), [data, run]);
  const finalSet = useMemo(() => new Set(run?.final.map((f) => f.doc) ?? []), [run]);

  useEffect(() => {
    const c = canvas.current!;
    const z = zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([1, 24])
      .translateExtent([
        [0, 0],
        [size.w, size.h],
      ])
      .on('zoom', (e) => setT(e.transform));
    zoomRef.current = z;
    select(c).call(z);
    return () => {
      select(c).on('.zoom', null);
    };
  }, [size.w, size.h]);

  // Zoom towards the query whenever a new search lands, so its neighbourhood is readable.
  useEffect(() => {
    if (!qpos || !zoomRef.current || !run) return;
    // fit the query and its retrieved documents (plus padding) into the view
    const xs = [sx(qpos[0]), ...run.final.map((f) => sx(data.map.x[f.doc]))];
    const ys = [sy(qpos[1]), ...run.final.map((f) => sy(data.map.y[f.doc]))];
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const k = Math.max(1.5, Math.min(12, 0.5 * Math.min(size.w / (x1 - x0 + 1e-6), size.h / (y1 - y0 + 1e-6))));
    const x = (x0 + x1) / 2;
    const y = (y0 + y1) / 2;
    const tx = Math.min(0, Math.max(size.w - size.w * k, size.w / 2 - x * k));
    const ty = Math.min(0, Math.max(size.h - size.h * k, size.h / 2 - y * k));
    select(canvas.current!).call(zoomRef.current.transform, zoomIdentity.translate(tx, ty).scale(k));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [qpos, size.w, size.h]);

  useEffect(() => {
    const c = canvas.current!;
    const dpr = window.devicePixelRatio || 1;
    c.width = size.w * dpr;
    c.height = size.h * dpr;
    c.style.width = `${size.w}px`;
    c.style.height = `${size.h}px`;
    const ctx = c.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const px = (i: number) => t.applyX(sx(data.map.x[i]));
    const py = (i: number) => t.applyY(sy(data.map.y[i]));
    const n = data.map.x.length;
    const r = Math.min(3.2, 1.4 * Math.sqrt(t.k));

    ctx.fillStyle = css('--point');
    for (let i = 0; i < n; i++) {
      if (finalSet.has(i)) continue;
      ctx.beginPath();
      ctx.arc(px(i), py(i), r, 0, Math.PI * 2);
      ctx.fill();
    }

    if (showClusters) {
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      const placed: [number, number, number, number][] = [];
      for (const cl of [...data.map.clusters].sort((a, b) => b.size - a.size)) {
        const x = t.applyX(sx(cl.x));
        const y = t.applyY(sy(cl.y));
        const label = cl.terms.slice(0, 2).join(' · ');
        const w = ctx.measureText(label).width + 12;
        const box: [number, number, number, number] = [x - w / 2, y - 10, x + w / 2, y + 10];
        if (placed.some((p) => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1])) continue;
        placed.push(box);
        ctx.fillStyle = dark ? 'rgba(22,22,24,0.78)' : 'rgba(255,255,255,0.82)';
        ctx.beginPath();
        ctx.roundRect(x - w / 2, y - 10, w, 20, 6);
        ctx.fill();
        ctx.fillStyle = css('--text-secondary');
        ctx.fillText(label, x, y + 4);
      }
    }

    if (run && qpos) {
      const qx = t.applyX(sx(qpos[0]));
      const qy = t.applyY(sy(qpos[1]));
      ctx.strokeStyle = css('--series-1');
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      for (const f of run.final) {
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(px(f.doc), py(f.doc));
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      // ground-truth relevant docs: green ring
      for (const d of run.relevant ?? []) {
        ctx.beginPath();
        ctx.arc(px(d), py(d), 8, 0, Math.PI * 2);
        ctx.strokeStyle = css('--good');
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      // retrieved docs
      run.final.forEach((f, i) => {
        ctx.beginPath();
        ctx.arc(px(f.doc), py(f.doc), 5, 0, Math.PI * 2);
        ctx.fillStyle = css('--series-1');
        ctx.fill();
        ctx.strokeStyle = css('--surface-1');
        ctx.lineWidth = 2;
        ctx.stroke();
        if (i < 3) {
          ctx.fillStyle = css('--text-primary');
          ctx.font = '700 11px system-ui, sans-serif';
          ctx.fillText(String(i + 1), px(f.doc), py(f.doc) - 9);
        }
      });
      // query star
      drawStar(ctx, qx, qy, 11, css('--series-2'), css('--surface-1'));
    }

    if (hovered !== null) {
      ctx.beginPath();
      ctx.arc(px(hovered), py(hovered), 9, 0, Math.PI * 2);
      ctx.strokeStyle = css('--text-primary');
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, run, qpos, finalSet, hovered, t, size, dark, showClusters]);

  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = -1;
    let bestD = 100;
    for (let i = 0; i < data.map.x.length; i++) {
      const dx = t.applyX(sx(data.map.x[i])) - mx;
      const dy = t.applyY(sy(data.map.y[i])) - my;
      const d = dx * dx + dy * dy;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) {
      setTip({ doc: best, x: mx, y: my });
      setHovered(best);
    } else if (tip) {
      setTip(null);
      setHovered(null);
    }
  };

  const tipDoc = tip?.doc;
  const finalRank = tipDoc !== undefined ? run?.final.findIndex((f) => f.doc === tipDoc) ?? -1 : -1;
  const cl = tipDoc !== undefined ? data.map.clusters[data.map.cluster[tipDoc]] : null;

  return (
    <div>
      <div className="legend">
        <span>
          <i className="swatch" style={{ background: 'var(--point)' }} /> document (5,183)
        </span>
        <span>
          <svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden>
            <polygon points={starPoints(0, 0, 6).join(' ')} fill="var(--series-2)" />
          </svg>
          your query
        </span>
        <span>
          <i className="swatch" style={{ background: 'var(--series-1)', borderRadius: '50%' }} /> retrieved top {run?.settings.k ?? 10}
        </span>
        <span>
          <i className="swatch ring" style={{ borderColor: 'var(--good)' }} /> ✓ ground-truth relevant
        </span>
        <label className="toggle" style={{ marginLeft: 'auto' }}>
          <input type="checkbox" checked={showClusters} onChange={(e) => setShowClusters(e.target.checked)} /> topic labels
        </label>
      </div>
      <div className="map-wrap" ref={wrap}>
        <canvas
          ref={canvas}
          onPointerMove={onMove}
          onPointerLeave={() => {
            setTip(null);
            setHovered(null);
          }}
          aria-label="2-D UMAP projection of all document embeddings"
        />
        <div className="map-hint">scroll to zoom · drag to pan</div>
        <button
          className="icon-btn"
          style={{ position: 'absolute', right: 10, bottom: 10 }}
          onClick={() => zoomRef.current && select(canvas.current!).call(zoomRef.current.transform, zoomIdentity)}
        >
          reset view
        </button>
        {tip && (
          <Tooltip x={tip.x} y={tip.y} containerWidth={size.w}>
            <div className="tt-title">{truncateText(data.corpus.titles[tip.doc] || data.corpus.texts[tip.doc], 110)}</div>
            {cl && <div className="muted">topic: {cl.terms.join(', ')}</div>}
            {finalRank >= 0 && <div>retrieved at rank <b>{finalRank + 1}</b></div>}
            {run?.relevant?.has(tip.doc) && <div className="check">✓ judged relevant for this query</div>}
          </Tooltip>
        )}
      </div>
    </div>
  );
}

function starPoints(cx: number, cy: number, r: number): string[] {
  const pts: string[] = [];
  for (let i = 0; i < 10; i++) {
    const a = (Math.PI / 5) * i - Math.PI / 2;
    const rr = i % 2 ? r * 0.45 : r;
    pts.push(`${cx + rr * Math.cos(a)},${cy + rr * Math.sin(a)}`);
  }
  return pts;
}

function drawStar(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number, fill: string, ring: string) {
  ctx.beginPath();
  starPoints(cx, cy, r).forEach((p, i) => {
    const [x, y] = p.split(',').map(Number);
    if (i) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = ring;
  ctx.lineWidth = 2;
  ctx.stroke();
}
