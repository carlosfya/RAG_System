// Components reused by several scenes: the pipeline "journey" diagram and ranked bar lists.
import type { ReactNode } from 'react';
import { Check, DrawPath, L, Label, easeOutBack, fade, fmt, lerp, seg, stagger, trunc, type Lang } from './kit';
import type { ExplainData } from './prepare';

export interface JNode {
  id: string;
  label: { en: string; es: string };
  sub: { en: string; es: string };
  color: string;
  x: number;
  y: number;
}

export function journeyNodes(W: number, portrait: boolean, yShift = 0): { nodes: JNode[]; r: number } {
  const n = (id: string, en: string, es: string, sen: string, ses: string, color: string, x: number, y: number): JNode => ({
    id,
    label: { en, es },
    sub: { en: sen, es: ses },
    color,
    x,
    y: y + yShift,
  });
  if (portrait) {
    const c = W / 2;
    return {
      r: 44,
      nodes: [
        n('q', 'Query', 'Query', 'your question', 'tu pregunta', 'var(--series-2)', c, 0),
        n('bm25', 'BM25', 'BM25', 'keywords', 'palabras', 'var(--series-4)', c - 150, 130),
        n('emb', 'Embed', 'Embed', 'meaning', 'significado', 'var(--series-1)', c + 150, 130),
        n('fuse', 'Fusion', 'Fusión', 'hybrid', 'híbrido', 'var(--series-3)', c, 255),
        n('rr', 'Rerank', 'Rerank', 'cross-encoder', 'cross-encoder', 'var(--series-2)', c, 370),
        n('top', 'Top-k', 'Top-k', 'best passages', 'mejores pasajes', 'var(--good)', c, 485),
        n('llm', 'LLM', 'LLM', 'grounded answer', 'respuesta citada', 'var(--text-secondary)', c, 600),
      ],
    };
  }
  const y = 0;
  return {
    r: 50,
    nodes: [
      n('q', 'Query', 'Query', 'your question', 'tu pregunta', 'var(--series-2)', 100, y),
      n('bm25', 'BM25', 'BM25', 'keywords', 'palabras clave', 'var(--series-4)', 300, y - 105),
      n('emb', 'Embed', 'Embed', 'meaning', 'significado', 'var(--series-1)', 300, y + 105),
      n('fuse', 'Fusion', 'Fusión', 'hybrid score', 'score híbrido', 'var(--series-3)', 505, y),
      n('rr', 'Rerank', 'Rerank', 'cross-encoder', 'cross-encoder', 'var(--series-2)', 705, y),
      n('top', 'Top-k', 'Top-k', 'best passages', 'mejores pasajes', 'var(--good)', 900, y),
      n('llm', 'LLM', 'LLM', 'grounded answer', 'respuesta citada', 'var(--text-secondary)', 1095, y),
    ],
  };
}

export const JOURNEY_EDGES: [string, string, number][] = [
  ['q', 'bm25', 0],
  ['q', 'emb', 0],
  ['bm25', 'fuse', 1],
  ['emb', 'fuse', 1],
  ['fuse', 'rr', 2],
  ['rr', 'top', 3],
  ['top', 'llm', 4],
];

type Pt = [number, number];
function edgeCurve(a: JNode, b: JNode, r: number, portrait: boolean): [Pt, Pt, Pt, Pt] {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  const p0: Pt = [a.x + (dx / len) * r, a.y + (dy / len) * r];
  const p3: Pt = [b.x - (dx / len) * (r + 6), b.y - (dy / len) * (r + 6)];
  if (portrait) {
    const my = (p0[1] + p3[1]) / 2;
    return [p0, [p0[0], my], [p3[0], my], p3];
  }
  const mx = (p0[0] + p3[0]) / 2;
  return [p0, [mx, p0[1]], [mx, p3[1]], p3];
}
export function bez(c: [Pt, Pt, Pt, Pt], k: number): Pt {
  const u = 1 - k;
  return [0, 1].map((i) => u * u * u * c[0][i] + 3 * u * u * k * c[1][i] + 3 * u * k * k * c[2][i] + k * k * k * c[3][i]) as Pt;
}
const curveD = (c: [Pt, Pt, Pt, Pt]) => `M${c[0][0]},${c[0][1]} C${c[1][0]},${c[1][1]} ${c[2][0]},${c[2][1]} ${c[3][0]},${c[3][1]}`;

/** Pipeline diagram: nodes pop in from `appear`, edges draw, and data packets flow from `flow`. */
export function Journey({
  W,
  portrait,
  t,
  lang,
  appear,
  flow,
  yShift,
  under,
  highlight,
}: {
  W: number;
  portrait: boolean;
  t: number;
  lang: Lang;
  appear: number;
  flow?: number;
  yShift: number;
  under?: Record<string, ReactNode>;
  highlight?: string;
}) {
  const { nodes, r } = journeyNodes(W, portrait, yShift);
  const by = Object.fromEntries(nodes.map((n) => [n.id, n]));
  return (
    <g>
      {JOURNEY_EDGES.map(([a, b, step], i) => {
        const c = edgeCurve(by[a], by[b], r, portrait);
        const k = seg(t, appear + 0.4 + step * 0.45, appear + 1.2 + step * 0.45);
        const pk = flow === undefined ? -1 : ((t - flow - step * 0.9) % 6.3) / 0.9;
        const p = pk >= 0 && pk <= 1 ? bez(c, pk) : null;
        return (
          <g key={i}>
            <DrawPath d={curveD(c)} k={k} stroke="var(--axis)" width={2.2} arrow />
            {p && <circle cx={p[0]} cy={p[1]} r={7} fill={by[b].color} filter="url(#ex-glow)" />}
          </g>
        );
      })}
      {nodes.map((n, i) => {
        const k = seg(t, appear + i * 0.28, appear + 0.6 + i * 0.28, easeOutBack);
        const dim = highlight && highlight !== n.id ? 0.35 : 1;
        const subBelow = !portrait || n.id === 'bm25' || n.id === 'emb';
        return (
          <g key={n.id} transform={`translate(${n.x} ${n.y}) scale(${Math.max(0, k)})`} opacity={Math.min(1, k) * dim}>
            <circle r={r + 8} fill={n.color} opacity={highlight === n.id ? 0.25 : 0.08} />
            <circle r={r} fill="var(--surface-1)" stroke={n.color} strokeWidth={3} />
            <text y={7} textAnchor="middle" fontSize={portrait ? 19 : 20} fontWeight={750} fill="var(--text-primary)">
              {L(lang, n.label.en, n.label.es)}
            </text>
            <text
              x={subBelow ? 0 : r + 14}
              y={subBelow ? r + 26 : 6}
              textAnchor={subBelow ? 'middle' : 'start'}
              fontSize={portrait ? 17 : 16}
              fill="var(--text-secondary)"
            >
              {L(lang, n.sub.en, n.sub.es)}
            </text>
            {under?.[n.id] && (
              <g transform={`translate(${subBelow ? 0 : r + 14} ${subBelow ? r + 50 : 30})`} opacity={fade(t, appear + 2)}>
                <text textAnchor={subBelow ? 'middle' : 'start'} fontSize={portrait ? 17 : 16} fontWeight={700} fill={n.color} fontFamily="var(--mono)">
                  {under[n.id]}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </g>
  );
}

/** Ranked list with growing bars, titles, ✓ for ground truth. */
export function RankBars({
  ex,
  items,
  x,
  y,
  w,
  rowH,
  t,
  start,
  color,
  lang,
  fmtScore = (v) => fmt(v, 2),
  max,
  min = 0,
  titleChars,
  highlight,
}: {
  ex: ExplainData;
  items: { doc: number; score: number }[];
  x: number;
  y: number;
  w: number;
  rowH: number;
  t: number;
  start: number;
  color: string;
  lang: Lang;
  fmtScore?: (v: number) => string;
  max?: number;
  min?: number;
  titleChars?: number;
  highlight?: Set<number>;
}) {
  const mx = max ?? Math.max(...items.map((i) => i.score));
  const barW = w * 0.34;
  const tw = w - barW - 60;
  const chars = titleChars ?? Math.floor(tw / 8.6);
  const fs = rowH > 40 ? 16 : 15;
  void lang;
  return (
    <g>
      {items.map((it, i) => {
        const k = stagger(t, i, items.length, start, start + 2.6, 0.7);
        const rel = ex.relevant?.has(it.doc);
        const title = ex.data.corpus.titles[it.doc] || ex.data.corpus.texts[it.doc];
        const yy = y + i * rowH;
        const bw = Math.max(2, ((barW - 64) * (it.score - min)) / (mx - min || 1));
        const bx = x + w - barW;
        return (
          <g key={it.doc} transform={`translate(${lerp(-30, 0, k)} 0)`} opacity={k * (highlight && !highlight.has(it.doc) ? 0.35 : 1)}>
            <rect x={x} y={yy + 2} width={w} height={rowH - 6} rx={8} fill="var(--surface-1)" stroke="var(--border)" />
            <text x={x + 14} y={yy + rowH / 2 + 3} fontSize={fs} fontWeight={750} fill="var(--text-secondary)" fontFamily="var(--mono)">
              {i + 1}
            </text>
            <text x={x + 42} y={yy + rowH / 2 + 3} fontSize={fs} fill="var(--text-primary)">
              {trunc(title, chars)}
            </text>
            {rel && <Check x={x + 42 + tw - 4} y={yy + rowH / 2 - 2} size={16} />}
            <rect x={bx} y={yy + rowH / 2 - 9} width={bw * k} height={14} rx={3} fill={color} />
            <text x={bx + bw * k + 6} y={yy + rowH / 2 + 3} fontSize={13} fill="var(--text-secondary)" fontFamily="var(--mono)" opacity={seg(t, start + 2.4, start + 3)}>
              {fmtScore(it.score)}
            </text>
          </g>
        );
      })}
    </g>
  );
}

export const SubTitle = ({ x, y, children, o = 1, anchor = 'start' }: { x: number; y: number; children: ReactNode; o?: number; anchor?: 'start' | 'middle' | 'end' }) => (
  <Label x={x} y={y} size={18} weight={700} fill="var(--text-primary)" o={o} anchor={anchor}>
    {children}
  </Label>
);
