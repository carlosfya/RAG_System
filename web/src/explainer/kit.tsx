// Small animation + drawing toolkit shared by every scene of the walkthrough.
// Scenes are pure functions of a local clock `t` (seconds since the scene started), so scrubbing,
// pausing, speed changes and replays all come for free.
import { createContext, useContext, useEffect, useRef, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import type { ExplainData } from './prepare';

export type Lang = 'en' | 'es';

export interface SceneProps {
  ex: ExplainData;
  t: number; // seconds into the scene
  W: number; // viewBox width
  H: number; // viewBox height
  portrait: boolean;
  lang: Lang;
  dark: boolean;
}

export interface Beat {
  at: number; // seconds into the scene
  en: ReactNode;
  es: ReactNode;
}

export interface SceneDef {
  id: string;
  chapter: number;
  title: { en: string; es: string };
  duration: number;
  beats: (ex: ExplainData) => Beat[];
  Component: (p: SceneProps) => ReactNode;
}

export const CHAPTERS: { en: string; es: string; color: string }[] = [
  { en: 'The question', es: 'La pregunta', color: 'var(--series-2)' },
  { en: 'Lexical search · BM25', es: 'Búsqueda léxica · BM25', color: 'var(--series-4)' },
  { en: 'Semantic search · embeddings', es: 'Búsqueda semántica · embeddings', color: 'var(--series-1)' },
  { en: 'Hybrid fusion', es: 'Fusión híbrida', color: 'var(--series-3)' },
  { en: 'Reranking', es: 'Reranking', color: 'var(--series-2)' },
  { en: 'Answer & evaluation', es: 'Respuesta y evaluación', color: 'var(--good)' },
];

// ------------------------------------------------------------------ timing
export const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const lerp = (a: number, b: number, k: number) => a + (b - a) * k;
export const easeInOut = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
export const easeOut = (k: number) => 1 - Math.pow(1 - k, 3);
export const easeOutBack = (k: number) => {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2);
};
/** Progress of the window [a, b] at time t, eased (0 before a, 1 after b). */
export const seg = (t: number, a: number, b: number, ease = easeInOut) => ease(clamp((t - a) / (b - a)));
/** Linear progress of [a, b]. */
export const lin = (t: number, a: number, b: number) => clamp((t - a) / (b - a));
/** Fade in at a, fade out at b (if given). */
export const fade = (t: number, a: number, b?: number, d = 0.5) =>
  b === undefined ? seg(t, a, a + d) : Math.min(seg(t, a, a + d), 1 - seg(t, b, b + d));
/** Staggered progress of item i out of n spread over [a, b], each lasting `each` seconds. */
export const stagger = (t: number, i: number, n: number, a: number, b: number, each = 0.6, ease = easeOut) => {
  const start = a + (n <= 1 ? 0 : ((b - a - each) * i) / (n - 1));
  return seg(t, start, start + each, ease);
};

export const L = (lang: Lang, en: string, es: string) => (lang === 'es' ? es : en);

// ------------------------------------------------------------------ text helpers
export function wrap(text: string, maxChars: number): string[] {
  const out: string[] = [];
  let line = '';
  for (const w of text.split(/\s+/)) {
    if (!w) continue;
    if ((line + ' ' + w).trim().length > maxChars && line) {
      out.push(line);
      line = w;
    } else line = (line + ' ' + w).trim();
  }
  if (line) out.push(line);
  return out;
}

export const trunc = (s: string, n: number) => (s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s);
export const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
/** Approximate rendered width of a string at a font size (system-ui average glyph). */
export const textW = (s: string, size: number, mono = false) => s.length * size * (mono ? 0.6 : 0.54);

// Colour per query term (cycled), used consistently across all lexical scenes.
export const TERM_COLORS = ['var(--series-2)', 'var(--series-1)', 'var(--series-3)', 'var(--series-4)', 'var(--down)', '#a06cd5', '#7aa62e', '#d6589f'];
export const termColor = (i: number) => TERM_COLORS[i % TERM_COLORS.length];
// Raw RGB for canvas drawing (matches the dark/light palette closely enough for fills).
export const TERM_RGB = (dark: boolean) =>
  dark
    ? ['#e76624', '#338ced', '#00a888', '#d28e05', '#eb6263', '#a06cd5', '#7aa62e', '#d6589f']
    : ['#f47230', '#257de0', '#00b894', '#f2a600', '#ec4647', '#a06cd5', '#7aa62e', '#d6589f'];

export function css(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ------------------------------------------------------------------ primitives
export function Title({ x, y, children, o = 1, size = 30, anchor = 'start' }: { x: number; y: number; children: ReactNode; o?: number; size?: number; anchor?: 'start' | 'middle' | 'end' }) {
  return (
    <text x={x} y={y} fontSize={size} fontWeight={750} fill="var(--text-primary)" opacity={o} textAnchor={anchor} style={{ letterSpacing: '-0.01em' }}>
      {children}
    </text>
  );
}

export function Label({ x, y, children, o = 1, size = 16, fill = 'var(--text-secondary)', anchor = 'start', weight = 500, mono = false }: { x: number; y: number; children: ReactNode; o?: number; size?: number; fill?: string; anchor?: 'start' | 'middle' | 'end'; weight?: number; mono?: boolean }) {
  return (
    <text x={x} y={y} fontSize={size} fill={fill} opacity={o} textAnchor={anchor} fontWeight={weight} fontFamily={mono ? 'var(--mono)' : undefined}>
      {children}
    </text>
  );
}

/** A path that draws itself as k goes 0 → 1 (uses pathLength so no measuring is needed). */
export function DrawPath({ d, k, stroke = 'var(--axis)', width = 2, dash, fill = 'none', o = 1, arrow }: { d: string; k: number; stroke?: string; width?: number; dash?: string; fill?: string; o?: number; arrow?: boolean }) {
  return (
    <path
      d={d}
      pathLength={1}
      fill={fill}
      stroke={stroke}
      strokeWidth={width}
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeDasharray={dash ?? '1 1'}
      strokeDashoffset={dash ? undefined : 1 - k}
      opacity={dash ? o * k : o}
      markerEnd={arrow && k > 0.98 ? 'url(#ex-arrow)' : undefined}
    />
  );
}

/** Rounded card with optional accent bar. */
export function Card({ x, y, w, h, o = 1, accent, children, fill = 'var(--surface-1)', r = 12, stroke = 'var(--border)' }: { x: number; y: number; w: number; h: number; o?: number; accent?: string; children?: ReactNode; fill?: string; r?: number; stroke?: string }) {
  return (
    <g opacity={o}>
      <rect x={x} y={y} width={w} height={h} rx={r} fill={fill} stroke={stroke} />
      {accent && <rect x={x} y={y + 10} width={4} height={h - 20} rx={2} fill={accent} />}
      {children}
    </g>
  );
}

/** Pill-shaped token chip. */
export function Chip({ x, y, text, color = 'var(--series-1)', o = 1, size = 17, mono = false, filled = false, strike = false, scale = 1 }: { x: number; y: number; text: string; color?: string; o?: number; size?: number; mono?: boolean; filled?: boolean; strike?: boolean; scale?: number }) {
  const w = textW(text, size, mono) + size * 1.1;
  const h = size * 1.75;
  return (
    <g opacity={o} transform={`translate(${x} ${y}) scale(${scale})`}>
      <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={h / 2} fill={filled ? color : 'var(--surface-1)'} stroke={color} strokeWidth={1.6} />
      <text y={size * 0.35} textAnchor="middle" fontSize={size} fontWeight={600} fill={filled ? '#fff' : 'var(--text-primary)'} fontFamily={mono ? 'var(--mono)' : undefined}>
        {text}
      </text>
      {strike && <line x1={-w / 2 + 6} x2={w / 2 - 6} y1={0} y2={0} stroke="var(--down)" strokeWidth={2.2} />}
    </g>
  );
}
export const chipW = (text: string, size = 17, mono = false) => textW(text, size, mono) + size * 1.1;

/** Lay chips out left-to-right, wrapping at maxW. Returns centre positions. */
export function flowLayout(widths: number[], x0: number, y0: number, maxW: number, gap = 10, lineH = 40): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = [];
  let x = x0;
  let y = y0;
  for (const w of widths) {
    if (x + w > x0 + maxW && x > x0) {
      x = x0;
      y += lineH;
    }
    out.push({ x: x + w / 2, y });
    x += w + gap;
  }
  return out;
}

/** Centre a single row of chips horizontally. */
export function rowLayout(widths: number[], cx: number, y: number, gap = 10) {
  const total = widths.reduce((a, b) => a + b, 0) + gap * (widths.length - 1);
  let x = cx - total / 2;
  return widths.map((w) => {
    const p = { x: x + w / 2, y };
    x += w + gap;
    return p;
  });
}

/** Mathematical formula line with coloured parts. */
export function Formula({ x, y, parts, size = 22, o = 1, anchor = 'middle' }: { x: number; y: number; parts: { t: string; c?: string; w?: number; sub?: boolean }[]; size?: number; o?: number; anchor?: 'start' | 'middle' | 'end' }) {
  return (
    <text x={x} y={y} fontSize={size} fontFamily="'STIX Two Math', 'Cambria Math', Georgia, serif" fill="var(--text-primary)" opacity={o} textAnchor={anchor}>
      {parts.map((p, i) => (
        <tspan key={i} fill={p.c} fontWeight={p.w} baselineShift={p.sub ? 'sub' : undefined} fontSize={p.sub ? size * 0.68 : undefined}>
          {p.t}
        </tspan>
      ))}
    </text>
  );
}

export function Check({ x, y, size = 16, o = 1 }: { x: number; y: number; size?: number; o?: number }) {
  return (
    <g opacity={o} transform={`translate(${x} ${y})`}>
      <circle r={size / 2} fill="var(--good)" />
      <path d={`M${-size * 0.22} 0 L${-size * 0.05} ${size * 0.18} L${size * 0.25} ${-size * 0.18}`} stroke="#fff" strokeWidth={size * 0.13} fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </g>
  );
}

/** Shared <defs>: arrow marker, glow filter, gradients. */
export function Defs() {
  return (
    <defs>
      {[
        ['ex-arrow', 'var(--text-secondary)'],
        ['ex-arrow-q', 'var(--series-2)'],
        ['ex-arrow-d', 'var(--series-1)'],
      ].map(([id, c]) => (
        <marker key={id} id={id} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="13" markerHeight="13" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill={c} />
        </marker>
      ))}
      <filter id="ex-glow" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="6" result="b" />
        <feMerge>
          <feMergeNode in="b" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <filter id="ex-shadow" x="-20%" y="-20%" width="140%" height="160%">
        <feDropShadow dx="0" dy="6" stdDeviation="10" floodOpacity="0.18" />
      </filter>
      <linearGradient id="ex-blue" x1="0" x2="1">
        <stop offset="0" stopColor="var(--series-1)" stopOpacity="0.15" />
        <stop offset="1" stopColor="var(--series-1)" stopOpacity="0.55" />
      </linearGradient>
      <radialGradient id="ex-spot" cx="0.5" cy="0.5" r="0.5">
        <stop offset="0" stopColor="var(--series-2)" stopOpacity="0.45" />
        <stop offset="1" stopColor="var(--series-2)" stopOpacity="0" />
      </radialGradient>
    </defs>
  );
}

// ------------------------------------------------------------------ canvas layer
/** The stage element that canvas layers are portalled into (canvas cannot live inside <svg>). */
export const CanvasHost = createContext<HTMLElement | null>(null);

/**
 * A canvas positioned over a region of the scene's viewBox (in viewBox units). `draw` receives a
 * context already scaled so that 1 unit = 1 viewBox unit. Rendered under the SVG overlay.
 */
export function CanvasLayer({
  x,
  y,
  w,
  h,
  W,
  H,
  draw,
  deps,
  interactive,
  onPointer,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  W: number;
  H: number;
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void;
  deps: unknown[];
  interactive?: boolean;
  onPointer?: (e: React.PointerEvent<HTMLCanvasElement>, kind: 'down' | 'move' | 'up') => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef(draw);
  drawRef.current = draw;
  const sizeRef = useRef({ pw: 0, ph: 0 });

  const paint = () => {
    const c = ref.current;
    if (!c) return;
    const { pw, ph } = sizeRef.current;
    if (!pw) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(pw * dpr)) c.width = Math.round(pw * dpr);
    if (c.height !== Math.round(ph * dpr)) c.height = Math.round(ph * dpr);
    const ctx = c.getContext('2d')!;
    ctx.setTransform((dpr * pw) / w, 0, 0, (dpr * ph) / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    drawRef.current(ctx, w, h);
  };

  useEffect(() => {
    const c = ref.current!;
    const ro = new ResizeObserver(([e]) => {
      sizeRef.current = { pw: e.contentRect.width, ph: e.contentRect.height };
      paint();
    });
    ro.observe(c);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(paint, deps);

  const host = useContext(CanvasHost);
  if (!host) return null;
  return createPortal(
    <canvas
      ref={ref}
      className="ex-canvas"
      style={{
        left: `${(x / W) * 100}%`,
        top: `${(y / H) * 100}%`,
        width: `${(w / W) * 100}%`,
        height: `${(h / H) * 100}%`,
        pointerEvents: interactive ? 'auto' : 'none',
        cursor: interactive ? 'grab' : undefined,
        touchAction: interactive ? 'none' : undefined,
      }}
      onPointerDown={onPointer && ((e) => onPointer(e, 'down'))}
      onPointerMove={onPointer && ((e) => onPointer(e, 'move'))}
      onPointerUp={onPointer && ((e) => onPointer(e, 'up'))}
      onPointerCancel={onPointer && ((e) => onPointer(e, 'up'))}
    />,
    host,
  );
}

/** Grid geometry for the 5,183-document "library". */
export function gridGeom(n: number, w: number, h: number) {
  const cols = Math.ceil(Math.sqrt((n * w) / h));
  const rows = Math.ceil(n / cols);
  const cell = Math.min(w / cols, h / rows);
  const ox = (w - cols * cell) / 2;
  const oy = (h - rows * cell) / 2;
  return { cols, rows, cell, pos: (i: number) => [ox + (i % cols) * cell, oy + Math.floor(i / cols) * cell] as const };
}
