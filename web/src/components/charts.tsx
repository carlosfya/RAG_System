import { scaleLinear, scaleLog } from 'd3-scale';
import { line } from 'd3-shape';
import { useCallback, useMemo, useRef, useState, type ReactNode } from 'react';

export const SERIES = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)', 'var(--series-4)'];

/** Measures its container so charts can draw in real pixels (crisp 1–2 px strokes). */
export function useWidth<T extends HTMLElement>(): [(el: T | null) => void, number] {
  const current = useRef<T | null>(null);
  const [w, setW] = useState(600);
  const obs = useMemo(
    () =>
      typeof ResizeObserver === 'undefined'
        ? null
        : new ResizeObserver((entries) => setW(Math.max(240, Math.floor(entries[0].contentRect.width)))),
    [],
  );
  const ref = useCallback(
    (el: T | null) => {
      if (el === current.current) return;
      obs?.disconnect();
      if (el) obs?.observe(el);
      current.current = el;
    },
    [obs],
  );
  return [ref, w];
}

export function Tooltip({ x, y, children, containerWidth }: { x: number; y: number; children: ReactNode; containerWidth: number }) {
  const flip = x > containerWidth - 240;
  return (
    <div className="tooltip" style={{ left: flip ? undefined : x + 14, right: flip ? containerWidth - x + 14 : undefined, top: y + 10 }}>
      {children}
    </div>
  );
}

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  values: { x: number; y: number }[];
  dashed?: boolean;
}

interface LineChartProps {
  series: LineSeries[];
  height?: number;
  xLabel: string;
  yLabel: string;
  xLog?: boolean;
  xTicks?: number[];
  yDomain?: [number, number];
  formatX?: (x: number) => string;
  formatY?: (y: number) => string;
  reference?: { y: number; label: string };
  highlightX?: number;
}

/** Multi-series line chart with a crosshair + tooltip listing every series at the hovered x. */
export function LineChart({
  series,
  height = 280,
  xLabel,
  yLabel,
  xLog,
  xTicks,
  yDomain,
  formatX = (x) => String(x),
  formatY = (y) => y.toFixed(3),
  reference,
  highlightX,
}: LineChartProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const m = { t: 12, r: 16, b: 40, l: 48 };
  const xs = series[0]?.values.map((v) => v.x) ?? [];
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const allY = series.flatMap((s) => s.values.map((v) => v.y));
  const yd = yDomain ?? [Math.max(0, Math.min(...allY) - 0.05), Math.min(1, Math.max(...allY) + 0.03)];
  const x = (xLog ? scaleLog() : scaleLinear()).domain([xMin, xMax]).range([m.l, width - m.r]);
  const y = scaleLinear().domain(yd).range([height - m.b, m.t]).nice();
  const path = line<{ x: number; y: number }>()
    .x((d) => x(d.x))
    .y((d) => y(d.y));
  const ticksX = xTicks ?? x.ticks(6);
  const ticksY = y.ticks(5);

  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left + m.l;
    let best = xs[0];
    for (const v of xs) if (Math.abs(x(v) - px) < Math.abs(x(best) - px)) best = v;
    setHover(best);
  };

  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        {series.map((s) => (
          <span key={s.id}>
            <i className="swatch line" style={lineSwatch(s)} />
            {s.label}
          </span>
        ))}
      </div>
      <svg height={height} role="img" aria-label={`${yLabel} versus ${xLabel}`}>
        {ticksY.map((t) => (
          <g key={t}>
            <line className="gridline" x1={m.l} x2={width - m.r} y1={y(t)} y2={y(t)} />
            <text x={m.l - 8} y={y(t)} dy="0.32em" textAnchor="end">
              {formatY(t)}
            </text>
          </g>
        ))}
        <line className="axisline" x1={m.l} x2={width - m.r} y1={height - m.b} y2={height - m.b} />
        {ticksX.map((t) => (
          <text key={t} x={x(t)} y={height - m.b + 16} textAnchor="middle">
            {formatX(t)}
          </text>
        ))}
        <text x={(m.l + width - m.r) / 2} y={height - 4} textAnchor="middle">
          {xLabel}
        </text>
        <text transform={`translate(12 ${(m.t + height - m.b) / 2}) rotate(-90)`} textAnchor="middle">
          {yLabel}
        </text>
        {reference && (
          <g>
            <line x1={m.l} x2={width - m.r} y1={y(reference.y)} y2={y(reference.y)} stroke="var(--text-secondary)" strokeDasharray="4 4" />
            <text x={width - m.r} y={y(reference.y) - 6} textAnchor="end">
              {reference.label}
            </text>
          </g>
        )}
        {highlightX !== undefined && (
          <line x1={x(highlightX)} x2={x(highlightX)} y1={m.t} y2={height - m.b} stroke="var(--axis)" strokeDasharray="2 3" />
        )}
        {series.map((s) => (
          <path
            key={s.id}
            d={path(s.values) ?? ''}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dashed ? '5 4' : undefined}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={m.t} y2={height - m.b} stroke="var(--axis)" />
            {series.map((s) => {
              const v = s.values.find((p) => p.x === hover);
              return v ? <circle key={s.id} cx={x(v.x)} cy={y(v.y)} r={4.5} fill={s.color} stroke="var(--surface-1)" strokeWidth={2} /> : null;
            })}
          </g>
        )}
        <rect
          x={m.l}
          y={m.t}
          width={Math.max(0, width - m.l - m.r)}
          height={height - m.t - m.b}
          fill="transparent"
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        />
      </svg>
      {hover !== null && (
        <Tooltip x={x(hover)} y={m.t} containerWidth={width}>
          <div className="tt-title">
            {xLabel}: {formatX(hover)}
          </div>
          {[...series]
            .map((s) => ({ s, v: s.values.find((p) => p.x === hover)?.y }))
            .sort((a, b) => (b.v ?? 0) - (a.v ?? 0))
            .map(({ s, v }) => (
              <div className="tt-row" key={s.id}>
                <span>
                  <i className="swatch line" style={lineSwatch(s)} /> {s.label}
                </span>
                <span className="num">{v === undefined ? '–' : formatY(v)}</span>
              </div>
            ))}
        </Tooltip>
      )}
    </div>
  );
}

/** Diverging blue ↔ grey ↔ red colour for a value in [-1, 1]. */
export function diverging(v: number, dark: boolean): string {
  const t = Math.max(-1, Math.min(1, v));
  const mid = dark ? [56, 56, 56] : [239, 239, 239];
  const pos = dark ? [51, 140, 237] : [37, 125, 224];
  const neg = dark ? [235, 98, 99] : [236, 70, 71];
  const end = t >= 0 ? pos : neg;
  const a = Math.abs(t);
  const c = mid.map((m, i) => Math.round(m + (end[i] - m) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

const lineSwatch = (s: LineSeries): React.CSSProperties =>
  s.dashed ? { background: 'none', borderTop: `2px dashed ${s.color}`, height: 0 } : { background: s.color };
