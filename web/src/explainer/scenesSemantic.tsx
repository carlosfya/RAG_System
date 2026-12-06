// Chapter 2: sub-word tokens → transformer → 384-d vector → 3-D vector space → cosine → dense top-10.
import { useMemo, useRef, useState } from 'react';
import { diverging } from '../components/charts';
import { RankBars, SubTitle } from './common';
import type { ExplainData } from './prepare';
import {
  CanvasLayer,
  Card,
  Chip,
  DrawPath,
  Formula,
  L,
  Label,
  chipW,
  clamp,
  easeOutBack,
  fade,
  flowLayout,
  fmt,
  lerp,
  lin,
  seg,
  stagger,
  trunc,
  wrap,
  type SceneDef,
  type SceneProps,
} from './kit';

const isSpecial = (tk: string) => /^\[(CLS|SEP|PAD|UNK)\]$/.test(tk);
const nf = (v: number) => v.toLocaleString('en-US');

// ======================================================================= 8. WordPiece
function WordPiece({ ex, t, W, portrait, lang }: SceneProps) {
  const prefix = ex.data.manifest.embedder.query_prefix;
  const fs = portrait ? 14 : 16;
  const x0 = portrait ? 20 : 50;
  const maxW = W - 2 * x0;
  const toks = ex.wp.tokens;
  const widths = toks.map((tk) => chipW(tk, fs, true));
  const pos = flowLayout(widths, x0, portrait ? 250 : 230, maxW, 8, portrait ? 58 : 64);
  const prefixLen = useMemo(() => {
    // number of tokens (after [CLS]) that belong to the instruction prefix
    const words = prefix.toLowerCase().split(/\s+/).filter(Boolean).join('');
    let acc = '';
    let i = 1;
    while (i < toks.length && acc.length < words.length) acc += toks[i++].replace(/^##/, '');
    return i - 1;
  }, [prefix, toks]);
  const split = seg(t, 2, 3.2);
  const lines = wrap(prefix + ex.query, portrait ? 46 : 86);
  const sub = toks.findIndex((tk, i) => i > prefixLen && tk.startsWith('##'));
  return (
    <g>
      <g opacity={1 - split}>
        {lines.map((ln, i) => (
          <text key={i} x={x0} y={(portrait ? 120 : 130) + i * 30} fontSize={portrait ? 18 : 21} fill="var(--text-primary)">
            {i === 0 ? (
              <>
                <tspan fill="var(--text-secondary)" fontStyle="italic">
                  {ln.slice(0, Math.min(ln.length, prefix.length))}
                </tspan>
                {ln.slice(prefix.length)}
              </>
            ) : (
              ln
            )}
          </text>
        ))}
      </g>
      <g opacity={fade(t, 0.4, 2.6)}>
        <Label x={x0} y={portrait ? 60 : 70} size={15}>
          {L(lang, 'bge-small expects an instruction before every query (grey):', 'bge-small espera una instrucción delante de cada consulta (en gris):')}
        </Label>
      </g>
      {toks.map((tk, i) => {
        const k = stagger(t, i, toks.length, 2, 4.4, 0.5, easeOutBack);
        const special = isSpecial(tk);
        const isPrefix = i > 0 && i <= prefixLen;
        const color = special ? 'var(--series-2)' : isPrefix ? 'var(--axis)' : 'var(--series-1)';
        const hi = sub >= 0 && (i === sub || i === sub - 1) ? seg(t, 8, 8.5) : 0;
        return (
          <g key={i} opacity={clamp(k)} transform={`translate(0 ${lerp(-20, 0, clamp(k)) - hi * 6})`}>
            <Chip x={pos[i].x} y={pos[i].y} text={tk} size={fs} mono color={color} filled={special} />
            <text x={pos[i].x} y={pos[i].y + fs * 1.9} textAnchor="middle" fontSize={12} fontFamily="var(--mono)" fill="var(--text-secondary)" opacity={seg(t, 4.8, 5.6)}>
              {ex.wp.ids[i]}
            </text>
          </g>
        );
      })}
      <g opacity={fade(t, 5.2)}>
        {wrap(L(lang, `${toks.length} tokens · each one is a row number in a vocabulary of 30,522 word-pieces`, `${toks.length} tokens · cada uno es un número de fila en un vocabulario de 30.522 trozos de palabra`), portrait ? 50 : 120).map((ln, i) => (
          <Label key={i} x={x0} y={(portrait ? 180 : 190) + i * 22} size={16} fill="var(--text-primary)" weight={650}>
            {ln}
          </Label>
        ))}
      </g>
      <g opacity={fade(t, 8)} transform={`translate(0 ${portrait ? 0 : 0})`}>
        <Card x={x0} y={portrait ? 700 : 545} w={maxW} h={portrait ? 160 : 110}>
          {wrap(
            sub >= 0
              ? L(lang, `Unknown long words are split into known pieces: "${toks[sub - 1]}" + "${toks[sub]}". "##" means "glued to the previous piece". [CLS] and [SEP] are special markers: start and end.`, `Las palabras largas desconocidas se parten en trozos conocidos: "${toks[sub - 1]}" + "${toks[sub]}". "##" significa "pegado al trozo anterior". [CLS] y [SEP] son marcadores especiales de inicio y fin.`)
              : L(lang, 'Every word of your query is in the vocabulary as a whole piece. Longer rare words would be split into pieces marked "##". [CLS] and [SEP] are special markers: start and end.', 'Todas tus palabras están en el vocabulario como piezas enteras. Las palabras raras largas se partirían en trozos marcados con "##". [CLS] y [SEP] son marcadores especiales de inicio y fin.'),
            portrait ? 52 : 120,
          ).map((ln, i) => (
            <text key={i} x={x0 + 20} y={(portrait ? 736 : 582) + i * 25} fontSize={portrait ? 15 : 17} fill="var(--text-primary)">
              {ln}
            </text>
          ))}
        </Card>
      </g>
    </g>
  );
}

// ======================================================================= 9. transformer
// Real attention: ex.attn holds the embedder's attention for prefix+query, averaged over its 12
// heads. att(l, i, j) = share of token i's attention that goes to token j in layer l+1.
function att(ex: ExplainData, l: number, i: number, j: number): number {
  const a = ex.attn!;
  return a.data[(l * a.seq + i) * a.seq + j];
}

// Which positions of the full token list are drawn (long queries keep the first maxT-1 and [SEP]).
function shownIndex(n: number, maxT: number): number[] {
  return n > maxT ? [...Array.from({ length: maxT - 1 }, (_, i) => i), n - 1] : Array.from({ length: n }, (_, i) => i);
}

// What [CLS] reads from in the last layer: the tokens that end up shaping the query vector.
export function clsReads(ex: ExplainData, k = 3): { tok: string; j: number; w: number }[] {
  if (!ex.attn) return [];
  const L = ex.attn.layers - 1;
  const toks = ex.wp.tokens;
  return toks
    .map((tok, j) => ({ tok, j, w: att(ex, L, 0, j) }))
    .filter((x) => x.j > ex.wp.prefix && !isSpecial(x.tok) && /\w/.test(x.tok))
    .sort((a, b) => b.w - a.w)
    .slice(0, k);
}

function Transformer({ ex, t, W, portrait, lang }: SceneProps) {
  const toks = ex.wp.tokens;
  const maxT = portrait ? 18 : 30;
  const idx = useMemo(() => shownIndex(toks.length, maxT), [toks.length, maxT]);
  const shown = idx.map((i) => toks[i]);
  const nT = shown.length;
  // For every layer and shown token: its 2 strongest links to other shown tokens (real weights).
  const links = useMemo(() => {
    if (!ex.attn) return null;
    return Array.from({ length: ex.attn.layers }, (_, l) =>
      idx.map((oi, p) =>
        idx
          .map((oj, q) => ({ q, w: att(ex, l, oi, oj) }))
          .filter((x) => x.q !== p)
          .sort((a, b) => b.w - a.w)
          .slice(0, 2),
      ),
    );
  }, [ex, idx]);
  // [CLS] row of the last layer, normalised to its strongest non-[CLS] target.
  const clsRow = useMemo(() => {
    if (!ex.attn) return null;
    const row = idx.map((oj) => att(ex, ex.attn!.layers - 1, 0, oj));
    const m = Math.max(...row.slice(1));
    return row.map((w) => w / m);
  }, [ex, idx]);
  const clsK = seg(t, 10.4, 11.2);
  const reads = clsReads(ex);
  const layers = 12;
  const area = portrait ? { x: 40, y: 230, w: W - 80, h: 540 } : { x: 80, y: 80, w: 820, h: 470 };
  const xs = (i: number) => area.x + (nT === 1 ? area.w / 2 : (i / (nT - 1)) * area.w);
  const ly = (l: number) => area.y + area.h - (l / layers) * area.h;
  const wave = lin(t, 1.5, 11) * layers; // layer currently being computed
  const outK = seg(t, 11.4, 13);
  const vec = ex.qVec;
  const vmax = 2.5 * Math.sqrt(Array.from(vec).reduce((a, b) => a + b * b, 0) / vec.length);
  const vx = portrait ? 40 : 990;
  const vy = portrait ? 90 : 90;
  return (
    <g>
      {/* layer bands */}
      {Array.from({ length: layers + 1 }, (_, l) => (
        <g key={l} opacity={fade(t, 0.2 + l * 0.05)}>
          <rect x={area.x - 30} y={ly(l) - 14} width={area.w + 60} height={28} rx={14} fill={l === 0 ? 'var(--surface-2)' : 'var(--series-1)'} opacity={l === 0 ? 1 : 0.04 + 0.1 * clamp(wave - l + 1)} />
          <text x={area.x - 40} y={ly(l) + 5} textAnchor="end" fontSize={13} fill="var(--text-secondary)" fontFamily="var(--mono)">
            {l === 0 ? L(lang, 'input', 'entrada') : `L${l}`}
          </text>
        </g>
      ))}
      {/* attention arcs for the layer being computed */}
      {Array.from({ length: layers }, (_, l) => {
        const k = clamp(wave - l);
        const o = k > 0 && k < 1 ? Math.sin(k * Math.PI) : 0;
        if (o <= 0.01) return null;
        return (
          <g key={l} opacity={o}>
            {links?.[l].map((ls, i) =>
              ls.map(({ q: j, w }) => (
                <path
                  key={`${i}-${j}`}
                  d={`M${xs(j)},${ly(l)} C${xs(j)},${ly(l) - 40} ${xs(i)},${ly(l + 1) + 40} ${xs(i)},${ly(l + 1)}`}
                  fill="none"
                  stroke={isSpecial(shown[j]) ? 'var(--series-2)' : 'var(--series-1)'}
                  strokeWidth={0.6 + 5 * w}
                  opacity={0.2 + 0.75 * Math.min(1, w / 0.35)}
                />
              )),
            )}
          </g>
        );
      })}
      {/* token nodes per layer */}
      {Array.from({ length: layers + 1 }, (_, l) =>
        shown.map((_tk, i) => {
          const done = clamp(wave - l + 1);
          if (l > 0 && done <= 0) return null;
          const special = i === 0;
          const r = portrait ? 5 : 6;
          return (
            <circle
              key={`${l}-${i}`}
              cx={xs(i)}
              cy={ly(l)}
              r={l === layers && clsRow ? (special ? r + 4 * outK : r + 7 * clsK * clsRow[i]) : r}
              fill={special ? 'var(--series-2)' : `color-mix(in srgb, var(--series-1) ${Math.round(30 + 70 * (l / layers))}%, var(--surface-1))`}
              stroke="var(--surface-1)"
              strokeWidth={1.5}
              opacity={l === 0 ? 1 : done}
              filter={special && l === layers && outK > 0 ? 'url(#ex-glow)' : undefined}
            />
          );
        }),
      )}
      {/* input labels */}
      {shown.map((tk, i) => (
        <text key={i} transform={`translate(${xs(i)} ${ly(0) + 22}) rotate(${portrait ? 60 : 50})`} fontSize={portrait ? 12 : 13} fontFamily="var(--mono)" fill={isSpecial(tk) ? 'var(--series-2)' : 'var(--text-secondary)'} opacity={fade(t, 0.3)}>
          {trunc(tk, 10)}
        </text>
      ))}
      {toks.length > maxT && (
        <text x={xs(nT - 2) + (xs(nT - 1) - xs(nT - 2)) / 2} y={ly(0) - 18} textAnchor="middle" fontSize={14} fill="var(--text-secondary)">
          …
        </text>
      )}
      <Label x={area.x + area.w} y={area.y - 28} anchor="end" size={13} o={fade(t, 2) * (1 - clsK * (1 - seg(t, 11.4, 12)))}>
        {ex.attn
          ? L(lang, 'real attention for this query · mean of 12 heads · 2 strongest links per token', 'atención real de esta consulta · media de 12 cabezas · 2 enlaces más fuertes por token')
          : L(lang, 'attention weights unavailable in this browser', 'pesos de atención no disponibles en este navegador')}
      </Label>
      {/* what [CLS] reads in the last layer: bigger dots on the top row + the top words named */}
      {reads.length > 0 && clsK > 0 && (
        <g opacity={clsK * (1 - seg(t, 11.4, 12))}>
          {[...reads].sort((a, b) => a.j - b.j).map((r, k) => {
            const p = idx.indexOf(r.j);
            if (p < 0) return null;
            return (
              <text key={k} x={xs(p)} y={ly(layers) - 20 - (k % 3) * 16} textAnchor="middle" fontSize={13} fontWeight={700} fontFamily="var(--mono)" fill="var(--series-2)">
                {trunc(r.tok, 10)} {Math.round(r.w * 100)}%
              </text>
            );
          })}
        </g>
      )}
      {/* CLS → vector */}
      {outK > 0 && (
        <g>
          <DrawPath
            d={portrait ? `M${xs(0)},${ly(layers) - 10} C${xs(0)},${ly(layers) - 60} ${vx + 40},${vy + 120} ${vx + 40},${vy + 70}` : `M${xs(0)},${ly(layers)} C${xs(0)},${ly(layers) - 50} ${vx - 60},${vy + 20} ${vx - 8},${vy + 20}`}
            k={outK}
            stroke="var(--series-2)"
            width={2.5}
            arrow
          />
          {Array.from(vec, (v, j) => {
            const k = seg(t, 12.4 + (j / vec.length) * 1.6, 12.6 + (j / vec.length) * 1.6);
            if (k <= 0) return null;
            if (portrait) {
              const cols = 64;
              return <rect key={j} x={vx + (j % cols) * ((W - 80) / cols)} y={vy + Math.floor(j / cols) * 9} width={(W - 80) / cols - 1} height={8} fill={diverging(v / vmax, document.documentElement.dataset.theme === 'dark')} opacity={k} />;
            }
            const cols = 8;
            return <rect key={j} x={vx + (j % cols) * 20} y={vy + Math.floor(j / cols) * 11} width={19} height={10} fill={diverging(v / vmax, document.documentElement.dataset.theme === 'dark')} opacity={k} />;
          })}
          <text x={portrait ? vx : vx + 80} y={portrait ? vy - 16 : vy - 16} textAnchor={portrait ? 'start' : 'middle'} fontSize={15} fontWeight={700} fill="var(--text-primary)" opacity={seg(t, 13, 14)}>
            {L(lang, '[CLS] output = 384 numbers', 'salida de [CLS] = 384 números')}
          </text>
        </g>
      )}
    </g>
  );
}

// ======================================================================= 10. the vector
function VectorScene({ ex, t, W, portrait, lang, dark }: SceneProps) {
  const v = ex.qVec;
  const vmax = 2.5 * Math.sqrt(Array.from(v).reduce((a, b) => a + b * b, 0) / v.length);
  const cols = 24;
  const cell = portrait ? 22 : 24;
  const gx = portrait ? (W - cols * cell) / 2 : 50;
  const gy = portrait ? 60 : 80;
  const norm = Math.sqrt(Array.from(v).reduce((a, b) => a + b * b, 0));
  const order = useMemo(() => Array.from(v.keys()).sort((a, b) => Math.abs(v[b]) - Math.abs(v[a])).slice(0, 4), [v]);
  const panel = portrait ? { x: 30, y: gy + 16 * cell + 50, w: W - 60 } : { x: 680, y: 70, w: W - 710 };
  const scale = ex.data.store.scales[ex.run.dense[0].doc];
  const dv = ex.denseDocVec;
  const j0 = order[0];
  const q8 = Math.round(dv[j0] / scale);
  return (
    <g>
      {Array.from(v, (x, j) => {
        const k = seg(t, 0.3 + (j / v.length) * 2.6, 0.6 + (j / v.length) * 2.6);
        const hi = order.includes(j) ? seg(t, 4, 4.6) : 0;
        return <rect key={j} x={gx + (j % cols) * cell} y={gy + Math.floor(j / cols) * cell} width={cell - 2} height={cell - 2} rx={3} fill={diverging(x / vmax, dark)} opacity={k * (1 - 0.6 * seg(t, 4, 4.6) * (order.includes(j) ? 0 : 1))} stroke={hi ? 'var(--text-primary)' : undefined} strokeWidth={hi * 2} />;
      })}
      <g opacity={fade(t, 2.6)}>
        <text x={gx} y={gy + 16 * cell + 24} fontSize={14} fill="var(--text-secondary)">
          <tspan fill={diverging(-1, dark)} fontWeight={800}>■</tspan> {L(lang, 'negative', 'negativo')} <tspan dx={10} fill={diverging(1, dark)} fontWeight={800}>■</tspan> {L(lang, 'positive', 'positivo')} · 24 × 16 = 384
        </text>
      </g>
      <g opacity={fade(t, 4)}>
        <SubTitle x={panel.x} y={panel.y}>
          {L(lang, 'Each number is one learned "feature"', 'Cada número es un "rasgo" aprendido')}
        </SubTitle>
        {order.map((j, i) => (
          <text key={j} x={panel.x} y={panel.y + 34 + i * 26} fontSize={16} fontFamily="var(--mono)" fill="var(--text-primary)" opacity={stagger(t, i, 4, 4.2, 5.6, 0.4)}>
            dim {String(j).padStart(3, ' ')} = {v[j] >= 0 ? '+' : ''}
            {fmt(v[j], 4)}
          </text>
        ))}
        <text x={panel.x} y={panel.y + 150} fontSize={15} fill="var(--text-secondary)" opacity={seg(t, 5.6, 6.2)}>
          {L(lang, 'No single dimension means "cancer" or "protein";', 'Ninguna dimensión significa "cáncer" o "proteína";')}
        </text>
        <text x={panel.x} y={panel.y + 172} fontSize={15} fill="var(--text-secondary)" opacity={seg(t, 5.6, 6.2)}>
          {L(lang, 'meaning lives in the whole pattern.', 'el significado vive en el patrón completo.')}
        </text>
      </g>
      <g opacity={fade(t, 7)}>
        <Formula x={panel.x} y={panel.y + 230} anchor="start" size={portrait ? 20 : 22} parts={[{ t: '‖q‖ = √(q' }, { t: '1', sub: true }, { t: '² + … + q' }, { t: '384', sub: true }, { t: '²) = ' }, { t: fmt(norm, 3), w: 800, c: 'var(--series-1)' }]} />
        <text x={panel.x} y={panel.y + 262} fontSize={15} fill="var(--text-secondary)">
          {L(lang, 'Normalised to length 1: only the direction matters.', 'Normalizado a longitud 1: solo importa la dirección.')}
        </text>
      </g>
      <g opacity={fade(t, 9.5)}>
        <Card x={panel.x} y={panel.y + 290} w={panel.w} h={portrait ? 150 : 170} accent="var(--series-1)">
          {wrap(L(lang, `All ${nf(ex.data.corpus.ids.length)} documents were embedded the same way, offline. To ship them, each float is stored as a 1-byte integer plus one scale per document:`, `Los ${nf(ex.data.corpus.ids.length)} documentos se convirtieron igual, offline. Para enviarlos, cada número se guarda como entero de 1 byte más una escala por documento:`), portrait ? 54 : 50).map((ln, i) => (
            <text key={i} x={panel.x + 20} y={panel.y + 322 + i * 22} fontSize={15} fill="var(--text-primary)">
              {ln}
            </text>
          ))}
          <text x={panel.x + 20} y={panel.y + (portrait ? 400 : 420)} fontSize={15} fontFamily="var(--mono)" fill="var(--series-1)" fontWeight={700}>
            {fmt(dv[j0], 4)} ≈ {q8} × {scale.toExponential(2)}
          </text>
          <text x={panel.x + 20} y={panel.y + (portrait ? 426 : 446)} fontSize={14} fill="var(--text-secondary)">
            8.0 MB → 2.0 MB · {L(lang, 'no measurable loss', 'sin pérdida medible')}
          </text>
        </Card>
      </g>
    </g>
  );
}

// ======================================================================= 11. 3-D space
const CLUSTER_HUES = [210, 25, 165, 45, 280, 340, 95, 190, 0, 125, 255, 60, 310, 145, 230, 15];

function Space3D({ ex, t, W, H, portrait, lang, dark }: SceneProps) {
  const drag = useRef({ yaw: 0, pitch: 0, x: 0, y: 0, down: false });
  const [, force] = useState(0);
  const { coords } = ex.pca;
  const n = coords.length / 3;
  const norm = useMemo(() => {
    // scale so the bulk of points fits a unit sphere
    const r = new Float32Array(n);
    for (let i = 0; i < n; i++) r[i] = Math.hypot(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]);
    const s = [...r].sort((a, b) => a - b)[Math.floor(n * 0.97)] || 1;
    return 1 / s;
  }, [coords, n]);
  const top = ex.run.dense.slice(0, 10).map((d) => d.doc);
  const area = portrait ? { x: 0, y: 40, w: W, h: 700 } : { x: 0, y: 0, w: W, h: H };
  const grow = seg(t, 0.2, 2.6);
  const qIn = seg(t, 4, 6.4);
  const linesK = seg(t, 7.2, 9);
  const zoom = seg(t, 12, 16);
  const yaw = -0.6 + t * 0.22 + drag.current.yaw;
  const pitch = 0.35 + drag.current.pitch;
  const q = ex.qPca.map((v) => v * norm) as [number, number, number];
  const cluster = ex.data.map.cluster;
  const pal = useMemo(() => CLUSTER_HUES.map((h) => (dark ? `hsla(${h},55%,62%,` : `hsla(${h},55%,42%,`)), [dark]);

  return (
    <g>
      <CanvasLayer
        {...area}
        W={W}
        H={H}
        deps={[t, dark, drag.current.yaw, drag.current.pitch]}
        interactive
        onPointer={(e, kind) => {
          const d = drag.current;
          if (kind === 'down') {
            d.down = true;
            d.x = e.clientX;
            d.y = e.clientY;
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
          } else if (kind === 'move' && d.down) {
            d.yaw += (e.clientX - d.x) * 0.01;
            d.pitch = clamp(d.pitch + (e.clientY - d.y) * 0.01, -1.2, 1.2);
            d.x = e.clientX;
            d.y = e.clientY;
            force((v) => v + 1);
          } else if (kind === 'up') d.down = false;
        }}
        draw={(ctx, w, h) => {
          const cy = Math.cos(yaw);
          const sy = Math.sin(yaw);
          const cp = Math.cos(pitch);
          const sp = Math.sin(pitch);
          // camera: zooms towards the query at the end
          const focus = [q[0] * zoom, q[1] * zoom, q[2] * zoom];
          const dist = lerp(3.4, 2.3, zoom);
          const f = Math.min(w, h) * lerp(1.7, 1.9, zoom);
          const proj = (x: number, y: number, z: number) => {
            x -= focus[0];
            y -= focus[1];
            z -= focus[2];
            const x1 = cy * x + sy * z;
            const z1 = -sy * x + cy * z;
            const y1 = cp * y - sp * z1;
            const z2 = sp * y + cp * z1;
            const s = f / (dist - z2);
            return [w / 2 + x1 * s, h / 2 - y1 * s, z2, s] as const;
          };
          // axes
          ctx.lineWidth = 1;
          ctx.font = '600 13px system-ui';
          (['PC1', 'PC2', 'PC3'] as const).forEach((lab, a) => {
            const e = [0, 0, 0];
            e[a] = 1.2;
            const o = proj(0, 0, 0);
            const p = proj(e[0], e[1], e[2]);
            ctx.strokeStyle = dark ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.25)';
            ctx.beginPath();
            ctx.moveTo(o[0], o[1]);
            ctx.lineTo(p[0], p[1]);
            ctx.stroke();
            ctx.fillStyle = dark ? 'rgba(255,255,255,0.5)' : 'rgba(0,0,0,0.5)';
            ctx.fillText(lab, p[0] + 4, p[1]);
          });
          // points, back to front
          const pts: [number, number, number, number, number][] = [];
          for (let i = 0; i < n; i++) {
            const p = proj(coords[3 * i] * norm * grow, coords[3 * i + 1] * norm * grow, coords[3 * i + 2] * norm * grow);
            pts.push([p[0], p[1], p[2], p[3], i]);
          }
          pts.sort((a, b) => a[2] - b[2]);
          const topSet = new Set(top);
          for (const [x, y, z, s, i] of pts) {
            if (topSet.has(i) && linesK > 0) continue;
            const a = clamp(0.35 + 0.3 * (z + 1)) * (1 - 0.4 * linesK);
            ctx.fillStyle = pal[cluster[i] % pal.length] + a + ')';
            const r = Math.min(3.6, Math.max(1.5, s * 0.0075));
            ctx.fillRect(x - r / 2, y - r / 2, r, r);
          }
          if (qIn > 0) {
            const start = [q[0], q[1] + 2.5, q[2]];
            const qp = proj(lerp(start[0], q[0], qIn), lerp(start[1], q[1], qIn), lerp(start[2], q[2], qIn));
            if (linesK > 0) {
              top.forEach((d, r) => {
                const p = proj(coords[3 * d] * norm, coords[3 * d + 1] * norm, coords[3 * d + 2] * norm);
                ctx.strokeStyle = dark ? 'rgba(80,160,240,0.7)' : 'rgba(37,125,224,0.7)';
                ctx.lineWidth = 1.4;
                ctx.globalAlpha = linesK;
                ctx.beginPath();
                ctx.moveTo(qp[0], qp[1]);
                ctx.lineTo(lerp(qp[0], p[0], linesK), lerp(qp[1], p[1], linesK));
                ctx.stroke();
                ctx.globalAlpha = 1;
                ctx.beginPath();
                ctx.arc(p[0], p[1], 5.5, 0, Math.PI * 2);
                ctx.fillStyle = dark ? '#338ced' : '#257de0';
                ctx.fill();
                if (ex.relevant?.has(d)) {
                  ctx.strokeStyle = '#0aac23';
                  ctx.lineWidth = 2.5;
                  ctx.beginPath();
                  ctx.arc(p[0], p[1], 9, 0, Math.PI * 2);
                  ctx.stroke();
                }
                if (r < 3) {
                  ctx.fillStyle = dark ? '#efefef' : '#191919';
                  ctx.font = '700 12px system-ui';
                  ctx.fillText(String(r + 1), p[0] + 7, p[1] - 7);
                }
              });
            }
            // query star
            ctx.save();
            ctx.translate(qp[0], qp[1]);
            ctx.shadowColor = dark ? '#e76624' : '#f47230';
            ctx.shadowBlur = 16;
            ctx.beginPath();
            for (let i = 0; i < 10; i++) {
              const ang = (Math.PI / 5) * i - Math.PI / 2;
              const rr = i % 2 ? 5 : 12;
              ctx.lineTo(rr * Math.cos(ang), rr * Math.sin(ang));
            }
            ctx.closePath();
            ctx.fillStyle = dark ? '#e76624' : '#f47230';
            ctx.fill();
            ctx.restore();
          }
        }}
      />
      <g opacity={fade(t, 1)}>
        <rect x={portrait ? 20 : 30} y={portrait ? 760 : 30} width={portrait ? W - 40 : 330} height={portrait ? 110 : 118} rx={12} fill="var(--surface-1)" stroke="var(--border)" opacity={0.92} />
        <text x={portrait ? 38 : 48} y={portrait ? 790 : 60} fontSize={15} fontWeight={700} fill="var(--text-primary)">
          {L(lang, `${nf(n)} documents, 384-D → 3-D (PCA)`, `${nf(n)} documentos, 384-D → 3-D (PCA)`)}
        </text>
        <text x={portrait ? 38 : 48} y={portrait ? 814 : 84} fontSize={14} fill="var(--text-secondary)">
          {L(lang, 'colour = topic cluster · drag to rotate', 'color = cluster temático · arrastra para girar')}
        </text>
        <text x={portrait ? 38 : 48} y={portrait ? 838 : 108} fontSize={14} fill="var(--text-secondary)">
          {L(lang, `these 3 axes keep ${Math.round(ex.pca.explained.reduce((a, b) => a + b, 0) * 100)}% of the variance —`, `estos 3 ejes conservan el ${Math.round(ex.pca.explained.reduce((a, b) => a + b, 0) * 100)}% de la varianza —`)}
        </text>
        <text x={portrait ? 38 : 48} y={portrait ? 860 : 130} fontSize={14} fill="var(--text-secondary)" opacity={portrait ? 0 : 1}>
          {L(lang, 'search itself uses all 384', 'la búsqueda usa las 384')}
        </text>
      </g>
      <g opacity={fade(t, 4.4)}>
        <circle cx={portrait ? 34 : W - 300} cy={portrait ? 20 : 50} r={7} fill="var(--series-2)" />
        <text x={portrait ? 48 : W - 286} y={portrait ? 25 : 55} fontSize={15} fill="var(--text-primary)">
          {L(lang, 'your query, placed exactly', 'tu consulta, colocada exactamente')}
        </text>
        <circle cx={portrait ? W / 2 + 70 : W - 300} cy={portrait ? 20 : 80} r={6} fill="var(--series-1)" opacity={seg(t, 7.2, 8)} />
        <text x={portrait ? W / 2 + 84 : W - 286} y={portrait ? 25 : 85} fontSize={15} fill="var(--text-primary)" opacity={seg(t, 7.2, 8)}>
          {L(lang, 'top-10 nearest', 'top-10 más cercanos')}
        </text>
      </g>
    </g>
  );
}

// ======================================================================= 12. cosine similarity
function Cosine({ ex, t, W, portrait, lang }: SceneProps) {
  const q = ex.qVec;
  const d = ex.denseDocVec;
  const s = ex.run.dense[0].score;
  const sFar = ex.farDoc.score;
  const th = Math.acos(clamp(s, -1, 1));
  const thFar = Math.acos(clamp(sFar, -1, 1));
  const o = portrait ? { x: 110, y: 330, r: 230 } : { x: 130, y: 470, r: 300 };
  const k = seg(t, 0.4, 2.2);
  const angQ = 1.25; // radians, direction of the query arrow on screen
  const tip = (a: number, r = o.r) => [o.x + r * Math.cos(a), o.y - r * Math.sin(a)] as const;
  const [qx, qy] = tip(angQ);
  const [dx, dy] = tip(angQ - th * seg(t, 2, 3.6));
  const [fx, fy] = tip(angQ - thFar * seg(t, 5.2, 6.6));
  const arc = (a0: number, a1: number, r: number) => {
    const [x0, y0] = tip(a0, r);
    const [x1, y1] = tip(a1, r);
    return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
  };
  // dot product panel
  const P = portrait ? { x: 30, y: 560, w: W - 60, h: 300 } : { x: 560, y: 70, w: W - 600, h: 560 };
  const cols = 48;
  const cw = P.w / cols;
  const scan = lin(t, 8, 15) * q.length;
  const cum: number[] = [];
  let acc = 0;
  for (let j = 0; j < q.length; j++) cum.push((acc += q[j] * d[j]));
  const rms = (a: ArrayLike<number>) => Math.sqrt(Array.from(a).reduce((x, y) => x + y * y, 0) / a.length);
  const vmaxQ = 1.2 * rms(q);
  const vmaxD = 1.2 * rms(d);
  const prodMax = 1.2 * rms(Array.from(q, (x, j) => x * d[j]));
  const ch = { x: P.x, y: P.y + 150, w: P.w, h: P.h - (portrait ? 170 : 220) };
  const cy = (v: number) => ch.y + ch.h - (v / Math.max(s, 0.1) / 1.1) * ch.h;
  const shownN = Math.floor(scan);
  const path = cum
    .slice(0, Math.max(1, shownN))
    .map((v, j) => `${j ? 'L' : 'M'}${(ch.x + (j / (q.length - 1)) * ch.w).toFixed(1)},${cy(v).toFixed(1)}`)
    .join(' ');
  const dark = document.documentElement.dataset.theme === 'dark';
  return (
    <g>
      <circle cx={o.x} cy={o.y} r={o.r} fill="none" stroke="var(--grid)" strokeDasharray="4 6" opacity={k} />
      <line x1={o.x} y1={o.y} x2={lerp(o.x, qx, k)} y2={lerp(o.y, qy, k)} stroke="var(--series-2)" strokeWidth={4} markerEnd={k > 0.95 ? 'url(#ex-arrow-q)' : undefined} />
      <text x={qx + 12} y={qy} fontSize={17} fontWeight={750} fill="var(--series-2)" opacity={k}>
        {L(lang, 'query', 'consulta')}
      </text>
      <g opacity={seg(t, 2, 2.6)}>
        <line x1={o.x} y1={o.y} x2={dx} y2={dy} stroke="var(--series-1)" strokeWidth={4} markerEnd="url(#ex-arrow-d)" />
        <path d={arc(angQ, angQ - th * seg(t, 2, 3.6), o.r * 0.32)} fill="none" stroke="var(--series-1)" strokeWidth={2.5} />
        <text x={dx + 10} y={dy + 22} fontSize={16} fontWeight={700} fill="var(--series-1)">
          {L(lang, 'dense #1', 'dense #1')}
        </text>
        <text x={tip(angQ - th / 2, o.r * 0.4)[0] + 6} y={tip(angQ - th / 2, o.r * 0.4)[1]} fontSize={16} fontWeight={700} fill="var(--series-1)" opacity={seg(t, 3.6, 4.2)}>
          {Math.round((th * 180) / Math.PI)}° · cos = {fmt(s, 3)}
        </text>
      </g>
      <g opacity={fade(t, 5.2) * 0.9}>
        <line x1={o.x} y1={o.y} x2={fx} y2={fy} stroke="var(--axis)" strokeWidth={3} strokeDasharray="6 5" />
        <path d={arc(angQ, angQ - thFar * seg(t, 5.2, 6.6), o.r * 0.18)} fill="none" stroke="var(--axis)" strokeWidth={2} />
        <text x={fx + 8} y={fy + (fy > o.y - 20 ? -12 : 22)} fontSize={15} fill="var(--text-secondary)">
          {L(lang, 'least similar doc', 'doc menos parecido')} · {Math.round((thFar * 180) / Math.PI)}° · cos = {fmt(sFar, 3)}
        </text>
      </g>
      <g opacity={fade(t, 7.6)}>
        <Formula
          x={P.x}
          y={P.y}
          anchor="start"
          size={portrait ? 19 : 22}
          parts={[{ t: 'cos θ = q · d = ' }, { t: 'q', c: 'var(--series-2)' }, { t: '1', sub: true }, { t: 'd', c: 'var(--series-1)' }, { t: '1', sub: true }, { t: ' + q' }, { t: '2', sub: true }, { t: 'd' }, { t: '2', sub: true }, { t: ' + … + q' }, { t: '384', sub: true }, { t: 'd' }, { t: '384', sub: true }]}
        />
        {[
          { lab: 'q', v: q, m: vmaxQ, y: P.y + 26 },
          { lab: 'd', v: d, m: vmaxD, y: P.y + 56 },
          { lab: 'q·d', v: q.map((x, j) => x * d[j]), m: prodMax, y: P.y + 86 },
        ].map((row) => (
          <g key={row.lab}>
            <text x={P.x - 8} y={row.y + 18} textAnchor="end" fontSize={13} fontFamily="var(--mono)" fill="var(--text-secondary)">
              {portrait ? '' : row.lab}
            </text>
            {Array.from({ length: cols }, (_, c) => {
              // each cell summarises 8 consecutive dimensions
              const j0 = c * 8;
              let m = 0;
              for (let j = j0; j < j0 + 8; j++) m += row.v[j];
              m /= 8;
              const lit = scan >= j0;
              return <rect key={c} x={P.x + c * cw} y={row.y} width={cw - 1} height={24} fill={diverging((m / row.m) * 2, dark)} opacity={row.lab === 'q·d' ? (lit ? 1 : 0.12) : 1} />;
            })}
          </g>
        ))}
        <rect x={P.x + (Math.min(scan, q.length - 1) / q.length) * P.w - 1} y={P.y + 20} width={3} height={96} fill="var(--text-primary)" opacity={scan > 0 && scan < q.length ? 1 : 0} />
        <line x1={ch.x} x2={ch.x + ch.w} y1={cy(0)} y2={cy(0)} stroke="var(--axis)" />
        <line x1={ch.x} x2={ch.x + ch.w} y1={cy(s)} y2={cy(s)} stroke="var(--series-1)" strokeDasharray="4 4" opacity={seg(t, 15, 15.6)} />
        <path d={path} fill="none" stroke="var(--series-1)" strokeWidth={2.5} />
        <text x={ch.x} y={ch.y - 10} fontSize={14} fill="var(--text-secondary)">
          {L(lang, 'running sum over the 384 dimensions', 'suma acumulada sobre las 384 dimensiones')}
        </text>
        <text x={ch.x + ch.w} y={cy(cum[Math.max(0, shownN - 1)]) - 12} textAnchor="end" fontSize={portrait ? 20 : 24} fontWeight={800} fill="var(--series-1)" fontFamily="var(--mono)">
          {fmt(cum[Math.max(0, Math.min(q.length - 1, shownN - 1))], 3)}
        </text>
        <text x={ch.x} y={ch.y + ch.h + 26} fontSize={14} fill="var(--text-secondary)" opacity={seg(t, 15, 15.6)}>
          {L(lang, `dim 1 → dim 384 · int8 storage gives ${fmt(s, 4)}, same ranking as float32`, `dim 1 → dim 384 · con int8 da ${fmt(s, 4)}, mismo ranking que float32`)}
        </text>
      </g>
    </g>
  );
}

// ======================================================================= 13. dense vs BM25
function DenseRank({ ex, t, W, portrait, lang }: SceneProps) {
  const b = ex.run.bm25.slice(0, 10).map((d) => d.doc);
  const dn = ex.run.dense.slice(0, 10).map((d) => d.doc);
  const overlap = dn.filter((d) => b.includes(d));
  if (portrait) {
    return (
      <g>
        <Label x={20} y={40} size={17} weight={700} fill="var(--text-primary)" o={fade(t, 0)}>
          {L(lang, 'Top 10 by meaning (cosine similarity)', 'Top 10 por significado (similitud coseno)')}
        </Label>
        <RankBars ex={ex} items={ex.run.dense.slice(0, 10)} x={20} y={60} w={W - 40} rowH={58} t={t} start={0.6} color="var(--series-1)" lang={lang} fmtScore={(v) => fmt(v, 3)} min={ex.run.dense[9].score - 0.02} />
        <g opacity={fade(t, 5)}>
          <Card x={20} y={660} w={W - 40} h={200} accent="var(--series-3)">
            <text x={44} y={704} fontSize={40} fontWeight={800} fill="var(--series-3)">
              {overlap.length}/10
            </text>
            {wrap(L(lang, 'also in the BM25 top 10. The rest were found only through meaning — or only through keywords. Each road sees what the other misses.', 'también están en el top 10 de BM25. El resto solo se encontró por significado — o solo por palabras clave. Cada camino ve lo que el otro no.'), 48).map((ln, i) => (
              <text key={i} x={44} y={740 + i * 24} fontSize={16} fill="var(--text-primary)">
                {ln}
              </text>
            ))}
          </Card>
        </g>
      </g>
    );
  }
  const colW = 470;
  const lx = 60;
  const rx = W - 60 - colW;
  const rowH = 50;
  const y0 = 100;
  const title = (d: number) => trunc(ex.data.corpus.titles[d] || ex.data.corpus.texts[d], 44);
  const col = (docs: number[], x: number, color: string, start: number, head: string, scores: number[]) => (
    <g>
      <Label x={x} y={y0 - 26} size={18} weight={750} fill={color} o={fade(t, start)}>
        {head}
      </Label>
      {docs.map((d, i) => {
        const k = stagger(t, i, 10, start, start + 2, 0.5);
        const shared = overlap.includes(d);
        return (
          <g key={d} opacity={k} transform={`translate(0 ${lerp(16, 0, k)})`}>
            <rect x={x} y={y0 + i * rowH} width={colW} height={rowH - 8} rx={8} fill={shared && seg(t, 6, 7) > 0 ? `color-mix(in srgb, var(--series-3) ${Math.round(14 * seg(t, 6, 7))}%, var(--surface-1))` : 'var(--surface-1)'} stroke="var(--border)" />
            <text x={x + 14} y={y0 + i * rowH + 27} fontSize={15} fontWeight={750} fill="var(--text-secondary)" fontFamily="var(--mono)">
              {i + 1}
            </text>
            <text x={x + 64} y={y0 + i * rowH + 27} fontSize={15} fill="var(--text-primary)">
              {title(d)}
            </text>
            <text x={x + colW - 12} y={y0 + i * rowH + 27} textAnchor="end" fontSize={13} fill="var(--text-secondary)" fontFamily="var(--mono)">
              {scores[i].toFixed(scores[i] < 2 ? 3 : 1)}
            </text>
            {ex.relevant?.has(d) && (
              <g transform={`translate(${x + 48} ${y0 + i * rowH + 21})`}>
                <circle r={8} fill="var(--good)" />
                <path d="M-3.5 0 L-1 3 L4 -3" stroke="#fff" strokeWidth={2} fill="none" />
              </g>
            )}
          </g>
        );
      })}
    </g>
  );
  return (
    <g>
      {col(b, lx, 'var(--series-4)', 0.3, L(lang, 'BM25 · keywords', 'BM25 · palabras clave'), ex.run.bm25.slice(0, 10).map((x) => x.score))}
      {col(dn, rx, 'var(--series-1)', 1.6, L(lang, 'Dense · meaning (cosine)', 'Denso · significado (coseno)'), ex.run.dense.slice(0, 10).map((x) => x.score))}
      {overlap.map((d, i) => {
        const a = b.indexOf(d);
        const c = dn.indexOf(d);
        const y1 = y0 + a * rowH + 22;
        const y2 = y0 + c * rowH + 22;
        return <DrawPath key={d} d={`M${lx + colW},${y1} C${lx + colW + 60},${y1} ${rx - 60},${y2} ${rx},${y2}`} k={seg(t, 5 + i * 0.2, 6.2 + i * 0.2)} stroke="var(--series-3)" width={2.5} />;
      })}
      <g opacity={fade(t, 7.5)}>
        <text x={W / 2} y={y0 + 10 * rowH + 30} textAnchor="middle" fontSize={20} fontWeight={750} fill="var(--text-primary)">
          {L(lang, `${overlap.length} of 10 in common — each road finds documents the other misses`, `${overlap.length} de 10 en común — cada camino encuentra documentos que el otro no ve`)}
        </text>
      </g>
    </g>
  );
}

export const SEMANTIC_SCENES: SceneDef[] = [
  {
    id: 'wordpiece',
    chapter: 2,
    title: { en: 'Text → sub-word tokens', es: 'Texto → tokens sub-palabra' },
    duration: 13,
    Component: WordPiece,
    beats: () => [
      { at: 0, en: 'The second road uses a neural network, bge-small, that turns text into numbers capturing its meaning. It first prepends a short instruction to your question.', es: 'El segundo camino usa una red neuronal, bge-small, que convierte texto en números que capturan su significado. Primero antepone una instrucción corta a tu pregunta.' },
      { at: 2, en: 'Then it splits the text into tokens from a fixed vocabulary. These are the real tokens of your query.', es: 'Después parte el texto en tokens de un vocabulario fijo. Estos son los tokens reales de tu consulta.' },
      { at: 4.8, en: 'Each token is just an ID — a row number. Stop-words stay: here grammar and word order matter.', es: 'Cada token es solo un ID — un número de fila. Las stop-words se quedan: aquí la gramática y el orden sí importan.' },
      { at: 8, en: 'Sub-word pieces let the model handle words it has never seen, by composing pieces it knows.', es: 'Los trozos sub-palabra permiten manejar palabras nunca vistas, componiéndolas con trozos conocidos.' },
    ],
  },
  {
    id: 'transformer',
    chapter: 2,
    title: { en: 'A transformer reads in context', es: 'Un transformer lee en contexto' },
    duration: 16,
    Component: Transformer,
    beats: (ex) => {
      const reads = clsReads(ex);
      return [
      { at: 0, en: 'Each token starts as a vector looked up from its ID. Then 12 transformer layers refine them.', es: 'Cada token empieza como un vector buscado por su ID. Luego 12 capas transformer lo refinan.' },
      { at: 2, en: 'In every layer, each token "attends" to the others — mixing in information from the words around it. That is how "cell" learns whether it means biology or a prison.', es: 'En cada capa, cada token "atiende" a los demás — mezclando información de las palabras de alrededor. Así "cell" aprende si es biología o una cárcel.' },
      { at: 8, en: 'Every line is a real weight from the model running on your query: thicker = stronger. Much of the attention goes to [CLS], [SEP] and punctuation; real BERT-style models use them as a "resting place" when nothing else is relevant.', es: 'Cada línea es un peso real del modelo procesando tu consulta: más gruesa = más fuerte. Mucha atención va a [CLS], [SEP] y la puntuación; los modelos tipo BERT reales los usan como "lugar de descanso" cuando nada más es relevante.' },
      ...(reads.length
        ? [{ at: 10.4, en: `In the last layer, among your own words, [CLS] reads most from ${reads.map((r) => `"${r.tok}" (${Math.round(r.w * 100)}%)`).join(', ')}. Bigger dots = more attention.`, es: `En la última capa, entre tus propias palabras, [CLS] lee sobre todo de ${reads.map((r) => `"${r.tok}" (${Math.round(r.w * 100)}%)`).join(', ')}. Puntos más grandes = más atención.` }]
        : []),
      { at: 11.4, en: 'The final vector of the special [CLS] token, which has gathered information from the whole sentence, becomes the embedding of your query.', es: 'El vector final del token especial [CLS], que ha reunido información de toda la frase, se convierte en el embedding de tu consulta.' },
    ];
    },
  },
  {
    id: 'vector',
    chapter: 2,
    title: { en: 'Your question as 384 numbers', es: 'Tu pregunta como 384 números' },
    duration: 13,
    Component: VectorScene,
    beats: () => [
      { at: 0, en: 'This is your query’s embedding: 384 real numbers, coloured blue for positive and red for negative.', es: 'Este es el embedding de tu consulta: 384 números reales, en azul los positivos y en rojo los negativos.' },
      { at: 4, en: 'No single number has a human meaning; the network learned the pattern from millions of question–passage pairs.', es: 'Ningún número tiene un significado humano; la red aprendió el patrón a partir de millones de pares pregunta–pasaje.' },
      { at: 7, en: 'The vector is normalised to length 1, so comparing two texts only depends on the direction they point to.', es: 'El vector se normaliza a longitud 1, así que comparar dos textos solo depende de hacia dónde apuntan.' },
      { at: 9.5, en: 'Every document went through the same model beforehand. Their vectors are compressed to 1 byte per number to load fast.', es: 'Todos los documentos pasaron antes por el mismo modelo. Sus vectores se comprimen a 1 byte por número para cargar rápido.' },
    ],
  },
  {
    id: 'space3d',
    chapter: 2,
    title: { en: 'A map of meaning', es: 'Un mapa del significado' },
    duration: 18,
    Component: Space3D,
    beats: (ex) => [
      { at: 0, en: `Each dot is one of the ${nf(ex.data.corpus.ids.length)} document vectors. We can’t draw 384 dimensions, so PCA picks the 3 directions along which they vary the most.`, es: `Cada punto es uno de los ${nf(ex.data.corpus.ids.length)} vectores de documento. No podemos dibujar 384 dimensiones, así que PCA elige las 3 direcciones en las que más varían.` },
      { at: 2.6, en: 'Documents about similar topics end up close together — the colours are topic clusters the system found on its own.', es: 'Los documentos de temas parecidos acaban juntos — los colores son grupos temáticos que el sistema encontró solo.' },
      { at: 4, en: 'Your query is projected into the very same space. It lands in the neighbourhood of documents that talk about the same thing.', es: 'Tu consulta se proyecta en el mismo espacio. Cae en el vecindario de los documentos que hablan de lo mismo.' },
      { at: 7.2, en: 'Its 10 nearest documents (in the full 384-D space) are the dense retriever’s answer. Drag to rotate the cloud.', es: 'Sus 10 documentos más cercanos (en el espacio completo de 384-D) son la respuesta del buscador denso. Arrastra para girar la nube.' },
      { at: 12, en: 'Zooming in: in 3-D some neighbours look further away than they are — the other 381 dimensions hold the rest of the story.', es: 'Acercándonos: en 3-D algunos vecinos parecen más lejos de lo que están — las otras 381 dimensiones cuentan el resto de la historia.' },
    ],
  },
  {
    id: 'cosine',
    chapter: 2,
    title: { en: 'Measuring closeness: cosine similarity', es: 'Midiendo cercanía: similitud coseno' },
    duration: 17,
    Component: Cosine,
    beats: () => [
      { at: 0, en: '"Close" is measured by the angle between two vectors. Same direction means same meaning.', es: '"Cerca" se mide con el ángulo entre dos vectores. Misma dirección significa mismo significado.' },
      { at: 2, en: 'Your query and the best-matching document point in almost the same direction: a small angle, cosine close to 1.', es: 'Tu consulta y el documento más parecido apuntan casi en la misma dirección: ángulo pequeño, coseno cercano a 1.' },
      { at: 5.2, en: 'The least similar document in the whole collection points somewhere else entirely.', es: 'El documento menos parecido de toda la colección apunta a otro sitio.' },
      { at: 7.6, en: 'Because both vectors have length 1, the cosine is just the dot product: multiply the 384 pairs of numbers and add them up.', es: 'Como ambos vectores miden 1, el coseno es simplemente el producto escalar: multiplicar los 384 pares de números y sumarlos.' },
      { at: 12, en: 'This is repeated for every document — 2 million multiplications — in a few milliseconds.', es: 'Esto se repite para cada documento — 2 millones de multiplicaciones — en unos milisegundos.' },
    ],
  },
  {
    id: 'denserank',
    chapter: 2,
    title: { en: 'Two leaderboards, two points of view', es: 'Dos rankings, dos puntos de vista' },
    duration: 12,
    Component: DenseRank,
    beats: () => [
      { at: 0, en: 'Left, the keyword ranking. Right, the ranking by meaning.', es: 'A la izquierda, el ranking por palabras clave. A la derecha, el ranking por significado.' },
      { at: 5, en: 'Lines connect documents both roads agree on. Often the overlap is partial: each method catches documents the other misses.', es: 'Las líneas unen documentos en los que ambos caminos coinciden. Suele ser parcial: cada método atrapa documentos que el otro pierde.' },
      { at: 8.5, en: 'So why choose? Next, we combine them.', es: '¿Y por qué elegir? A continuación, los combinamos.' },
    ],
  },
];
