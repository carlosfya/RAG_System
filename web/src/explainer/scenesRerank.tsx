// Chapters 3–5: hybrid fusion, cross-encoder reranking, the final answer, evaluation and recap.
import { useEffect, useState } from 'react';
import { PROVIDERS, currentProvider, type StoredAnswer } from '../lib/answerCache';
import { Journey, SubTitle } from './common';
import {
  Card,
  Check,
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
import type { ExplainData } from './prepare';

const nf = (v: number) => v.toLocaleString('en-US');
const titleOf = (ex: ExplainData, d: number) => ex.data.corpus.titles[d] || ex.data.corpus.texts[d];

// ======================================================================= 14. fusion
function Fusion({ ex, t, W, portrait, lang }: SceneProps) {
  const a = ex.run.settings.alpha;
  const fused = ex.run.fused.slice(0, 10);
  const parts = ex.run.rrfParts!;
  const maxB = ex.run.bm25[0].score;
  const minD = ex.farDoc.score;
  const maxD = ex.run.dense[0].score;
  const rows = fused.map((f) => {
    const p = parts.get(f.doc) ?? {};
    const nb = (p.bm25 ?? 0) / (1 - a);
    const nd = (p.dense ?? 0) / a;
    return { doc: f.doc, nb, nd, rawB: nb * maxB, rawD: nd * (maxD - minD) + minD, total: f.score };
  });
  const x0 = portrait ? 40 : 120;
  const w = W - x0 - (portrait ? 40 : 120);
  const phaseAB = fade(t, 0, 8.6);
  const norm = seg(t, 4.4, 6.4);
  // phase A: one raw number line; phase B: two normalised lines
  const lineY = (which: 0 | 1) => (portrait ? 300 : 300) + which * lerp(0, portrait ? 150 : 130, norm) - (portrait ? 0 : 0);
  const rawMax = Math.ceil(maxB);
  const px = (v: number, which: 0 | 1, raw: number) => x0 + lerp(raw / rawMax, v, norm) * w * (which === 0 ? 1 : 1);
  const C = { x: portrait ? 20 : 80, y: portrait ? 200 : 170, w: W - (portrait ? 40 : 160), rowH: portrait ? 58 : 46 };
  const labelW = portrait ? 0 : 420;
  const barW = C.w - labelW - 70;
  const grow = seg(t, 10, 12.4);
  return (
    <g>
      <g opacity={phaseAB}>
        <Formula
          x={W / 2}
          y={portrait ? 70 : 80}
          size={portrait ? 20 : 26}
          o={seg(t, 4.4, 5.2)}
          parts={[{ t: 'x̂ = (x − min) / (max − min)', w: 600 }]}
        />
        <Label x={W / 2} y={portrait ? 110 : 120} anchor="middle" size={16} o={fade(t, 0.3, 4.2)} fill="var(--down)" weight={650}>
          {L(lang, 'Problem: the two scores live on different scales', 'Problema: los dos scores viven en escalas distintas')}
        </Label>
        <Label x={W / 2} y={portrait ? 140 : 120} anchor="middle" size={16} o={fade(t, 5.2)} fill="var(--series-3)" weight={650}>
          {L(lang, 'Min-max: squeeze each score into 0 … 1', 'Min-max: comprimir cada score a 0 … 1')}
        </Label>
        {([0, 1] as const).map((which) => {
          const y = lineY(which);
          const ticks = norm < 0.5 ? [0, Math.round(rawMax / 2), rawMax] : [0, 0.5, 1];
          return (
            <g key={which} opacity={which === 1 ? 1 : 1}>
              <line x1={x0} x2={x0 + w} y1={y} y2={y} stroke="var(--axis)" strokeWidth={2} opacity={which === 1 ? norm : 1} />
              {ticks.map((tk) => (
                <text key={tk} x={x0 + (norm < 0.5 ? tk / rawMax : tk) * w} y={y + 26} textAnchor="middle" fontSize={14} fill="var(--text-secondary)" opacity={which === 1 ? norm : 1}>
                  {tk}
                </text>
              ))}
              <text x={x0 - 14} y={y + 5} textAnchor="end" fontSize={15} fontWeight={700} fill={which === 0 ? 'var(--series-4)' : 'var(--series-1)'} opacity={which === 1 ? norm : 1}>
                {portrait ? '' : which === 0 ? 'BM25' : L(lang, 'dense', 'denso')}
              </text>
            </g>
          );
        })}
        {rows.map((r, i) => {
          const kA = stagger(t, i, rows.length, 0.6, 2.4, 0.5, easeOutBack);
          const yB = lineY(0);
          const yD = lerp(lineY(0), lineY(1), norm);
          return (
            <g key={r.doc} opacity={clamp(kA)}>
              <circle cx={px(r.nb, 0, r.rawB)} cy={yB - 12 - (i % 3) * 9} r={7} fill="var(--series-4)" stroke="var(--surface-1)" strokeWidth={2} />
              <circle cx={px(r.nd, 1, r.rawD)} cy={yD - 12 - (i % 3) * 9} r={7} fill="var(--series-1)" stroke="var(--surface-1)" strokeWidth={2} />
            </g>
          );
        })}
        <g opacity={fade(t, 2.4, 4.2)}>
          <text x={x0 + (maxD / rawMax) * w + 12} y={lineY(0) - 50} fontSize={15} fill="var(--series-1)" fontWeight={700}>
            ← {L(lang, `cosines: all crammed in ${fmt(minD, 2)}–${fmt(maxD, 2)}`, `cosenos: apretados en ${fmt(minD, 2)}–${fmt(maxD, 2)}`)}
          </text>
          <text x={x0 + w} y={lineY(0) - 50} textAnchor="end" fontSize={15} fill="var(--series-4)" fontWeight={700}>
            {L(lang, `BM25: 0 – ${fmt(maxB, 1)}`, `BM25: 0 – ${fmt(maxB, 1)}`)}
          </text>
        </g>
        <g opacity={fade(t, 6.4)}>
          {wrap(L(lang, `For BM25 the minimum is 0 and the maximum is the #1 score; for cosine, the least and most similar documents. Now both speak the same language.`, `En BM25 el mínimo es 0 y el máximo el score del #1; en coseno, el documento menos y más parecido. Ahora ambos hablan el mismo idioma.`), portrait ? 52 : 100).map((ln, i) => (
            <text key={i} x={W / 2} y={(portrait ? 560 : 540) + i * 24} textAnchor="middle" fontSize={16} fill="var(--text-primary)">
              {ln}
            </text>
          ))}
        </g>
      </g>
      {/* phase C: weighted sum */}
      <g opacity={fade(t, 9)}>
        <Formula
          x={W / 2}
          y={portrait ? 70 : 80}
          size={portrait ? 20 : 26}
          parts={[{ t: 'score = ' }, { t: `${a}`, c: 'var(--series-1)', w: 800 }, { t: ' · norm(dense) + ' }, { t: `${fmt(1 - a, 1)}`, c: 'var(--series-4)', w: 800 }, { t: ' · norm(BM25)' }]}
        />
        <Label x={W / 2} y={portrait ? 108 : 120} anchor="middle" size={15}>
          {L(lang, `α = ${a} was tuned on 200 separate training questions, never on the test set`, `α = ${a} se ajustó con 200 preguntas de entrenamiento aparte, nunca con el test`)}
        </Label>
        <Label x={C.x} y={C.y - 16} size={15} weight={700} fill="var(--text-primary)">
          {L(lang, 'Fused top 10', 'Top 10 fusionado')}
        </Label>
        {rows.map((r, i) => {
          const y = C.y + i * C.rowH;
          const k = stagger(t, i, rows.length, 9.4, 11.4, 0.5);
          const bx = C.x + labelW + (portrait ? 30 : 34);
          const wd = a * r.nd * barW * grow;
          const wb = (1 - a) * r.nb * barW * grow;
          return (
            <g key={r.doc} opacity={k}>
              <text x={C.x + 4} y={y + (portrait ? 18 : 22)} fontSize={14} fontWeight={750} fontFamily="var(--mono)" fill="var(--text-secondary)">
                {i + 1}
              </text>
              {!portrait && (
                <text x={C.x + 30} y={y + 22} fontSize={15} fill="var(--text-primary)">
                  {trunc(titleOf(ex, r.doc), 46)}
                </text>
              )}
              {portrait && (
                <text x={C.x + 30} y={y + 18} fontSize={13} fill="var(--text-primary)">
                  {trunc(titleOf(ex, r.doc), 54)}
                </text>
              )}
              <rect x={bx} y={y + (portrait ? 28 : 8)} width={wd} height={portrait ? 18 : 22} fill="var(--series-1)" rx={3} />
              <rect x={bx + wd} y={y + (portrait ? 28 : 8)} width={wb} height={portrait ? 18 : 22} fill="var(--series-4)" rx={3} />
              <text x={bx + wd + wb + 8} y={y + (portrait ? 43 : 25)} fontSize={13} fontFamily="var(--mono)" fill="var(--text-secondary)" opacity={grow}>
                {fmt(r.total, 3)}
              </text>
              {ex.relevant?.has(r.doc) && <Check x={bx - 14} y={y + (portrait ? 37 : 19)} size={15} />}
            </g>
          );
        })}
        <g opacity={fade(t, 12.5)}>
          <rect x={C.x} y={C.y + rows.length * C.rowH + 18} width={14} height={14} fill="var(--series-1)" rx={3} />
          <text x={C.x + 20} y={C.y + rows.length * C.rowH + 30} fontSize={14} fill="var(--text-secondary)">
            {L(lang, 'from meaning', 'del significado')}
          </text>
          <rect x={C.x + 150} y={C.y + rows.length * C.rowH + 18} width={14} height={14} fill="var(--series-4)" rx={3} />
          <text x={C.x + 170} y={C.y + rows.length * C.rowH + 30} fontSize={14} fill="var(--text-secondary)">
            {L(lang, 'from keywords', 'de palabras clave')}
          </text>
        </g>
      </g>
    </g>
  );
}

// ======================================================================= 15. cross-encoder
function CrossEncoder({ ex, t, W, portrait, lang }: SceneProps) {
  const rr = ex.run.rerank!;
  const byBefore = [...rr].sort((x, y) => x.before - y.before);
  const A = fade(t, 0, 6.4);
  const B = fade(t, 6.6, 10.4);
  const Cc = fade(t, 10.6);
  const box = (x: number, y: number, w: number, h: number, label: string, color: string, k: number, sub?: string) => (
    <g opacity={k} transform={`translate(${x} ${y})`}>
      <rect width={w} height={h} rx={12} fill="var(--surface-1)" stroke={color} strokeWidth={2} />
      <text x={w / 2} y={h / 2 + (sub ? -2 : 6)} textAnchor="middle" fontSize={16} fontWeight={700} fill="var(--text-primary)">
        {label}
      </text>
      {sub && (
        <text x={w / 2} y={h / 2 + 18} textAnchor="middle" fontSize={13} fill="var(--text-secondary)">
          {sub}
        </text>
      )}
    </g>
  );
  // ---- phase A: bi-encoder vs cross-encoder diagrams
  const half = portrait ? W - 40 : (W - 120) / 2;
  const Ax = portrait ? 20 : 40;
  const Bx = portrait ? 20 : 80 + half;
  const Ay = portrait ? 40 : 90;
  const By = portrait ? 420 : 90;
  const k1 = seg(t, 0.3, 1.3);
  const k2 = seg(t, 2.6, 3.6);
  // ---- phase B tokens
  const toks = ex.ce.tokens.slice(0, portrait ? 44 : 70);
  const fs = portrait ? 13 : 15;
  const pos = flowLayout(
    toks.map((tk) => chipW(tk, fs, true)),
    portrait ? 20 : 50,
    portrait ? 140 : 150,
    W - (portrait ? 40 : 100),
    6,
    portrait ? 40 : 44,
  );
  let seenSep = false;
  // ---- phase C bars
  const P = portrait ? { x: 40, y: 220, w: W - 70, h: 480 } : { x: 90, y: 160, w: W - 160, h: 400 };
  const lg = byBefore.map((r) => r.ce);
  const mx = Math.max(...lg, 1);
  const mn = Math.min(...lg, -1);
  const zy = P.y + (mx / (mx - mn)) * P.h;
  const bw = P.w / byBefore.length;
  const scan = lin(t, 11, 16.5) * byBefore.length;
  const best = byBefore.reduce((a, b) => (b.ce > a.ce ? b : a));
  return (
    <g>
      <g opacity={A}>
        <SubTitle x={Ax} y={Ay - 20 + (portrait ? 0 : 0)}>
          {L(lang, 'Before: bi-encoder (fast)', 'Antes: bi-encoder (rápido)')}
        </SubTitle>
        {box(Ax, Ay, half * 0.36, 56, L(lang, 'query', 'consulta'), 'var(--series-2)', k1)}
        {box(Ax, Ay + 110, half * 0.36, 56, 'doc', 'var(--series-1)', k1)}
        {box(Ax + half * 0.48, Ay, half * 0.24, 56, 'bge', 'var(--axis)', k1)}
        {box(Ax + half * 0.48, Ay + 110, half * 0.24, 56, 'bge', 'var(--axis)', k1)}
        <DrawPath d={`M${Ax + half * 0.36},${Ay + 28} L${Ax + half * 0.48 - 4},${Ay + 28}`} k={k1} arrow />
        <DrawPath d={`M${Ax + half * 0.36},${Ay + 138} L${Ax + half * 0.48 - 4},${Ay + 138}`} k={k1} arrow />
        <DrawPath d={`M${Ax + half * 0.72},${Ay + 28} C${Ax + half * 0.86},${Ay + 28} ${Ax + half * 0.86},${Ay + 83} ${Ax + half * 0.9},${Ay + 83}`} k={seg(t, 1.2, 2)} />
        <DrawPath d={`M${Ax + half * 0.72},${Ay + 138} C${Ax + half * 0.86},${Ay + 138} ${Ax + half * 0.86},${Ay + 83} ${Ax + half * 0.9},${Ay + 83}`} k={seg(t, 1.2, 2)} />
        <text x={Ax + half * 0.92} y={Ay + 89} fontSize={18} fontWeight={800} fill="var(--series-1)" opacity={seg(t, 1.8, 2.2)}>
          cos
        </text>
        {wrap(L(lang, 'Query and document never see each other. Document vectors are computed once, in advance → milliseconds for 5,183 docs.', 'Consulta y documento nunca se ven. Los vectores de documento se calculan una vez, por adelantado → milisegundos para 5.183 docs.'), portrait ? 52 : 52).map((ln, i) => (
          <text key={i} x={Ax} y={Ay + 210 + i * 22} fontSize={15} fill="var(--text-secondary)" opacity={seg(t, 1.6, 2.4)}>
            {ln}
          </text>
        ))}
        <SubTitle x={Bx} y={By - 20}>
          {L(lang, 'Now: cross-encoder (precise)', 'Ahora: cross-encoder (preciso)')}
        </SubTitle>
        <g opacity={k2}>
          <rect x={Bx} y={By + 40} width={half * 0.46} height={86} rx={12} fill="var(--surface-1)" stroke="var(--border)" />
          <rect x={Bx + 10} y={By + 50} width={half * 0.42} height={28} rx={6} fill="var(--series-2)" opacity={0.85} />
          <rect x={Bx + 10} y={By + 86} width={half * 0.42} height={30} rx={6} fill="var(--series-1)" opacity={0.85} />
          <text x={Bx + 10 + half * 0.21} y={By + 69} textAnchor="middle" fontSize={14} fontWeight={700} fill="#fff">
            {L(lang, 'query', 'consulta')}
          </text>
          <text x={Bx + 10 + half * 0.21} y={By + 106} textAnchor="middle" fontSize={14} fontWeight={700} fill="#fff">
            doc
          </text>
        </g>
        {box(Bx + half * 0.56, By + 40, half * 0.24, 86, 'MiniLM', 'var(--series-2)', k2, L(lang, 'reads both', 'lee ambos'))}
        <DrawPath d={`M${Bx + half * 0.46},${By + 83} L${Bx + half * 0.56 - 4},${By + 83}`} k={seg(t, 3.2, 3.8)} arrow />
        <DrawPath d={`M${Bx + half * 0.8},${By + 83} L${Bx + half * 0.9},${By + 83}`} k={seg(t, 3.6, 4.2)} arrow />
        <text x={Bx + half * 0.92} y={By + 89} fontSize={18} fontWeight={800} fill="var(--series-2)" opacity={seg(t, 4, 4.4)}>
          {L(lang, 'score', 'score')}
        </text>
        {wrap(L(lang, 'Every word of the query can attend to every word of the document — far more precise, but it must run once per pair, so only the top 20 get this treatment.', 'Cada palabra de la consulta puede atender a cada palabra del documento — mucho más preciso, pero hay que ejecutarlo por cada par, así que solo el top 20 recibe este trato.'), portrait ? 52 : 52).map((ln, i) => (
          <text key={i} x={Bx} y={By + 210 + i * 22} fontSize={15} fill="var(--text-secondary)" opacity={seg(t, 4.2, 5)}>
            {ln}
          </text>
        ))}
      </g>
      <g opacity={B}>
        <Label x={portrait ? 20 : 50} y={portrait ? 70 : 80} size={17} weight={700} fill="var(--text-primary)">
          {L(lang, `The real input for the top candidate: [CLS] query [SEP] document [SEP]`, `La entrada real para el mejor candidato: [CLS] consulta [SEP] documento [SEP]`)}
        </Label>
        <Label x={portrait ? 20 : 50} y={portrait ? 100 : 108} size={14}>
          {L(lang, `${ex.ce.tokens.length} tokens in total (first ${toks.length} shown) · up to 512 fit`, `${ex.ce.tokens.length} tokens en total (se muestran ${toks.length}) · caben hasta 512`)}
        </Label>
        {toks.map((tk, i) => {
          const special = tk === '[CLS]' || tk === '[SEP]';
          if (tk === '[SEP]' && !seenSep) seenSep = true;
          const isDoc = seenSep && tk !== '[SEP]';
          const k = stagger(t, i, toks.length, 6.8, 9, 0.3, easeOutBack);
          return <Chip key={i} x={pos[i].x} y={pos[i].y} text={tk} size={fs} mono o={clamp(k)} color={special ? 'var(--text-secondary)' : isDoc ? 'var(--series-1)' : 'var(--series-2)'} filled={special} />;
        })}
      </g>
      <g opacity={Cc}>
        <Label x={P.x - 50 + (portrait ? 30 : 0)} y={P.y - 70} size={17} weight={700} fill="var(--text-primary)">
          {L(lang, `Cross-encoder relevance logit for the ${byBefore.length} candidates (in fused order)`, `Logit de relevancia del cross-encoder para los ${byBefore.length} candidatos (orden fusionado)`)}
        </Label>
        <line x1={P.x} x2={P.x + P.w} y1={zy} y2={zy} stroke="var(--axis)" />
        <text x={P.x - 8} y={zy + 5} textAnchor="end" fontSize={13} fill="var(--text-secondary)">
          0
        </text>
        {byBefore.map((r, i) => {
          const k = seg(t, 11 + (i / byBefore.length) * 5.5, 11.5 + (i / byBefore.length) * 5.5, easeOutBack);
          const h = ((r.ce / (mx - mn)) * P.h) * k;
          const isBest = r === best && seg(t, 16.8, 17.4) > 0;
          return (
            <g key={r.doc}>
              <rect x={P.x + i * bw + bw * 0.15} y={h >= 0 ? zy - h : zy} width={bw * 0.7} height={Math.abs(h)} rx={3} fill={r.ce >= 0 ? 'var(--series-2)' : 'var(--flat)'} stroke={isBest ? 'var(--text-primary)' : undefined} strokeWidth={2} />
              <text x={P.x + i * bw + bw / 2} y={P.y + P.h + 40} textAnchor="middle" fontSize={portrait ? 11 : 13} fontFamily="var(--mono)" fill="var(--text-secondary)">
                {r.before}
              </text>
              {ex.relevant?.has(r.doc) && <Check x={P.x + i * bw + bw / 2} y={P.y + P.h + 58} size={portrait ? 11 : 14} o={k} />}
              {k > 0.9 && !portrait && (
                <text x={P.x + i * bw + bw / 2} y={h >= 0 ? zy - h - 8 : zy + 16} textAnchor="middle" fontSize={11} fontFamily="var(--mono)" fill={h >= 0 ? 'var(--text-secondary)' : 'var(--surface-1)'} fontWeight={700}>
                  {fmt(r.ce, 1)}
                </text>
              )}
            </g>
          );
        })}
        <rect x={P.x + Math.min(scan, byBefore.length - 1) * bw} y={P.y - 20} width={bw} height={P.h + 20} rx={6} fill="var(--series-2)" opacity={scan > 0 && scan < byBefore.length ? 0.12 : 0} />
        <text x={P.x + P.w / 2} y={P.y + P.h + (portrait ? 84 : 88)} textAnchor="middle" fontSize={14} fill="var(--text-secondary)">
          {L(lang, `first-stage rank · ${fmt((ex.timings.rerank ?? 0) / 1000, 1)} s for all ${byBefore.length} pairs`, `rank de la primera etapa · ${fmt((ex.timings.rerank ?? 0) / 1000, 1)} s para los ${byBefore.length} pares`)}
        </text>
      </g>
    </g>
  );
}

// ======================================================================= 16. blend + reorder
function Blend({ ex, t, W, portrait, lang }: SceneProps) {
  const rr = ex.run.rerank!;
  const beta = ex.run.settings.beta;
  const n = rr.length;
  const top = portrait ? 170 : 170;
  const hgt = portrait ? 620 : 470;
  const lx = portrait ? 70 : 160;
  const rx = portrait ? W - 70 : 560;
  const ry = (r: number) => top + ((r - 1) / (n - 1)) * hgt;
  const k = seg(t, 4, 8);
  return (
    <g>
      <Formula
        x={W / 2}
        y={portrait ? 60 : 70}
        size={portrait ? 18 : 24}
        o={fade(t, 0.2)}
        parts={[{ t: 'final = ' }, { t: `${beta}`, c: 'var(--series-2)', w: 800 }, { t: ' · norm(CE) + ' }, { t: `${fmt(1 - beta, 1)}`, c: 'var(--series-3)', w: 800 }, { t: ' · norm(fused)' }]}
      />
      <Label x={W / 2} y={portrait ? 96 : 108} anchor="middle" size={15} o={fade(t, 1)}>
        {L(lang, `β = ${beta} tuned on dev: the web-trained reranker alone made results worse here`, `β = ${beta} ajustado en dev: el reranker (entrenado en web) por sí solo empeoraba los resultados`)}
      </Label>
      <text x={lx} y={top - 30} textAnchor="middle" fontSize={15} fontWeight={700} fill="var(--text-secondary)" opacity={fade(t, 1.5)}>
        {L(lang, 'before', 'antes')}
      </text>
      <text x={rx} y={top - 30} textAnchor="middle" fontSize={15} fontWeight={700} fill="var(--text-secondary)" opacity={fade(t, 1.5)}>
        {L(lang, 'after', 'después')}
      </text>
      {rr.map((r, i) => {
        const moved = r.before - r.after;
        const color = moved > 0 ? 'var(--up)' : moved < 0 ? 'var(--down)' : 'var(--flat)';
        const appear = stagger(t, i, n, 1.6, 3.6, 0.4);
        const y1 = ry(r.before);
        const y2 = ry(r.after);
        const cx = lerp(lx, rx, k);
        const cy = lerp(y1, y2, k);
        const rel = ex.relevant?.has(r.doc);
        return (
          <g key={r.doc} opacity={appear}>
            <line x1={lx} y1={y1} x2={cx} y2={cy} stroke={color} strokeWidth={moved ? 2.4 : 1.4} opacity={0.85} />
            <circle cx={lx} cy={y1} r={6} fill={color} />
            <text x={lx - 14} y={y1 + 5} textAnchor="end" fontSize={13} fontFamily="var(--mono)" fill="var(--text-secondary)">
              {r.before}
            </text>
            <circle cx={cx} cy={cy} r={rel ? 8 : 6} fill={color} stroke={rel ? 'var(--good)' : 'none'} strokeWidth={3} />
            {k > 0.98 && (
              <g opacity={seg(t, 8, 8.6)}>
                <text x={rx + 14} y={y2 + 5} fontSize={13} fontFamily="var(--mono)" fill="var(--text-secondary)">
                  {r.after}
                </text>
                {!portrait && (
                  <text x={rx + 44} y={y2 + 5} fontSize={14} fill={r.after <= 10 ? 'var(--text-primary)' : 'var(--text-secondary)'} fontWeight={r.after <= 3 ? 700 : 400}>
                    {trunc(titleOf(ex, r.doc), 62)}
                    {moved !== 0 && (
                      <tspan fill={color} fontWeight={700}>
                        {'  '}
                        {moved > 0 ? `▲${moved}` : `▼${-moved}`}
                      </tspan>
                    )}
                  </text>
                )}
              </g>
            )}
          </g>
        );
      })}
      <g opacity={fade(t, 9)}>
        <line x1={portrait ? lx - 40 : rx + 10} x2={portrait ? rx + 40 : W - 30} y1={(ry(10) + ry(11)) / 2} y2={(ry(10) + ry(11)) / 2} stroke="var(--text-secondary)" strokeDasharray="5 5" />
        <text x={portrait ? rx + 40 : W - 30} y={(ry(10) + ry(11)) / 2 - 8} textAnchor="end" fontSize={13} fill="var(--text-secondary)">
          {L(lang, 'cut-off: top 10 kept', 'corte: se quedan los 10 primeros')}
        </text>
      </g>
      {portrait && (
        <g opacity={fade(t, 9.5)}>
          <text x={20} y={top + hgt + 56} fontSize={14} fill="var(--up)" fontWeight={700}>
            ▲ {L(lang, 'moved up', 'sube')}
          </text>
          <text x={140} y={top + hgt + 56} fontSize={14} fill="var(--down)" fontWeight={700}>
            ▼ {L(lang, 'moved down', 'baja')}
          </text>
          <text x={260} y={top + hgt + 56} fontSize={14} fill="var(--good-text)" fontWeight={700}>
            ◯ {L(lang, 'ground-truth relevant', 'relevante (ground truth)')}
          </text>
        </g>
      )}
    </g>
  );
}

// ======================================================================= 17. final top-k + generation
// The real answer (if any) resolves once per walkthrough; remember it so seeking does not flash.
const resolved = new WeakMap<ExplainData, StoredAnswer | null>();
function useAnswer(ex: ExplainData): { answer: StoredAnswer | null; pending: boolean } {
  const [, bump] = useState(0);
  useEffect(() => {
    let live = true;
    if (!resolved.has(ex))
      ex.answer().then((a) => {
        resolved.set(ex, a);
        if (live) bump((n) => n + 1);
      });
    return () => {
      live = false;
    };
  }, [ex]);
  return { answer: resolved.get(ex) ?? null, pending: !resolved.has(ex) };
}

// Answer text as words, with each citation as its own "[n]" word, greedily wrapped into lines.
function answerLines(a: StoredAnswer, width: number): { w: string; cite: boolean }[][] {
  const words: { w: string; cite: boolean }[] = [];
  for (const p of a.parts) {
    for (const w of p.text.split(/\s+/).filter(Boolean)) words.push({ w, cite: false });
    for (const si of [...new Set(p.citations.map((c) => c.sourceIndex))]) words.push({ w: `[${si + 1}]`, cite: true });
  }
  const lines: { w: string; cite: boolean }[][] = [[]];
  let len = 0;
  for (const wd of words) {
    if (len + wd.w.length + 1 > width && len > 0) {
      lines.push([]);
      len = 0;
    }
    lines[lines.length - 1].push(wd);
    len += wd.w.length + 1;
  }
  return lines;
}

function Final({ ex, t, W, portrait, lang }: SceneProps) {
  const top = ex.run.final.slice(0, 5);
  const cardW = portrait ? W - 40 : 520;
  const cardH = portrait ? 64 : 92;
  const x0 = portrait ? 20 : 40;
  const y0 = portrait ? 40 : 60;
  const fly = seg(t, 6.5, 8.5);
  const prompt = portrait ? { x: 20, y: 440, w: W - 40, h: 230 } : { x: 640, y: 60, w: 520, h: 300 };
  const llm = portrait ? { x: W / 2 - 70, y: 700, w: 140, h: 60 } : { x: 800, y: 410, w: 200, h: 64 };
  const ans = portrait ? { x: 20, y: 790, w: W - 40, h: 100 } : { x: 640, y: 520, w: 520, h: 130 };
  const typing = lin(t, 10.5, 14.5);
  const ansLines = [0.92, 0.85, 0.6];
  const { answer, pending } = useAnswer(ex);
  const llmName = PROVIDERS[answer?.provider ?? currentProvider()].name;
  return (
    <g>
      {top.map((f, i) => {
        const kIn = stagger(t, i, 5, 0.3, 3, 0.6, easeOutBack);
        const y = y0 + i * (cardH + 10);
        const rel = ex.relevant?.has(f.doc);
        const tx = portrait ? 0 : lerp(0, prompt.x + 20 - x0, fly * 0) ;
        void tx;
        const lines = wrap(titleOf(ex, f.doc), portrait ? 48 : 56).slice(0, 2);
        return (
          <g key={f.doc} opacity={clamp(kIn) * (1 - 0.55 * fly)} transform={`translate(${lerp(-40, 0, clamp(kIn))} 0)`}>
            <Card x={x0} y={y} w={cardW} h={cardH} accent={rel ? 'var(--good)' : 'var(--series-1)'} />
            <text x={x0 + 20} y={y + 30} fontSize={portrait ? 18 : 22} fontWeight={800} fill="var(--text-secondary)">
              [{i + 1}]
            </text>
            {lines.map((ln, j) => (
              <text key={j} x={x0 + (portrait ? 62 : 70)} y={y + 30 + j * 22} fontSize={portrait ? 14 : 16} fontWeight={j ? 400 : 650} fill="var(--text-primary)">
                {ln}
              </text>
            ))}
            {!portrait && (
              <text x={x0 + 70} y={y + 78} fontSize={13} fill="var(--text-secondary)">
                {trunc(ex.data.corpus.texts[f.doc], 66)}
              </text>
            )}
            {rel && <Check x={x0 + cardW - 22} y={y + 22} size={18} />}
          </g>
        );
      })}
      {/* packets flying to the prompt */}
      {top.map((_, i) => {
        const k = seg(t, 6.5 + i * 0.25, 7.6 + i * 0.25);
        if (k <= 0 || k >= 1) return null;
        const sx = x0 + cardW;
        const sy = y0 + i * (cardH + 10) + cardH / 2;
        const ex2 = prompt.x + 30;
        const ey = prompt.y + 70 + i * 24;
        return <circle key={i} cx={portrait ? lerp(x0 + 40, ex2, k) : lerp(sx, ex2, k)} cy={portrait ? lerp(sy, ey, k) : lerp(sy, ey, k) - Math.sin(k * Math.PI) * 40} r={7} fill="var(--series-1)" filter="url(#ex-glow)" />;
      })}
      <g opacity={fade(t, 5.6)}>
        <Card x={prompt.x} y={prompt.y} w={prompt.w} h={prompt.h} fill="var(--surface-2)">
          <text x={prompt.x + 20} y={prompt.y + 32} fontSize={15} fontWeight={750} fill="var(--text-primary)">
            {L(lang, 'Prompt sent to the LLM', 'Prompt enviado al LLM')}
          </text>
          <text x={prompt.x + 20} y={prompt.y + 56} fontSize={13} fontFamily="var(--mono)" fill="var(--text-secondary)">
            {L(lang, 'Answer using ONLY these sources; cite them.', 'Responde usando SOLO estas fuentes; cítalas.')}
          </text>
          {top.map((f, i) => (
            <text key={f.doc} x={prompt.x + 20} y={prompt.y + 80 + i * (portrait ? 20 : 24)} fontSize={13} fontFamily="var(--mono)" fill="var(--series-1)" opacity={seg(t, 7 + i * 0.25, 7.6 + i * 0.25)}>
              [{i + 1}] {trunc(titleOf(ex, f.doc), portrait ? 44 : 56)}
            </text>
          ))}
          <text x={prompt.x + 20} y={prompt.y + prompt.h - 20} fontSize={13} fontFamily="var(--mono)" fill="var(--series-2)" opacity={seg(t, 8.4, 9)}>
            Q: {trunc(ex.query, portrait ? 48 : 60)}
          </text>
        </Card>
      </g>
      <DrawPath d={`M${llm.x + llm.w / 2},${prompt.y + prompt.h} L${llm.x + llm.w / 2},${llm.y - 4}`} k={seg(t, 9, 9.6)} arrow />
      <g opacity={fade(t, 9.2)}>
        <rect x={llm.x} y={llm.y} width={llm.w} height={llm.h} rx={llm.h / 2} fill="var(--text-primary)" />
        <text x={llm.x + llm.w / 2} y={llm.y + llm.h / 2 + 6} textAnchor="middle" fontSize={18} fontWeight={800} fill="var(--surface-1)">
          {llmName}
        </text>
      </g>
      <DrawPath d={`M${llm.x + llm.w / 2},${llm.y + llm.h} L${llm.x + llm.w / 2},${ans.y - 4}`} k={seg(t, 10, 10.5)} arrow />
      <g opacity={fade(t, 10.2)}>
        <Card x={ans.x} y={ans.y} w={ans.w} h={ans.h} accent="var(--good)">
          {answer
            ? (() => {
                const lines = answerLines(answer, portrait ? 66 : 62);
                const maxL = portrait ? 4 : 5;
                const total = lines.slice(0, maxL).reduce((n, ln) => n + ln.length, 0);
                let left = Math.floor(typing * total);
                return lines.slice(0, maxL).map((ln, i) => {
                  const vis = ln.slice(0, Math.max(0, left));
                  left -= ln.length;
                  const more = i === maxL - 1 && lines.length > maxL && vis.length === ln.length;
                  return (
                    <text key={i} x={ans.x + 22} y={ans.y + 28 + i * 21} fontSize={14} fill="var(--text-primary)">
                      {vis.map((wd, k) => (
                        <tspan key={k} fill={wd.cite ? 'var(--series-1)' : undefined} fontWeight={wd.cite ? 800 : undefined}>
                          {(k && !/^[.,;:!?)]/.test(wd.w) ? ' ' : '') + wd.w}
                        </tspan>
                      ))}
                      {more ? ' …' : ''}
                    </text>
                  );
                });
              })()
            : ansLines.map((f, i) => {
                const w = (ans.w - 60) * f * clamp(typing * 3 - i);
                return (
                  <g key={i} opacity={pending ? 0.5 + 0.5 * Math.sin(t * 4) : 1}>
                    <rect x={ans.x + 24} y={ans.y + 22 + i * (portrait ? 22 : 30)} width={Math.max(0, w)} height={10} rx={5} fill="var(--axis)" />
                    {!pending && w > (ans.w - 60) * f * 0.98 && (
                      <g transform={`translate(${ans.x + 24 + w + 6} ${ans.y + 27 + i * (portrait ? 22 : 30)})`}>
                        <rect x={0} y={-10} width={26} height={20} rx={6} fill="var(--series-1)" />
                        <text x={13} y={5} textAnchor="middle" fontSize={12} fontWeight={800} fill="#fff">
                          {[1, 3, 2][i]}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}
        </Card>
        <text x={ans.x} y={ans.y + ans.h + 22} fontSize={13} fill="var(--text-secondary)" opacity={portrait ? 0 : 1}>
          {answer
            ? L(lang, `real answer from ${answer.model} for this query · full text in the Playground`, `respuesta real de ${answer.model} para esta consulta · texto completo en el Playground`)
            : pending
              ? L(lang, `${llmName} is writing the real answer with your API key…`, `${llmName} está escribiendo la respuesta real con tu API key…`)
              : L(lang, 'placeholder · add a Claude or Gemini API key in the Playground to see the real answer here', 'marcador · añade una API key de Claude o Gemini en el Playground para ver aquí la respuesta real')}
        </text>
      </g>
    </g>
  );
}

// ======================================================================= 18. evaluation
function Evaluation({ ex, t, W, portrait, lang }: SceneProps) {
  const g = ex.grade;
  const own = g.claim === null;
  const ranks = g.ranks;
  const nRel = g.relevant.size;
  const slots = 10;
  const x0 = portrait ? 30 : 80;
  const sw = (W - 2 * x0) / slots;
  const y0 = portrait ? 150 : 140;
  const gain = (r: number) => 1 / Math.log2(r + 1);
  const dcg = ranks.reduce((a, r) => a + gain(r), 0);
  const idcg = Array.from({ length: Math.min(nRel, slots) }, (_, i) => gain(i + 1)).reduce((a, b) => a + b, 0);
  const ndcg = idcg ? dcg / idcg : 0;
  const recall = ranks.length / nRel;
  const mrr = ranks.length ? 1 / ranks[0] : 0;
  const gh = portrait ? 130 : 130;
  const by = ex.data.evalData.configs;
  const pick = ['bm25', 'dense_bge', 'hybrid_convex', 'hybrid_convex+ce_mix'];
  const bars = pick.map((id) => by.find((c) => c.id === id)!).filter(Boolean);
  const finalDocs = g.finalIds.slice(0, slots);
  const bars0 = portrait ? 650 : 520;
  return (
    <g>
      {wrap(
        own
          ? L(lang, `This claim is in the test set: experts marked ${nRel} relevant document${nRel > 1 ? 's' : ''}`, `Esta afirmación está en el test: los expertos marcaron ${nRel} documento${nRel > 1 ? 's' : ''} relevante${nRel > 1 ? 's' : ''}`)
          : L(lang, `Your query has no labels, so we grade the closest labelled claim (${nRel} relevant): "${trunc(g.claim!, portrait ? 60 : 90)}"`, `Tu consulta no tiene etiquetas, así que calificamos el claim etiquetado más cercano (${nRel} relevante${nRel > 1 ? 's' : ''}): "${trunc(g.claim!, portrait ? 60 : 90)}"`),
        portrait ? 52 : 120,
      ).slice(0, 2).map((ln, i) => (
        <Label key={i} x={x0} y={(portrait ? 30 : 46) + i * 22} size={own ? 17 : 15} weight={700} fill="var(--text-primary)" o={fade(t, 0)}>
          {ln}
        </Label>
      ))}
      <Label x={x0} y={portrait ? 98 : own ? 88 : 110} size={14} o={fade(t, 0.5)}>
        {own ? L(lang, 'our final top 10 →', 'nuestro top 10 final →') : L(lang, 'our final top 10 for that claim →', 'nuestro top 10 final para ese claim →')}
      </Label>
      {Array.from({ length: slots }, (_, i) => {
        const r = i + 1;
        const hit = ranks.includes(r);
        const k = stagger(t, i, slots, 0.6, 2.4, 0.4, easeOutBack);
        return (
          <g key={i} opacity={clamp(k)}>
            <rect x={x0 + i * sw + 3} y={y0} width={sw - 6} height={sw - 6} rx={8} fill={hit ? 'var(--good)' : 'var(--surface-1)'} stroke="var(--border)" />
            <text x={x0 + i * sw + sw / 2} y={y0 + sw / 2 + 2} textAnchor="middle" fontSize={portrait ? 15 : 20} fontWeight={800} fill={hit ? '#fff' : 'var(--text-secondary)'}>
              {r}
            </text>
            {hit && !portrait && (
              <text x={x0 + i * sw + sw / 2} y={y0 - 10} textAnchor="middle" fontSize={11} fill="var(--good-text)">
                {trunc(titleOf(ex, finalDocs[i]), 16)}
              </text>
            )}
            {/* gain bar */}
            {hit && (
              <g opacity={seg(t, 3.5, 4.2)}>
                <rect x={x0 + i * sw + sw * 0.25} y={y0 + sw + 10 + gh * (1 - gain(r) * seg(t, 3.5, 5))} width={sw * 0.5} height={gh * gain(r) * seg(t, 3.5, 5)} fill="var(--good)" rx={3} />
                {!portrait && (
                  <text x={x0 + i * sw + sw / 2} y={y0 + sw + gh + 30} textAnchor="middle" fontSize={13} fontFamily="var(--mono)" fill="var(--text-primary)">
                    1/log₂({r + 1})
                  </text>
                )}
                <text x={x0 + i * sw + sw / 2} y={y0 + sw + gh + 48} textAnchor="middle" fontSize={portrait ? 11 : 13} fontFamily="var(--mono)" fontWeight={700} fill="var(--good-text)">
                  {fmt(gain(r), 3)}
                </text>
              </g>
            )}
          </g>
        );
      })}
      <g opacity={fade(t, 5.5)}>
        <Formula
          x={x0}
          y={y0 + sw + gh + (portrait ? 96 : 92)}
          anchor="start"
          size={portrait ? 17 : 20}
          parts={[
            { t: 'nDCG@10 = ' },
            { t: 'DCG', c: 'var(--good-text)', w: 700 },
            { t: ' / ' },
            { t: 'ideal DCG', w: 700 },
            { t: ` = ${fmt(dcg, 3)} / ${fmt(idcg, 3)} = ` },
            { t: fmt(ndcg, 3), w: 800, c: 'var(--series-1)' },
          ]}
        />
        {wrap(L(lang, 'Hits near the top count more (a log discount); "ideal" = all relevant docs at ranks 1, 2, …', 'Los aciertos arriba cuentan más (descuento logarítmico); "ideal" = todos los relevantes en las posiciones 1, 2, …'), portrait ? 64 : 70).map((ln, i) => (
          <text key={i} x={x0} y={y0 + sw + gh + (portrait ? 124 : 122) + i * 19} fontSize={14} fill="var(--text-secondary)">
            {ln}
          </text>
        ))}
      </g>
      <g opacity={fade(t, 8)}>
        {[
          { l: 'nDCG@10', v: ndcg, c: 'var(--series-1)' },
          { l: 'Recall@10', v: recall, c: 'var(--series-3)', s: `${ranks.length}/${nRel}` },
          { l: 'MRR@10', v: mrr, c: 'var(--series-2)', s: ranks.length ? `1/${ranks[0]}` : '0' },
        ].map((m, i) => {
          const cw = portrait ? (W - 60 - 20) / 3 : 170;
          const x = (portrait ? x0 : x0) + i * (cw + 10);
          const y = portrait ? y0 + sw + gh + 166 : bars0 + 20;
          return (
            <g key={m.l} opacity={stagger(t, i, 3, 8, 9.4, 0.5)}>
              <Card x={x} y={y} w={cw} h={100} />
              <text x={x + cw / 2} y={y + 46} textAnchor="middle" fontSize={portrait ? 26 : 30} fontWeight={800} fill={m.c}>
                {fmt(m.v, 3)}
              </text>
              <text x={x + cw / 2} y={y + 74} textAnchor="middle" fontSize={14} fill="var(--text-secondary)">
                {m.l} {m.s ? `· ${m.s}` : ''}
              </text>
            </g>
          );
        })}
      </g>
      <g opacity={fade(t, 11)}>
        {(() => {
          const bx = portrait ? x0 : 660;
          const byy = portrait ? y0 + sw + gh + 306 : bars0 - 10;
          const bwid = portrait ? W - 2 * x0 - 150 : W - 660 - 200;
          return (
            <g>
              <text x={bx} y={byy} fontSize={15} fontWeight={700} fill="var(--text-primary)">
                {L(lang, 'Average nDCG@10 over all 300 test claims', 'nDCG@10 medio en los 300 claims de test')}
              </text>
              {bars.map((c, i) => {
                const v = c.metrics['ndcg@10'];
                const w = ((v - 0.5) / 0.3) * bwid * seg(t, 11.4 + i * 0.3, 12.4 + i * 0.3);
                const y = byy + 16 + i * (portrait ? 28 : 30);
                const label = [L(lang, 'BM25', 'BM25'), L(lang, 'Dense', 'Denso'), L(lang, 'Hybrid', 'Híbrido'), L(lang, 'Hybrid + rerank', 'Híbrido + rerank')][i];
                return (
                  <g key={c.id}>
                    <text x={bx} y={y + 15} fontSize={14} fill="var(--text-secondary)">
                      {label}
                    </text>
                    <rect x={bx + 130} y={y + 3} width={Math.max(0, w)} height={16} rx={3} fill={i === 3 ? 'var(--series-1)' : 'var(--flat)'} />
                    <text x={bx + 136 + Math.max(0, w)} y={y + 16} fontSize={13} fontFamily="var(--mono)" fill="var(--text-primary)">
                      {fmt(v, 3)}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })()}
      </g>
    </g>
  );
}

// ======================================================================= 19. recap
function Recap({ ex, t, W, portrait, lang }: SceneProps) {
  const tm = ex.timings;
  const ms = (v?: number) => (v === undefined ? '' : v > 1000 ? `${fmt(v / 1000, 1)} s` : `${fmt(v, v < 10 ? 1 : 0)} ms`);
  const under = {
    q: `${ex.terms.length} ${L(lang, 'terms', 'términos')}`,
    bm25: ms(tm.bm25),
    emb: ms((tm.embed ?? 0) + (tm.dense ?? 0)),
    fuse: ms(tm.fuse),
    rr: ms(tm.rerank),
    top: 'k = 10',
    llm: L(lang, 'optional', 'opcional'),
  };
  const funnel = [
    { v: ex.data.corpus.ids.length, l: L(lang, 'documents', 'documentos') },
    { v: ex.bm25Positive, l: L(lang, 'share a keyword', 'comparten palabra') },
    { v: 100, l: L(lang, 'candidates per retriever', 'candidatos por buscador') },
    { v: ex.run.rerank?.length ?? 20, l: L(lang, 'reread by the cross-encoder', 'releídos por el cross-encoder') },
    { v: 10, l: L(lang, 'returned', 'devueltos') },
    { v: 5, l: L(lang, 'sent to the LLM', 'enviados al LLM') },
  ];
  const fy = portrait ? 760 : 515;
  const fw = (W - (portrait ? 40 : 120)) / funnel.length;
  return (
    <g>
      <Journey W={W} portrait={portrait} t={t} lang={lang} appear={0.2} flow={2.5} yShift={portrait ? 130 : 290} under={under} />
      <g opacity={fade(t, 4.5)}>
        {funnel.map((f, i) => {
          const x = (portrait ? 20 : 60) + i * fw;
          const h = 12 + 58 * (Math.log10(f.v) / Math.log10(funnel[0].v));
          const k = stagger(t, i, funnel.length, 4.5, 7, 0.5, easeOutBack);
          return (
            <g key={i} opacity={clamp(k)}>
              <rect x={x + 6} y={fy + 70 - h * clamp(k)} width={fw - 12} height={h * clamp(k)} rx={6} fill="var(--series-1)" opacity={0.25 + 0.75 * (i / (funnel.length - 1))} />
              <text x={x + fw / 2} y={fy + (portrait ? 90 : 98)} textAnchor="middle" fontSize={portrait ? 15 : 20} fontWeight={800} fill="var(--text-primary)">
                {nf(f.v)}
              </text>
              {wrap(f.l, portrait ? 11 : 18).map((ln, j) => (
                <text key={j} x={x + fw / 2} y={fy + (portrait ? 106 : 118) + j * (portrait ? 13 : 16)} textAnchor="middle" fontSize={portrait ? 11 : 13} fill="var(--text-secondary)">
                  {ln}
                </text>
              ))}
            </g>
          );
        })}
      </g>
      {!portrait && (
        <g opacity={fade(t, 8)}>
          <text x={W / 2} y={60} textAnchor="middle" fontSize={24} fontWeight={800} fill="var(--text-primary)">
            {L(lang, 'Retrieve broadly, rank precisely, answer from evidence.', 'Recuperar en amplio, ordenar con precisión, responder con evidencia.')}
          </text>
          <text x={W / 2} y={92} textAnchor="middle" fontSize={16} fill="var(--text-secondary)">
            {L(lang, 'Everything above ran in your browser — no server involved.', 'Todo lo anterior se ejecutó en tu navegador — sin ningún servidor.')}
          </text>
        </g>
      )}
      {portrait && (
        <g opacity={fade(t, 8)}>
          <text x={W / 2} y={40} textAnchor="middle" fontSize={19} fontWeight={800} fill="var(--text-primary)">
            {L(lang, 'Retrieve broadly, rank precisely,', 'Recuperar en amplio, ordenar con precisión,')}
          </text>
          <text x={W / 2} y={66} textAnchor="middle" fontSize={19} fontWeight={800} fill="var(--text-primary)">
            {L(lang, 'answer from evidence.', 'responder con evidencia.')}
          </text>
        </g>
      )}
    </g>
  );
}

export const RERANK_SCENES: SceneDef[] = [
  {
    id: 'fusion',
    chapter: 3,
    title: { en: 'Fusing keywords and meaning', es: 'Fusionando palabras y significado' },
    duration: 17,
    Component: Fusion,
    beats: (ex) => [
      { at: 0, en: 'To combine the two rankings we add their scores — but BM25 scores go up to the tens while cosines sit between roughly 0.3 and 0.9.', es: 'Para combinar los dos rankings sumamos sus scores — pero BM25 llega a decenas mientras los cosenos están más o menos entre 0,3 y 0,9.' },
      { at: 4.4, en: 'Min-max normalisation rescales each one so its worst document is 0 and its best is 1.', es: 'La normalización min-max reescala cada uno para que su peor documento valga 0 y el mejor 1.' },
      { at: 9, en: `Then a weighted sum: ${Math.round(ex.run.settings.alpha * 100)}% meaning, ${Math.round((1 - ex.run.settings.alpha) * 100)}% keywords. Blue is what the embedding contributed, yellow what BM25 contributed.`, es: `Después una suma ponderada: ${Math.round(ex.run.settings.alpha * 100)}% significado, ${Math.round((1 - ex.run.settings.alpha) * 100)}% palabras clave. Azul es lo que aportó el embedding, amarillo lo que aportó BM25.` },
      { at: 13, en: 'On the 300 test claims this hybrid beats both roads alone — the single biggest improvement in the whole system.', es: 'En los 300 claims de test este híbrido supera a ambos caminos por separado — la mayor mejora de todo el sistema.' },
    ],
  },
  {
    id: 'crossenc',
    chapter: 4,
    title: { en: 'A second, closer reading', es: 'Una segunda lectura, más atenta' },
    duration: 18,
    Component: CrossEncoder,
    beats: () => [
      { at: 0, en: 'So far query and document were encoded separately and compared afterwards. That is fast, but coarse.', es: 'Hasta ahora consulta y documento se codificaban por separado y se comparaban después. Rápido, pero grosero.' },
      { at: 2.6, en: 'A cross-encoder reads the query and one document together, so every word can be checked against every other.', es: 'Un cross-encoder lee la consulta y un documento juntos, así cada palabra se contrasta con todas las demás.' },
      { at: 6.6, en: 'This is the real input it receives: your question (orange) glued to the candidate document (blue).', es: 'Esta es la entrada real que recibe: tu pregunta (naranja) pegada al documento candidato (azul).' },
      { at: 10.6, en: 'It outputs one number per pair — a relevance logit. Running it 20 times takes a few seconds in your browser, which is why it only reranks the top 20.', es: 'Devuelve un número por par — un logit de relevancia. Ejecutarlo 20 veces tarda unos segundos en tu navegador, por eso solo reordena el top 20.' },
    ],
  },
  {
    id: 'blend',
    chapter: 4,
    title: { en: 'Blending and reordering', es: 'Mezcla y reordenación' },
    duration: 13,
    Component: Blend,
    beats: () => [
      { at: 0, en: 'Trusting the reranker blindly hurt quality here: it was trained on web search, not on biomedical claims. So its opinion is blended with the first stage.', es: 'Fiarse ciegamente del reranker empeoraba la calidad aquí: se entrenó con búsquedas web, no con afirmaciones biomédicas. Por eso su opinión se mezcla con la primera etapa.' },
      { at: 4, en: 'Each line is one candidate moving from its old position to its new one. Blue moved up, red moved down.', es: 'Cada línea es un candidato que se mueve de su posición antigua a la nueva. Azul sube, rojo baja.' },
      { at: 9, en: 'Only the top 10 survive the cut.', es: 'Solo los 10 primeros pasan el corte.' },
    ],
  },
  {
    id: 'final',
    chapter: 5,
    title: { en: 'From passages to an answer', es: 'De pasajes a una respuesta' },
    duration: 15,
    Component: Final,
    beats: () => [
      { at: 0, en: 'These are the final results — the best evidence the system could find for your question.', es: 'Estos son los resultados finales — la mejor evidencia que el sistema encontró para tu pregunta.' },
      { at: 5.6, en: 'This is the "Augmented" part of RAG: the top passages are pasted into the prompt, numbered.', es: 'Esta es la parte "Augmented" de RAG: los mejores pasajes se pegan en el prompt, numerados.' },
      { at: 9.2, en: 'The "Generation": the LLM writes an answer using only those sources and cites them, so every claim can be checked.', es: 'La "Generation": el LLM redacta una respuesta usando solo esas fuentes y las cita, para que cada afirmación se pueda comprobar.' },
      { at: 12.5, en: 'If retrieval fails, no LLM can save the answer. That is why most of this walkthrough was about retrieval.', es: 'Si la recuperación falla, ningún LLM puede salvar la respuesta. Por eso casi todo este recorrido trataba de la recuperación.' },
    ],
  },
  {
    id: 'eval',
    chapter: 5,
    title: { en: 'Was it good? Measuring retrieval', es: '¿Ha ido bien? Midiendo la recuperación' },
    duration: 15,
    Component: Evaluation,
    beats: (ex) => [
      { at: 0, en: ex.metrics ? 'Scientists labelled which abstracts really support or refute this claim. We can grade our ranking against them.' : 'Only the 300 benchmark claims have expert labels. Your query has none, so we really run the pipeline on the labelled claim whose relevant abstracts are closest to your query, and grade that.', es: ex.metrics ? 'Científicos etiquetaron qué resúmenes realmente apoyan o refutan esta afirmación. Podemos calificar nuestro ranking con ellos.' : 'Solo los 300 claims del benchmark tienen etiquetas de expertos. Tu consulta no tiene, así que ejecutamos de verdad el pipeline con el claim etiquetado cuyos resúmenes relevantes están más cerca de tu consulta, y calificamos ese.' },
      { at: 3.5, en: 'nDCG rewards relevant documents, more when they appear near the top: a hit at rank 1 is worth 1, at rank 3 only 0.5.', es: 'nDCG premia los documentos relevantes, más cuanto más arriba: un acierto en la posición 1 vale 1, en la 3 solo 0,5.' },
      { at: 8, en: 'Recall asks "did we find them all?", MRR "how soon did the first one appear?".', es: 'Recall pregunta "¿los encontramos todos?", MRR "¿cuánto tardó en aparecer el primero?".' },
      { at: 11, en: 'Averaged over all 300 test claims, each stage of this pipeline earns its place.', es: 'Promediado en los 300 claims de test, cada etapa del pipeline se gana su sitio.' },
    ],
  },
  {
    id: 'recap',
    chapter: 5,
    title: { en: 'The whole journey', es: 'El viaje completo' },
    duration: 12,
    Component: Recap,
    beats: () => [
      { at: 0, en: 'Recap, with the real timings of your query.', es: 'Resumen, con los tiempos reales de tu consulta.' },
      { at: 4.5, en: 'A funnel: cheap methods scan everything, expensive ones only look at the few that survive.', es: 'Un embudo: los métodos baratos miran todo, los caros solo lo poco que sobrevive.' },
      { at: 8, en: 'Try another question above, or explore every stage interactively in the Playground.', es: 'Prueba otra pregunta arriba, o explora cada etapa de forma interactiva en el Playground.' },
    ],
  },
];
