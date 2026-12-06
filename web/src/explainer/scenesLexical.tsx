// Chapters 0–1: the question, the library, and lexical search with BM25.
import { useMemo } from 'react';
import { Journey, RankBars, SubTitle } from './common';
import {
  CanvasLayer,
  Card,
  Check,
  Chip,
  DrawPath,
  Formula,
  L,
  Label,
  TERM_RGB,
  chipW,
  clamp,
  easeOutBack,
  fade,
  flowLayout,
  fmt,
  gridGeom,
  lerp,
  lin,
  seg,
  stagger,
  termColor,
  trunc,
  wrap,
  type SceneDef,
  type SceneProps,
} from './kit';
import type { ExplainData } from './prepare';

const N = (ex: ExplainData) => ex.data.corpus.ids.length;
const nf = (v: number) => v.toLocaleString('en-US');

// ======================================================================= 1. intro
function Intro({ ex, t, W, portrait, lang }: SceneProps) {
  const chars = Math.floor(lin(t, 0.6, 3.6) * ex.query.length);
  const typed = ex.query.slice(0, chars);
  const maxChars = portrait ? 36 : 64;
  const lines = wrap(ex.query, maxChars).slice(0, 3);
  // reveal the typed prefix line by line
  let left = typed.length;
  const shown = lines.map((ln) => {
    const s = ln.slice(0, Math.max(0, left));
    left -= ln.length + 1;
    return s;
  });
  const bw = Math.min(W - 60, 860);
  const bh = 34 * lines.length + 30;
  const bx = (W - bw) / 2;
  const by = portrait ? 40 : 46;
  const caret = Math.floor(t * 2.2) % 2 === 0 && t < 4.4;
  const lastLine = shown.reduce((acc, s, i) => (s.length ? i : acc), 0);
  const yShift = portrait ? by + bh + 120 : Math.max(395, by + bh + 210);
  return (
    <g>
      <g filter="url(#ex-shadow)" opacity={seg(t, 0, 0.5)}>
        <rect x={bx} y={by} width={bw} height={bh} rx={bh > 70 ? 22 : bh / 2} fill="var(--surface-1)" stroke="var(--series-2)" strokeWidth={2.5} />
      </g>
      <circle cx={bx + 30} cy={by + 31} r={9} fill="none" stroke="var(--text-secondary)" strokeWidth={2.5} opacity={seg(t, 0, 0.5)} />
      <line x1={bx + 37} y1={by + 38} x2={bx + 44} y2={by + 45} stroke="var(--text-secondary)" strokeWidth={2.5} strokeLinecap="round" opacity={seg(t, 0, 0.5)} />
      {shown.map((s, i) => (
        <text key={i} x={bx + 60} y={by + 38 + i * 34} fontSize={portrait ? 21 : 23} fill="var(--text-primary)" fontWeight={500}>
          {s}
          {caret && i === lastLine ? '▍' : ''}
        </text>
      ))}
      <Journey W={W} portrait={portrait} t={t} lang={lang} appear={4.2} flow={8.5} yShift={yShift} />
    </g>
  );
}

// ======================================================================= 2. library
function Library({ ex, t, W, H, portrait, lang, dark }: SceneProps) {
  const n = N(ex);
  const area = portrait ? { x: 30, y: 20, w: W - 60, h: 430 } : { x: 40, y: 30, w: 620, h: 615 };
  const g = gridGeom(n, area.w, area.h);
  const sample = ex.run.final[Math.min(4, ex.run.final.length - 1)].doc;
  const [sx, sy] = g.pos(sample);
  const reveal = lin(t, 0.2, 3.2);
  const focus = seg(t, 3.6, 4.6);
  const hours = ex.corpusWords / 250 / 60;
  const title = ex.data.corpus.titles[sample];
  const bodyLines = wrap(ex.data.corpus.texts[sample], portrait ? 46 : 46).slice(0, portrait ? 4 : 6);
  const card = portrait ? { x: 30, y: 470, w: W - 60 } : { x: 700, y: 40, w: W - 740 };
  const statY = portrait ? 700 : 400;
  return (
    <g>
      <CanvasLayer
        {...area}
        W={W}
        H={H}
        deps={[reveal, focus, dark, g.cell]}
        draw={(ctx) => {
          const c = dark ? '200,205,215' : '60,64,72';
          for (let i = 0; i < n; i++) {
            const [x, y] = g.pos(i);
            const order = ((i % g.cols) + Math.floor(i / g.cols)) / (g.cols + g.rows);
            const a = clamp((reveal - order) * 6);
            if (a <= 0) continue;
            ctx.fillStyle = `rgba(${c},${(0.18 + 0.2 * ((i * 7919) % 13) / 13) * a * (1 - 0.5 * focus)})`;
            ctx.fillRect(x + g.cell * 0.12, y + g.cell * 0.12, g.cell * 0.76, g.cell * 0.76);
          }
          if (focus > 0) {
            ctx.fillStyle = TERM_RGB(dark)[0];
            ctx.fillRect(sx - g.cell, sy - g.cell, g.cell * 3, g.cell * 3);
          }
        }}
      />
      <text x={area.x + area.w / 2} y={area.y + area.h / 2 + 30} textAnchor="middle" fontSize={portrait ? 64 : 84} fontWeight={800} fill="var(--text-primary)" opacity={fade(t, 1.4, 3.4) * 0.92}>
        {nf(Math.round(n * lin(t, 0.2, 2.6)))}
      </text>
      <DrawPath
        d={portrait ? `M${area.x + sx + g.cell / 2},${area.y + sy + g.cell} L${card.x + 40},${card.y}` : `M${area.x + sx + g.cell * 2},${area.y + sy + g.cell / 2} L${card.x},${card.y + 40}`}
        k={seg(t, 4.2, 5)}
        stroke="var(--series-2)"
        width={2}
      />
      <Card x={card.x} y={card.y} w={card.w} h={portrait ? 200 : 300} o={seg(t, 4.6, 5.4)} accent="var(--series-2)">
        <text x={card.x + 22} y={card.y + 34} fontSize={14} fill="var(--text-secondary)" fontFamily="var(--mono)">
          doc #{ex.data.corpus.ids[sample]}
        </text>
        {wrap(title, portrait ? 44 : 44)
          .slice(0, 2)
          .map((ln, i) => (
            <text key={i} x={card.x + 22} y={card.y + 64 + i * 24} fontSize={18} fontWeight={700} fill="var(--text-primary)">
              {ln}
            </text>
          ))}
        {bodyLines.map((ln, i) => (
          <text key={i} x={card.x + 22} y={card.y + 122 + i * 22} fontSize={15} fill="var(--text-secondary)" opacity={portrait && i > 2 ? 0 : 1}>
            {ln}
          </text>
        ))}
      </Card>
      {[
        { v: nf(n), l: L(lang, 'scientific abstracts', 'resúmenes científicos') },
        { v: nf(ex.corpusWords), l: L(lang, 'words in total', 'palabras en total') },
        { v: `${Math.round(hours)} h`, l: L(lang, 'to read them all, non-stop', 'para leerlo todo, sin parar') },
      ].map((s, i) => {
        const k = stagger(t, i, 3, 6.5, 9, 0.7, easeOutBack);
        const cw = portrait ? (W - 60 - 20) / 3 : (W - 740 - 20) / 3;
        const x = card.x + i * (cw + 10);
        return (
          <g key={i} opacity={clamp(k)} transform={`translate(0 ${lerp(20, 0, clamp(k))})`}>
            <Card x={x} y={statY} w={cw} h={portrait ? 120 : 130} />
            <text x={x + cw / 2} y={statY + 56} textAnchor="middle" fontSize={portrait ? 26 : 32} fontWeight={800} fill="var(--series-2)">
              {s.v}
            </text>
            {wrap(s.l, portrait ? 14 : 16).map((ln, j) => (
              <text key={j} x={x + cw / 2} y={statY + 86 + j * 19} textAnchor="middle" fontSize={portrait ? 14 : 15} fill="var(--text-secondary)">
                {ln}
              </text>
            ))}
          </g>
        );
      })}
      <g opacity={fade(t, 10)}>
        {wrap(L(lang, `Goal: find the handful that answer your question — in milliseconds.`, `Objetivo: encontrar los pocos que responden a tu pregunta — en milisegundos.`), portrait ? 44 : 44).map((ln, i) => (
          <text key={i} x={card.x} y={statY + (portrait ? 170 : 190) + i * 28} fontSize={portrait ? 20 : 22} fontWeight={700} fill="var(--text-primary)">
            {ln}
          </text>
        ))}
      </g>
    </g>
  );
}

// ======================================================================= 3. tokens
function Tokens({ ex, t, W, portrait, lang }: SceneProps) {
  const fs = portrait ? 17 : 19;
  const maxW = W - (portrait ? 50 : 140);
  const x0 = portrait ? 25 : 70;
  const lineH = fs * 2.5;
  // layout A: original words
  const wA = ex.words.map((w) => chipW(w.original, fs));
  const posA = flowLayout(wA, x0, portrait ? 90 : 120, maxW, 12, lineH);
  // layout B: lower-cased pieces (punctuation split)
  const pieces = ex.words.flatMap((w, wi) => w.pieces.map((p) => ({ ...p, wi })));
  const posB = flowLayout(
    pieces.map((p) => chipW(p.text, fs)),
    x0,
    portrait ? 90 : 120,
    maxW,
    12,
    lineH,
  );
  // layout C: unique kept terms
  const termIdx = new Map(ex.terms.map((tm, i) => [tm.term, i]));
  const cY = portrait ? 520 : 470;
  const posC = flowLayout(
    ex.terms.map((tm) => chipW(tm.term, fs + 2)),
    x0,
    cY,
    maxW,
    14,
    lineH + 6,
  );
  const split = seg(t, 2.2, 3.4);
  const drop = seg(t, 4.6, 6.4);
  const gather = seg(t, 7.2, 8.8);
  const stops = pieces.filter((p) => !p.kept).length;
  return (
    <g>
      <SubTitle x={x0} y={portrait ? 50 : 70} o={fade(t, 0)}>
        {L(lang, 'Your words', 'Tus palabras')}
      </SubTitle>
      {split < 1 &&
        ex.words.map((w, i) => (
          <Chip key={i} x={posA[i].x} y={posA[i].y} text={w.original} color="var(--axis)" size={fs} o={stagger(t, i, ex.words.length, 0, 1.6, 0.5) * (1 - split)} />
        ))}
      {split > 0 &&
        pieces.map((p, i) => {
          const tIdx = termIdx.get(p.text);
          const from = posB[i];
          const fallen = !p.kept ? drop : 0;
          const to = p.kept ? posC[tIdx!] : null;
          const x = to ? lerp(from.x, to.x, gather) : from.x + fallen * (i % 2 ? 30 : -30);
          const y = to ? lerp(from.y, to.y, gather) : from.y + fallen * 160;
          const color = p.kept ? (drop > 0.2 ? termColor(tIdx!) : 'var(--axis)') : drop > 0.05 ? 'var(--down)' : 'var(--axis)';
          return (
            <g key={i} transform={`rotate(${fallen * (i % 2 ? 18 : -18)} ${x} ${y})`}>
              <Chip x={x} y={y} text={p.text} color={color} size={to ? lerp(fs, fs + 2, gather) : fs} o={split * (p.kept ? 1 : 1 - fallen)} strike={!p.kept && drop > 0.05} filled={p.kept && gather > 0.9} />
            </g>
          );
        })}
      <g opacity={fade(t, 2.4, 4.4)}>
        <Label x={x0} y={portrait ? 330 : 330} size={16}>
          {L(lang, '① lower-case everything  ② split on anything that is not a letter or digit', '① todo a minúsculas  ② cortar en todo lo que no sea letra o dígito')}
        </Label>
      </g>
      <g opacity={fade(t, 4.8, 7)}>
        <Label x={x0} y={portrait ? 330 : 330} size={16} fill="var(--down)" weight={650}>
          {L(lang, `③ drop ${stops} stop-word${stops === 1 ? '' : 's'} (the, of, is…) and 1-letter tokens — they carry no topic`, `③ quitar ${stops} stop-word${stops === 1 ? '' : 's'} (the, of, is…) y tokens de 1 letra — no aportan tema`)}
        </Label>
      </g>
      <g opacity={fade(t, 8.6)}>
        <SubTitle x={x0} y={cY - 50}>
          {L(lang, `${ex.terms.length} search terms — this "bag of words" is all BM25 will ever see`, `${ex.terms.length} términos — esta "bolsa de palabras" es todo lo que verá BM25`)}
        </SubTitle>
        <Label x={x0} y={cY + Math.ceil(posC.length ? (posC[posC.length - 1].y - cY) / (lineH + 6) + 1 : 1) * (lineH + 6) + 10} size={16}>
          {L(lang, 'Order and grammar are gone; each term gets its own colour from here on.', 'El orden y la gramática desaparecen; cada término conserva su color a partir de aquí.')}
        </Label>
      </g>
    </g>
  );
}

// ======================================================================= 4. inverted index
function Index({ ex, t, W, H, portrait, lang, dark }: SceneProps) {
  const n = N(ex);
  const nt = ex.terms.length;
  const list = portrait ? { x: 25, y: 40, w: W - 50 } : { x: 40, y: 60, w: 470 };
  const rowH = portrait ? Math.min(40, 260 / Math.max(1, nt)) : Math.min(54, 470 / Math.max(1, nt));
  const area = portrait ? { x: 25, y: 60 + nt * rowH + 60, w: W - 50, h: 860 - (60 + nt * rowH + 60) } : { x: 560, y: 40, w: 610, h: 560 };
  const g = gridGeom(n, area.w, area.h);
  const per = Math.min(1.6, 7 / Math.max(1, nt));
  const lightT = (i: number) => 1.5 + i * per;
  const done = lightT(nt) + 0.4;
  const counts = useMemo(() => {
    const c = new Uint8Array(n);
    ex.postings.forEach((p) => p.forEach((d) => c[d]++));
    return c;
  }, [ex, n]);
  const rgb = TERM_RGB(dark);
  const maxLog = Math.log(1 + n);
  const first = ex.terms.findIndex((tm) => tm.df > 0);
  return (
    <g>
      <CanvasLayer
        {...area}
        W={W}
        H={H}
        deps={[t, dark, g.cell]}
        draw={(ctx) => {
          ctx.fillStyle = dark ? 'rgba(200,205,215,0.10)' : 'rgba(60,64,72,0.10)';
          for (let i = 0; i < n; i++) {
            const [x, y] = g.pos(i);
            ctx.fillRect(x + g.cell * 0.12, y + g.cell * 0.12, g.cell * 0.76, g.cell * 0.76);
          }
          const merge = seg(t, done, done + 1.5);
          ex.postings.forEach((p, ti) => {
            const k = seg(t, lightT(ti), lightT(ti) + per * 0.8);
            if (k <= 0) return;
            ctx.fillStyle = rgb[ti % rgb.length];
            ctx.globalAlpha = 0.9 * (1 - merge * 0.6);
            const m = Math.floor(p.length * k);
            for (let j = 0; j < m; j++) {
              const [x, y] = g.pos(p[j]);
              ctx.fillRect(x, y, g.cell, g.cell);
            }
          });
          if (merge > 0) {
            const hot = dark ? '255,255,255' : '20,20,20';
            for (let i = 0; i < n; i++) {
              if (counts[i] < 2) continue;
              const [x, y] = g.pos(i);
              ctx.fillStyle = `rgba(${hot},${merge * Math.min(1, 0.3 + counts[i] * 0.22)})`;
              ctx.fillRect(x - g.cell * 0.2, y - g.cell * 0.2, g.cell * 1.4, g.cell * 1.4);
            }
          }
          ctx.globalAlpha = 1;
        }}
      />
      <SubTitle x={list.x} y={list.y - 10} o={fade(t, 0)}>
        {L(lang, 'term → documents that contain it (its "postings")', 'término → documentos que lo contienen ("postings")')}
      </SubTitle>
      {ex.terms.map((tm, i) => {
        const k = seg(t, lightT(i) - 0.6, lightT(i));
        const y = list.y + 20 + i * rowH;
        const bw = ((list.w - 210) * Math.log(1 + tm.df)) / maxLog;
        const cnt = Math.round(tm.df * seg(t, lightT(i), lightT(i) + per * 0.8));
        return (
          <g key={tm.term} opacity={0.25 + 0.75 * k}>
            <Chip x={list.x + chipW(tm.term, 15) / 2} y={y + rowH / 2} text={trunc(tm.term, 14)} size={15} color={termColor(i)} filled={k > 0.9} />
            <rect x={list.x + 140} y={y + rowH / 2 - 6} width={Math.max(2, bw * k)} height={12} rx={3} fill={termColor(i)} opacity={0.85} />
            <text x={list.x + 146 + bw * k} y={y + rowH / 2 + 5} fontSize={14} fill="var(--text-secondary)" fontFamily="var(--mono)">
              {nf(cnt)}
            </text>
          </g>
        );
      })}
      {first >= 0 && !portrait && (
        <g opacity={fade(t, done + 0.5)}>
          <Card x={list.x} y={list.y + 40 + nt * rowH} w={list.w} h={110} />
          <text x={list.x + 18} y={list.y + 72 + nt * rowH} fontSize={15} fontFamily="var(--mono)" fill={termColor(first)} fontWeight={700}>
            "{ex.terms[first].term}"
          </text>
          <text x={list.x + 18} y={list.y + 100 + nt * rowH} fontSize={14} fontFamily="var(--mono)" fill="var(--text-secondary)">
            → [{Array.from(ex.postings[first].slice(0, 5), (d) => ex.data.corpus.ids[d]).join(', ')}
            {ex.postings[first].length > 5 ? ', …' : ''}]
          </text>
          <text x={list.x + 18} y={list.y + 128 + nt * rowH} fontSize={14} fill="var(--text-secondary)">
            {L(lang, 'Built once when the page loads, so lookups are instant.', 'Se construye una vez al cargar la página: consultar es instantáneo.')}
          </text>
        </g>
      )}
      <g opacity={fade(t, done + 1.2)}>
        <rect x={area.x + area.w / 2 - 210} y={area.y + area.h - 64} width={420} height={50} rx={25} fill="var(--surface-1)" stroke="var(--border)" filter="url(#ex-shadow)" />
        <text x={area.x + area.w / 2} y={area.y + area.h - 33} textAnchor="middle" fontSize={17} fontWeight={700} fill="var(--text-primary)">
          {L(lang, `${nf(ex.bm25Positive)} of ${nf(n)} docs share ≥ 1 term`, `${nf(ex.bm25Positive)} de ${nf(n)} docs comparten ≥ 1 término`)}
        </text>
      </g>
    </g>
  );
}

// ======================================================================= 5. IDF
const idfOf = (n: number, df: number) => Math.log(1 + (n - df + 0.5) / (df + 0.5));
function Idf({ ex, t, W, portrait, lang }: SceneProps) {
  const n = N(ex);
  const pl = portrait ? { x: 70, y: 300, w: W - 110, h: 380 } : { x: 90, y: 200, w: 640, h: 380 };
  const lx = (df: number) => pl.x + (Math.log10(df) / Math.log10(n)) * pl.w;
  const maxIdf = idfOf(n, 1);
  const ly = (v: number) => pl.y + pl.h - (v / maxIdf) * pl.h;
  const pts: string[] = [];
  for (let i = 0; i <= 80; i++) {
    const df = Math.pow(n, i / 80);
    pts.push(`${i ? 'L' : 'M'}${lx(df).toFixed(1)},${ly(idfOf(n, df)).toFixed(1)}`);
  }
  const valid = ex.terms.map((tm, i) => ({ ...tm, i })).filter((tm) => tm.df > 0);
  // greedy label placement: push a label up until it no longer overlaps one already placed
  const idfLabelY: number[] = [];
  const placed: [number, number, number][] = [];
  valid.forEach((tm) => {
    const x = lx(Math.max(1, tm.df)) + 12;
    const w = tm.term.length * 8.5;
    let y = ly(tm.idf) - 10;
    while (placed.some(([px, pw, py]) => x < px + pw && px < x + w && Math.abs(py - y) < 17)) y -= 17;
    placed.push([x, w, y]);
    idfLabelY.push(y);
  });
  const rare = valid.reduce((a, b) => (b.idf > a.idf ? b : a), valid[0]);
  const common = valid.reduce((a, b) => (b.idf < a.idf ? b : a), valid[0]);
  const fy = portrait ? 80 : 240;
  return (
    <g>
      <Formula
        x={portrait ? W / 2 : W / 2}
        y={portrait ? 70 : 90}
        size={portrait ? 22 : 30}
        o={fade(t, 0.3)}
        parts={[{ t: 'IDF(term) = ln( 1 + ', w: 600 }, { t: '(N − df + 0.5)', c: 'var(--series-1)' }, { t: ' / ' }, { t: '(df + 0.5)', c: 'var(--series-2)' }, { t: ' )' }]}
      />
      <Label x={portrait ? W / 2 : W / 2} y={portrait ? 104 : 128} anchor="middle" size={portrait ? 14 : 16} o={fade(t, 1)}>
        {L(lang, `N = ${nf(n)} documents · df = how many of them contain the term`, `N = ${nf(n)} documentos · df = cuántos contienen el término`)}
      </Label>
      {/* axes */}
      <g opacity={fade(t, 1.2)}>
        <line x1={pl.x} x2={pl.x + pl.w} y1={pl.y + pl.h} y2={pl.y + pl.h} stroke="var(--axis)" />
        <line x1={pl.x} x2={pl.x} y1={pl.y} y2={pl.y + pl.h} stroke="var(--axis)" />
        {[1, 10, 100, 1000].map((d) => (
          <g key={d}>
            <line x1={lx(d)} x2={lx(d)} y1={pl.y} y2={pl.y + pl.h} stroke="var(--grid)" />
            <text x={lx(d)} y={pl.y + pl.h + 22} textAnchor="middle" fontSize={14} fill="var(--text-secondary)">
              {d}
            </text>
          </g>
        ))}
        {[0, 2, 4, 6, 8].map((v) => (
          <text key={v} x={pl.x - 10} y={ly(v) + 5} textAnchor="end" fontSize={14} fill="var(--text-secondary)">
            {v}
          </text>
        ))}
        <text x={pl.x + pl.w / 2} y={pl.y + pl.h + 48} textAnchor="middle" fontSize={15} fill="var(--text-secondary)">
          {L(lang, 'df — documents containing the term (log scale)', 'df — documentos que contienen el término (escala log)')}
        </text>
        <text transform={`translate(${pl.x - 44} ${pl.y + pl.h / 2}) rotate(-90)`} textAnchor="middle" fontSize={15} fill="var(--text-secondary)">
          IDF
        </text>
        <text x={pl.x} y={pl.y - (portrait ? 60 : 44)} fontSize={15} fontWeight={700} fill="var(--series-3)">
          {L(lang, 'rare → strong evidence', 'raro → evidencia fuerte')}
        </text>
        <text x={pl.x + pl.w} y={pl.y - (portrait ? 60 : 44)} textAnchor="end" fontSize={15} fontWeight={700} fill="var(--down)">
          {L(lang, 'everywhere → weak', 'en todas partes → débil')}
        </text>
      </g>
      <DrawPath d={pts.join(' ')} k={seg(t, 1.4, 3.4)} stroke="var(--text-primary)" width={2.6} />
      {valid.map((tm, j) => {
        const k = stagger(t, j, valid.length, 3.4, 6.2, 0.8, easeOutBack);
        const x = lx(Math.max(1, tm.df));
        const y = ly(tm.idf);
        const labY = idfLabelY[j];
        return (
          <g key={tm.term} opacity={clamp(k * 3)}>
            <line x1={x} x2={x} y1={y} y2={pl.y + pl.h} stroke={termColor(tm.i)} strokeDasharray="3 4" opacity={0.6 * clamp(k)} />
            <circle cx={x} cy={lerp(pl.y - 40, y, clamp(k))} r={8} fill={termColor(tm.i)} stroke="var(--surface-1)" strokeWidth={2.5} />
            <text x={x + 12} y={lerp(pl.y - 40, labY, clamp(k))} fontSize={15} fontWeight={700} fill={termColor(tm.i)}>
              {trunc(tm.term, 14)}
            </text>
          </g>
        );
      })}
      {rare && (
        <g opacity={fade(t, 7)}>
          <Card x={portrait ? 30 : 770} y={portrait ? 740 : fy - 40} w={portrait ? W - 60 : W - 800} h={portrait ? 140 : 300} />
          {[rare, common]
            .filter((v, i, a) => a.indexOf(v) === i)
            .map((tm, j) => {
              const ox = portrait ? 50 : 790;
              const oy = portrait ? 776 + j * 62 : fy + j * 130;
              return (
                <g key={tm.term} opacity={seg(t, 7.4 + j * 2, 8.2 + j * 2)}>
                  <text x={ox} y={oy} fontSize={17} fontWeight={750} fill={termColor(tm.i)}>
                    "{trunc(tm.term, 16)}" · df = {nf(tm.df)}
                  </text>
                  <text x={ox} y={oy + (portrait ? 28 : 34)} fontSize={portrait ? 15 : 16} fontFamily="var(--mono)" fill="var(--text-primary)">
                    ln(1 + {nf(n - tm.df)}.5 / {tm.df}.5) = <tspan fontWeight={800}>{fmt(tm.idf)}</tspan>
                  </text>
                  {!portrait && (
                    <text x={ox} y={oy + 64} fontSize={15} fill="var(--text-secondary)">
                      {j === 0
                        ? L(lang, `in 1 of every ${Math.round(n / tm.df)} docs`, `en 1 de cada ${Math.round(n / tm.df)} docs`)
                        : L(lang, `in 1 of every ${Math.max(1, Math.round(n / tm.df))} docs`, `en 1 de cada ${Math.max(1, Math.round(n / tm.df))} docs`)}
                    </text>
                  )}
                </g>
              );
            })}
        </g>
      )}
    </g>
  );
}

// ======================================================================= 6. BM25 on one document
function PanelTitle({ x, y, w, children }: { x: number; y: number; w: number; children: string }) {
  return (
    <>
      {wrap(children, Math.floor(w / 9.6)).map((ln, i) => (
        <Label key={i} x={x} y={y + i * 22} size={18} weight={700} fill="var(--text-primary)">
          {ln}
        </Label>
      ))}
    </>
  );
}

function Bm25Doc({ ex, t, W, portrait, lang }: SceneProps) {
  const e = ex.bm25Doc;
  const k1 = ex.data.manifest.bm25.k1;
  const b = ex.data.manifest.bm25.b;
  const termIdx = new Map(ex.terms.map((tm, i) => [tm.term, i]));
  const card = portrait ? { x: 20, y: 20, w: W - 40, h: 330 } : { x: 30, y: 30, w: 560, h: 615 };
  const fs = portrait ? 13.5 : 15;
  const cw = fs * 0.6;
  const maxChars = Math.floor((card.w - 40) / cw);
  const words = ex.data.docText(e.doc).split(/\s+/);
  const lines: { w: string; x: number }[][] = [];
  let cur: { w: string; x: number }[] = [];
  let col = 0;
  for (const w of words) {
    if (col + w.length > maxChars && cur.length) {
      lines.push(cur);
      cur = [];
      col = 0;
    }
    cur.push({ w, x: col });
    col += w.length + 1;
  }
  if (cur.length) lines.push(cur);
  const maxLines = Math.floor((card.h - 90) / (fs * 1.55));
  const tfSeen = new Map<string, number>();
  const hl = seg(t, 2.5, 3.2);
  const panel = portrait ? { x: 20, y: 380, w: W - 40, h: 500 } : { x: 620, y: 30, w: W - 650, h: 615 };
  const P1 = fade(t, 6, 10.6);
  const P2 = fade(t, 11, 15.6);
  const P3 = fade(t, 16);
  const contributing = e.terms.filter((x, i, a) => a.findIndex((y) => y.term === x.term) === i);
  // saturation plot
  const sp = { x: panel.x + 60, y: panel.y + 150, w: panel.w - 100, h: panel.h - 270 };
  const maxTf = Math.max(8, ...contributing.map((c) => c.tf + 2));
  const sat = (tf: number) => (tf * (k1 + 1)) / (tf + e.norm);
  const sx = (tf: number) => sp.x + (tf / maxTf) * sp.w;
  const sy = (v: number) => sp.y + sp.h - (v / (k1 + 1.2)) * sp.h;
  const satPath = Array.from({ length: 61 }, (_, i) => {
    const tf = (i / 60) * maxTf;
    return `${i ? 'L' : 'M'}${sx(tf).toFixed(1)},${sy(sat(tf)).toFixed(1)}`;
  }).join(' ');
  const total = e.total;
  return (
    <g>
      <Card x={card.x} y={card.y} w={card.w} h={card.h} o={seg(t, 0, 0.6)} accent="var(--series-4)">
        <text x={card.x + 22} y={card.y + 34} fontSize={14} fill="var(--text-secondary)">
          {L(lang, 'BM25 #1 · doc', 'BM25 #1 · doc')} {ex.data.corpus.ids[e.doc]} · {e.dl} {L(lang, 'terms', 'términos')}
        </text>
        {lines.slice(0, maxLines).map((ln, li) => (
          <text key={li} x={card.x + 22} y={card.y + 66 + li * fs * 1.55} fontSize={fs} fontFamily="var(--mono)" fill="var(--text-secondary)" opacity={stagger(t, li, maxLines, 0.3, 2, 0.4)}>
            {ln.map((wd, wi) => {
              const toks = wd.w.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
              const hit = toks.find((tk) => termIdx.has(tk));
              if (hit) tfSeen.set(hit, (tfSeen.get(hit) ?? 0) + 1);
              return (
                <tspan
                  key={wi}
                  x={card.x + 22 + wd.x * cw}
                  fill={hit && hl > 0 ? termColor(termIdx.get(hit)!) : undefined}
                  fontWeight={hit && hl > 0 ? 800 : undefined}
                >
                  {wd.w}
                </tspan>
              );
            })}
          </text>
        ))}
        {lines.length > maxLines && (
          <text x={card.x + 22} y={card.y + card.h - 18} fontSize={14} fill="var(--text-secondary)">
            … {L(lang, `${lines.length - maxLines} more lines`, `${lines.length - maxLines} líneas más`)}
          </text>
        )}
      </Card>
      {/* tf chips */}
      <g opacity={fade(t, 3, 6)}>
        <PanelTitle x={panel.x} y={panel.y + 20} w={panel.w}>
          {L(lang, 'tf — how often each term appears here', 'tf — cuántas veces aparece cada término aquí')}
        </PanelTitle>
        {contributing.map((c, i) => {
          const k = stagger(t, i, contributing.length, 3.2, 5, 0.5, easeOutBack);
          const y = panel.y + 80 + i * (portrait ? 40 : 48);
          return (
            <g key={c.term} opacity={clamp(k)}>
              <Chip x={panel.x + 80} y={y} text={trunc(c.term, 13)} color={termColor(termIdx.get(c.term)!)} filled={c.tf > 0} size={15} />
              <text x={panel.x + 170} y={y + 6} fontSize={18} fontFamily="var(--mono)" fontWeight={750} fill={c.tf ? 'var(--text-primary)' : 'var(--text-secondary)'}>
                tf = {c.tf}
              </text>
              {Array.from({ length: Math.min(c.tf, 12) }, (_, j) => (
                <circle key={j} cx={panel.x + 270 + j * 16} cy={y} r={6} fill={termColor(termIdx.get(c.term)!)} opacity={stagger(t, j, 12, 3.6, 5.4, 0.3)} />
              ))}
            </g>
          );
        })}
      </g>
      {/* length normalisation */}
      <g opacity={P1}>
        <PanelTitle x={panel.x} y={panel.y + 20} w={panel.w}>
          {L(lang, 'Long documents repeat words by chance — so penalise length', 'Los documentos largos repiten palabras por azar — penalizamos la longitud')}
        </PanelTitle>
        {[
          { l: L(lang, 'this doc', 'este doc'), v: e.dl, c: 'var(--series-4)' },
          { l: L(lang, 'average doc', 'doc medio'), v: e.avgdl, c: 'var(--axis)' },
        ].map((r, i) => {
          const mx = Math.max(e.dl, e.avgdl) * 1.15;
          const bw = ((panel.w - 170) * r.v * seg(t, 6.4 + i * 0.4, 7.6 + i * 0.4)) / mx;
          return (
            <g key={i}>
              <text x={panel.x} y={panel.y + 92 + i * 50} fontSize={16} fill="var(--text-secondary)">
                {r.l}
              </text>
              <rect x={panel.x + 120} y={panel.y + 76 + i * 50} width={bw} height={22} rx={4} fill={r.c} />
              <text x={panel.x + 128 + bw} y={panel.y + 93 + i * 50} fontSize={15} fontFamily="var(--mono)" fill="var(--text-primary)">
                {fmt(r.v, r.v % 1 ? 1 : 0)}
              </text>
            </g>
          );
        })}
        <Formula
          x={panel.x}
          y={panel.y + 220}
          anchor="start"
          size={portrait ? 19 : 22}
          o={seg(t, 7.8, 8.6)}
          parts={[{ t: 'K = k' }, { t: '1', sub: true }, { t: ' · (1 − b + b · ' }, { t: 'dl', c: 'var(--series-4)' }, { t: ' / ' }, { t: 'avgdl', c: 'var(--text-secondary)' }, { t: ')' }]}
        />
        <text x={panel.x} y={panel.y + 262} fontSize={portrait ? 15 : 17} fontFamily="var(--mono)" fill="var(--text-primary)" opacity={seg(t, 8.6, 9.4)}>
          = {k1} · (1 − {b} + {b} · {e.dl} / {fmt(e.avgdl, 1)}) = <tspan fontWeight={800}>{fmt(e.norm, 3)}</tspan>
        </text>
        <text x={panel.x} y={panel.y + 300} fontSize={15} fill="var(--text-secondary)" opacity={seg(t, 9, 9.8)}>
          {e.dl > e.avgdl
            ? L(lang, 'Longer than average → K grows → each match counts a bit less.', 'Más largo que la media → K crece → cada coincidencia cuenta algo menos.')
            : L(lang, 'Shorter than average → K shrinks → each match counts a bit more.', 'Más corto que la media → K baja → cada coincidencia cuenta algo más.')}
        </text>
      </g>
      {/* saturation */}
      <g opacity={P2}>
        <PanelTitle x={panel.x} y={panel.y + 20} w={panel.w}>
          {L(lang, 'Saturation: the 10th mention adds little', 'Saturación: la 10ª mención apenas suma')}
        </PanelTitle>
        <Formula
          x={panel.x}
          y={panel.y + 80}
          anchor="start"
          size={portrait ? 19 : 22}
          parts={[{ t: 'tf · (k' }, { t: '1', sub: true }, { t: ' + 1) / (tf + ' }, { t: 'K', c: 'var(--series-4)' }, { t: ')' }]}
        />
        <line x1={sp.x} x2={sp.x + sp.w} y1={sp.y + sp.h} y2={sp.y + sp.h} stroke="var(--axis)" />
        <line x1={sp.x} x2={sp.x} y1={sp.y} y2={sp.y + sp.h} stroke="var(--axis)" />
        <line x1={sp.x} x2={sp.x + sp.w} y1={sy(k1 + 1)} y2={sy(k1 + 1)} stroke="var(--axis)" strokeDasharray="4 4" />
        <text x={sp.x + sp.w} y={sy(k1 + 1) - 8} textAnchor="end" fontSize={14} fill="var(--text-secondary)">
          {L(lang, `ceiling k1+1 = ${k1 + 1}`, `techo k1+1 = ${k1 + 1}`)}
        </text>
        {(() => {
          // the un-saturated line tf·(k1+1)/(1+K), clipped to the plot
          const end = Math.min(maxTf, ((k1 + 1.2) * (1 + e.norm)) / (k1 + 1));
          return <DrawPath d={`M${sx(0)},${sy(0)} L${sx(end)},${sy((end * (k1 + 1)) / (1 + e.norm))}`} k={seg(t, 11.4, 12.4)} stroke="var(--text-secondary)" dash="5 6" width={1.6} />;
        })()}
        <DrawPath d={satPath} k={seg(t, 11.6, 13)} stroke="var(--series-4)" width={3} />
        {Array.from({ length: maxTf + 1 }, (_, i) => (
          <text key={i} x={sx(i)} y={sp.y + sp.h + 20} textAnchor="middle" fontSize={13} fill="var(--text-secondary)">
            {i % 2 === 0 ? i : ''}
          </text>
        ))}
        <text x={sp.x + sp.w / 2} y={sp.y + sp.h + 42} textAnchor="middle" fontSize={14} fill="var(--text-secondary)">
          tf
        </text>
        {contributing
          .filter((c) => c.tf > 0)
          .map((c, i, arr) => (
            <g key={c.term} opacity={seg(t, 13 + i * 0.3, 13.5 + i * 0.3)}>
              <circle cx={sx(c.tf)} cy={sy(sat(c.tf))} r={8} fill={termColor(termIdx.get(c.term)!)} stroke="var(--surface-1)" strokeWidth={2} />
              <text x={sx(c.tf) + 11} y={sy(sat(c.tf)) + 22 + arr.slice(0, i).filter((o) => o.tf === c.tf).length * 17} fontSize={14} fontWeight={700} fill={termColor(termIdx.get(c.term)!)}>
                {trunc(c.term, 12)}
              </text>
            </g>
          ))}
      </g>
      {/* sum */}
      <g opacity={P3}>
        <PanelTitle x={panel.x} y={panel.y + 20} w={panel.w}>
          {L(lang, 'Score = Σ IDF × saturated tf', 'Score = Σ IDF × tf saturado')}
        </PanelTitle>
        {contributing.map((c, i) => {
          const y = panel.y + 70 + i * (portrait ? 34 : 40);
          return (
            <g key={c.term} opacity={stagger(t, i, contributing.length, 16.2, 17.6, 0.5)}>
              <text x={panel.x} y={y + 16} fontSize={portrait ? 14 : 15} fontFamily="var(--mono)" fill={termColor(termIdx.get(c.term)!)} fontWeight={700}>
                {trunc(c.term, 12)}
              </text>
              <text x={panel.x + 130} y={y + 16} fontSize={portrait ? 14 : 15} fontFamily="var(--mono)" fill="var(--text-primary)">
                {fmt(c.idf)} × {fmt(sat(c.tf))} = <tspan fontWeight={800}>{fmt(c.score)}</tspan>
              </text>
            </g>
          );
        })}
        {(() => {
          const by = panel.y + 90 + contributing.length * (portrait ? 34 : 40);
          const bw = panel.w - 20;
          let acc = 0;
          return (
            <g>
              {contributing.map((c) => {
                const x = panel.x + (acc / total) * bw * seg(t, 17.6, 19);
                acc += c.score;
                return <rect key={c.term} x={x} y={by} width={Math.max(0, (c.score / total) * bw * seg(t, 17.6, 19))} height={34} fill={termColor(termIdx.get(c.term)!)} stroke="var(--surface-1)" strokeWidth={2} />;
              })}
              <text x={panel.x} y={by + 72} fontSize={portrait ? 22 : 26} fontWeight={800} fill="var(--text-primary)" opacity={seg(t, 18.6, 19.4)}>
                BM25 = {fmt(total, 2)}
              </text>
            </g>
          );
        })()}
      </g>
    </g>
  );
}

// ======================================================================= 7. BM25 ranking
function Bm25Rank({ ex, t, W, portrait, lang }: SceneProps) {
  const items = ex.run.bm25.slice(0, 10);
  const x = portrait ? 20 : 60;
  const w = W - 2 * x;
  return (
    <g>
      <Label x={x} y={portrait ? 50 : 60} size={portrait ? 18 : 20} weight={650} fill="var(--text-primary)" o={fade(t, 0)}>
        {L(lang, `Score all ${nf(N(ex))} → sort → keep the best`, `Puntuar los ${nf(N(ex))} → ordenar → quedarse con los mejores`)}
      </Label>
      <Label x={x} y={portrait ? 80 : 92} size={15} o={fade(t, 0.6)}>
        {L(lang, `${nf(ex.bm25Positive)} docs scored > 0 · computed in ${fmt(ex.timings.bm25 ?? 0, 1)} ms`, `${nf(ex.bm25Positive)} docs con score > 0 · calculado en ${fmt(ex.timings.bm25 ?? 0, 1)} ms`)}
      </Label>
      <RankBars ex={ex} items={items} x={x} y={portrait ? 110 : 115} w={w} rowH={portrait ? 60 : 46} t={t} start={1.2} color="var(--series-4)" lang={lang} />
      {ex.relevant && (
        <g opacity={fade(t, 6)}>
          <Check x={x + 10} y={portrait ? 750 : 600} size={18} />
          <Label x={x + 26} y={portrait ? 756 : 606} size={15}>
            {L(lang, '= judged relevant by the SciFact experts (ground truth)', '= marcado como relevante por los expertos de SciFact (ground truth)')}
          </Label>
        </g>
      )}
      <g opacity={fade(t, 8)}>
        {wrap(
          L(lang, 'Fast and exact — but blind to synonyms: "heart attack" never matches "myocardial infarction".', 'Rápido y exacto — pero ciego a sinónimos: "heart attack" nunca coincide con "myocardial infarction".'),
          portrait ? 50 : 100,
        ).map((ln, i) => (
          <text key={i} x={x} y={(portrait ? 800 : 645) + i * 24} fontSize={portrait ? 16 : 17} fontWeight={650} fill="var(--down)">
            {ln}
          </text>
        ))}
      </g>
    </g>
  );
}

export const LEXICAL_SCENES: SceneDef[] = [
  {
    id: 'intro',
    chapter: 0,
    title: { en: 'It starts with a question', es: 'Todo empieza con una pregunta' },
    duration: 14,
    Component: Intro,
    beats: () => [
      { at: 0, en: 'You type a question — here, a scientific claim — in plain English.', es: 'Escribes una pregunta — aquí, una afirmación científica — en lenguaje natural.' },
      { at: 4.2, en: 'Before any AI writes an answer, the system has to find the right sources. That is the "R" in RAG: Retrieval.', es: 'Antes de que una IA escriba nada, el sistema debe encontrar las fuentes correctas. Esa es la "R" de RAG: Retrieval (recuperación).' },
      { at: 8.5, en: 'Your query travels two roads at once — exact keywords (BM25) and meaning (embeddings) — then both are fused, re-read by a stronger model, and handed to the LLM.', es: 'Tu consulta recorre dos caminos a la vez — palabras exactas (BM25) y significado (embeddings) — que luego se fusionan, un modelo más potente los relee y se entregan al LLM.' },
      { at: 11.5, en: 'Every number in the next few minutes is computed live, for your query, in your browser.', es: 'Cada número de los próximos minutos se calcula en directo, para tu consulta, en tu navegador.' },
    ],
  },
  {
    id: 'library',
    chapter: 0,
    title: { en: 'A haystack of abstracts', es: 'Un pajar de artículos' },
    duration: 13,
    Component: Library,
    beats: (ex) => [
      { at: 0, en: `Each square is one scientific abstract — ${nf(N(ex))} of them, from the SciFact benchmark.`, es: `Cada cuadradito es un resumen científico — ${nf(N(ex))} en total, del benchmark SciFact.` },
      { at: 4.2, en: 'Each one is a short text like this: a title and a paragraph about a biomedical finding.', es: 'Cada uno es un texto corto como este: un título y un párrafo sobre un hallazgo biomédico.' },
      { at: 6.5, en: 'Far too much to read every time someone asks something. We need a way to score all of them automatically.', es: 'Demasiado para leerlo cada vez que alguien pregunta algo. Necesitamos puntuarlos todos automáticamente.' },
    ],
  },
  {
    id: 'tokens',
    chapter: 1,
    title: { en: 'From words to search terms', es: 'De palabras a términos de búsqueda' },
    duration: 13,
    Component: Tokens,
    beats: () => [
      { at: 0, en: 'The first road is the classic search engine. It starts by chopping your question into words.', es: 'El primer camino es el buscador clásico. Empieza troceando tu pregunta en palabras.' },
      { at: 2.2, en: 'Everything is lower-cased and punctuation becomes a separator, so "Cells," and "cells" are the same term.', es: 'Todo pasa a minúsculas y la puntuación se convierte en separador, así "Cells," y "cells" son el mismo término.' },
      { at: 4.6, en: 'Very common words ("the", "of", "is") appear in almost every document, so they cannot tell documents apart. They are thrown away.', es: 'Las palabras muy comunes ("the", "of", "is") aparecen en casi todos los documentos, así que no sirven para distinguirlos. Se descartan.' },
      { at: 7.2, en: 'What is left is a small bag of search terms. Each one keeps its colour for the rest of this chapter.', es: 'Queda una pequeña bolsa de términos. Cada uno conserva su color durante el resto del capítulo.' },
    ],
  },
  {
    id: 'index',
    chapter: 1,
    title: { en: 'The inverted index', es: 'El índice invertido' },
    duration: 14,
    Component: Index,
    beats: (ex) => [
      { at: 0, en: 'Like the index at the back of a book, an inverted index lists, for every word, the documents where it appears.', es: 'Como el índice al final de un libro, un índice invertido lista, para cada palabra, los documentos donde aparece.' },
      { at: 1.5, en: 'Watch each of your terms light up its documents in the library. Bars on the left count them (df, the "document frequency").', es: 'Mira cómo cada término ilumina sus documentos en la biblioteca. Las barras de la izquierda los cuentan (df, la "frecuencia documental").' },
      { at: 9, en: `Bright spots contain several of your terms. In total, ${nf(ex.bm25Positive)} documents match at least one — only those can get a BM25 score above zero.`, es: `Los puntos brillantes contienen varios términos. En total, ${nf(ex.bm25Positive)} documentos tienen al menos uno — solo esos pueden puntuar por encima de cero en BM25.` },
    ],
  },
  {
    id: 'idf',
    chapter: 1,
    title: { en: 'Rare words weigh more (IDF)', es: 'Las palabras raras pesan más (IDF)' },
    duration: 14,
    Component: Idf,
    beats: () => [
      { at: 0, en: 'Not all matches are equal. A word found in a handful of documents is a much stronger clue than one found in thousands.', es: 'No todas las coincidencias valen igual. Una palabra que está en un puñado de documentos es una pista mucho más fuerte que una que está en miles.' },
      { at: 3.4, en: 'This is Inverse Document Frequency: the curve falls as a term gets more common. Your terms land on it.', es: 'Es la Inverse Document Frequency: la curva cae a medida que un término es más común. Tus términos caen sobre ella.' },
      { at: 7, en: 'Here are the real numbers for your rarest and most common terms.', es: 'Aquí están los números reales de tu término más raro y del más común.' },
    ],
  },
  {
    id: 'bm25doc',
    chapter: 1,
    title: { en: 'Scoring one document with BM25', es: 'Puntuando un documento con BM25' },
    duration: 21,
    Component: Bm25Doc,
    beats: () => [
      { at: 0, en: 'Let’s open the document that BM25 will end up ranking first, and score it by hand.', es: 'Abramos el documento que BM25 acabará poniendo primero, y puntuémoslo a mano.' },
      { at: 2.5, en: 'Your terms are highlighted. "tf" (term frequency) counts how many times each one appears.', es: 'Tus términos están resaltados. "tf" (term frequency) cuenta cuántas veces aparece cada uno.' },
      { at: 6, en: 'A long document mentions more words just by being long, so BM25 compares its length with the average and adjusts.', es: 'Un documento largo menciona más palabras solo por ser largo, así que BM25 compara su longitud con la media y ajusta.' },
      { at: 11, en: 'Repeating a word helps, but with diminishing returns: the curve flattens towards a ceiling instead of growing forever (dashed line).', es: 'Repetir una palabra ayuda, pero cada vez menos: la curva se aplana hacia un techo en lugar de crecer sin fin (línea discontinua).' },
      { at: 16, en: 'Each term contributes IDF × saturated tf. Add them up and you get this document’s BM25 score.', es: 'Cada término aporta IDF × tf saturado. Súmalos y tienes el score BM25 de este documento.' },
    ],
  },
  {
    id: 'bm25rank',
    chapter: 1,
    title: { en: 'The keyword leaderboard', es: 'El ranking por palabras clave' },
    duration: 12,
    Component: Bm25Rank,
    beats: (ex) => [
      { at: 0, en: `The same arithmetic runs for all ${nf(N(ex))} documents in a few milliseconds, then they are sorted.`, es: `La misma cuenta se hace para los ${nf(N(ex))} documentos en unos milisegundos, y se ordenan.` },
      { at: 4, en: 'This is the top 10 by keywords alone. Green ticks mark documents the human experts judged relevant to this claim.', es: 'Este es el top 10 solo por palabras clave. Los ticks verdes marcan los documentos que los expertos juzgaron relevantes.' },
      { at: 8, en: 'Its weakness: it only matches the exact words you typed. The second road fixes that.', es: 'Su debilidad: solo encuentra las palabras exactas que escribiste. El segundo camino lo soluciona.' },
    ],
  },
];
