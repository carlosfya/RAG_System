// The animated walkthrough: a scrubbable, query-driven "film" of everything that happens between a
// question and its answer. Every scene is a pure function of its local time, rendered as SVG (plus
// canvas layers for the 5,183-point visuals), so play / pause / seek / speed are trivial.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { AppData } from '../lib/data';
import { CHAPTERS, CanvasHost, Defs, seg, type Lang, type SceneDef } from './kit';
import { prepareExplain, type ExplainData } from './prepare';
import { LEXICAL_SCENES } from './scenesLexical';
import { RERANK_SCENES } from './scenesRerank';
import { SEMANTIC_SCENES } from './scenesSemantic';

const SCENES: SceneDef[] = [...LEXICAL_SCENES, ...SEMANTIC_SCENES, ...RERANK_SCENES];
const STARTS = SCENES.reduce<number[]>((acc, _s, i) => [...acc, i ? acc[i - 1] + SCENES[i - 1].duration : 0], []);
const TOTAL = STARTS[STARTS.length - 1] + SCENES[SCENES.length - 1].duration;
const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5, 2];

const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

interface Props {
  data: AppData;
  modelsReady: boolean;
  dark: boolean;
}

export default function Explainer({ data, modelsReady, dark }: Props) {
  const [lang, setLang] = useState<Lang>(() => (localStorage.getItem('ex-lang') as Lang) || (navigator.language?.startsWith('es') ? 'es' : 'en'));
  const examples = useMemo(() => {
    const gain = data.queries
      .filter((q) => q.text.length < 105 && q.relevant.length >= 2 && q.results['hybrid_convex+ce_mix'] && q.results['hybrid_convex'])
      .map((q) => ({ q, g: q.results['hybrid_convex+ce_mix']['ndcg@10'] - q.results['hybrid_convex']['ndcg@10'] + 0.3 * q.results['hybrid_convex+ce_mix']['ndcg@10'] }))
      .sort((a, b) => b.g - a.g);
    return gain.slice(0, 4).map((x) => x.q.text);
  }, [data]);
  const [input, setInput] = useState('');
  const [ex, setEx] = useState<ExplainData | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [portrait, setPortrait] = useState(false);
  const [host, setHost] = useState<HTMLDivElement | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const timeRef = useRef(0);
  timeRef.current = time;

  useEffect(() => localStorage.setItem('ex-lang', lang), [lang]);
  // dev-only hook used by the screenshot tests to jump to an exact frame
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    (window as unknown as Record<string, unknown>).__ex = { seek: setTime, play: setPlaying, starts: STARTS, ids: SCENES.map((s) => s.id), setLang };
  }, []);

  const run = useCallback(
    async (q: string) => {
      const query = q.trim();
      if (!query || !modelsReady) return;
      setBusy('…');
      setErr(null);
      setPlaying(false);
      try {
        const res = await prepareExplain(data, query, setBusy);
        setEx(res);
        setInput(query);
        setTime(0);
        setPlaying(true);
      } catch (e) {
        setErr(String((e as Error).message ?? e));
      } finally {
        setBusy(null);
      }
    },
    [data, modelsReady],
  );

  // first visit: run the top example as soon as the models are ready
  useEffect(() => {
    if (modelsReady && !ex && !busy && examples[0]) {
      setInput(examples[0]);
      run(examples[0]);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelsReady]);

  // animation clock
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const next = timeRef.current + dt * speed;
      if (next >= TOTAL) {
        setTime(TOTAL);
        setPlaying(false);
        return;
      }
      setTime(next);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed]);

  // layout: landscape stage on wide screens, portrait stage on phones
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setPortrait(e.contentRect.width < 700));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const idx = Math.max(0, STARTS.findLastIndex((s) => s <= time));
  const scene = SCENES[Math.min(idx, SCENES.length - 1)];
  const local = time - STARTS[idx];
  const beats = useMemo(() => (ex ? scene.beats(ex) : []), [ex, scene]);
  const beatIdx = Math.max(0, beats.findLastIndex((b) => b.at <= local));
  const beat = beats[beatIdx];
  const chapter = CHAPTERS[scene.chapter];

  const goto = useCallback((i: number) => {
    const j = Math.max(0, Math.min(SCENES.length - 1, i));
    setTime(STARTS[j] + 0.001);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === ' ') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'ArrowRight') goto(idx + 1);
      else if (e.key === 'ArrowLeft') goto(local > 1.5 ? idx : idx - 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [goto, idx, local]);

  const W = portrait ? 600 : 1200;
  const H = portrait ? 900 : 675;
  const Comp = scene.Component;

  return (
    <section className="explainer" ref={wrapRef}>
      <div className="ex-head">
        <span className="eyebrow">{lang === 'es' ? 'Recorrido animado · de la pregunta a la respuesta' : 'Animated walkthrough · from question to answer'}</span>
        <h2>{lang === 'es' ? 'Cómo funciona un sistema RAG, paso a paso, con tu pregunta' : 'How a RAG system works, step by step, on your question'}</h2>
        <form
          className="ex-query"
          onSubmit={(e) => {
            e.preventDefault();
            run(input);
          }}
        >
          <input value={input} onChange={(e) => setInput(e.target.value)} placeholder={lang === 'es' ? 'Escribe una afirmación científica (en inglés)…' : 'Type a scientific claim…'} aria-label="Query" />
          <button className="btn primary" disabled={!modelsReady || !!busy || !input.trim()}>
            {busy ? (lang === 'es' ? 'Calculando…' : 'Computing…') : lang === 'es' ? '▶ Explicar' : '▶ Explain'}
          </button>
        </form>
        <div className="examples">
          {examples.map((q) => (
            <button key={q} className="chip" onClick={() => run(q)} disabled={!modelsReady || !!busy}>
              {q}
            </button>
          ))}
        </div>
        {!modelsReady && <p className="small muted">{lang === 'es' ? 'Descargando los modelos (se guardan en caché)…' : 'Downloading the models (cached after the first visit)…'}</p>}
        {busy && <p className="small muted">{busy}</p>}
        {err && <p className="small" style={{ color: 'var(--down)' }}>{err}</p>}
      </div>

      <div className="ex-player">
        <div className="ex-titlebar">
          <span className="ex-chapter" style={{ color: chapter.color }}>
            {lang === 'es' ? 'Capítulo' : 'Chapter'} {scene.chapter + 1} · {chapter[lang]}
          </span>
          <span className="ex-scene-title">{scene.title[lang]}</span>
          <span className="ex-scene-count num">
            {idx + 1}/{SCENES.length}
          </span>
        </div>
        <div className="ex-stage" ref={setHost} style={{ aspectRatio: `${W} / ${H}` }} onClick={() => ex && setPlaying((p) => !p)}>
          {ex && host && (
            <CanvasHost.Provider value={host}>
              <svg viewBox={`0 0 ${W} ${H}`} className="ex-svg" role="img" aria-label={scene.title[lang]}>
                <Defs />
                <g key={`${scene.id}-${portrait}`} opacity={seg(local, 0, 0.35)}>
                  <Comp ex={ex} t={local} W={W} H={H} portrait={portrait} lang={lang} dark={dark} />
                </g>
              </svg>
            </CanvasHost.Provider>
          )}
          {!ex && <div className="ex-empty">{busy ?? (lang === 'es' ? 'Preparando…' : 'Preparing…')}</div>}
          {ex && !playing && time < TOTAL && (
            <div className="ex-paused" aria-hidden>
              ❚❚
            </div>
          )}
          {ex && !playing && time >= TOTAL && (
            <button
              className="ex-replay"
              onClick={(e) => {
                e.stopPropagation();
                setTime(0);
                setPlaying(true);
              }}
            >
              ↺ {lang === 'es' ? 'Ver de nuevo' : 'Replay'}
            </button>
          )}
        </div>
        <div className="ex-caption" aria-live="polite">
          {beat && (
            <p key={`${scene.id}-${beatIdx}-${lang}`} className="ex-beat">
              {beat[lang]}
            </p>
          )}
        </div>
        <div className="ex-timeline">
          {SCENES.map((s, i) => {
            const k = Math.max(0, Math.min(1, (time - STARTS[i]) / s.duration));
            return (
              <button
                key={s.id}
                className={`ex-seg${i === idx ? ' current' : ''}`}
                style={{ flexGrow: s.duration }}
                title={s.title[lang]}
                onClick={() => goto(i)}
                aria-label={s.title[lang]}
              >
                <span style={{ width: `${k * 100}%`, background: CHAPTERS[s.chapter].color }} />
              </button>
            );
          })}
        </div>
        <div className="ex-controls">
          <button className="icon-btn" onClick={() => goto(local > 1.5 ? idx : idx - 1)} aria-label="Previous scene" disabled={!ex}>
            ⏮
          </button>
          <button className="btn primary ex-play" onClick={() => (time >= TOTAL ? (setTime(0), setPlaying(true)) : setPlaying((p) => !p))} disabled={!ex}>
            {playing ? '❚❚' : '▶'}
          </button>
          <button className="icon-btn" onClick={() => goto(idx + 1)} aria-label="Next scene" disabled={!ex}>
            ⏭
          </button>
          <span className="num small muted">
            {mmss(time)} / {mmss(TOTAL)}
          </span>
          <span className="ex-spacer" />
          <label className="small muted">
            {lang === 'es' ? 'velocidad' : 'speed'}{' '}
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
              {SPEEDS.map((s) => (
                <option key={s} value={s}>
                  {s}×
                </option>
              ))}
            </select>
          </label>
          <div className="seg-toggle" role="group" aria-label="Language">
            {(['en', 'es'] as const).map((l) => (
              <button key={l} className={lang === l ? 'on' : ''} onClick={() => setLang(l)}>
                {l.toUpperCase()}
              </button>
            ))}
          </div>
          <button className="icon-btn" onClick={() => (document.fullscreenElement ? document.exitFullscreen() : wrapRef.current?.querySelector('.ex-player')?.requestFullscreen())} aria-label="Fullscreen">
            ⛶
          </button>
        </div>
      </div>

      <ol className="ex-chapters">
        {CHAPTERS.map((c, ci) => (
          <li key={ci}>
            <div className="ex-ch-name" style={{ color: c.color }}>
              {ci + 1}. {c[lang]}
            </div>
            {SCENES.map((s, i) =>
              s.chapter === ci ? (
                <button key={s.id} className={i === idx ? 'current' : ''} onClick={() => goto(i)} disabled={!ex}>
                  {s.title[lang]}
                  <span className="num muted">{mmss(STARTS[i])}</span>
                </button>
              ) : null,
            )}
          </li>
        ))}
      </ol>
      <p className="small muted ex-foot">
        {lang === 'es'
          ? 'Atajos: espacio = pausa · ← → = escena anterior / siguiente · clic en el escenario = pausa. Todos los números se calculan en directo para tu consulta.'
          : 'Shortcuts: space = pause · ← → = previous / next scene · click the stage to pause. Every number is computed live for your query.'}
      </p>
    </section>
  );
}
