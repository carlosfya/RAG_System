import { useEffect, useRef, useState } from 'react';
import type { AppData } from '../lib/data';
import type { AnswerPart } from '../lib/generate';
import { KEY_STORE, MODEL_STORE, cachedAnswer, saveAnswer, sourcesFor } from '../lib/answerCache';
import type { SearchRun } from '../lib/types';

const KEY = KEY_STORE;

const GEN_MODELS = [
  { id: 'claude-opus-5-5', label: 'Claude Opus 5.5' },
  { id: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5' },
  { id: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
];

/** Optional generation step. The visitor's key stays in sessionStorage and is sent only to the Claude API. */
export function Answer({ run, data }: { run: SearchRun; data: AppData }) {
  const [key, setKey] = useState(() => sessionStorage.getItem(KEY) ?? '');
  const [model, setModel] = useState(() => sessionStorage.getItem(MODEL_STORE) ?? GEN_MODELS[0].id);
  const [parts, setParts] = useState<AnswerPart[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const sources = sourcesFor(run, data);

  useEffect(() => {
    // Reuse an answer already generated for this exact question and sources (e.g. by the walkthrough).
    setParts(cachedAnswer(run.query, sourcesFor(run, data))?.parts ?? null);
    setError(null);
    abort.current?.abort();
  }, [run, data]);

  const go = async () => {
    sessionStorage.setItem(KEY, key);
    sessionStorage.setItem(MODEL_STORE, model);
    abort.current?.abort();
    abort.current = new AbortController();
    setBusy(true);
    setError(null);
    setParts([]);
    try {
      // The SDK is only downloaded when someone actually asks for an answer.
      const { generateAnswer } = await import('../lib/generate');
      const done = await generateAnswer(key, model, run.query, sources, setParts, abort.current.signal);
      saveAnswer(run.query, sources, { model, parts: done });
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="keyrow">
        <input
          type="password"
          placeholder="Anthropic API key (optional — stays in this browser tab)"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          autoComplete="off"
          aria-label="Anthropic API key"
        />
        <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
          {GEN_MODELS.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        <button className="btn" style={{ padding: '9px 18px' }} disabled={!key || busy} onClick={go}>
          {busy ? 'Generating…' : 'Generate answer'}
        </button>
      </div>
      <p className="notice">
        The top {sources.length} passages are sent as documents with citations enabled, so every claim in the answer
        links back to a retrieved passage. The key is kept in <code>sessionStorage</code> and only sent to
        api.anthropic.com. Retrieval above works without it.
      </p>
      {error && <p style={{ color: 'var(--down)' }}>Error: {error}</p>}
      {parts && (
        <div className="answer card" style={{ marginTop: 12 }}>
          {parts.length === 0 && <span className="muted">Waiting for the first tokens…</span>}
          {parts.map((p, i) => (
            <span key={i}>
              {p.text}
              {[...new Set(p.citations.map((c) => c.sourceIndex))].map((si) => (
                <span
                  key={si}
                  className="cite"
                  title={p.citations
                    .filter((c) => c.sourceIndex === si)
                    .map((c) => `“${c.citedText.trim()}” — ${sources[si]?.title}`)
                    .join('\n\n')}
                >
                  {si + 1}
                </span>
              ))}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
