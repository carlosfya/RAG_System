import { useEffect, useRef, useState } from 'react';
import { PROVIDERS, PROVIDER_STORE, cachedAnswer, currentProvider, modelStore, saveAnswer, sourcesFor, type Provider } from '../lib/answerCache';
import type { AppData } from '../lib/data';
import type { AnswerPart } from '../lib/generate';
import { GEMINI_DEFAULT_MODELS } from '../lib/generateGemini';
import type { SearchRun } from '../lib/types';

type ModelOpt = { id: string; label: string };

const CLAUDE_MODELS: ModelOpt[] = [
  { id: 'claude-opus-5-5', label: 'Claude Opus 5.5' },
  { id: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5' },
  { id: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
];

/**
 * Optional generation step, with Claude or Gemini. The visitor's key stays in sessionStorage and is
 * sent only to that provider's API (api.anthropic.com or generativelanguage.googleapis.com).
 */
export function Answer({ run, data }: { run: SearchRun; data: AppData }) {
  const [provider, setProvider] = useState<Provider>(currentProvider);
  const [key, setKey] = useState(() => sessionStorage.getItem(PROVIDERS[currentProvider()].keyStore) ?? '');
  const [models, setModels] = useState<ModelOpt[]>(() => (currentProvider() === 'gemini' ? GEMINI_DEFAULT_MODELS : CLAUDE_MODELS));
  const [liveList, setLiveList] = useState(false); // the Gemini list came from the API for this key
  const [model, setModel] = useState(() => sessionStorage.getItem(modelStore(currentProvider())) ?? PROVIDERS[currentProvider()].defaultModel);
  const [parts, setParts] = useState<AnswerPart[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const sources = sourcesFor(run, data);

  useEffect(() => {
    // Reuse an answer already generated for this exact question, sources and provider (e.g. by the walkthrough).
    setParts(cachedAnswer(run.query, sourcesFor(run, data), provider)?.parts ?? null);
    setError(null);
    abort.current?.abort();
  }, [run, data, provider]);

  // Gemini: once a key is typed, replace the default list with the models this key can really call.
  useEffect(() => {
    setLiveList(false);
    if (provider !== 'gemini' || key.trim().length < 30) return;
    const ctl = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const { listGeminiModels } = await import('../lib/generateGemini');
        const live = await listGeminiModels(key.trim(), ctl.signal);
        if (!live.length) return;
        // Put the recommended defaults first (when available), then everything else the key can use.
        const known = GEMINI_DEFAULT_MODELS.filter((d) => live.some((m) => m.id === d.id));
        const rest = live.filter((m) => !known.some((d) => d.id === m.id)).sort((a, b) => b.id.localeCompare(a.id));
        setModels([...known, ...rest]);
        setLiveList(true);
        setModel((cur) => (live.some((m) => m.id === cur) ? cur : (known[0] ?? live[0]).id));
      } catch {
        /* invalid key or offline: keep the documented list; generate will show the real error */
      }
    }, 500);
    return () => {
      clearTimeout(timer);
      ctl.abort();
    };
  }, [provider, key]);

  const switchProvider = (p: Provider) => {
    if (p === provider) return;
    abort.current?.abort();
    sessionStorage.setItem(PROVIDER_STORE, p);
    setProvider(p);
    setKey(sessionStorage.getItem(PROVIDERS[p].keyStore) ?? '');
    setModels(p === 'gemini' ? GEMINI_DEFAULT_MODELS : CLAUDE_MODELS);
    setModel(sessionStorage.getItem(modelStore(p)) ?? PROVIDERS[p].defaultModel);
  };

  const go = async () => {
    sessionStorage.setItem(PROVIDER_STORE, provider);
    sessionStorage.setItem(PROVIDERS[provider].keyStore, key.trim());
    sessionStorage.setItem(modelStore(provider), model);
    abort.current?.abort();
    abort.current = new AbortController();
    setBusy(true);
    setError(null);
    setParts([]);
    try {
      // Provider code is only downloaded when someone actually asks for an answer.
      const done =
        provider === 'gemini'
          ? await (await import('../lib/generateGemini')).generateAnswerGemini(key.trim(), model, run.query, sources, setParts, abort.current.signal)
          : await (await import('../lib/generate')).generateAnswer(key.trim(), model, run.query, sources, setParts, abort.current.signal);
      saveAnswer(run.query, sources, { provider, model, parts: done });
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="keyrow">
        <div className="seg-toggle" role="group" aria-label="Provider">
          {(Object.keys(PROVIDERS) as Provider[]).map((p) => (
            <button key={p} type="button" className={p === provider ? 'on' : ''} onClick={() => switchProvider(p)} disabled={busy}>
              {PROVIDERS[p].name}
            </button>
          ))}
        </div>
        <input
          type="password"
          placeholder={`${PROVIDERS[provider].keyHint} (optional — stays in this browser tab)`}
          value={key}
          onChange={(e) => setKey(e.target.value)}
          autoComplete="off"
          aria-label={PROVIDERS[provider].keyHint}
        />
        <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        <button className="btn" style={{ padding: '9px 18px' }} disabled={!key.trim() || busy} onClick={go}>
          {busy ? 'Generating…' : 'Generate answer'}
        </button>
      </div>
      <p className="notice">
        {provider === 'anthropic' ? (
          <>
            The top {sources.length} passages are sent as documents with citations enabled, so every claim in the answer links
            back to a retrieved passage. The key is kept in <code>sessionStorage</code> and only sent to api.anthropic.com.
          </>
        ) : (
          <>
            The top {sources.length} passages are sent as numbered documents and Gemini is asked to cite them as [n] (Gemini has no
            native document citations, so the numbers come from the prompt). {liveList ? 'The model list comes from your key.' : 'Enter a key to list every model it can use.'} The
            key is kept in <code>sessionStorage</code> and only sent to generativelanguage.googleapis.com.
          </>
        )}{' '}
        Retrieval above works without it.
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
                  title={
                    p.citations
                      .filter((c) => c.sourceIndex === si && c.citedText.trim())
                      .map((c) => `“${c.citedText.trim()}” — ${sources[si]?.title}`)
                      .join('\n\n') || sources[si]?.title
                  }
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
