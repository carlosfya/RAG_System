// Shares real generated answers between the Playground and the walkthrough. Nothing here leaves the
// browser tab: the key and the answers live in sessionStorage, and only generate.ts / generateGemini.ts call an API.
import type { AppData } from './data';
import type { AnswerPart, Source } from './generate';
import type { SearchRun } from './types';

export type Provider = 'anthropic' | 'gemini';
export const PROVIDERS: Record<Provider, { name: string; keyStore: string; defaultModel: string; keyHint: string }> = {
  anthropic: { name: 'Claude', keyStore: 'rag-demo-anthropic-key', defaultModel: 'claude-opus-5-5', keyHint: 'Anthropic API key' },
  gemini: { name: 'Gemini', keyStore: 'rag-demo-gemini-key', defaultModel: 'gemini-4-hydrogen', keyHint: 'Gemini API key (Google AI Studio)' },
};
export const PROVIDER_STORE = 'rag-demo-provider';
export const modelStore = (p: Provider) => `rag-demo-model:${p}`;

export function currentProvider(): Provider {
  return sessionStorage.getItem(PROVIDER_STORE) === 'gemini' ? 'gemini' : 'anthropic';
}

export interface StoredAnswer {
  provider: Provider;
  model: string;
  parts: AnswerPart[];
}

export function sourcesFor(run: SearchRun, data: AppData): Source[] {
  return run.final.slice(0, 5).map((f) => ({ doc: f.doc, title: data.corpus.titles[f.doc], text: data.corpus.texts[f.doc] }));
}

// The same question with the same 5 sources gives the same prompt, so its answer can be reused.
const slot = (query: string, sources: Source[], p: Provider) => `rag-demo-answer:${p}:${query.trim().toLowerCase()}|${sources.map((s) => s.doc).join(',')}`;

export function cachedAnswer(query: string, sources: Source[], provider: Provider = currentProvider()): StoredAnswer | null {
  try {
    const raw = sessionStorage.getItem(slot(query, sources, provider));
    return raw ? (JSON.parse(raw) as StoredAnswer) : null;
  } catch {
    return null;
  }
}

export function saveAnswer(query: string, sources: Source[], answer: StoredAnswer) {
  try {
    sessionStorage.setItem(slot(query, sources, answer.provider), JSON.stringify(answer));
  } catch {
    /* storage full or disabled: the answer just is not reused */
  }
}

/** A cached answer, or a fresh one from the chosen provider if the visitor saved its key in this tab; else null. */
export async function answerFor(run: SearchRun, data: AppData): Promise<StoredAnswer | null> {
  const sources = sourcesFor(run, data);
  const hit = cachedAnswer(run.query, sources);
  if (hit) return hit;
  const provider = currentProvider();
  const key = sessionStorage.getItem(PROVIDERS[provider].keyStore);
  if (!key) return null;
  const model = sessionStorage.getItem(modelStore(provider)) ?? PROVIDERS[provider].defaultModel;
  const parts =
    provider === 'gemini'
      ? await (await import('./generateGemini')).generateAnswerGemini(key, model, run.query, sources, () => {})
      : await (await import('./generate')).generateAnswer(key, model, run.query, sources, () => {});
  const answer = { provider, model, parts };
  saveAnswer(run.query, sources, answer);
  return answer;
}
