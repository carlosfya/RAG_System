// Shares real generated answers between the Playground and the walkthrough. Nothing here leaves the
// browser tab: the key and the answers live in sessionStorage, and only generate.ts calls the API.
import type { AppData } from './data';
import type { AnswerPart, Source } from './generate';
import type { SearchRun } from './types';

export const KEY_STORE = 'rag-demo-anthropic-key';
export const MODEL_STORE = 'rag-demo-model';
export const DEFAULT_MODEL = 'claude-opus-5-5';

export interface StoredAnswer {
  model: string;
  parts: AnswerPart[];
}

export function sourcesFor(run: SearchRun, data: AppData): Source[] {
  return run.final.slice(0, 5).map((f) => ({ doc: f.doc, title: data.corpus.titles[f.doc], text: data.corpus.texts[f.doc] }));
}

// The same question with the same 5 sources gives the same prompt, so its answer can be reused.
const slot = (query: string, sources: Source[]) => `rag-demo-answer:${query.trim().toLowerCase()}|${sources.map((s) => s.doc).join(',')}`;

export function cachedAnswer(query: string, sources: Source[]): StoredAnswer | null {
  try {
    const raw = sessionStorage.getItem(slot(query, sources));
    return raw ? (JSON.parse(raw) as StoredAnswer) : null;
  } catch {
    return null;
  }
}

export function saveAnswer(query: string, sources: Source[], answer: StoredAnswer) {
  try {
    sessionStorage.setItem(slot(query, sources), JSON.stringify(answer));
  } catch {
    /* storage full or disabled: the answer just is not reused */
  }
}

/** A cached answer, or a fresh one if the visitor has saved an API key in this tab; otherwise null. */
export async function answerFor(run: SearchRun, data: AppData): Promise<StoredAnswer | null> {
  const sources = sourcesFor(run, data);
  const hit = cachedAnswer(run.query, sources);
  if (hit) return hit;
  const key = sessionStorage.getItem(KEY_STORE);
  if (!key) return null;
  const model = sessionStorage.getItem(MODEL_STORE) ?? DEFAULT_MODEL;
  const { generateAnswer } = await import('./generate');
  const parts = await generateAnswer(key, model, run.query, sources, () => {});
  const answer = { model, parts };
  saveAnswer(run.query, sources, answer);
  return answer;
}
