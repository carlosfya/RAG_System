// Gemini alternative for the optional "G" in RAG, over the plain REST API (no SDK, CORS-enabled).
// Gemini has no native citations for supplied documents, so the prompt numbers the sources and
// asks for inline [n] markers, which are parsed into the same AnswerPart shape the UI already renders.
import type { AnswerPart, Source } from './generate';

const API = 'https://generativelanguage.googleapis.com/v1beta';

const SYSTEM = `You answer questions about scientific claims using ONLY the numbered documents provided.
After each statement, cite the supporting documents as [1], [2] or [1, 3]. If the documents do not
contain the answer, say so plainly instead of guessing. Answer in 2–5 sentences, in the language of the question.`;

/** Models offered before the key is known: current IDs from Google's model docs (Dec 2026). */
export const GEMINI_DEFAULT_MODELS = [
  { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen' },
  { id: 'gemini-4-neon', label: 'Gemini 4 Neon' },
  { id: 'gemini-4-carbon', label: 'Gemini 4 Carbon' },
  { id: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash' },
  { id: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite' },
];

/** The models this key can actually call with generateContent, straight from the API. */
export async function listGeminiModels(apiKey: string, signal?: AbortSignal): Promise<{ id: string; label: string }[]> {
  const out: { id: string; label: string }[] = [];
  let page = '';
  do {
    const res = await fetch(`${API}/models?pageSize=1000${page ? `&pageToken=${page}` : ''}`, { headers: { 'x-goog-api-key': apiKey }, signal });
    if (!res.ok) throw new Error(await errorText(res));
    const j = (await res.json()) as { models?: { name: string; displayName?: string; supportedGenerationMethods?: string[] }[]; nextPageToken?: string };
    for (const m of j.models ?? []) {
      const id = m.name.replace(/^models\//, '');
      // Text chat models only: skip embedding, image, audio/TTS and live-only models.
      if (!m.supportedGenerationMethods?.includes('generateContent') || !/^gemini-/.test(id) || /embedding|image|tts|audio|live/i.test(id)) continue;
      out.push({ id, label: m.displayName || id });
    }
    page = j.nextPageToken ?? '';
  } while (page);
  return out;
}

async function errorText(res: Response): Promise<string> {
  try {
    const j = await res.json();
    return j?.error?.message ?? `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}

/** Splits "text [1, 3] more text [2]" into parts that end at each citation marker. */
export function parseCitations(text: string, sources: Source[]): AnswerPart[] {
  const parts: AnswerPart[] = [];
  const re = /\s*\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g;
  let last = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    const nums = m[1].split(/\s*,\s*/).flatMap((g) => {
      const [a, b = a] = g.split(/\s*[–-]\s*/).map(Number);
      return b >= a && b - a < 10 ? Array.from({ length: b - a + 1 }, (_, k) => a + k) : [a, b];
    });
    const idx = [...new Set(nums.map((n) => n - 1))].filter((i) => i >= 0 && i < sources.length);
    if (!idx.length) continue; // e.g. "[2020]": not a source, keep it as text
    parts.push({ text: text.slice(last, m.index), citations: idx.map((i) => ({ sourceIndex: i, citedText: '' })) });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last), citations: [] });
  return parts;
}

export async function generateAnswerGemini(
  apiKey: string,
  model: string,
  question: string,
  sources: Source[],
  onUpdate: (parts: AnswerPart[]) => void,
  signal?: AbortSignal,
): Promise<AnswerPart[]> {
  const docs = sources.map((s, i) => `[${i + 1}] ${s.title || `Document ${s.doc}`}\n${s.text}`).join('\n\n');
  const res = await fetch(`${API}/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-goog-api-key': apiKey },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: SYSTEM }] },
      contents: [{ role: 'user', parts: [{ text: `Documents:\n\n${docs}\n\nQuestion: ${question}` }] }],
    }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await errorText(res));

  // Server-sent events: each "data:" line is a partial GenerateContentResponse.
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = '';
  let text = '';
  let blocked = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const chunk = JSON.parse(line.slice(5)) as {
        candidates?: { content?: { parts?: { text?: string; thought?: boolean }[] }; finishReason?: string }[];
        promptFeedback?: { blockReason?: string };
        error?: { message: string };
      };
      if (chunk.error) throw new Error(chunk.error.message);
      if (chunk.promptFeedback?.blockReason) blocked = chunk.promptFeedback.blockReason;
      const cand = chunk.candidates?.[0];
      for (const p of cand?.content?.parts ?? []) if (p.text && !p.thought) text += p.text;
      if (cand?.finishReason === 'SAFETY') blocked = 'SAFETY';
      onUpdate(parseCitations(text, sources));
    }
  }
  if (blocked) text += `\n[The model declined to answer this request (${blocked}).]`;
  const parts = parseCitations(text, sources);
  onUpdate(parts);
  return parts;
}
