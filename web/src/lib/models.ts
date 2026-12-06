// Promise-based client for the model worker.
type Listener = (msg: any) => void; // eslint-disable-line @typescript-eslint/no-explicit-any

const worker = new Worker(new URL('../workers/models.worker.ts', import.meta.url), { type: 'module' });
const listeners = new Map<number, Listener>();
let nextId = 1;
worker.onmessage = (e) => listeners.get(e.data.id)?.(e.data);

function call<T>(msg: Record<string, unknown>, onEvent?: Listener): Promise<T> {
  const id = nextId++;
  return new Promise<T>((resolve, reject) => {
    listeners.set(id, (m) => {
      if (m.type === 'done') {
        listeners.delete(id);
        resolve(m as T);
      } else if (m.type === 'error') {
        listeners.delete(id);
        reject(new Error(m.error));
      } else onEvent?.(m);
    });
    worker.postMessage({ ...msg, id });
  });
}

export interface LoadProgress {
  model: string;
  file?: string;
  loaded: number;
  total: number;
}

export const models = {
  load: (embedder: string, reranker: string, onProgress?: (p: LoadProgress) => void) =>
    call<void>({ type: 'load', embedder, reranker }, onProgress),
  embed: (text: string, pooling: 'cls' | 'mean') =>
    call<{ vector: Float32Array; ms: number }>({ type: 'embed', text, pooling }),
  rerank: (query: string, docs: string[], onProgress?: (done: number, total: number) => void) =>
    call<{ scores: number[]; ms: number }>({ type: 'rerank', query, docs }, (m) => onProgress?.(m.done, m.total)),
  attention: (text: string) => call<{ layers: number; seq: number; data: Float32Array }>({ type: 'attention', text }),
  tokenize: (model: 'embedder' | 'reranker', text: string, pair?: string) =>
    call<{ ids: number[]; tokens: string[] }>({ type: 'tokenize', model, text, pair }),
};
