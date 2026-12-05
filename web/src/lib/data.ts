import { BM25 } from './bm25';
import type { Corpus, EvalData, Manifest, MapData, TestQuery } from './types';
import { Int8VectorStore } from './vectors';

const base = `${import.meta.env.BASE_URL}data/`;

async function json<T>(name: string): Promise<T> {
  const r = await fetch(base + name);
  if (!r.ok) throw new Error(`Failed to load ${name}: ${r.status}`);
  return r.json() as Promise<T>;
}

async function bin(name: string): Promise<ArrayBuffer> {
  const r = await fetch(base + name);
  if (!r.ok) throw new Error(`Failed to load ${name}: ${r.status}`);
  return r.arrayBuffer();
}

export interface AppData {
  manifest: Manifest;
  corpus: Corpus;
  map: MapData;
  evalData: EvalData;
  queries: TestQuery[];
  store: Int8VectorStore;
  bm25: BM25;
  docText: (i: number) => string;
}

export async function loadData(onProgress?: (msg: string) => void): Promise<AppData> {
  onProgress?.('Downloading corpus, vectors and evaluation results…');
  const [manifest, corpus, map, evalData, queries, vecs, scales] = await Promise.all([
    json<Manifest>('manifest.json'),
    json<Corpus>('corpus.json'),
    json<MapData>('map.json'),
    json<EvalData>('eval.json'),
    json<TestQuery[]>('queries.json'),
    bin('bge_int8.bin'),
    bin('bge_scale.bin'),
  ]);
  const docText = (i: number) => (corpus.titles[i] ? `${corpus.titles[i]}. ${corpus.texts[i]}` : corpus.texts[i]);
  onProgress?.('Building the BM25 inverted index in your browser…');
  await new Promise((r) => setTimeout(r, 0));
  const bm25 = new BM25(
    corpus.ids.map((_, i) => docText(i)),
    manifest.bm25.k1,
    manifest.bm25.b,
  );
  const store = new Int8VectorStore(new Int8Array(vecs), new Float32Array(scales), manifest.dim);
  return { manifest, corpus, map, evalData, queries, store, bm25, docText };
}
