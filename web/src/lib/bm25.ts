// Okapi BM25 with Lucene-style IDF. Mirror of pipeline/rag/bm25.py.
import { tokenize } from './tokenizer';

export interface TermContribution {
  term: string;
  idf: number;
  df: number;
}

export interface DocExplanation {
  doc: number;
  dl: number;
  avgdl: number;
  norm: number; // k1 · (1 − b + b · dl / avgdl)
  terms: { term: string; tf: number; idf: number; df: number; score: number }[];
  total: number;
}

function binarySearch(a: Int32Array, v: number): number {
  let lo = 0;
  let hi = a.length - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1;
    if (a[m] === v) return m;
    if (a[m] < v) lo = m + 1;
    else hi = m - 1;
  }
  return -1;
}

export class BM25 {
  readonly n: number;
  readonly avgdl: number;
  readonly docLen: Float64Array;
  private postingsMap = new Map<string, { docs: Int32Array; tfs: Int32Array }>();
  readonly idf = new Map<string, number>();

  constructor(docs: string[], readonly k1 = 0.9, readonly b = 0.4) {
    this.n = docs.length;
    this.docLen = new Float64Array(this.n);
    const tmp = new Map<string, number[]>();
    docs.forEach((d, i) => {
      const toks = tokenize(d);
      this.docLen[i] = toks.length;
      const tf = new Map<string, number>();
      for (const t of toks) tf.set(t, (tf.get(t) ?? 0) + 1);
      for (const [t, c] of tf) {
        let arr = tmp.get(t);
        if (!arr) tmp.set(t, (arr = []));
        arr.push(i, c);
      }
    });
    let total = 0;
    for (const l of this.docLen) total += l;
    this.avgdl = total / this.n;
    for (const [t, arr] of tmp) {
      const docsArr = new Int32Array(arr.length / 2);
      const tfs = new Int32Array(arr.length / 2);
      for (let j = 0; j < arr.length; j += 2) {
        docsArr[j / 2] = arr[j];
        tfs[j / 2] = arr[j + 1];
      }
      this.postingsMap.set(t, { docs: docsArr, tfs });
      const df = docsArr.length;
      this.idf.set(t, Math.log(1 + (this.n - df + 0.5) / (df + 0.5)));
    }
  }

  /** Per-term statistics for a query (for the "how BM25 sees your query" panel). */
  explain(query: string): TermContribution[] {
    return tokenize(query).map((term) => ({
      term,
      idf: this.idf.get(term) ?? 0,
      df: this.postingsMap.get(term)?.docs.length ?? 0,
    }));
  }

  /** Documents that contain a term (the term's postings list). */
  postings(term: string): Int32Array {
    return this.postingsMap.get(term)?.docs ?? new Int32Array(0);
  }

  /** Full BM25 breakdown of one (query, document) pair: every factor of the formula, per term. */
  explainDoc(query: string, doc: number): DocExplanation {
    const dl = this.docLen[doc];
    const norm = this.k1 * (1 - this.b + (this.b * dl) / this.avgdl);
    const terms = tokenize(query).map((term) => {
      const p = this.postingsMap.get(term);
      let tf = 0;
      if (p) {
        const j = binarySearch(p.docs, doc);
        if (j >= 0) tf = p.tfs[j];
      }
      const idf = this.idf.get(term) ?? 0;
      return { term, tf, idf, df: p?.docs.length ?? 0, score: tf ? (idf * tf * (this.k1 + 1)) / (tf + norm) : 0 };
    });
    return { doc, dl, avgdl: this.avgdl, norm, terms, total: terms.reduce((a, t) => a + t.score, 0) };
  }

  scores(query: string): Float64Array {
    const s = new Float64Array(this.n);
    for (const term of tokenize(query)) {
      const p = this.postingsMap.get(term);
      if (!p) continue;
      const idf = this.idf.get(term)!;
      for (let j = 0; j < p.docs.length; j++) {
        const i = p.docs[j];
        const tf = p.tfs[j];
        const norm = this.k1 * (1 - this.b + (this.b * this.docLen[i]) / this.avgdl);
        s[i] += (idf * tf * (this.k1 + 1)) / (tf + norm);
      }
    }
    return s;
  }
}
