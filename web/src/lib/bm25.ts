// Okapi BM25 with Lucene-style IDF. Mirror of pipeline/rag/bm25.py.
import { tokenize } from './tokenizer';

export interface TermContribution {
  term: string;
  idf: number;
  df: number;
}

export class BM25 {
  readonly n: number;
  readonly avgdl: number;
  private docLen: Float64Array;
  private postings = new Map<string, { docs: Int32Array; tfs: Int32Array }>();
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
      this.postings.set(t, { docs: docsArr, tfs });
      const df = docsArr.length;
      this.idf.set(t, Math.log(1 + (this.n - df + 0.5) / (df + 0.5)));
    }
  }

  /** Per-term statistics for a query (for the "how BM25 sees your query" panel). */
  explain(query: string): TermContribution[] {
    return tokenize(query).map((term) => ({
      term,
      idf: this.idf.get(term) ?? 0,
      df: this.postings.get(term)?.docs.length ?? 0,
    }));
  }

  scores(query: string): Float64Array {
    const s = new Float64Array(this.n);
    for (const term of tokenize(query)) {
      const p = this.postings.get(term);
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
