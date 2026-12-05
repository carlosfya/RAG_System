// int8-quantised vector store with brute-force inner-product search.
export class Int8VectorStore {
  constructor(
    readonly data: Int8Array,
    readonly scales: Float32Array,
    readonly dim: number,
  ) {}

  get count() {
    return this.scales.length;
  }

  /** Cosine similarity (vectors are L2-normalised before quantisation) of q against every document. */
  scores(q: Float32Array): Float32Array {
    const out = new Float32Array(this.count);
    const { data, dim } = this;
    for (let i = 0; i < this.count; i++) {
      let s = 0;
      const off = i * dim;
      for (let j = 0; j < dim; j++) s += data[off + j] * q[j];
      out[i] = s * this.scales[i];
    }
    return out;
  }

  vector(i: number): Float32Array {
    const v = new Float32Array(this.dim);
    for (let j = 0; j < this.dim; j++) v[j] = this.data[i * this.dim + j] * this.scales[i];
    return v;
  }
}
