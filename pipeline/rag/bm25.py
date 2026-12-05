"""Okapi BM25 (Lucene-style IDF), mirrored in web/src/lib/bm25.ts."""
import math
from collections import Counter, defaultdict

import numpy as np

from .tokenizer import tokenize


class BM25:
    def __init__(self, docs: list[str], k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = np.zeros(self.n, dtype=np.float64)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            toks = tokenize(d)
            self.doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.avgdl = float(self.doc_len.mean())
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float64)
        for term in tokenize(query):  # repeated query terms count again, as in Lucene
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return s
