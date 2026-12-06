"""Build every artefact the web app needs, and evaluate all retrieval configurations.

    python build.py            # full run (cached steps are reused from .cache/)
    python build.py --fresh    # ignore the cache

Outputs go to ../web/public/data/.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from rag.bm25 import BM25
from rag.fusion import convex, minmax, ranking_from, rrf, top_k
from rag.metrics import (average_precision, first_relevant_rank, mrr_at_k, ndcg_at_k,
                         precision_at_k, recall_at_k)
from rag.tokenizer import STOPWORDS, tokenize

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT.parent / "web" / "public" / "data"

EMBEDDERS = {
    # key: (sentence-transformers id, browser id, query prefix, pooling). A browser id without "/" is
    # served from web/public/models/ (export_attention_model.py: bge-small that also returns attention).
    "bge": ("BAAI/bge-small-en-v1.5", "bge-small-en-v1.5-attn",
            "Represent this sentence for searching relevant passages: ", "cls"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "Xenova/all-MiniLM-L6-v2", "", "mean"),
}
RERANKER = ("cross-encoder/ms-marco-MiniLM-L-6-v2", "Xenova/ms-marco-MiniLM-L-6-v2")
DEPTH = 100          # first-stage candidates kept per query
RERANK_DEPTH = 20    # candidates scored by the cross-encoder (default in the playground too)
RERANK_SWEEP = (5, 10, 20, 30, 50)
RRF_K = 60
KS = [1, 3, 5, 10, 20, 50, 100]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cached(name: str, fn, fresh: bool):
    path = CACHE / f"{name}.npy"
    if path.exists() and not fresh:
        return np.load(path, allow_pickle=True)
    value = fn()
    CACHE.mkdir(exist_ok=True)
    np.save(path, value, allow_pickle=True)
    return value


def load_scifact():
    """Returns the corpus, the 300 test queries and a dev split (200 train queries) used only for tuning."""
    from datasets import load_dataset
    corpus = load_dataset("BeIR/scifact", "corpus")["corpus"]
    queries = load_dataset("BeIR/scifact", "queries")["queries"]
    qrels = load_dataset("BeIR/scifact-qrels")
    doc_ids = [str(x) for x in corpus["_id"]]
    titles, texts = list(corpus["title"]), list(corpus["text"])
    pos = {d: i for i, d in enumerate(doc_ids)}
    qtext = {str(q["_id"]): q["text"] for q in queries}

    def split(name: str) -> list[dict]:
        rel: dict[str, set[int]] = {}
        for row in qrels[name]:
            rel.setdefault(str(row["query-id"]), set()).add(pos[str(row["corpus-id"])])
        return [{"id": qid, "text": qtext[qid], "relevant": sorted(r)}
                for qid, r in sorted(rel.items(), key=lambda kv: int(kv[0]))]

    dev = split("train")[::4][:200]  # deterministic subsample of the train claims
    return doc_ids, titles, texts, split("test"), dev


def doc_string(title: str, text: str) -> str:
    return f"{title}. {text}" if title else text


def evaluate(rankings: list[list[int]], test: list[dict]) -> dict:
    agg: dict[str, float] = {}
    per_query = []
    for ranking, q in zip(rankings, test):
        rel = set(q["relevant"])
        m = {f"recall@{k}": recall_at_k(ranking, rel, k) for k in KS}
        m.update({f"precision@{k}": precision_at_k(ranking, rel, k) for k in (1, 5, 10)})
        m.update({"ndcg@10": ndcg_at_k(ranking, rel, 10), "mrr@10": mrr_at_k(ranking, rel, 10),
                  "map@100": average_precision(ranking, rel, 100)})
        for key, v in m.items():
            agg[key] = agg.get(key, 0.0) + v
        per_query.append({"ndcg@10": round(m["ndcg@10"], 4), "first": first_relevant_rank(ranking, rel)})
    n = len(rankings)
    curve = [float(np.mean([recall_at_k(r, set(q["relevant"]), k) for r, q in zip(rankings, test)]))
             for k in range(1, DEPTH + 1)]
    return {"metrics": {k: round(v / n, 4) for k, v in agg.items()},
            "recall_curve": [round(x, 4) for x in curve], "per_query": per_query}


def quantize_int8(emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-vector int8 quantisation: x ≈ q * scale, scale = max|x| / 127."""
    scale = np.abs(emb).max(axis=1) / 127.0
    q = np.clip(np.round(emb / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def cluster_labels(docs: list[str], labels: np.ndarray, n_terms: int = 4) -> list[list[str]]:
    """c-TF-IDF (BERTopic-style): term frequency per cluster, weighted by inverse cluster frequency."""
    k = int(labels.max()) + 1
    tf = [Counter() for _ in range(k)]
    for d, c in zip(docs, labels):
        tf[c].update(tokenize(d))
    df = Counter()
    for c in tf:
        df.update({t: 1 for t, n in c.items() if n >= 3})
    avg_words = np.mean([sum(c.values()) for c in tf])
    out = []
    for c in tf:
        total = sum(c.values())
        scored = {t: (n / total) * np.log(1 + avg_words / sum(tf_[t] for tf_ in tf))
                  for t, n in c.items() if n >= 3 and not t.isdigit() and df[t] <= k // 2}
        out.append([t for t, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:n_terms]])
    return out


class CEScores:
    """Cross-encoder scores for (query index, doc index) pairs, computed lazily and cached on disk."""

    def __init__(self, name: str, queries: list[str], docs: list[str], fresh: bool):
        self.path = CACHE / f"ce_{name}.npy"
        self.queries, self.docs = queries, docs
        self.model = None
        self.scores: dict[tuple[int, int], float] = {}
        if self.path.exists() and not fresh:
            self.scores = {(int(a), int(b)): float(c) for a, b, c in np.load(self.path)}

    def ensure(self, pairs: set[tuple[int, int]]) -> None:
        todo = sorted(pairs - self.scores.keys())
        if not todo:
            return
        from sentence_transformers import CrossEncoder
        log(f"cross-encoder over {len(todo)} new (query, doc) pairs")
        self.model = self.model or CrossEncoder(RERANKER[0], device="cpu", max_length=512)
        s = self.model.predict([(self.queries[q], self.docs[d]) for q, d in todo], batch_size=64,
                               show_progress_bar=True)
        self.scores.update({p: float(x) for p, x in zip(todo, s)})
        CACHE.mkdir(exist_ok=True)
        np.save(self.path, np.array([(a, b, c) for (a, b), c in self.scores.items()], dtype=np.float64))

    def __getitem__(self, pair: tuple[int, int]) -> float:
        return self.scores[pair]


def first_stage(kind: str, bm: np.ndarray, dense: np.ndarray, alpha: float = 0.5) -> tuple[list[int], dict[int, float]]:
    """Top-DEPTH ranking and its scores for one query."""
    if kind == "bm25":
        s = bm
    elif kind == "dense":
        s = dense
    elif kind == "convex":
        s = convex(bm, dense, alpha)
    elif kind == "rrf":
        fused = rrf([top_k(bm, DEPTH), top_k(dense, DEPTH)], k=RRF_K, depth=DEPTH)
        r = ranking_from(fused)[:DEPTH]
        return r, {d: fused[d] for d in r}
    else:
        raise ValueError(kind)
    r = list(map(int, top_k(s, DEPTH)))
    return r, {d: float(s[d]) for d in r}


def rerank(qi: int, ranking: list[int], scores: dict[int, float], ce: CEScores, depth: int, beta: float) -> list[int]:
    """Rescore the head of a ranking: beta * minmax(cross-encoder) + (1 - beta) * minmax(first stage).
    beta = 1 is plain cross-encoder reranking. Mirrored in web/src/lib/engine.ts."""
    head = ranking[:depth]
    c = minmax(np.array([ce[(qi, d)] for d in head]))
    a = minmax(np.array([scores[d] for d in head]))
    s = beta * c + (1 - beta) * a
    return [head[j] for j in np.argsort(-s, kind="stable")] + ranking[depth:]


def main(fresh: bool) -> None:
    from sentence_transformers import SentenceTransformer

    OUT.mkdir(parents=True, exist_ok=True)
    log("loading SciFact")
    doc_ids, titles, texts, test, dev = load_scifact()
    docs = [doc_string(t, x) for t, x in zip(titles, texts)]
    qs, dqs = [q["text"] for q in test], [q["text"] for q in dev]
    log(f"{len(docs)} docs, {len(test)} test queries, {len(dev)} dev queries (tuning only)")

    # ---------------------------------------------------------------- embeddings
    emb, qemb = {}, {}
    for key, (st_id, _, prefix, _) in EMBEDDERS.items():
        def enc_docs(st_id=st_id):
            m = SentenceTransformer(st_id, device="cpu")
            m.max_seq_length = 512
            return m.encode(docs, batch_size=32, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)

        def enc_q(texts_, st_id=st_id, prefix=prefix):
            m = SentenceTransformer(st_id, device="cpu")
            return m.encode([prefix + q for q in texts_], batch_size=64, normalize_embeddings=True).astype(np.float32)
        log(f"embeddings: {st_id}")
        emb[key] = cached(f"emb_{key}", enc_docs, fresh)
        qemb[key] = cached(f"qemb_{key}", lambda f=enc_q: f(qs), fresh)
    dev_qemb = cached("qemb_bge_dev", lambda: SentenceTransformer(EMBEDDERS["bge"][0], device="cpu").encode(
        [EMBEDDERS["bge"][2] + q for q in dqs], batch_size=64, normalize_embeddings=True).astype(np.float32), fresh)

    # ---------------------------------------------------------------- raw scores
    log("BM25 + dense scores")
    bm25 = BM25(docs)
    B = np.stack([bm25.scores(q) for q in qs])
    dB = np.stack([bm25.scores(q) for q in dqs])
    Dd = {k: qemb[k] @ emb[k].T for k in EMBEDDERS}
    dDd = dev_qemb @ emb["bge"].T
    q8, scale8 = quantize_int8(emb["bge"])
    D8 = qemb["bge"] @ (q8.astype(np.float32) * scale8[:, None]).T

    ce = CEScores("test", qs, docs, fresh)
    dce = CEScores("dev", dqs, docs, fresh)
    legacy = CACHE / "ce_scores.npy"  # scores from an earlier layout of this script: same (query, doc) pairs
    if legacy.exists() and not ce.scores:
        ce.scores = {(int(a), int(b)): float(c) for a, b, c in np.load(legacy, allow_pickle=True)}

    # ---------------------------------------------------------------- tuning on the dev split
    log("tuning alpha and beta on the dev split")
    alphas = [round(a, 2) for a in np.linspace(0, 1, 11)]
    betas = [round(b, 2) for b in np.linspace(0, 1, 11)]

    def sweep_alpha(Bm, Dm, qset):
        out = []
        for a in alphas:
            m = evaluate([first_stage("convex", Bm[i], Dm[i], a)[0] for i in range(len(qset))], qset)["metrics"]
            out.append({"alpha": a, "ndcg@10": m["ndcg@10"], "recall@10": m["recall@10"], "recall@100": m["recall@100"]})
        return out

    dev_alpha = sweep_alpha(dB, dDd, dev)
    best_alpha = max(dev_alpha, key=lambda x: x["ndcg@10"])["alpha"]
    dev_fs = [first_stage("convex", dB[i], dDd[i], best_alpha) for i in range(len(dev))]
    dce.ensure({(i, d) for i, (r, _) in enumerate(dev_fs) for d in r[:RERANK_DEPTH]})

    def sweep_beta(fs, cescores, qset):
        out = []
        for b in betas:
            m = evaluate([rerank(i, r, s, cescores, RERANK_DEPTH, b) for i, (r, s) in enumerate(fs)], qset)["metrics"]
            out.append({"beta": b, "ndcg@10": m["ndcg@10"], "mrr@10": m["mrr@10"]})
        return out

    dev_beta = sweep_beta(dev_fs, dce, dev)
    best_beta = max(dev_beta, key=lambda x: x["ndcg@10"])["beta"]
    log(f"dev-tuned alpha={best_alpha}, beta={best_beta}")

    # ---------------------------------------------------------------- test-set runs
    fs = {
        "bm25": [first_stage("bm25", B[i], Dd["bge"][i]) for i in range(len(qs))],
        "dense_minilm": [first_stage("dense", B[i], Dd["minilm"][i]) for i in range(len(qs))],
        "dense_bge": [first_stage("dense", B[i], Dd["bge"][i]) for i in range(len(qs))],
        "dense_bge_int8": [first_stage("dense", B[i], D8[i]) for i in range(len(qs))],
        "hybrid_rrf": [first_stage("rrf", B[i], Dd["bge"][i]) for i in range(len(qs))],
        "hybrid_convex": [first_stage("convex", B[i], Dd["bge"][i], best_alpha) for i in range(len(qs))],
    }
    ce.ensure({(i, d) for name in ("bm25", "dense_bge", "hybrid_rrf", "hybrid_convex")
               for i, (r, _) in enumerate(fs[name]) for d in r[:max(RERANK_SWEEP)]})
    rank = {k: [r for r, _ in v] for k, v in fs.items()}
    for name in ("bm25", "dense_bge", "hybrid_convex"):
        rank[f"{name}+ce"] = [rerank(i, r, s, ce, RERANK_DEPTH, 1.0) for i, (r, s) in enumerate(fs[name])]
    for name in ("dense_bge", "hybrid_rrf", "hybrid_convex"):
        rank[f"{name}+ce_mix"] = [rerank(i, r, s, ce, RERANK_DEPTH, best_beta) for i, (r, s) in enumerate(fs[name])]

    test_alpha = sweep_alpha(B, Dd["bge"], test)
    test_beta = sweep_beta(fs["hybrid_convex"], ce, test)
    depth_sweep = []
    for depth in RERANK_SWEEP:
        row = {"depth": depth}
        for tag, beta in (("ce", 1.0), ("mix", best_beta)):
            m = evaluate([rerank(i, r, s, ce, depth, beta) for i, (r, s) in enumerate(fs["hybrid_convex"])], test)["metrics"]
            row[f"{tag}_ndcg@10"], row[f"{tag}_mrr@10"] = m["ndcg@10"], m["mrr@10"]
        depth_sweep.append(row)

    # ---------------------------------------------------------------- evaluation
    log("evaluating")
    labels = {
        "bm25": "BM25",
        "dense_minilm": "Dense · MiniLM-L6",
        "dense_bge": "Dense · bge-small",
        "dense_bge_int8": "Dense · bge-small int8",
        "hybrid_rrf": "Hybrid · RRF",
        "hybrid_convex": f"Hybrid · convex α={best_alpha}",
        "bm25+ce": "BM25 → cross-encoder",
        "dense_bge+ce": "Dense → cross-encoder",
        "hybrid_convex+ce": "Hybrid → cross-encoder",
        "dense_bge+ce_mix": f"Dense → CE blend β={best_beta}",
        "hybrid_rrf+ce_mix": f"Hybrid RRF → CE blend β={best_beta}",
        "hybrid_convex+ce_mix": f"Hybrid convex → CE blend β={best_beta}",
    }
    results = {name: evaluate(rank[name], test) for name in labels}
    configs = [{"id": n, "label": labels[n], "metrics": results[n]["metrics"],
                "recall_curve": results[n]["recall_curve"]} for n in labels]
    per_query = [{"id": q["id"], "text": q["text"], "relevant": q["relevant"],
                  "results": {n: results[n]["per_query"][i] for n in labels}} for i, q in enumerate(test)]
    eval_out = {
        "dataset": {"name": "BEIR SciFact", "docs": len(docs), "queries": len(test), "dev_queries": len(dev),
                    "qrels": sum(len(q["relevant"]) for q in test)},
        "settings": {"first_stage_depth": DEPTH, "rerank_depth": RERANK_DEPTH, "rrf_k": RRF_K,
                     "bm25": {"k1": bm25.k1, "b": bm25.b}, "best_alpha": best_alpha, "best_beta": best_beta,
                     "embedders": {k: v[0] for k, v in EMBEDDERS.items()}, "reranker": RERANKER[0]},
        "configs": configs,
        "alpha_sweep": {"dev": dev_alpha, "test": test_alpha},
        "beta_sweep": {"dev": dev_beta, "test": test_beta},
        "rerank_depth_sweep": depth_sweep,
        "quantization": {"fp32_bytes": int(emb["bge"].nbytes), "int8_bytes": int(q8.nbytes + scale8.nbytes),
                         "fp32": results["dense_bge"]["metrics"], "int8": results["dense_bge_int8"]["metrics"]},
    }
    (OUT / "eval.json").write_text(json.dumps(eval_out, separators=(",", ":")))
    (OUT / "queries.json").write_text(json.dumps(per_query, separators=(",", ":")))

    # ---------------------------------------------------------------- map
    def project():
        import umap
        log("UMAP projection")
        return umap.UMAP(n_neighbors=15, min_dist=0.08, metric="cosine", random_state=42).fit_transform(emb["bge"])
    xy = cached("umap_bge", project, fresh)
    from pca3d import export_pca
    export_pca(emb["bge"], OUT / "pca.json")
    from sklearn.cluster import KMeans
    k = 16
    cl = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb["bge"])
    terms = cluster_labels(docs, cl)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    clusters = [{"id": c, "terms": terms[c], "size": int((cl == c).sum()),
                 "x": round(float(np.median(xy[cl == c, 0])), 4), "y": round(float(np.median(xy[cl == c, 1])), 4)}
                for c in range(k)]
    (OUT / "map.json").write_text(json.dumps({
        "x": [round(float(v), 4) for v in xy[:, 0]], "y": [round(float(v), 4) for v in xy[:, 1]],
        "cluster": cl.tolist(), "clusters": clusters}, separators=(",", ":")))

    # ---------------------------------------------------------------- corpus + vectors
    (OUT / "corpus.json").write_text(json.dumps({"ids": doc_ids, "titles": titles, "texts": texts},
                                                separators=(",", ":"), ensure_ascii=False))
    q8.tofile(OUT / "bge_int8.bin")
    scale8.tofile(OUT / "bge_scale.bin")
    (OUT / "manifest.json").write_text(json.dumps({
        "dim": int(emb["bge"].shape[1]), "count": len(docs),
        "embedder": {"python": EMBEDDERS["bge"][0], "browser": EMBEDDERS["bge"][1],
                     "query_prefix": EMBEDDERS["bge"][2], "pooling": EMBEDDERS["bge"][3]},
        "reranker": {"python": RERANKER[0], "browser": RERANKER[1]},
        "bm25": {"k1": bm25.k1, "b": bm25.b}, "rrf_k": RRF_K, "best_alpha": best_alpha, "best_beta": best_beta,
        "rerank_depth": RERANK_DEPTH, "doc_format": "{title}. {text}", "stopwords": STOPWORDS,
    }, indent=1))

    # ---------------------------------------------------------------- parity fixtures for the JS tests
    sample = list(range(0, len(test), 12))
    fixtures = ROOT.parent / "web" / "src" / "lib" / "__fixtures__"
    fixtures.mkdir(parents=True, exist_ok=True)
    (fixtures / "parity.json").write_text(json.dumps({
        "tokenizer": [{"text": t, "tokens": tokenize(t)} for t in
                      ["The p53 gene IS a Tumour-suppressor!", "IL-6 & TNF-α levels (n=17) rose 2.5x",
                       *[qs[i] for i in sample[:5]]]],
        "bm25": [{"query": qs[i], "top": rank["bm25"][i][:10],
                  "scores": [round(float(B[i][d]), 5) for d in rank["bm25"][i][:10]]} for i in sample],
        "rrf": [{"bm25": rank["bm25"][i], "dense": rank["dense_bge"][i], "fused": rank["hybrid_rrf"][i][:20]}
                for i in sample[:5]],
        "blend": [{"head": fs["hybrid_convex"][i][0][:RERANK_DEPTH],
                   "first": [fs["hybrid_convex"][i][1][d] for d in fs["hybrid_convex"][i][0][:RERANK_DEPTH]],
                   "ce": [ce[(i, d)] for d in fs["hybrid_convex"][i][0][:RERANK_DEPTH]],
                   "beta": best_beta, "expected": rank["hybrid_convex+ce_mix"][i][:RERANK_DEPTH]} for i in sample[:5]],
    }, separators=(",", ":")))

    from readme_table import main as write_readme_table
    write_readme_table()
    log("done")
    for c in configs:
        m = c["metrics"]
        print(f"  {c['label']:<34} nDCG@10={m['ndcg@10']:.3f}  R@10={m['recall@10']:.3f}  "
              f"R@100={m['recall@100']:.3f}  MRR@10={m['mrr@10']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    main(ap.parse_args().fresh)
