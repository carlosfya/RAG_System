"""Rank fusion strategies for hybrid (lexical + dense) retrieval. Mirrored in web/src/lib/fusion.ts."""
import numpy as np


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first (stable on ties: lower index wins)."""
    idx = np.argsort(-scores, kind="stable")
    return idx[:k]


def rrf(rankings: list[np.ndarray], k: int = 60, depth: int = 100) -> dict[int, float]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum 1 / (k + rank_i(d))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking[:depth]):
            fused[int(doc)] = fused.get(int(doc), 0.0) + 1.0 / (k + r + 1)
    return fused


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def convex(bm25: np.ndarray, dense: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * dense + (1 - alpha) * bm25, after min-max normalising each score vector."""
    return alpha * minmax(dense) + (1 - alpha) * minmax(bm25)


def ranking_from(scores: dict[int, float]) -> list[int]:
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
