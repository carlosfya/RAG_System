"""Standard IR metrics with binary relevance (SciFact qrels are all score=1)."""
import math


def recall_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranking[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranking[:k]) & relevant) / k


def mrr_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    for i, d in enumerate(ranking[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranking[:k]) if d in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


def average_precision(ranking: list[int], relevant: set[int], k: int = 100) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranking[:k]):
        if d in relevant:
            hits += 1
            total += hits / (i + 1)
    return total / len(relevant) if relevant else 0.0


def first_relevant_rank(ranking: list[int], relevant: set[int]) -> int | None:
    for i, d in enumerate(ranking):
        if d in relevant:
            return i + 1
    return None
