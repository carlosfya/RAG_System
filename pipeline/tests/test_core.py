import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.bm25 import BM25  # noqa: E402
from rag.fusion import convex, ranking_from, rrf  # noqa: E402
from rag.metrics import average_precision, mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from rag.tokenizer import tokenize  # noqa: E402


def test_tokenizer_lowercases_and_drops_stopwords():
    assert tokenize("The p53 gene IS a Tumour-suppressor!") == ["p53", "gene", "tumour", "suppressor"]


def test_metrics_hand_computed():
    ranking, rel = [5, 1, 7, 2], {1, 2}
    assert recall_at_k(ranking, rel, 2) == 0.5
    assert mrr_at_k(ranking, rel, 10) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(ranking, rel, 10), expected)
    assert math.isclose(average_precision(ranking, rel), (1 / 2 + 2 / 4) / 2)


def test_bm25_prefers_matching_doc():
    bm = BM25(["cats purr loudly", "dogs bark", "cats and dogs"])
    s = bm.scores("cats purr")
    assert int(np.argmax(s)) == 0 and s[1] == 0


def test_rrf_and_convex():
    fused = rrf([np.array([0, 1, 2]), np.array([2, 0, 1])], k=60)
    assert ranking_from(fused)[0] == 0
    c = convex(np.array([0.0, 10.0]), np.array([1.0, 0.0]), alpha=1.0)
    assert list(c) == [1.0, 0.0]
