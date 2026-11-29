import numpy as np

from hem.evaluation.metrics import query_metrics
from hem.retrieval.fusion import cascade, ranks, rrf
from hem.retrieval.retrievers import tokenize


def test_query_metrics_basic():
    scores = np.array([0.9, 0.1, 0.5, 0.3])
    gold = np.array([False, False, True, False])  # gold ranked 2nd
    m = query_metrics(scores, gold)
    assert m["MRR"] == 0.5 and m["Hit@1"] == 0.0 and m["Hit@5"] == 1.0
    assert np.isclose(m["nDCG@10"], 1 / np.log2(3))


def test_query_metrics_multiple_gold():
    scores = np.array([3.0, 2.0, 1.0, 0.0])
    gold = np.array([True, False, False, True])  # ranks 1 and 4
    m = query_metrics(scores, gold, ks=(1, 5))
    assert m["R@1"] == 0.5 and m["R@5"] == 1.0 and m["MRR"] == 1.0


def test_ties_use_tiebreak():
    scores = np.zeros(4)
    tb = np.array([3, 2, 1, 0])  # last item wins ties
    assert ranks(scores, tb)[3] == 0


def test_cascade_respects_primary_levels():
    primary = np.array([2.0, 3.0, 2.0])
    secondary = [np.array([100.0, 0.0, 50.0])]
    order = np.argsort(-cascade(primary, secondary))
    assert order[0] == 1  # higher primary level always first
    assert list(order[1:]) == [0, 2]  # secondary only reorders within a level


def test_rrf_monotone():
    a = np.array([3.0, 2.0, 1.0])
    assert np.argmax(rrf([a, a])) == 0


def test_tokenize_camel():
    assert {"creditcard", "credit", "card"} <= set(tokenize("CreditCard"))
