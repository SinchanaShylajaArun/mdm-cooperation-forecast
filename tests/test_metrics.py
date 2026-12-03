import numpy as np
import pandas as pd
import pytest

from cooplink.metrics import average_precision, metrics_by_origin, mrr, precision_at_k, roc_auc


def test_perfect_and_reversed_ranking():
    y = np.array([1, 1, 0, 0])
    assert average_precision(y, np.array([4, 3, 2, 1])) == 1.0
    assert roc_auc(y, np.array([4, 3, 2, 1])) == 1.0
    assert roc_auc(y, np.array([1, 2, 3, 4])) == 0.0


def test_single_class_window_gives_nan():
    assert np.isnan(average_precision(np.array([1, 1]), np.array([0.2, 0.3])))
    assert np.isnan(roc_auc(np.array([0, 0]), np.array([0.2, 0.3])))


def test_precision_at_k_by_hand_and_with_ties():
    y = np.array([1, 0, 1, 0, 0])
    assert precision_at_k(y, np.array([5, 4, 3, 2, 1]), 2) == 0.5
    # all scores tied: expected precision equals the base rate for any k
    assert precision_at_k(y, np.zeros(5), 2) == pytest.approx(2 / 5)
    # one clear winner (positive), then 4 tied for the 2nd slot holding 1 positive in 4
    assert precision_at_k(y, np.array([1, 0, 0, 0, 0]), 2) == pytest.approx((1 + 1 * 0.25) / 2)
    with pytest.raises(ValueError):
        precision_at_k(y, np.zeros(5), 6)


def test_mrr_by_hand():
    # Countries A, B, C. Positive pair A-B. Scores: A-B 0.9, A-C 0.5, B-C 0.1.
    pairs = pd.Series(["A-B", "A-C", "B-C"])
    y = np.array([1, 0, 0])
    # From A: partners B (0.9, pos) and C (0.5, neg) -> rank 1. From B: A (0.9) vs C (0.1) -> rank 1.
    assert mrr(pairs, y, np.array([0.9, 0.5, 0.1])) == 1.0
    # A-B now scored lowest: from A rank 2, from B rank 2 -> MRR 0.5
    assert mrr(pairs, y, np.array([0.0, 0.5, 0.1])) == 0.5


def test_mrr_filters_other_positives_and_handles_ties():
    pairs = pd.Series(["A-B", "A-C", "A-D", "B-C", "B-D", "C-D"])
    y = np.array([1, 1, 0, 0, 0, 0])            # A-B and A-C positive
    s = np.array([0.5, 0.9, 0.5, 0.0, 0.0, 0.0])
    # From A: B (0.5) ties with negative D (0.5); C is filtered out -> rank 1.5. C (0.9) -> rank 1.
    # From B: A (0.5) above negatives C, D (0.0) -> rank 1. From C: A (0.9) -> rank 1.
    expected = np.mean([1 / 1.5, 1.0, 1.0, 1.0])
    assert mrr(pairs, y, s) == pytest.approx(expected)


def test_metrics_by_origin_returns_one_row_per_origin():
    df = pd.DataFrame({
        "origin": pd.to_datetime(["2023-01-01"] * 3 + ["2023-01-31"] * 3),
        "pair": ["A-B", "A-C", "B-C"] * 2,
        "label": [1, 0, 0, 0, 1, 0],
        "score": [0.9, 0.5, 0.1, 0.2, 0.8, 0.3],
    })
    m = metrics_by_origin(df, "score", ks=(1, 2))
    assert len(m) == 2 and (m["ap"] == 1.0).all() and (m["p@1"] == 1.0).all()
