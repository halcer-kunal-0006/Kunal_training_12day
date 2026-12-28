import numpy as np
from src.diagnose import metrics, worst_errors


def test_metrics_hand_computed():
    y = np.array([1, 1, 1, 0, 0, 0.])
    p = np.array([.9, .8, .2, .1, .6, .3])  # TP=2 FN=1 FP=1 TN=2
    m = metrics(y, p)
    assert m["confusion"] == [[2, 1], [1, 2]]  # [[TN, FP], [FN, TP]]
    assert np.isclose(m["accuracy"], 4 / 6)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)


def test_metrics_all_negative_predictions_no_zero_division():
    m = metrics(np.array([1, 0, 1.]), np.array([.1, .1, .1]))
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0


def test_worst_errors_returns_most_confident_mistakes_first():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0.])
    p = np.array([.1, .9, .4, .6, .2, .55, .99, .01])  # 6 mistakes, idx 6,7 are right
    idx = worst_errors(y, p, k=5)
    assert len(idx) == 5 and idx[0] == 0 and 6 not in idx and 7 not in idx
    assert list(idx[:2]) == [0, 1]  # |p-y| = .9 and .9 are the largest


def test_worst_errors_with_fewer_mistakes_than_k():
    assert len(worst_errors(np.array([1, 0.]), np.array([.9, .1]), k=5)) == 0


def test_borderline_returns_correct_predictions_closest_to_threshold():
    from src.diagnose import borderline
    y = np.array([1, 0, 1, 0, 1.])
    p = np.array([.51, .49, .95, .6, .7])  # idx 3 is wrong (0 predicted 1)
    assert list(borderline(y, p, k=3)) == [0, 1, 4]  # wrong rows excluded, nearest 0.5 first
