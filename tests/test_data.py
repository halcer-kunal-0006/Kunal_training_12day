import numpy as np
import pytest
from src.data import load_split, check_finite


def test_split_sizes_and_class_ratio():
    d = load_split()
    n = sum(len(d[k]) for k in ("y_train", "y_val", "y_test"))
    assert n == 569
    assert abs(len(d["y_train"]) / n - 0.6) < 0.01
    assert abs(len(d["y_val"]) / n - 0.2) < 0.01
    full = np.concatenate([d["y_train"], d["y_val"], d["y_test"]]).mean()
    for k in ("y_train", "y_val", "y_test"):
        assert abs(d[k].mean() - full) < 0.02  # stratified


def test_scaler_fit_on_train_only():
    d = load_split()
    assert np.allclose(d["X_train"].mean(0), 0, atol=1e-8)
    assert np.allclose(d["X_train"].std(0), 1, atol=1e-8)
    # if val had been used to fit, its mean would also be exactly 0
    assert not np.allclose(d["X_val"].mean(0), 0, atol=1e-8)


def test_same_seed_same_split():
    a, b = load_split(seed=7), load_split(seed=7)
    assert np.array_equal(a["X_train"], b["X_train"])
    assert not np.array_equal(a["X_train"], load_split(seed=8)["X_train"])


def test_check_finite_rejects_nan_and_inf():
    for bad in (np.nan, np.inf):
        X = np.ones((3, 2)); X[1, 1] = bad
        with pytest.raises(ValueError, match="non-finite"):
            check_finite(X)


def test_constant_column_stays_finite():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3)); X[:, 1] = 5.0
    y = (rng.random(100) > 0.5).astype(float)
    d = load_split(X=X, y=y)
    assert np.isfinite(d["X_train"]).all() and np.isfinite(d["X_test"]).all()
    assert (d["X_train"][:, 1] == 0).all()


def test_load_split_rejects_nan_input():
    X = np.ones((50, 2)); X[3, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        load_split(X=X, y=np.zeros(50))
