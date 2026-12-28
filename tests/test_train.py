import numpy as np
import pytest
from src.ann import ANN, bce
from src.train import batches, fit, save_checkpoint, load_checkpoint


def toy(n=200, seed=0, noise_val=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)); y = (X[:, 0] + X[:, 1] > 0).astype(float)
    Xv = rng.normal(size=(60, 4)); yv = (Xv[:, 0] + Xv[:, 1] > 0).astype(float)
    if noise_val:
        yv = (rng.random(60) > 0.5).astype(float)  # unlearnable -> val loss must plateau
    return dict(X_train=X, y_train=y, X_val=Xv, y_val=yv)


@pytest.mark.parametrize("n,bs", [(10, 4), (10, 1), (8, 4), (3, 100)])
def test_every_row_seen_exactly_once_per_epoch(n, bs):
    seen = np.concatenate(list(batches(n, bs, np.random.default_rng(0))))
    assert sorted(seen) == list(range(n))


def test_batches_include_partial_last_batch():
    assert [len(b) for b in batches(10, 4, np.random.default_rng(0))] == [4, 4, 2]


def test_training_loss_decreases():
    d = toy()
    h = fit(ANN([4, 8, 1], seed=0), d, lr=0.1, epochs=30, patience=30)
    assert h["train_loss"][-1] < h["train_loss"][0] * 0.7


def test_same_seed_same_history():
    h1 = fit(ANN([4, 8, 1], seed=0), toy(), epochs=10, seed=5)
    h2 = fit(ANN([4, 8, 1], seed=0), toy(), epochs=10, seed=5)
    assert h1["val_loss"] == h2["val_loss"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # overflow is the point of this test
def test_huge_learning_rate_raises_diverged():
    with pytest.raises(RuntimeError, match="diverged"):
        fit(ANN([4, 8, 1], seed=0), toy(), lr=1e6, epochs=50)


def test_early_stopping_restores_best_weights():
    d = toy(noise_val=True)
    m = ANN([4, 16, 1], seed=0)
    h = fit(m, d, lr=0.3, epochs=300, patience=5)
    assert len(h["val_loss"]) < 300
    assert np.isclose(bce(m.forward(d["X_val"]), d["y_val"]), min(h["val_loss"]))
    assert h["val_loss"][h["best_epoch"]] == min(h["val_loss"])


def test_checkpoint_round_trip(tmp_path):
    a, b = ANN([4, 3, 1], seed=1), ANN([4, 3, 1], seed=2)
    save_checkpoint(a, tmp_path / "m.npz")
    load_checkpoint(b, tmp_path / "m.npz")
    assert all(np.array_equal(a.params[k], b.params[k]) for k in a.params)
