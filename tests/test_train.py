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


# ---- Day 12 additions ----
from src.data import load_split
from src.train import _add_decay


def test_default_fit_matches_day11():
    # Day 11 settings must still give the Day 11 result (best epoch 94), so old and new runs compare.
    d = load_split(42)
    h = fit(ANN([30, 16, 8, 1], seed=42), d, lr=0.1, batch_size=32, epochs=300, patience=20, seed=42)
    assert h["best_epoch"] == 94


def test_weight_decay_shrinks_weights():
    def norm(wd):
        m = ANN([4, 8, 1], seed=0)
        fit(m, toy(), epochs=20, patience=20, weight_decay=wd)
        return sum((w ** 2).sum() for k, w in m.params.items() if k.startswith("W"))
    assert norm(0.1) < norm(0.0)


def test_weight_decay_leaves_biases_out():
    params = {"W1": np.full((2, 2), 3.0), "b1": np.full((1, 2), 3.0)}
    grads = {"W1": np.zeros((2, 2)), "b1": np.zeros((1, 2))}
    out = _add_decay(grads, params, 0.5)
    assert np.allclose(out["W1"], 1.5) and np.allclose(out["b1"], 0.0)


def test_full_batch_one_update_per_epoch():
    h = fit(ANN([4, 8, 1], seed=0), toy(), batch_size=10_000, epochs=3, patience=3)
    assert h["updates_per_epoch"] == 1


def test_updates_per_epoch_counts_partial_batch():
    h = fit(ANN([4, 8, 1], seed=0), toy(n=200), batch_size=32, epochs=2, patience=2)
    assert h["updates_per_epoch"] == 7  # 6 full batches + 1 partial


def test_history_has_seconds():
    h = fit(ANN([4, 8, 1], seed=0), toy(), epochs=2, patience=2)
    assert h["seconds"] > 0


@pytest.mark.parametrize("opt,lr", [("momentum", 0.05), ("adam", 0.01)])
def test_other_optimizers_learn(opt, lr):
    h = fit(ANN([4, 8, 1], seed=0), toy(), lr=lr, optimizer=opt, epochs=30, patience=30)
    assert h["train_loss"][-1] < h["train_loss"][0] * 0.7
