import numpy as np
import pytest
from src.experiment import BASE, make_model, run_one, run_grid, summarize

FAST = dict(BASE, epochs=6, patience=6)


def test_run_one_is_deterministic():
    a, b = run_one(FAST, 1), run_one(FAST, 1)
    assert a["val_loss"] == b["val_loss"] and a["train_loss"] == b["train_loss"]


def test_different_seeds_differ():
    assert run_one(FAST, 0)["val_loss"] != run_one(FAST, 1)["val_loss"]


def test_same_seed_same_init_across_configs():
    assert np.array_equal(make_model(1).params["W1"], make_model(1).params["W1"])
    assert not np.array_equal(make_model(1).params["W1"], make_model(2).params["W1"])


def test_run_one_records_everything_needed():
    r = run_one(FAST, 0)
    for k in ("cfg", "seed", "diverged", "best_epoch", "epochs_run", "seconds", "updates_per_epoch",
              "train_loss", "val_loss", "train_acc", "val_acc", "final"):
        assert k in r
    assert r["diverged"] is False and r["epochs_run"] == len(r["val_loss"]) == 6
    assert set(r["final"]) == {"train", "val"} and "accuracy" in r["final"]["val"]


def test_diverged_run_is_recorded_not_raised(monkeypatch):
    def boom(*a, **k): raise RuntimeError("training diverged at epoch 3")
    monkeypatch.setattr("src.experiment.fit", boom)
    r = run_one(FAST, 0)
    assert r["diverged"] is True and r["final"] == {}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_huge_lr_collapses_without_nan_and_is_flagged():
    # Real behaviour: ReLUs die, weights stay finite, loss is stuck high. Not a NaN divergence.
    r = run_one(dict(FAST, lr=1e6), 0)
    assert r["diverged"] is False and r["collapsed"] is True
    assert min(r["val_loss"]) > 5  # stuck near 10, far above a working model's ~0.1


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_oscillating_lr_is_flagged_unstable_even_though_best_epoch_looks_fine():
    r = run_one(dict(BASE, lr=5.0, epochs=30), 0)
    assert r["unstable"] is True  # best epoch restored, but later epochs blew up
    assert r["peak_val_loss"] > 3 * min(r["val_loss"])


def test_normal_run_is_not_flagged_unstable():
    r = run_one(FAST, 0)
    assert r["unstable"] is False and r["collapsed"] is False


def test_full_batch_works():
    r = run_one(dict(FAST, batch_size=100_000), 0)
    assert r["updates_per_epoch"] == 1 and not r["diverged"]


def test_run_grid_changes_only_one_factor():
    rows = run_grid("lr", [0.01, 0.1], [0, 1], base=FAST)
    assert len(rows) == 4
    for r in rows:
        assert {k: v for k, v in r["cfg"].items() if k != "lr"} == {k: v for k, v in FAST.items() if k != "lr"}
    assert {r["label"] for r in rows} == {"lr=0.01", "lr=0.1"}


def test_run_grid_accepts_override_dicts():
    rows = run_grid("optimizer", [dict(optimizer="adam", lr=0.001)], [0], base=FAST)
    assert rows[0]["cfg"]["optimizer"] == "adam" and rows[0]["cfg"]["lr"] == 0.001
    assert rows[0]["label"] == "optimizer=adam,lr=0.001"


def test_run_grid_rejects_unknown_factor():
    with pytest.raises(KeyError):
        run_grid("learning_rate", [0.1], [0], base=FAST)


def _row(label, seed, diverged, vl=0.1, va=0.97, unstable=False, collapsed=False):
    return dict(label=label, seed=seed, diverged=diverged, unstable=unstable, collapsed=collapsed, best_epoch=10, epochs_run=30, seconds=1.0,
                val_loss=[vl + 0.5, vl] if not diverged else [],
                final={} if diverged else dict(train=dict(accuracy=1.0), val=dict(accuracy=va)))


def test_summarize_ignores_diverged_seeds():
    s = summarize([_row("a", 0, False, 0.1), _row("a", 1, False, 0.3), _row("a", 2, True)])[0]
    assert s["n_diverged"] == 1 and s["n_runs"] == 3
    assert np.isclose(s["val_loss_min_mean"], 0.2) and np.isclose(s["val_loss_min_std"], 0.1)
    assert np.isclose(s["gap_mean"], 1.0 - 0.97)


def test_summarize_counts_unstable_runs():
    s = summarize([_row("a", 0, False, unstable=True), _row("a", 1, False)])[0]
    assert s["n_unstable"] == 1 and s["n_diverged"] == 0 and s["n_collapsed"] == 0


def test_summarize_all_diverged_gives_none():
    s = summarize([_row("a", 0, True), _row("a", 1, True)])[0]
    assert s["n_diverged"] == 2 and s["val_acc_mean"] is None and s["val_loss_min_mean"] is None


def test_summarize_keeps_group_order():
    labels = [s["label"] for s in summarize([_row("b", 0, False), _row("a", 0, False), _row("b", 1, False)])]
    assert labels == ["b", "a"]


def test_healthy_run_with_high_initial_loss_is_not_unstable():
    # Epoch 0 loss is far above the best loss in every normal run; that is learning, not instability.
    r = run_one(dict(BASE, epochs=60, patience=60), 0)
    assert r["val_loss"][0] > 3 * min(r["val_loss"])
    assert r["unstable"] is False


def test_evaluate_on_test_is_deterministic_and_complete():
    from src.experiment import evaluate_on_test
    a, b = evaluate_on_test(FAST, 0), evaluate_on_test(FAST, 0)
    assert a == b and {"loss", "accuracy", "precision", "recall", "f1", "confusion"} <= set(a)
    assert sum(map(sum, a["confusion"])) == 114  # every test row counted once
