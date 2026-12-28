"""Run one training config for one seed, run a one-factor grid, and summarise over seeds."""
from functools import lru_cache
import numpy as np
from src.data import load_split
from src.ann import ANN, bce
from src.train import fit
from src.diagnose import metrics

SIZES = [30, 16, 8, 1]
SPLIT_SEED = 42  # fixed: seeds below change init and shuffling, not which rows are in which set
UNSTABLE_FACTOR = 3  # unstable = after the best epoch, val loss rises above 3x the best val loss
BASE = dict(optimizer="sgd", lr=0.1, batch_size=32, weight_decay=0.0, epochs=300, patience=20)


@lru_cache(maxsize=1)
def _data():
    return load_split(SPLIT_SEED)


def make_model(seed):
    return ANN(SIZES, seed=seed)


def run_one(cfg, seed):
    d = _data()
    model = make_model(seed)
    out = dict(cfg=dict(cfg), seed=seed, diverged=False, unstable=False, collapsed=False, final={}, best_epoch=None, epochs_run=0,
               seconds=None, updates_per_epoch=None, train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    try:
        h = fit(model, d, lr=cfg["lr"], batch_size=cfg["batch_size"], epochs=cfg["epochs"],
                patience=cfg["patience"], seed=seed, optimizer=cfg["optimizer"],
                weight_decay=cfg["weight_decay"])
    except RuntimeError:  # fit raises when weights stop being finite
        out["diverged"] = True
        return out
    out.update({k: h[k] for k in ("best_epoch", "seconds", "updates_per_epoch",
                                  "train_loss", "val_loss", "train_acc", "val_acc")})
    out["epochs_run"] = len(h["val_loss"])
    # early stopping restores the best epoch, which can hide a run that blew up afterwards; flag it.
    # Only epochs from the best one onward count: the first epochs are always high, that is just learning.
    after_best = h["val_loss"][h["best_epoch"]:]
    out["peak_val_loss"] = float(max(after_best))
    out["unstable"] = bool(max(after_best) > UNSTABLE_FACTOR * min(h["val_loss"]))
    for name in ("train", "val"):  # model holds the best weights now
        p = model.forward(d[f"X_{name}"])
        out["final"][name] = dict(loss=bce(p, d[f"y_{name}"]), **metrics(d[f"y_{name}"], p))
    # dead ReLUs: the net outputs a constant, so it can do no better than guessing the majority class
    majority = max(d["y_val"].mean(), 1 - d["y_val"].mean())
    out["collapsed"] = bool(out["final"]["val"]["accuracy"] <= majority + 1e-9)
    return out


def _label(overrides):
    return ",".join(f"{k}={v}" for k, v in overrides.items())


def run_grid(factor, values, seeds, base=BASE):
    """One run per (value, seed). A value is a plain number, or a dict of overrides (optimizer + its lr)."""
    if factor not in base:
        raise KeyError(f"{factor!r} is not a setting; choose from {sorted(base)}")
    rows = []
    for v in values:
        over = v if isinstance(v, dict) else {factor: v}
        cfg = dict(base, **over)
        for s in seeds:
            r = run_one(cfg, s)
            r["label"] = _label(over)
            rows.append(r)
    return rows


def _ms(xs):
    return (None, None) if not xs else (float(np.mean(xs)), float(np.std(xs)))


def summarize(rows):
    """Mean and std over seeds per config. Diverged seeds are counted but never averaged in."""
    groups = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r)
    out = []
    for label, rs in groups.items():
        ok = [r for r in rs if not r["diverged"]]
        vl, vl_s = _ms([min(r["val_loss"]) for r in ok])
        va, va_s = _ms([r["final"]["val"]["accuracy"] for r in ok])
        gap, _ = _ms([r["final"]["train"]["accuracy"] - r["final"]["val"]["accuracy"] for r in ok])
        be, _ = _ms([r["best_epoch"] for r in ok])
        er, _ = _ms([r["epochs_run"] for r in ok])
        sec, _ = _ms([r["seconds"] for r in ok])
        out.append(dict(label=label, n_runs=len(rs), n_diverged=len(rs) - len(ok), n_unstable=sum(r.get("unstable", False) for r in ok),
                        n_collapsed=sum(r.get("collapsed", False) for r in ok),
                        val_loss_min_mean=vl, val_loss_min_std=vl_s, val_acc_mean=va, val_acc_std=va_s,
                        best_epoch_mean=be, epochs_run_mean=er, seconds_mean=sec, gap_mean=gap))
    return out


def evaluate_on_test(cfg, seed):
    """Train with cfg, then score the best-validation weights on the TEST set. Use only for the final report."""
    d = _data()
    model = make_model(seed)
    fit(model, d, lr=cfg["lr"], batch_size=cfg["batch_size"], epochs=cfg["epochs"], patience=cfg["patience"],
        seed=seed, optimizer=cfg["optimizer"], weight_decay=cfg["weight_decay"])
    p = model.forward(d["X_test"])
    return dict(loss=bce(p, d["y_test"]), **metrics(d["y_test"], p))
