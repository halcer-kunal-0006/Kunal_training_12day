"""Mini-batch gradient descent with early stopping on validation loss."""
import math
import time
import numpy as np
from src.ann import bce
from src.optim import make_optimizer


def batches(n, batch_size, rng):
    idx = rng.permutation(n)  # reshuffle every epoch
    for s in range(0, n, batch_size):
        yield idx[s:s + batch_size]  # last one may be smaller


def _eval(model, X, y):
    p = model.forward(X)
    return bce(p, y), float(((p.ravel() > 0.5) == y).mean())


def _add_decay(grads, params, wd):
    """L2 weight decay: add wd * W to each weight gradient. Biases are left alone."""
    return {k: g + wd * params[k] if k.startswith("W") else g for k, g in grads.items()}


def fit(model, data, lr=0.1, batch_size=32, epochs=200, patience=15, seed=42,
        optimizer="sgd", weight_decay=0.0, **opt_kw):
    rng = np.random.default_rng(seed)
    opt = make_optimizer(optimizer, lr, **opt_kw)
    X, y = data["X_train"], data["y_train"]
    h = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], best_epoch=0,
             updates_per_epoch=math.ceil(len(X) / batch_size))
    t0 = time.perf_counter()
    best, best_params = np.inf, None
    for ep in range(epochs):
        for b in batches(len(X), batch_size, rng):
            model.forward(X[b])
            grads = model.backward(y[b])
            if weight_decay:
                grads = _add_decay(grads, model.params, weight_decay)
            opt.step(model.params, grads)  # the weight update
        if not all(np.isfinite(w).all() for w in model.params.values()):
            raise RuntimeError(f"training diverged at epoch {ep}: weights are not finite, lower the learning rate")
        tl, ta = _eval(model, X, y)
        vl, va = _eval(model, data["X_val"], data["y_val"])
        for k, v in zip(("train_loss", "train_acc", "val_loss", "val_acc"), (tl, ta, vl, va)):
            h[k].append(v)
        if vl < best:
            best, h["best_epoch"] = vl, ep
            best_params = {k: w.copy() for k, w in model.params.items()}
        elif ep - h["best_epoch"] >= patience:
            break
    model.params = best_params
    h["seconds"] = time.perf_counter() - t0
    return h


def save_checkpoint(model, path):
    np.savez(path, **model.params)


def load_checkpoint(model, path):
    with np.load(path) as f:
        model.params = {k: f[k] for k in f.files}
