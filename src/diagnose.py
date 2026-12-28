"""Metrics and error inspection."""
import numpy as np


def metrics(y, p, thr=0.5):
    pred = p.ravel() > thr
    y = y.astype(bool)
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0  # no positive predictions -> 0, not a crash
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, f1=f1,
                confusion=[[tn, fp], [fn, tp]])


def worst_errors(y, p, k=5):
    """Indices of wrong predictions, most confidently wrong first (at most k)."""
    p = p.ravel()
    wrong = np.where((p > 0.5) != y.astype(bool))[0]
    return wrong[np.argsort(-np.abs(p[wrong] - y[wrong]), kind="stable")][:k]


def borderline(y, p, k=5):
    """Indices of correct predictions the model was least sure about (closest to 0.5)."""
    p = p.ravel()
    right = np.where((p > 0.5) == y.astype(bool))[0]
    return right[np.argsort(np.abs(p[right] - 0.5), kind="stable")][:k]
