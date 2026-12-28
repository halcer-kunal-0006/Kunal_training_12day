"""Load Breast Cancer data, split it, scale it. Scaler sees train rows only."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def check_finite(X):
    if not np.isfinite(X).all():
        raise ValueError("input has non-finite values (NaN or inf)")


def load_split(seed=42, X=None, y=None):
    """Stratified 60/20/20 split. X, y can be passed in for tests."""
    if X is None:
        X, y = load_breast_cancer(return_X_y=True)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    check_finite(X)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    sc = StandardScaler().fit(X_tr)  # train only -> no leakage; sklearn maps zero-variance cols to 0
    return dict(X_train=sc.transform(X_tr), X_val=sc.transform(X_val), X_test=sc.transform(X_te),
                y_train=y_tr, y_val=y_val, y_test=y_te)
