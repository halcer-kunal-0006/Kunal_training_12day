"""Small fully-connected net: ReLU hidden layers, sigmoid output, binary cross-entropy."""
import numpy as np

EPS = 1e-12


def sigmoid(z):
    e = np.exp(-np.abs(z))  # never overflows: exponent is always <= 0
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def bce(p, y):
    p = np.clip(p.ravel(), EPS, 1 - EPS)  # keep log() away from 0
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class ANN:
    def __init__(self, sizes, seed=42):
        rng = np.random.default_rng(seed)
        self.n_layers = len(sizes) - 1
        self.params = {}
        for i in range(self.n_layers):
            # He init: variance 2/fan_in keeps ReLU activations from shrinking layer by layer
            self.params[f"W{i+1}"] = rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1]))
            self.params[f"b{i+1}"] = np.zeros((1, sizes[i + 1]))

    def forward(self, X):
        self.cache = [X]
        a = X
        for i in range(1, self.n_layers + 1):
            z = a @ self.params[f"W{i}"] + self.params[f"b{i}"]
            a = sigmoid(z) if i == self.n_layers else np.maximum(0, z)
            self.cache.append(a)
        return a

    def backward(self, y):
        """Gradients of mean BCE w.r.t. every W and b, by the chain rule, last layer first."""
        n = len(y)
        grads = {}
        dz = (self.cache[-1] - y.reshape(-1, 1)) / n  # sigmoid + BCE collapse to (p - y)
        for i in range(self.n_layers, 0, -1):
            grads[f"W{i}"] = self.cache[i - 1].T @ dz
            grads[f"b{i}"] = dz.sum(axis=0, keepdims=True)
            if i > 1:
                dz = (dz @ self.params[f"W{i}"].T) * (self.cache[i - 1] > 0)  # ReLU gate
        return grads
