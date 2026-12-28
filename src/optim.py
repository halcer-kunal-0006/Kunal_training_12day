"""Three ways to turn a gradient into a weight change. step() updates params in place."""
import numpy as np


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, params, grads):
        for k, g in grads.items():
            params[k] -= self.lr * g  # straight downhill


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, {}

    def step(self, params, grads):
        for k, g in grads.items():
            v = self.beta * self.v.get(k, 0.0) + g  # velocity: keeps part of the last direction
            self.v[k] = v
            params[k] -= self.lr * v


class Adam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            m = self.b1 * self.m.get(k, 0.0) + (1 - self.b1) * g        # average gradient
            v = self.b2 * self.v.get(k, 0.0) + (1 - self.b2) * g * g    # average squared gradient
            self.m[k], self.v[k] = m, v
            m_hat = m / (1 - self.b1 ** self.t)  # bias correction: m and v start at 0, so early averages are too small
            v_hat = v / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def make_optimizer(name, lr, **kw):
    table = {"sgd": SGD, "momentum": Momentum, "adam": Adam}
    if name not in table:
        raise ValueError(f"unknown optimizer {name!r}; choose from {sorted(table)}")
    return table[name](lr, **kw)
