import numpy as np
import pytest
from src.optim import make_optimizer


def test_sgd_step():
    p = {"W": np.array([1.0])}
    make_optimizer("sgd", 0.1).step(p, {"W": np.array([0.5])})
    assert np.isclose(p["W"][0], 0.95)


def test_momentum_zero_beta_equals_sgd():
    rng = np.random.default_rng(0)
    a, b = {"W": np.ones(3)}, {"W": np.ones(3)}
    o1, o2 = make_optimizer("momentum", 0.1, beta=0.0), make_optimizer("sgd", 0.1)
    for _ in range(5):
        g = {"W": rng.normal(size=3)}
        o1.step(a, g); o2.step(b, g)
    assert np.allclose(a["W"], b["W"])


def test_momentum_accumulates():
    p = {"W": np.array([0.0])}
    o = make_optimizer("momentum", 1.0, beta=0.9)
    g = {"W": np.array([1.0])}
    o.step(p, g); assert np.isclose(p["W"][0], -1.0)
    o.step(p, g); assert np.isclose(p["W"][0], -2.9)  # second step is 1.9 * g


@pytest.mark.parametrize("scale", [1e-3, 1.0, 123.0])
def test_adam_first_step_is_about_lr(scale):
    p = {"W": np.array([0.0])}
    make_optimizer("adam", 0.001).step(p, {"W": np.array([scale])})
    assert abs(p["W"][0] + 0.001) < 1e-6  # bias correction: size does not depend on gradient scale


def test_adam_zero_gradient_does_not_nan():
    p = {"W": np.array([1.0])}
    make_optimizer("adam", 0.001).step(p, {"W": np.array([0.0])})
    assert np.isfinite(p["W"]).all() and p["W"][0] == 1.0


def test_unknown_optimizer_raises():
    with pytest.raises(ValueError, match="rmsprop"):
        make_optimizer("rmsprop", 0.1)
