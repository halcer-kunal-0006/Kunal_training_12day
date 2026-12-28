import warnings
import numpy as np
from src.ann import ANN, bce, sigmoid


def test_shape_trace_through_layers():
    m = ANN([30, 16, 8, 1], seed=0)
    p = m.forward(np.zeros((5, 30)))
    assert [a.shape for a in m.cache] == [(5, 30), (5, 16), (5, 8), (5, 1)]
    assert p.shape == (5, 1)
    assert [m.params[f"W{i}"].shape for i in (1, 2, 3)] == [(30, 16), (16, 8), (8, 1)]
    assert [m.params[f"b{i}"].shape for i in (1, 2, 3)] == [(1, 16), (1, 8), (1, 1)]


def test_bce_matches_hand_calculation():
    expected = -np.log(0.9)  # both samples are 0.9 confident and right
    assert np.isclose(bce(np.array([[0.9], [0.1]]), np.array([1.0, 0.0])), expected)


def test_bce_finite_when_prediction_is_exactly_0_or_1():
    assert np.isfinite(bce(np.array([[0.0], [1.0]]), np.array([1.0, 0.0])))


def test_sigmoid_extreme_inputs_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(out, [0.0, 0.5, 1.0])


def test_relu_hidden_activations_are_non_negative():
    m = ANN([4, 6, 3, 1], seed=1)
    m.forward(np.random.default_rng(0).normal(size=(10, 4)))
    assert (m.cache[1] >= 0).all() and (m.cache[2] >= 0).all()


def test_backward_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 4)), (rng.random(12) > 0.5).astype(float)
    m = ANN([4, 5, 3, 1], seed=0)
    m.forward(X)
    grads = m.backward(y)
    eps = 1e-6
    for name, w in m.params.items():
        num = np.zeros_like(w)
        for idx in np.ndindex(w.shape):
            old = w[idx]
            w[idx] = old + eps; up = bce(m.forward(X), y)
            w[idx] = old - eps; dn = bce(m.forward(X), y)
            w[idx] = old
            num[idx] = (up - dn) / (2 * eps)
        assert np.allclose(grads[name], num, rtol=1e-4, atol=1e-8), name


def test_same_seed_same_weights():
    a, b = ANN([4, 3, 1], seed=3), ANN([4, 3, 1], seed=3)
    assert all(np.array_equal(a.params[k], b.params[k]) for k in a.params)
