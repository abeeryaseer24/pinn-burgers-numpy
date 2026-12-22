import numpy as np
import pytest

from nanograd import tensor, grad, tanh, exp, sin, cos


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    for _ in it:
        i = it.multi_index
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (f(xp) - f(xm)) / (2 * eps)
    return g


def check(fn, *shapes, seed=0, tol=1e-6):
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(size=s) + 0.1 for s in shapes]
    ts = [tensor(a, requires_grad=True) for a in arrays]
    out = fn(*ts)
    got = grad(out, ts)
    for k, a in enumerate(arrays):
        want = numeric_grad(lambda x: float(fn(*[tensor(x) if j == k else tensor(b) for j, b in enumerate(arrays)]).data.sum()), a)
        np.testing.assert_allclose(got[k].data, want, atol=tol, rtol=1e-5)


def test_add_mul_broadcast():
    check(lambda a, b: (a * b + a).sum(), (3, 4), (4,))


def test_sub_div_neg():
    check(lambda a, b: ((a - b) / (b * b + 2.0) + (-a)).sum(), (2, 3), (2, 3))


def test_pow_and_exp():
    check(lambda a: (exp(a) * (a * a + 1.0) ** 1.5).sum(), (5,))


def test_tanh_sin_cos():
    check(lambda a: (tanh(a) + sin(a) * cos(a)).sum(), (4, 2))


def test_matmul_and_transpose():
    check(lambda a, b: ((a @ b).T @ (a @ b)).sum(), (3, 4), (4, 2))


def test_sum_axis_keepdims():
    check(lambda a: (a.sum(axis=0, keepdims=True) * a).sum() + a.sum(axis=1).sum(), (3, 4))


def test_row_vector_bias_broadcast():
    check(lambda x, w, b: tanh(x @ w + b).sum(), (5, 3), (3, 4), (1, 4))


def test_unused_input_has_zero_gradient():
    a, b = tensor([1.0, 2.0], True), tensor([3.0], True)
    g = grad((a * a).sum(), [a, b])
    np.testing.assert_allclose(g[0].data, [2.0, 4.0])
    np.testing.assert_allclose(g[1].data, [0.0])


def test_second_derivative_of_x_cubed():
    x = tensor([1.0, 2.0, -1.5], True)
    y = (x ** 3).sum()
    (dy,) = grad(y, [x])
    (d2y,) = grad(dy.sum(), [x])
    np.testing.assert_allclose(dy.data, 3 * x.data ** 2)
    np.testing.assert_allclose(d2y.data, 6 * x.data)


def test_second_derivative_of_tanh():
    x = tensor(np.linspace(-2, 2, 7), True)
    (d1,) = grad(tanh(x).sum(), [x])
    (d2,) = grad(d1.sum(), [x])
    t = np.tanh(x.data)
    np.testing.assert_allclose(d1.data, 1 - t ** 2, atol=1e-12)
    np.testing.assert_allclose(d2.data, -2 * t * (1 - t ** 2), atol=1e-12)


def test_gradient_of_a_gradient_wrt_weights():
    # d/dw of du/dx where u = tanh(w x): needs the backward pass itself to be differentiable
    x = tensor(np.array([[0.3], [-0.8]]), True)
    w = tensor(np.array([[1.7]]), True)
    u = tanh(x @ w)
    (ux,) = grad(u.sum(), [x])
    (dw,) = grad(ux.sum(), [w])
    def f(wv):
        t = np.tanh(x.data * wv)
        return float((wv * (1 - t ** 2)).sum())
    want = (f(1.7 + 1e-6) - f(1.7 - 1e-6)) / 2e-6
    assert dw.data.item() == pytest.approx(want, rel=1e-5)
