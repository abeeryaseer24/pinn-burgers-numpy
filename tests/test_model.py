import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from nanograd import MLP, tensor, grad
from pinn.model import residual_terms, loss_fn, make_batch, predict
from pinn.reference import NU


def test_derivatives_of_the_network_match_finite_differences():
    net = MLP(2, 10, 2, seed=4)
    rng = np.random.default_rng(1)
    xv, tv = rng.uniform(-1, 1, (6, 1)), rng.uniform(0, 1, (6, 1))
    x, t = tensor(xv, True), tensor(tv, True)
    u, f = residual_terms(net, x, t)
    h = 1e-4
    up = predict(net, xv + h, tv)
    um = predict(net, xv - h, tv)
    u0 = predict(net, xv, tv)
    ux = (up - um) / (2 * h)
    uxx = (up - 2 * u0 + um) / h ** 2
    ut = (predict(net, xv, tv + h) - predict(net, xv, tv - h)) / (2 * h)
    want = ut + u0 * ux - NU * uxx
    np.testing.assert_allclose(f.data.ravel(), want, atol=2e-4)


def test_residual_of_the_exact_solution_is_near_zero():
    # feed the exact solution through the same residual formula using finite differences
    from pinn.reference import exact
    h = 2e-3
    for x0, t0 in [(0.3, 0.2), (-0.5, 0.4)]:
        u = exact(x0, t0)[0]
        ut = (exact(x0, t0 + h)[0] - exact(x0, t0 - h)[0]) / (2 * h)
        ux = (exact(x0 + h, t0)[0] - exact(x0 - h, t0)[0]) / (2 * h)
        uxx = (exact(x0 + h, t0)[0] - 2 * u + exact(x0 - h, t0)[0]) / h ** 2
        assert abs(ut + u * ux - NU * uxx) < 5e-3


def test_loss_gradient_wrt_weights_matches_finite_differences():
    net = MLP(2, 6, 2, seed=5)
    batch = make_batch(np.random.default_rng(2), 20, 8, 8)
    loss, _ = loss_fn(net, batch)
    grads = grad(loss, net.parameters())
    for p, g in list(zip(net.parameters(), grads))[:4]:
        idx = tuple(0 for _ in p.shape)
        old = p.data[idx]
        p.data[idx] = old + 1e-6
        hi = loss_fn(net, batch)[0].item()
        p.data[idx] = old - 1e-6
        lo = loss_fn(net, batch)[0].item()
        p.data[idx] = old
        assert g.data[idx] == pytest.approx((hi - lo) / 2e-6, rel=1e-3, abs=1e-8)


def test_batch_shapes_and_ranges():
    xf, tf, xi, tb, xb = make_batch(np.random.default_rng(0), 50, 10, 12)
    assert xf.shape == tf.shape == (50, 1)
    assert xf.min() >= -1 and xf.max() <= 1 and tf.min() >= 0 and tf.max() <= 1
    assert set(np.unique(xb)) <= {-1.0, 1.0}
