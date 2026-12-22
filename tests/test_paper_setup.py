import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from nanograd import MLP
from pinn.paper import latin_hypercube, data_points


def test_latin_hypercube_has_one_point_per_stratum_in_each_dimension():
    rng = np.random.default_rng(0)
    n = 200
    pts = latin_hypercube(n, rng, [-1, 0], [1, 1])
    assert pts.shape == (n, 2)
    for j, (lo, hi) in enumerate([(-1, 1), (0, 1)]):
        strata = np.floor((pts[:, j] - lo) / (hi - lo) * n).astype(int)
        assert sorted(strata) == list(range(n))


def test_data_points_come_from_the_initial_line_and_boundaries():
    x, t, u = data_points(np.random.default_rng(1))
    assert x.shape == t.shape == u.shape == (100, 1)
    initial = t[:, 0] == 0
    np.testing.assert_allclose(u[initial, 0], -np.sin(np.pi * x[initial, 0]), atol=1e-12)
    on_boundary = np.abs(x[:, 0]) == 1
    np.testing.assert_allclose(u[on_boundary, 0], 0.0)
    assert np.all(initial | on_boundary)


def test_network_has_the_papers_3021_parameters():
    net = MLP(2, 20, 8)
    assert sum(p.data.size for p in net.parameters()) == 3021


def test_chunked_loss_equals_single_pass_loss():
    from nanograd import tensor, grad
    from pinn.model import residual_terms
    from pinn.paper import make_loss
    rng = np.random.default_rng(3)
    net = MLP(2, 6, 2, seed=1)
    xu, tu, uu = data_points(rng, n_u=20)
    pts = latin_hypercube(60, rng, [-1, 0], [1, 1])
    xf, tf = pts[:, :1], pts[:, 1:]
    loss_c, grads_c, _ = make_loss(net, xu, tu, uu, xf, tf, chunk=25)()
    d = net(tensor(xu), tensor(tu)) - uu
    _, f = residual_terms(net, tensor(xf, True), tensor(tf, True))
    full = (d * d).mean() + (f * f).mean()
    assert loss_c == __import__('pytest').approx(full.item(), rel=1e-12)
    for a, b in zip(grads_c, grad(full, net.parameters())):
        np.testing.assert_allclose(a, b.data, rtol=1e-8, atol=1e-12)
