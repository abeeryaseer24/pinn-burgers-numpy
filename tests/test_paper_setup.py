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
