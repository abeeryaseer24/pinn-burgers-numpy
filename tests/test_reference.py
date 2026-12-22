import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pinn.reference import exact, NU


def test_initial_condition():
    x = np.linspace(-1, 1, 11)
    np.testing.assert_allclose(exact(x, 0.0), -np.sin(np.pi * x))


def test_boundaries_stay_zero():
    t = np.linspace(0.05, 1, 6)
    np.testing.assert_allclose(exact(np.ones_like(t), t), 0.0, atol=1e-9)
    np.testing.assert_allclose(exact(-np.ones_like(t), t), 0.0, atol=1e-9)


def test_solution_is_odd_in_x():
    x = np.linspace(0.1, 0.9, 5)
    np.testing.assert_allclose(exact(-x, 0.4), -exact(x, 0.4), atol=1e-9)


def test_satisfies_the_pde_by_finite_differences():
    h = 2e-3
    for x0, t0 in [(0.3, 0.2), (-0.6, 0.5), (0.1, 0.7)]:
        u = exact(x0, t0)[0]
        ut = (exact(x0, t0 + h)[0] - exact(x0, t0 - h)[0]) / (2 * h)
        ux = (exact(x0 + h, t0)[0] - exact(x0 - h, t0)[0]) / (2 * h)
        uxx = (exact(x0 + h, t0)[0] - 2 * u + exact(x0 - h, t0)[0]) / h ** 2
        assert abs(ut + u * ux - NU * uxx) < 5e-3


def test_shock_forms_at_the_origin():
    # the sine wave steepens into a shock at x = 0; the slope there grows large by t = 1
    h = 1e-3
    slope = (exact(h, 1.0)[0] - exact(-h, 1.0)[0]) / (2 * h)
    assert slope < -20
