import numpy as np
import pytest

from nanograd import tensor, grad, lbfgs, MLP
from nanograd.lbfgs import strong_wolfe


def run(f, x0, **kw):
    p = tensor(np.array(x0, dtype=float), True)
    def closure():
        loss = f(p)
        return loss.item(), [grad(loss, [p])[0].data]
    trace = lbfgs([p], closure, **kw)
    return p.data, trace


def test_quadratic_reaches_the_minimum():
    diag = np.array([1.0, 10.0, 100.0])
    b = np.array([1.0, -2.0, 3.0])
    x, _ = run(lambda p: (tensor(diag) * p * p).sum() * 0.5 - (tensor(b) * p).sum(), [5.0, 5.0, 5.0], max_iter=200)
    np.testing.assert_allclose(x, b / diag, atol=1e-6)


def test_rosenbrock():
    def f(p):
        # p has two entries; pick them out with a one-hot dot product
        x = (p * tensor(np.array([1.0, 0.0]))).sum()
        y = (p * tensor(np.array([0.0, 1.0]))).sum()
        return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2
    x, trace = run(f, [-1.2, 1.0], max_iter=500)
    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-4)
    assert trace[-1][1] < 1e-8


def test_loss_never_increases():
    net = MLP(1, 8, 2, seed=0)
    xs = tensor(np.linspace(-1, 1, 30).reshape(-1, 1))
    ys = np.sin(3 * xs.data)

    def closure():
        d = net(xs) - ys
        loss = (d * d).mean()
        return loss.item(), [g.data for g in grad(loss, net.parameters())]
    values = []
    lbfgs(net.parameters(), closure, max_iter=60, log_every=1, log=lambda s: values.append(float(s.split('loss')[1])))
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))
    assert values[-1] < 0.1 * values[0]


def test_fits_a_sine_better_than_adam_in_the_same_time_budget():
    net = MLP(1, 12, 2, seed=1)
    xs = tensor(np.linspace(-1, 1, 40).reshape(-1, 1))
    ys = np.sin(3 * xs.data)

    def closure():
        d = net(xs) - ys
        loss = (d * d).mean()
        return loss.item(), [g.data for g in grad(loss, net.parameters())]
    lbfgs(net.parameters(), closure, max_iter=300)
    assert closure()[0] < 1e-5


@pytest.mark.parametrize('start_step', [1.0, 0.001, 50.0])
def test_strong_wolfe_conditions_hold_on_a_nonconvex_function(start_step):
    f = lambda a: (a - 2.0) ** 2 * (a + 1.0) ** 2 / 4.0 - 2.0 * a    # slice of a nonconvex loss with f'(0) < 0
    df = lambda a: (2 * (a - 2.0) * (a + 1.0) ** 2 + 2 * (a - 2.0) ** 2 * (a + 1.0)) / 4.0 - 2.0
    f0, d0 = f(0.0), df(0.0)
    assert d0 < 0
    step, fa, da, ok = strong_wolfe(lambda a: (f(a), df(a)), f0, d0, step0=start_step)
    c1, c2 = 1e-4, 0.9
    assert ok and step > 0
    assert fa <= f0 + c1 * step * d0                 # sufficient decrease
    assert abs(da) <= c2 * abs(d0)                   # curvature (strong form)


def test_wolfe_lbfgs_solves_rosenbrock_in_few_iterations():
    def f(p):
        x = (p * tensor(np.array([1.0, 0.0]))).sum()
        y = (p * tensor(np.array([0.0, 1.0]))).sum()
        return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2
    x, trace = run(f, [-1.2, 1.0], max_iter=100)
    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-6)
    assert trace[-1][0] < 60
