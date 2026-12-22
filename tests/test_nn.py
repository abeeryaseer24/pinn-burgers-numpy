import numpy as np
import pytest

from nanograd import MLP, Adam, tensor, grad


def test_mlp_output_shape_and_parameter_count():
    net = MLP(2, hidden=8, n_layers=3, seed=1)
    x, t = tensor(np.zeros((5, 1))), tensor(np.ones((5, 1)))
    assert net(x, t).shape == (5, 1)
    # 2 first-layer rows + b0 + 2 hidden W + out W, and matching biases
    assert len(net.parameters()) == 2 + 1 + 3 + 3


def test_first_layer_equals_matmul_on_concatenated_input():
    net = MLP(2, hidden=6, n_layers=1, seed=2)
    rng = np.random.default_rng(0)
    x, t = rng.normal(size=(4, 1)), rng.normal(size=(4, 1))
    joint = np.concatenate([x, t], axis=1) @ np.concatenate([w.data for w in net.first], axis=0)
    a = np.tanh(joint + net.b0.data) @ net.W[-1].data + net.b[-1].data
    np.testing.assert_allclose(net(tensor(x), tensor(t)).data, a, atol=1e-12)


def test_weight_gradients_match_finite_differences():
    net = MLP(1, hidden=5, n_layers=2, seed=3)
    x = tensor(np.linspace(-1, 1, 6).reshape(-1, 1))
    target = np.sin(3 * x.data)

    def loss():
        d = net(x) - target
        return (d * d).mean()
    grads = grad(loss(), net.parameters())
    for p, g in zip(net.parameters(), grads):
        idx = tuple(0 for _ in p.shape)
        old = p.data[idx]
        p.data[idx] = old + 1e-6
        hi = loss().item()
        p.data[idx] = old - 1e-6
        lo = loss().item()
        p.data[idx] = old
        assert g.data[idx] == pytest.approx((hi - lo) / 2e-6, rel=1e-4, abs=1e-8)


def test_adam_fits_a_smooth_function():
    net = MLP(1, hidden=16, n_layers=2, seed=0)
    opt = Adam(net.parameters(), lr=5e-3)
    x = tensor(np.linspace(-1, 1, 40).reshape(-1, 1))
    y = np.sin(2 * x.data)
    first = None
    for _ in range(600):
        d = net(x) - y
        loss = (d * d).mean()
        first = first if first is not None else loss.item()
        opt.step(grad(loss, net.parameters()))
    assert loss.item() < 1e-3 < first


def test_adam_first_step_moves_each_weight_by_about_lr():
    p = tensor(np.array([1.0, -2.0]), True)
    opt = Adam([p], lr=0.1)
    opt.step([np.array([5.0, -0.001])])
    np.testing.assert_allclose(p.data, [0.9, -1.9], atol=1e-6)
