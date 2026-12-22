"""Physics-informed network for Burgers' equation u_t + u u_x = nu u_xx on x in [-1, 1], t in [0, 1]."""
import numpy as np

from nanograd import MLP, tensor, grad
from pinn.reference import NU


def residual_terms(net, x, t, nu=NU):
    """u and the PDE residual f = u_t + u u_x - nu u_xx at the points (x, t).

    x and t are Tensors with requires_grad=True. The residual contains u_xx, so training
    differentiates through two derivatives of the network and then once more with respect to the weights.
    """
    u = net(x, t)
    u_x, u_t = grad(u.sum(), [x, t])
    (u_xx,) = grad(u_x.sum(), [x])
    return u, u_t + u * u_x - nu * u_xx


def make_batch(rng, n_f, n_ic, n_bc):
    """Random collocation points inside the domain, plus initial-time and boundary points."""
    xf = rng.uniform(-1, 1, (n_f, 1))
    tf = rng.uniform(0, 1, (n_f, 1))
    xi = rng.uniform(-1, 1, (n_ic, 1))
    tb = rng.uniform(0, 1, (n_bc, 1))
    xb = rng.choice([-1.0, 1.0], (n_bc, 1))
    return xf, tf, xi, tb, xb


def loss_fn(net, batch, nu=NU):
    xf, tf, xi, tb, xb = batch
    x = tensor(xf, True)
    t = tensor(tf, True)
    _, f = residual_terms(net, x, t, nu)
    l_pde = (f * f).mean()
    u0 = net(tensor(xi), tensor(np.zeros_like(xi)))
    d0 = u0 + np.sin(np.pi * xi)
    l_ic = (d0 * d0).mean()
    ub = net(tensor(xb), tensor(tb))
    l_bc = (ub * ub).mean()
    return l_pde + l_ic + l_bc, (l_pde, l_ic, l_bc)


def predict(net, x, t):
    return net(tensor(np.asarray(x).reshape(-1, 1)), tensor(np.asarray(t).reshape(-1, 1))).data.ravel()
