"""Exact solution of Burgers' equation u_t + u u_x = nu u_xx on [-1, 1].

Initial condition u(x, 0) = -sin(pi x), boundaries u(+-1, t) = 0, nu = 0.01 / pi.
The Cole-Hopf transform turns the equation into the heat equation, which gives
    u(x, t) = - int sin(pi (x - y)) f(x - y) exp(-y^2 / (4 nu t)) dy / int f(x - y) exp(-y^2 / (4 nu t)) dy
with f(z) = exp(-cos(pi z) / (2 pi nu)). The integrals are done with Gauss-Hermite quadrature.
"""
import numpy as np

NU = 0.01 / np.pi


def exact(x, t, nu=NU, n=200):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    x, t = np.broadcast_arrays(x, t)
    z, w = np.polynomial.hermite.hermgauss(n)
    out = np.empty(x.shape)
    for i, (xi, ti) in enumerate(zip(x.ravel(), t.ravel())):
        if ti == 0.0:
            out.flat[i] = -np.sin(np.pi * xi)
            continue
        y = 2.0 * np.sqrt(nu * ti) * z
        # work with log-weights so the narrow exponentials never underflow
        logf = -np.cos(np.pi * (xi - y)) / (2.0 * np.pi * nu)
        logf -= logf.max()
        wt = w * np.exp(logf)
        out.flat[i] = -np.sum(np.sin(np.pi * (xi - y)) * wt) / np.sum(wt)
    return out
