"""Burgers' equation with the setup of Raissi, Perdikaris and Karniadakis (2019), arXiv:1711.10561.

100 initial and boundary points, 10,000 Latin hypercube collocation points, 8 hidden layers of 20
tanh units (3,021 parameters), full-batch training. The paper uses L-BFGS alone. Here a short Adam
warm-up runs first and L-BFGS does the rest.

Usage:  python -m pinn.paper --adam 2000 --lbfgs 6000 --out results_paper
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from nanograd import MLP, Adam, grad, lbfgs, tensor
from pinn.model import residual_terms
from pinn.reference import exact
from pinn.train import eval_grid, rel_l2


def latin_hypercube(n, rng, lo, hi):
    """One point per equal-probability stratum in every dimension, columns shuffled independently."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = len(lo)
    cut = (np.arange(n)[:, None] + rng.uniform(size=(n, d))) / n
    for j in range(d):
        cut[:, j] = cut[rng.permutation(n), j]
    return lo + cut * (hi - lo)


def data_points(rng, n_u=100, n_pool=256):
    """100 points drawn at random from the initial line and the two boundaries, as in the paper."""
    x0 = np.linspace(-1, 1, n_pool)
    tb = np.linspace(0, 1, 100)
    pool_x = np.concatenate([x0, -np.ones_like(tb), np.ones_like(tb)])
    pool_t = np.concatenate([np.zeros_like(x0), tb, tb])
    pool_u = np.concatenate([-np.sin(np.pi * x0), np.zeros_like(tb), np.zeros_like(tb)])
    idx = rng.choice(len(pool_x), n_u, replace=False)
    return pool_x[idx, None], pool_t[idx, None], pool_u[idx, None]


def make_loss(net, xu, tu, uu, xf, tf, chunk=1000):
    """Full-batch loss and gradient. The collocation term is summed over chunks of points so the
    autodiff graph (which holds second derivatives of a deep network) stays small in memory.
    The result equals the single-pass loss exactly, since the mean over points is a sum of chunk sums."""
    n_f = len(xf)
    xd, td = tensor(xu), tensor(tu)

    def closure():
        params = net.parameters()
        d = net(xd, td) - uu
        mse_u = (d * d).mean()
        total, grads = mse_u.item(), [g.data for g in grad(mse_u, params)]
        mse_f = 0.0
        for k in range(0, n_f, chunk):
            xt, tt = tensor(xf[k:k + chunk], True), tensor(tf[k:k + chunk], True)
            _, f = residual_terms(net, xt, tt)
            part = (f * f).sum() * (1.0 / n_f)
            mse_f += part.item()
            for acc, g in zip(grads, grad(part, params)):
                acc += g.data
        return total + mse_f, grads, (mse_u.item(), mse_f)
    return closure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adam', type=int, default=2000)
    ap.add_argument('--lbfgs', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_f', type=int, default=10000)
    ap.add_argument('--out', default='results_paper')
    ap.add_argument('--resume', default=None, help='weights.npz to continue from (skips Adam)')
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(a.seed)
    xu, tu, uu = data_points(rng)
    pts = latin_hypercube(a.n_f, rng, [-1, 0], [1, 1])
    xf, tf = pts[:, :1], pts[:, 1:]
    net = MLP(2, 20, 8, seed=a.seed)
    n_params = int(sum(p.data.size for p in net.parameters()))
    closure3 = make_loss(net, xu, tu, uu, xf, tf)
    grid = eval_grid()
    history, t0 = [], time.time()

    def record(stage, step, loss):
        err, mx = rel_l2(net, grid)
        history.append({'stage': stage, 'step': step, 'loss': loss, 'rel_l2': err, 'max_abs': mx,
                        'seconds': round(time.time() - t0)})
        print(f'{stage:5s} {step:6d} loss {loss:.3e} relL2 {err:.3e} max {mx:.3f} {time.time() - t0:.0f}s', flush=True)
        np.savez(out / 'weights.npz', *net.state())
        json.dump(history, open(out / 'history.json', 'w'), indent=1)

    if a.resume:
        w = np.load(a.resume)
        net.load([w[f'arr_{i}'] for i in range(len(w.files))])
        a.adam = 0
    opt = Adam(net.parameters(), lr=1e-3)
    for step in range(1, a.adam + 1):
        loss, g, _ = closure3()
        opt.step(g)
        if step % 250 == 0:
            record('adam', step, loss)

    def closure():
        loss, g, _ = closure3()
        return loss, g

    done = 0
    while done < a.lbfgs:
        chunk = min(500, a.lbfgs - done)
        lbfgs(net.parameters(), closure, max_iter=chunk, history=50)
        done += chunk
        record('lbfgs', done, closure()[0])

    err, mx = rel_l2(net, grid)
    json.dump({'paper_rel_l2': 6.7e-4, 'rel_l2': err, 'max_abs_error': mx, 'parameters': n_params,
               'n_u': 100, 'n_f': a.n_f, 'adam_steps': a.adam, 'lbfgs_iterations': a.lbfgs,
               'seed': a.seed, 'seconds': round(time.time() - t0)}, open(out / 'metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
