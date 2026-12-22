"""Train the Burgers PINN with Adam and an exponentially decaying learning rate.

Usage:  python -m pinn.train --steps 30000 --out results
Writes results/weights.npz, results/history.csv and results/metrics.json.
"""
import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from nanograd import MLP, Adam, grad
from pinn.model import loss_fn, make_batch, predict
from pinn.reference import exact


def eval_grid(n_x=201, n_t=101):
    x = np.linspace(-1, 1, n_x)
    t = np.linspace(0, 1, n_t)
    X, T = np.meshgrid(x, t)
    return X, T, exact(X.ravel(), T.ravel()).reshape(X.shape)


def rel_l2(net, grid):
    X, T, U = grid
    P = predict(net, X.ravel(), T.ravel()).reshape(X.shape)
    return float(np.linalg.norm(P - U) / np.linalg.norm(U)), float(np.abs(P - U).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--hidden', type=int, default=20)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--n_f', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--lr_end', type=float, default=5e-5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results')
    ap.add_argument('--log_every', type=int, default=500)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net = MLP(2, a.hidden, a.layers, seed=a.seed)
    opt = Adam(net.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    grid = eval_grid()
    decay = (a.lr_end / a.lr) ** (1.0 / a.steps)
    rows, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        opt.lr = a.lr * decay ** step
        loss, (lp, li, lb) = loss_fn(net, make_batch(rng, a.n_f, 200, 200))
        opt.step(grad(loss, net.parameters()))
        if step % a.log_every == 0 or step == a.steps:
            err, mx = rel_l2(net, grid)
            rows.append([step, loss.item(), lp.item(), li.item(), lb.item(), err, mx])
            print(f'{step:6d} loss {loss.item():.3e} pde {lp.item():.2e} ic {li.item():.2e} '
                  f'bc {lb.item():.2e}  relL2 {err:.4f}  {time.time() - t0:.0f}s', flush=True)
            np.savez(out / 'weights.npz', *net.state())
    with open(out / 'history.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'loss', 'pde', 'ic', 'bc', 'rel_l2', 'max_abs'])
        w.writerows(rows)
    err, mx = rel_l2(net, grid)
    json.dump({'steps': a.steps, 'hidden': a.hidden, 'layers': a.layers, 'n_f': a.n_f,
               'seed': a.seed, 'rel_l2': err, 'max_abs_error': mx,
               'parameters': int(sum(p.data.size for p in net.parameters())),
               'seconds': round(time.time() - t0)}, open(out / 'metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
