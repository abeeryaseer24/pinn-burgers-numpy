"""Figures for the README: solution snapshots, error map and training curves.

Usage:  python -m pinn.plots results
"""
import csv
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from nanograd import MLP
from pinn.model import predict
from pinn.reference import exact


def load(out):
    meta = __import__('json').load(open(out / 'metrics.json'))
    net = MLP(2, meta.get('hidden', 20), meta.get('layers', 8), seed=0)
    w = np.load(out / 'weights.npz')
    net.load([w[f'arr_{i}'] for i in range(len(w.files))])
    return net, meta


def main(out):
    out = pathlib.Path(out)
    net, meta = load(out)
    x = np.linspace(-1, 1, 201)
    t = np.linspace(0, 1, 101)
    X, T = np.meshgrid(x, t)
    U = exact(X.ravel(), T.ravel()).reshape(X.shape)
    P = predict(net, X.ravel(), T.ravel()).reshape(X.shape)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for a, Z, title, cmap, lim in [(ax[0], U, 'Exact', 'RdBu_r', 1), (ax[1], P, 'Network', 'RdBu_r', 1),
                                   (ax[2], np.abs(P - U), 'Absolute error', 'magma', None)]:
        im = a.pcolormesh(T, X, Z, cmap=cmap, shading='auto', vmin=-lim if lim else None, vmax=lim)
        a.set_title(title); a.set_xlabel('t'); a.set_ylabel('x')
        fig.colorbar(im, ax=a)
    fig.savefig(out / 'fields.png', dpi=140)

    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True, constrained_layout=True)
    for a, tv in zip(ax, [0.25, 0.5, 0.75, 1.0]):
        a.plot(x, exact(x, np.full_like(x, tv)), 'k', lw=2, label='exact')
        a.plot(x, predict(net, x, np.full_like(x, tv)), 'r--', lw=1.6, label='network')
        a.set_title(f't = {tv}'); a.set_xlabel('x')
    ax[0].set_ylabel('u'); ax[0].legend()
    fig.savefig(out / 'snapshots.png', dpi=140)

    if not (out / 'history.csv').exists():
        return
    rows = list(csv.DictReader(open(out / 'history.csv')))
    s = [int(r['step']) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for k in ('pde', 'ic', 'bc'):
        ax[0].semilogy(s, [float(r[k]) for r in rows], label=k)
    ax[0].set_xlabel('step'); ax[0].set_title('Loss terms'); ax[0].legend()
    ax[1].semilogy(s, [float(r['rel_l2']) for r in rows])
    ax[1].set_xlabel('step'); ax[1].set_title('Relative L2 error on a 201 x 101 grid')
    fig.savefig(out / 'training.png', dpi=140)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
