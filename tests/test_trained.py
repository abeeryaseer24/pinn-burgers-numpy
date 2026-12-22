"""The saved weights in results/ must reproduce the numbers quoted in the README."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nanograd import MLP
from pinn.model import predict
from pinn.reference import exact


def load():
    meta = json.loads((ROOT / 'results' / 'metrics.json').read_text())
    w = np.load(ROOT / 'results' / 'weights.npz')
    net = MLP(2, meta['hidden'], meta['layers'])
    net.load([w[f'arr_{i}'] for i in range(len(w.files))])
    return net, meta


def test_saved_network_matches_the_recorded_error():
    net, meta = load()
    x, t = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(0, 1, 101))
    u = exact(x.ravel(), t.ravel())
    p = predict(net, x.ravel(), t.ravel())
    assert np.linalg.norm(p - u) / np.linalg.norm(u) == np.float64(meta['rel_l2']) or \
        abs(np.linalg.norm(p - u) / np.linalg.norm(u) - meta['rel_l2']) < 1e-9


def test_error_is_small_away_from_the_shock():
    net, _ = load()
    x = np.linspace(0.3, 1.0, 50)
    for tv in (0.25, 0.5, 0.75, 1.0):
        t = np.full_like(x, tv)
        assert np.abs(predict(net, x, t) - exact(x, t)).max() < 0.02


def test_initial_condition_and_boundaries():
    net, _ = load()
    x = np.linspace(-1, 1, 41)
    assert np.abs(predict(net, x, np.zeros_like(x)) + np.sin(np.pi * x)).max() < 0.1
    t = np.linspace(0, 1, 21)
    assert np.abs(predict(net, np.ones_like(t), t)).max() < 0.02
    assert np.abs(predict(net, -np.ones_like(t), t)).max() < 0.02


def test_paper_setup_weights_match_the_recorded_error():
    meta = json.loads((ROOT / 'results_paper' / 'metrics.json').read_text())
    w = np.load(ROOT / 'results_paper' / 'weights.npz')
    net = MLP(2, 20, 8)
    net.load([w[f'arr_{i}'] for i in range(len(w.files))])
    assert meta['parameters'] == sum(p.data.size for p in net.parameters()) == 3021
    x, t = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(0, 1, 101))
    u = exact(x.ravel(), t.ravel())
    p = predict(net, x.ravel(), t.ravel())
    assert abs(np.linalg.norm(p - u) / np.linalg.norm(u) - meta['rel_l2']) < 1e-9
