"""A small fully connected network and the Adam optimizer, built on nanograd tensors."""
import numpy as np

from .tensor import Tensor, tensor, tanh


class MLP:
    """Tanh network that takes several input columns (for example x and t) and returns one column.

    The first layer is applied to each input column separately and summed, which equals a matmul on
    the concatenated input but keeps every input as its own Tensor. That lets us differentiate the
    output with respect to x and t individually without slicing or concatenation operations.
    """

    def __init__(self, n_inputs, hidden, n_layers, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [n_inputs] + [hidden] * n_layers + [1]
        self.first = []                                   # one (1, hidden) weight row per input
        limit = np.sqrt(6.0 / (sizes[0] + sizes[1]))      # Glorot uniform on the full first layer
        for _ in range(n_inputs):
            self.first.append(tensor(rng.uniform(-limit, limit, (1, hidden)), True))
        self.b0 = tensor(np.zeros((1, hidden)), True)
        self.W, self.b = [], []
        for i in range(1, len(sizes) - 1):
            lim = np.sqrt(6.0 / (sizes[i] + sizes[i + 1]))
            self.W.append(tensor(rng.uniform(-lim, lim, (sizes[i], sizes[i + 1])), True))
            self.b.append(tensor(np.zeros((1, sizes[i + 1])), True))

    def parameters(self):
        return self.first + [self.b0] + self.W + self.b

    def __call__(self, *cols):
        h = self.b0
        for c, w in zip(cols, self.first):
            h = h + c @ w
        h = tanh(h)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = tanh(h @ W + b)
        return h @ self.W[-1] + self.b[-1]

    def state(self):
        return [p.data.copy() for p in self.parameters()]

    def load(self, arrays):
        for p, a in zip(self.parameters(), arrays):
            p.data = a.copy()


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps = params, lr, betas, eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        b1, b2 = self.betas
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            g = g.data if isinstance(g, Tensor) else np.asarray(g)
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            mh = m / (1 - b1 ** self.t)
            vh = v / (1 - b2 ** self.t)
            p.data = p.data - self.lr * mh / (np.sqrt(vh) + self.eps)
