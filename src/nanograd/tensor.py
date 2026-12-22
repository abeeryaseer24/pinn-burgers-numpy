"""Reverse-mode automatic differentiation on NumPy arrays.

Every backward rule is written with Tensor operations, so the gradients are themselves
part of the graph and can be differentiated again. That is what a physics-informed
network needs: the PDE residual contains u_xx, and training differentiates the residual
with respect to the weights.
"""
import numpy as np


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=np.float64))


class Tensor:
    def __init__(self, data, parents=(), backward=None, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.parents = parents
        self._backward = backward          # maps the output gradient to one gradient per parent
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)

    # basic properties
    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        return transpose(self)

    def item(self):
        return float(self.data)

    def __repr__(self):
        return f'Tensor({self.data!r})'

    # operators
    def __add__(self, o): return add(self, _as_tensor(o))
    __radd__ = __add__
    def __sub__(self, o): return add(self, neg(_as_tensor(o)))
    def __rsub__(self, o): return add(_as_tensor(o), neg(self))
    def __mul__(self, o): return mul(self, _as_tensor(o))
    __rmul__ = __mul__
    def __truediv__(self, o): return mul(self, power(_as_tensor(o), -1.0))
    def __rtruediv__(self, o): return mul(_as_tensor(o), power(self, -1.0))
    def __neg__(self): return neg(self)
    def __pow__(self, p): return power(self, float(p))
    def __matmul__(self, o): return matmul(self, _as_tensor(o))

    def sum(self, axis=None, keepdims=False): return tsum(self, axis, keepdims)
    def mean(self): return tsum(self) * (1.0 / self.data.size)


def tensor(x, requires_grad=False):
    return Tensor(np.asarray(x, dtype=np.float64), requires_grad=requires_grad)


# ---- primitive operations -------------------------------------------------

def unbroadcast(g, shape):
    """Sum a gradient down to the shape a broadcast operand had."""
    if g.shape == shape:
        return g
    lead = g.data.ndim - len(shape)
    if lead > 0:
        g = tsum(g, axis=tuple(range(lead)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    if axes:
        g = tsum(g, axis=axes, keepdims=True)
    return g


def add(a, b):
    return Tensor(a.data + b.data, (a, b),
                  lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))


def neg(a):
    return Tensor(-a.data, (a,), lambda g: (neg(g),))


def mul(a, b):
    return Tensor(a.data * b.data, (a, b),
                  lambda g: (unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)))


def power(a, p):
    return Tensor(a.data ** p, (a,), lambda g: (g * (p * power(a, p - 1.0)),))


def exp(a):
    out = Tensor(np.exp(a.data), (a,), None)
    out._backward = lambda g: (g * out,)
    return out


def tanh(a):
    out = Tensor(np.tanh(a.data), (a,), None)
    out._backward = lambda g: (g * (1.0 - out * out),)
    return out


def sin(a):
    return Tensor(np.sin(a.data), (a,), lambda g: (g * cos(a),))


def cos(a):
    return Tensor(np.cos(a.data), (a,), lambda g: (neg(g * sin(a)),))


def matmul(a, b):
    return Tensor(a.data @ b.data, (a, b),
                  lambda g: (g @ transpose(b), transpose(a) @ g))


def transpose(a):
    return Tensor(a.data.T, (a,), lambda g: (transpose(g),))


def tsum(a, axis=None, keepdims=False):
    out = np.sum(a.data, axis=axis, keepdims=keepdims)

    def back(g):
        if axis is not None and not keepdims:
            ax = (axis,) if isinstance(axis, int) else tuple(axis)
            shape = list(a.shape)
            for i in ax:
                shape[i] = 1
            g = reshape(g, tuple(shape))
        return (broadcast_to(g, a.shape),)
    return Tensor(out, (a,), back)


def broadcast_to(a, shape):
    return Tensor(np.broadcast_to(a.data, shape).copy(), (a,),
                  lambda g: (unbroadcast(g, a.shape),))


def reshape(a, shape):
    return Tensor(a.data.reshape(shape), (a,), lambda g: (reshape(g, a.shape),))


# ---- gradients ------------------------------------------------------------

def grad(output, inputs, grad_output=None):
    """d output / d inputs, as new Tensors that stay connected to the graph.

    `output` is differentiated against every Tensor in `inputs`. A scalar output starts
    from 1. Call grad again on a result to get higher derivatives.
    """
    if grad_output is None:
        grad_output = Tensor(np.ones_like(output.data))
    order, seen = [], set()

    def visit(t):
        if id(t) in seen:
            return
        seen.add(id(t))
        for p in t.parents:
            visit(p)
        order.append(t)
    visit(output)

    grads = {id(output): grad_output}
    for t in reversed(order):
        g = grads.get(id(t))
        if g is None or t._backward is None:
            continue
        for p, pg in zip(t.parents, t._backward(g)):
            if not p.requires_grad:
                continue
            grads[id(p)] = pg if id(p) not in grads else grads[id(p)] + pg
    return [grads.get(id(x), Tensor(np.zeros_like(x.data))) for x in inputs]
