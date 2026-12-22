"""Limited-memory BFGS with a backtracking line search, for full-batch training."""
import numpy as np


def flatten(arrays):
    return np.concatenate([a.ravel() for a in arrays])


def unflatten(vec, like):
    out, i = [], 0
    for a in like:
        out.append(vec[i:i + a.size].reshape(a.shape))
        i += a.size
    return out


def lbfgs(params, closure, max_iter=1000, history=30, gtol=1e-9, ftol=1e-14, log_every=0, log=print):
    """Minimise a loss over the Tensors in `params`.

    `closure()` must return (loss as float, list of gradient arrays, one per parameter) for the
    current parameter values. The parameters are updated in place. Returns the list of
    (iteration, loss) recorded every `log_every` iterations, plus the final one.
    """
    def set_vec(v):
        for p, a in zip(params, unflatten(v, [q.data for q in params])):
            p.data = a

    x = flatten([p.data for p in params])
    f, g = closure()
    g = flatten(g)
    S, Y = [], []
    trace = [(0, f)]
    for it in range(1, max_iter + 1):
        if np.linalg.norm(g, np.inf) < gtol:
            break
        # two-loop recursion for the search direction
        q = g.copy()
        alphas = []
        for s, y in zip(reversed(S), reversed(Y)):
            a = (s @ q) / (y @ s)
            alphas.append(a)
            q -= a * y
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            q *= 1.0 / max(1.0, np.linalg.norm(g))
        for (s, y), a in zip(zip(S, Y), reversed(alphas)):
            q += s * (a - (y @ q) / (y @ s))
        d = -q
        slope = g @ d
        if slope >= 0:                     # not a descent direction: restart from steepest descent
            S, Y = [], []
            d = -g / max(1.0, np.linalg.norm(g))
            slope = g @ d
        step, ok = 1.0, False
        for _ in range(40):                # Armijo backtracking
            set_vec(x + step * d)
            f_new, g_new = closure()
            if np.isfinite(f_new) and f_new <= f + 1e-4 * step * slope:
                ok = True
                break
            step *= 0.5
        if not ok:
            set_vec(x)
            if S:
                S, Y = [], []
                continue
            break
        g_new = flatten(g_new)
        s, y = step * d, g_new - g
        if s @ y > 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
            S.append(s)
            Y.append(y)
            if len(S) > history:
                S.pop(0)
                Y.pop(0)
        converged = abs(f - f_new) < ftol * max(1.0, abs(f))
        x, f, g = x + step * d, f_new, g_new
        if log_every and it % log_every == 0:
            trace.append((it, f))
            log(f'  lbfgs {it:6d}  loss {f:.4e}')
        if converged:
            break
    if trace[-1][0] != it:
        trace.append((it, f))
    return trace
