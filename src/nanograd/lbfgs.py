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


def strong_wolfe(phi, f0, d0, step0=1.0, c1=1e-4, c2=0.9, max_evals=25):
    """Strong Wolfe line search (Nocedal and Wright, algorithms 3.5 and 3.6).

    `phi(a)` returns (loss, directional derivative) at step a along the search direction.
    `f0`, `d0` are the loss and directional derivative at a = 0, with d0 < 0.
    Returns (step, loss, slope, ok). `ok` is False when no step met both conditions in the budget;
    the best sufficient-decrease step found is returned in that case.
    """
    evals = [0]

    def ev(a):
        evals[0] += 1
        return phi(a)

    def zoom(lo, f_lo, d_lo, hi, f_hi):
        best = (lo, f_lo, d_lo)
        while evals[0] < max_evals:
            # cubic-free safeguard: bisect, which is slow but cannot fail
            a = 0.5 * (lo + hi)
            f, d = ev(a)
            if not np.isfinite(f) or f > f0 + c1 * a * d0 or f >= f_lo:
                hi, f_hi = a, f
            else:
                if abs(d) <= -c2 * d0:
                    return a, f, d, True
                if d * (hi - lo) >= 0:
                    hi, f_hi = lo, f_lo
                lo, f_lo, d_lo = a, f, d
                best = (lo, f_lo, d_lo)
            if abs(hi - lo) < 1e-16:
                break
        return best[0], best[1], best[2], best[0] > 0

    a_prev, f_prev, d_prev = 0.0, f0, d0
    a = step0
    for i in range(max_evals):
        f, d = ev(a)
        if not np.isfinite(f) or f > f0 + c1 * a * d0 or (i > 0 and f >= f_prev):
            return zoom(a_prev, f_prev, d_prev, a, f)
        if abs(d) <= -c2 * d0:
            return a, f, d, True
        if d >= 0:
            return zoom(a, f, d, a_prev, f_prev)
        a_prev, f_prev, d_prev = a, f, d
        a *= 2.0
        if evals[0] >= max_evals:
            break
    return a_prev, f_prev, d_prev, a_prev > 0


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
        cache = {}

        def phi(a):
            set_vec(x + a * d)
            f_a, g_a = closure()
            g_a = flatten(g_a)
            cache[a] = (f_a, g_a)
            return f_a, float(g_a @ d)
        step, f_new, _, ok = strong_wolfe(phi, f, slope, step0=1.0)
        if not ok or step <= 0:
            set_vec(x)
            if S:
                S, Y = [], []
                continue
            break
        f_new, g_new = cache[step]
        set_vec(x + step * d)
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
