"""All non-learning experiments.  usage: experiments.py <E1|E5|E6|E2> out.json"""
import sys, json, numpy as np
from datetime import datetime
from multiprocessing import Pool
from scipy.optimize import brentq
from theory import *; from sim import simulate

# ---------- E1: model check with replications ----------
E1_CASES = [(N, s, lam, eta, c) for N in (2, 5, 10, 20) for s in (0, .25, .5, .75, 1)
            for lam, eta, c in ((1, 1, .5), (2, 4, .1))]
def e1(cs):
    N, s, lam, eta, c = cs; out = dict(case=cs)
    pols = dict(ne=(x_ne(N, s, lam, eta, c), 'shed'), opt=(x_opt(N, s, lam, eta, c), 'shed'),
                quota=(x_ne_quota(N, s, lam, eta, c), 'quota'))
    for name, (x, srv) in pols.items():
        reps = [float(simulate([x] * N, s, lam, eta, T=2000 * age(x, N, s, lam, eta) / lam, server=srv,
                               seed=1000 * r + 7)[0].mean()) for r in range(10)]
        out[name] = dict(th=float(age(x, N, s, lam, eta)), mean=float(np.mean(reps)),
                         ci=float(1.96 * np.std(reps, ddof=1) / np.sqrt(10)))
    return out

# ---------- E6: heterogeneous request costs ----------
def het_ne_pool(cs, s, lam, eta):
    """Exact NE with shared pool. FOC: z_i^2 + (lam/(c_i eta)) z_i - lam(eta+L)/(c_i eta) = 0, z_i=(1-s)x_i+sL."""
    if s >= 1.0:                                  # only the cheapest agents fetch; total is pinned
        x = np.zeros(len(cs)); x[np.argmin(cs)] = np.sqrt(lam / cs.min()); return x
    def xs(L):
        a = lam / (cs * eta); z = (-a + np.sqrt(a * a + 4 * a * (eta + L))) / 2
        return np.maximum(0.0, (z - s * L) / (1 - s))
    L = brentq(lambda L: xs(L).sum() - L, 1e-12, 1e7, xtol=1e-14)
    return xs(L)
def het_ne_quota(cs, s, lam, eta, iters=20000):
    N = len(cs); q = eta / N; a = lambda y: q * y / (q + y)
    x = np.sqrt(lam / cs) / (1 + s * (N - 1))
    for _ in range(iters):
        xn = x.copy()
        for i in range(N):
            sh = s * (a(x).sum() - a(x[i]))
            f = lambda y: lam * q * q / (q + y) ** 2 / (a(y) + sh) ** 2 - cs[i]
            xn[i] = brentq(f, 1e-12, 1e7) if f(1e-12) > 0 else 0.0
        if np.max(np.abs(xn - x)) < 1e-12 * (1 + x.max()): return xn
        x = 0.5 * x + 0.5 * xn
    return x
def het_soc(x, cs, s, lam, eta, quota=False):
    N = len(x); L = x.sum()
    if quota:
        a = (eta / N) * x / (eta / N + x); r = a + s * (a.sum() - a)
    else:
        r = eta * (x + s * (L - x)) / (eta + L)
    return float(np.sum(lam / np.maximum(r, 1e-300) + cs * x))
def het_opt(cs, s, lam, eta, quota, starts):
    from scipy.optimize import minimize
    best = np.inf
    for x0 in starts:
        res = minimize(lambda z: het_soc(np.exp(z), cs, s, lam, eta, quota), np.log(np.maximum(x0, 1e-6)),
                       method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-12))
        best = min(best, res.fun)
    return best
def e6(cfg):
    N, spread, s, seed = cfg; rng = np.random.default_rng(seed); lam, eta = 1.0, 1.0
    cs = 0.2 * np.exp(rng.uniform(-spread, spread, N))
    xp = het_ne_pool(cs, s, lam, eta); xq = het_ne_quota(cs, s, lam, eta)
    sym = np.full(N, x_opt(N, s, lam, eta, cs.mean()))
    starts = [sym, sym * 0.3, sym * 3, np.maximum(xp, 1e-3), np.maximum(xq, 1e-3), np.sqrt(lam / cs) / (1 + s * (N - 1)) ** .5]
    opt_pool = het_opt(cs, s, lam, eta, False, starts); opt_quota = het_opt(cs, s, lam, eta, True, starts)
    best = min(opt_pool, opt_quota)
    return dict(N=N, spread=spread, s=float(s), seed=seed, opt_pool=opt_pool, opt_quota=opt_quota,
                pool=dict(ratio=het_soc(xp, cs, s, lam, eta) / best, total=float(xp.sum())),
                quota=dict(ratio=het_soc(xq, cs, s, lam, eta, True) / best, total=float(xq.sum())))

# ---------- E5: real edit histories ----------
def load_pages(path=None):
    import os
    path = path or os.environ.get('WIKI') or next(f for f in ('wiki_snapshot_20261002.json', 'wiki_revisions_many.json') if os.path.exists(f))
    d = json.load(open(path)); out = {}
    for pg, v in d.items():
        if len(v['ts']) < 500: continue
        t = np.array(sorted(datetime.fromisoformat(x.replace('Z', '+00:00')).timestamp() for x in v['ts']))
        t = (t - t[0]) / 3600.0; g = np.diff(t); g = g[g > 0]
        out[pg] = dict(cat=v['category'], t=t, cv=float(g.std() / g.mean()))
    return out
def e5(args):
    pg, info, N, s_kind = args; t = info['t']; n = len(t)
    tr, te = t[: n // 2], t[n // 2:] - t[n // 2]
    lam = len(tr) / tr[-1]                       # rate learned on the first half only
    eta, c = 1.0 * lam, 0.2 / lam                # capacity and price in units of the change rate
    s = {'none': 0.0, 'star': s_star(N, lam, eta, c), 'full': 1.0}[s_kind]
    T = te[-1]; out = dict(page=pg, cat=info['cat'], cv=info['cv'], N=N, s=s, s_kind=s_kind, lam=lam)
    tx = tax(N, s, lam, eta, c)
    pols = dict(pool=(x_ne(N, s, lam, eta, c), 'shed'), quota=(x_ne_quota(N, s, lam, eta, c), 'quota'),
                tax=(x_ne(N, s, lam, eta, c + tx), 'shed'), opt=(x_opt(N, s, lam, eta, c), 'shed'))
    for name, (x, srv) in pols.items():
        a = np.mean([simulate([x] * N, s, lam, eta, T, server=srv, changes=te, seed=r)[0].mean() for r in range(3)])
        out[name] = dict(x=float(x), age_trace=float(a), age_poisson=float(age(x, N, s, lam, eta)),
                         cost_trace=float(a + c * x), cost_poisson=float(cost(x, N, s, lam, eta, c)))
    return out

if __name__ == '__main__':
    which, path = sys.argv[1], sys.argv[2]
    with Pool(16) as p:
        if which == 'E1': res = p.map(e1, E1_CASES)
        elif which == 'E6': res = p.map(e6, [(N, sp, s, sd) for N in (5, 20) for sp in (0.5, 1.5) for s in np.linspace(0, 1, 11) for sd in range(5)])
        elif which == 'E5':
            P = load_pages(); res = p.map(e5, [(pg, info, 10, sk) for pg, info in P.items() for sk in ('none', 'star', 'full')], chunksize=2)
    json.dump(res, open(path, 'w'), indent=1, default=float); print('done', which, len(res))
