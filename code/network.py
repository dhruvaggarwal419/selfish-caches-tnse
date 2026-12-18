"""Network sharing: agent j's accepted copy reaches agent i w.p. S[i,j] (symmetric, zero diagonal).
Load-shedding server p = eta/(eta+L), equal costs c. Claim: if I+S is positive definite, the unique NE is
x = z(L*) y*, where y* solves the LCP y = max(0, 1 - S y) and L* solves L = z(L) * sum(y*)."""
import sys, json, numpy as np
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar

def z_of(L, lam, eta, c):            # root of c eta z^2 + lam z - lam (eta + L) = 0
    b = lam / (c * eta); return 0.5 * (-b + np.sqrt(b * b + 4 * b * (eta + L)))
def lcp(S, iters=200000, tol=1e-13):   # y = max(0, 1 - S y), projected Gauss-Seidel (converges when I+S is PD)
    y = np.ones(len(S)) / (1 + S.sum(1))
    for _ in range(iters):
        yo = y.copy()
        for i in range(len(S)): y[i] = max(0.0, 1.0 - S[i] @ y + S[i, i] * y[i])
        if np.max(np.abs(y - yo)) < tol: break
    return y
def ne(S, lam, eta, c):
    y = lcp(S); Y = y.sum(); L = brentq(lambda L: z_of(L, lam, eta, c) * Y - L, 1e-12, 1e9, xtol=1e-14)
    return z_of(L, lam, eta, c) * y
def social(x, S, lam, eta, c):
    L = x.sum(); z = x + S @ x; return float(np.sum(lam * (eta + L) / (eta * np.maximum(z, 1e-300))) + c * L)
def opt(S, lam, eta, c, x0):
    best = None
    for f in (1.0, 0.3, 3.0):
        r = minimize(lambda q: social(np.exp(q), S, lam, eta, c), np.clip(np.log(np.maximum(x0 * f, 1e-4)), -15, 8), method='L-BFGS-B', bounds=[(-25, 9)] * len(x0), options=dict(ftol=1e-15, gtol=1e-12, maxiter=50000))
        if best is None or r.fun < best.fun: best = r
    return np.exp(best.x), best.fun
def foc_res(q, S, lam, eta, c, tau=None):
    x = np.exp(q); L = x.sum(); z = x + S @ x; cc = c if tau is None else c + tau
    return lam * (eta + L - z) / (eta * z * z) / cc - 1

def graph(kind, N, sbar, rng):
    A = np.zeros((N, N))
    if kind == 'complete': A = 1 - np.eye(N)
    elif kind == 'ring':
        for i in range(N): A[i, (i + 1) % N] = A[(i + 1) % N, i] = A[i, (i + 2) % N] = A[(i + 2) % N, i] = 1
    elif kind == 'star': A[0, 1:] = A[1:, 0] = 1
    elif kind == 'er':
        while True:
            U = np.triu((rng.random((N, N)) < 0.2).astype(float), 1); A = U + U.T
            if A.sum(1).min() > 0: break
    elif kind == 'ba':
        A[0, 1] = A[1, 0] = 1
        for v in range(2, N):
            deg = A.sum(1)[:v]; tgt = rng.choice(v, size=min(2, v), replace=False, p=deg / deg.sum())
            A[v, tgt] = A[tgt, v] = 1
    return A * sbar, A          # every link shares with the same probability s_e = sbar

def run(cfg):
    kind, N, sbar, seed = cfg; lam, eta, c = 1.0, 1.0, 0.2; rng = np.random.default_rng(seed)
    S, A = graph(kind, N, sbar, rng); ev = float(np.linalg.eigvalsh(S).min())
    x = ne(S, lam, eta, c); out = dict(kind=kind, N=N, sbar=sbar, seed=seed, lam_min=ev, unique_cond=bool(ev > -1))
    # uniqueness check: FOC from random interior starts must return the same x (only meaningful if all fetch)
    if np.all(x > 1e-9):
        dev = 0
        for t in range(3):
            r = least_squares(foc_res, np.log(x * rng.uniform(0.3, 3, N)), args=(S, lam, eta, c), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
            if np.max(np.abs(r.fun)) < 1e-9: dev = max(dev, float(np.max(np.abs(np.exp(r.x) - x) / x)))
        out['uniq_dev'] = dev
    # best-response check for every agent (covers corner agents)
    brdev = 0
    for i in range(N):
        def ci(v):
            y = x.copy(); y[i] = v; L = y.sum(); z = y + S @ y
            return lam * (eta + L) / (eta * z[i]) + c * v if z[i] > 0 else 1e18
        base = ci(x[i]); r = minimize_scalar(ci, bounds=(0, 50 * max(x.max(), 1)), method='bounded', options={'xatol': 1e-12})
        brdev = max(brdev, (base - r.fun) / base)
    out['br_gain'] = brdev
    starts = [np.maximum(x, 1e-3), np.full(N, x.mean() + 1e-3), (S > 0).sum(1) / (S > 0).sum(1).mean() * (x.mean() + 1e-3) + 1e-3]
    cand = [opt(S, lam, eta, c, x0) for x0 in starts]; xo, so = min(cand, key=lambda t: t[1]); sn = social(x, S, lam, eta, c)
    if np.all(xo > 1e-6):   # per-agent charges that make the optimum satisfy every first-order condition
        L = xo.sum(); zz = xo + S @ xo; tau_i = lam * (eta + L - zz) / (eta * zz ** 2) - c
        r = least_squares(foc_res, np.log(xo * rng.uniform(0.7, 1.4, N)), args=(S, lam, eta, c, tau_i), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        out['pers_price_dev'] = float(np.max(np.abs(np.exp(r.x) - xo) / xo)) if np.max(np.abs(r.fun)) < 1e-9 else None
        out['pers_price_min_net'] = float(np.min(c + tau_i))
    deg = (S > 0).sum(1)
    out.update(poa=sn / so, free_riders=int((x < 1e-9).sum()), corr_deg=float(np.corrcoef(deg, x)[0, 1]) if np.ptp(deg) > 0 else 0.0,
               x_ne=x.tolist(), x_opt=xo.tolist(), deg=deg.tolist())
    # best uniform charge
    def soc_tau(t):
        if c + t <= 0: return 1e18
        return social(ne(S, lam, eta, c + t), S, lam, eta, c)
    r = minimize_scalar(soc_tau, bounds=(-0.95 * c, 20), method='bounded', options={'xatol': 1e-10}); out['poa_uniform'] = r.fun / so
    return out

if __name__ == '__main__':
    from multiprocessing import Pool
    cfgs = [(k, N, sb, sd) for k in ('complete', 'ring', 'star', 'er', 'ba') for N in (20, 50) for sb in (0.05, 0.1, 0.2) for sd in range(5 if k in ('er', 'ba') else 1)]
    with Pool(16) as p: res = p.map(run, cfgs)
    json.dump(res, open(sys.argv[1], 'w')); print('done', len(res))
