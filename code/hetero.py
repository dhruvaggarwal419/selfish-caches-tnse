"""Unequal request costs c_i (shedding server). Checks: unique NE via z(L) characterization, free-rider cutoff,
personalized price implements optimum, best uniform price gap."""
import numpy as np
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar
from experiments import het_ne_pool, het_soc

def foc_res(z, cs, s, lam, eta):
    x = np.exp(z); L = x.sum(); zi = x + s * (L - x)
    return lam * (eta + L - zi) / (eta * zi ** 2) / cs - 1
def opt_profile(cs, s, lam, eta, x0):
    res = minimize(lambda z: het_soc(np.exp(z), cs, s, lam, eta), np.log(x0), method='L-BFGS-B', options=dict(ftol=1e-15, gtol=1e-12, maxiter=20000))
    return np.exp(res.x), res.fun
def personal_price(xo, cs, s, lam, eta):
    """tau_i that makes xo satisfy every agent's FOC: lam(eta+L-z_i)/(eta z_i^2) = c_i + tau_i."""
    L = xo.sum(); zi = xo + s * (L - xo); return lam * (eta + L - zi) / (eta * zi ** 2) - cs
def ne_with_price(cs, s, lam, eta): return het_ne_pool(cs, s, lam, eta)

if __name__ == '__main__':
    rng = np.random.default_rng(3); lam, eta = 1.0, 1.0; rows = []
    worst_unique = 0; worst_pers = 0
    for trial in range(40):
        N = int(rng.choice([3, 5, 10])); s = float(rng.uniform(0, 0.95)); cs = 0.2 * np.exp(rng.uniform(-1.5, 1.5, N))
        xn = het_ne_pool(cs, s, lam, eta)
        # (1) uniqueness: interior FOC solutions from random starts equal the characterised NE (only if all interior)
        if np.all(xn > 1e-8):
            for t in range(3):
                sol = least_squares(foc_res, np.log(xn * rng.uniform(0.3, 3, N)), args=(cs, s, lam, eta), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
                if np.max(np.abs(sol.fun)) < 1e-9: worst_unique = max(worst_unique, np.max(np.abs(np.exp(sol.x) - xn) / xn))
        # (2) ordering: cheaper agents fetch weakly more
        order_ok = bool(np.all(np.diff(xn[np.argsort(cs)]) <= 1e-9))
        # (3) personalized price implements the optimum (when optimum is interior)
        xo, so = opt_profile(cs, s, lam, eta, np.maximum(xn, 1e-3))
        tau = personal_price(xo, cs, s, lam, eta)
        xp = het_ne_pool(cs + tau, s, lam, eta) if np.all(cs + tau > 0) else None
        if xp is not None and np.all(xo > 1e-6): worst_pers = max(worst_pers, np.max(np.abs(xp - xo) / xo))
        # (4) best uniform extra price
        def soc_u(t):
            if np.any(cs + t <= 0): return 1e18
            return het_soc(het_ne_pool(cs + t, s, lam, eta), cs, s, lam, eta)
        lo = -0.99 * cs.min(); r = minimize_scalar(soc_u, bounds=(lo, 50), method='bounded', options={'xatol': 1e-10})
        rows.append(dict(N=N, s=s, poa_none=het_soc(xn, cs, s, lam, eta) / so, poa_uniform=r.fun / so, order_ok=order_ok,
                         free_riders=int(np.sum(xn < 1e-8)), tau_spread=float(np.ptp(tau))))
    print('uniqueness max rel err', worst_unique, '| personalized price max rel err', worst_pers)
    print('ordering ok in all:', all(r['order_ok'] for r in rows), '| cases with free riders:', sum(r['free_riders'] > 0 for r in rows))
    u = np.array([r['poa_uniform'] for r in rows]); n0 = np.array([r['poa_none'] for r in rows])
    print('no price PoA median %.3f max %.3f | best uniform price median %.4f max %.4f' % (np.median(n0), n0.max(), np.median(u), u.max()))
