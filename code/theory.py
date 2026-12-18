"""Closed forms for the selfish-cache game and checks against numerics.
Model: N agents, object changes at Poisson rate lam. Agent i fetches at rate x_i.
Shared loss server, capacity eta: a fetch succeeds w.p. eta/(eta+L), L = sum x.
A success by j != i refreshes i w.p. s.  r_i = eta (x_i + s L_{-i}) / (eta + L).
Version age E[X_i] = lam / r_i.  Cost_i = lam/r_i + c x_i.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq

def k_m(N, s): return 1 + s * (N - 1), (1 - s) * (N - 1)

def x_ne(N, s, lam, eta, c):              # symmetric NE, shared pool
    k, m = k_m(N, s)
    return (lam * m + np.sqrt((lam * m) ** 2 + 4 * c * eta**2 * k**2 * lam)) / (2 * c * eta * k**2)

def x_opt(N, s, lam, eta, c):             # social optimum (symmetric, by Jensen)
    k, _ = k_m(N, s); return np.sqrt(lam / (c * k))

def x_ne_quota(N, s, lam, eta, c):        # NE with equal private quotas eta/N
    k, _ = k_m(N, s); return np.sqrt(lam / c) / k

def cost(x, N, s, lam, eta, c):           # per-agent cost at symmetric profile (pool or quota: same)
    k, _ = k_m(N, s); return lam / (k * x) + lam * N / (eta * k) + c * x

def age(x, N, s, lam, eta):
    k, _ = k_m(N, s); return lam / (k * x) + lam * N / (eta * k)

def poa(N, s, lam, eta, c, quota=False):
    xn = x_ne_quota(N, s, lam, eta, c) if quota else x_ne(N, s, lam, eta, c)
    return cost(xn, N, s, lam, eta, c) / cost(x_opt(N, s, lam, eta, c), N, s, lam, eta, c)

def s_star(N, lam, eta, c):               # NE = OPT:  eta s = (1-s) sqrt(lam/(c k))
    f = lambda s: eta * s - (1 - s) * x_opt(N, s, lam, eta, c)
    return brentq(f, 1e-12, 1 - 1e-12)

def tax(N, s, lam, eta, c):               # per-request charge to add so NE = OPT
    k, m = k_m(N, s); xo = x_opt(N, s, lam, eta, c)
    return c * (N - 1) * ((1 - s) * xo - s * eta) / (eta * k)

# ---- numerical best response (no closed form used) ----
def cost_i_pool(xi, xo_sum, s, lam, eta, c):
    r = eta * (xi + s * xo_sum) / (eta + xi + xo_sum); return lam / r + c * xi
def cost_i_quota(xi, xo, N, s, lam, eta, c):
    a = lambda x: (eta / N) * x / (eta / N + x)
    r = a(xi) + s * (N - 1) * a(xo); return lam / r + c * xi
def br(f):
    return minimize_scalar(f, bounds=(1e-9, 1e4), method='bounded', options={'xatol': 1e-12}).x

if __name__ == "__main__":
    rng = np.random.default_rng(0); worst = 0
    for _ in range(300):
        N = int(rng.integers(2, 40)); s = rng.uniform(0, 1); lam = rng.uniform(.2, 5)
        eta = rng.uniform(.2, 10); c = 10 ** rng.uniform(-2, 0.5)
        xn = x_ne(N, s, lam, eta, c)
        e1 = abs(br(lambda y: cost_i_pool(y, (N - 1) * xn, s, lam, eta, c)) - xn) / xn   # NE check
        xq = x_ne_quota(N, s, lam, eta, c)
        e2 = abs(br(lambda y: cost_i_quota(y, xq, N, s, lam, eta, c)) - xq) / xq
        xo = x_opt(N, s, lam, eta, c)
        e3 = abs(br(lambda y: cost(y, N, s, lam, eta, c)) - xo) / xo
        # random asymmetric profiles never beat the symmetric optimum
        xs = rng.uniform(.01, 3, N) * xo; L = xs.sum()
        soc = sum(lam * (eta + L) / (eta * (x + s * (L - x))) + c * x for x in xs)
        e4 = max(0, N * cost(xo, N, s, lam, eta, c) - soc)
        # tax restores optimum
        e5 = abs(x_ne(N, s, lam, eta, c + tax(N, s, lam, eta, c)) - xo) / xo
        worst = max(worst, e1, e2, e3, e4, e5)
    print("max relative error over 300 random cases:", worst)
    print("s=0 PoA vs N (lam=1,eta=1,c=.5):", [round(poa(N, 0, 1, 1, .5), 4) for N in (2, 10, 100, 1000, 10**5)])
    print("sup PoA s=0 over grid:", max(poa(N, 0, 1, eta, c) for N in (2, 5, 20, 100, 1000, 10**4) for eta in np.logspace(-2, 2, 30) for c in np.logspace(-3, 2, 30)))
    print("s*(N) lam=eta=c=1:", [round(s_star(N, 1, 1, 1), 4) for N in (2, 5, 10, 50, 200)])
