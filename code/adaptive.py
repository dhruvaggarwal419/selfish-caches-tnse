"""Adaptive price: server knows lam, eta, N; does not know s or c. It posts two probe prices, reads the
settled per-agent rate x(tau), solves (c + tau) = lam/(k^2 x^2) + lam m/(eta k^2 x) for (s, c), then posts tau*."""
import numpy as np
from scipy.optimize import brentq
import theory as T

def y(s, x, N, lam, eta):
    k = 1 + s * (N - 1); m = (1 - s) * (N - 1)
    return lam / (k * k * x * x) + lam * m / (eta * k * k * x)
def identify(taus, xs, N, lam, eta):
    """least-squares over s of the residuals of c + tau_j = y(s, x_j); c is profiled out."""
    taus = np.asarray(taus); xs = np.asarray(xs)
    def resid(s):
        ys = np.array([y(s, x, N, lam, eta) for x in xs]); cs = ys - taus
        return cs, float(np.sum((cs - cs.mean()) ** 2))
    grid = np.linspace(0, 1, 2001); vals = [resid(s)[1] for s in grid]; s0 = grid[int(np.argmin(vals))]
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda s: resid(s)[1], bounds=(max(0, s0 - 1e-3), min(1, s0 + 1e-3)), method='bounded', options={'xatol': 1e-12})
    s_hat = float(r.x); c_hat = float(resid(s_hat)[0].mean()); return s_hat, c_hat
def tau_star(N, s, lam, eta, c): return T.tax(N, s, lam, eta, c)

if __name__ == '__main__':
    # identifiability with exact equilibrium rates
    rng = np.random.default_rng(0); worst = 0
    for _ in range(200):
        N = int(rng.integers(2, 200)); s = rng.uniform(0, 1); lam = 1.0; eta = rng.uniform(.2, 5); c = 10 ** rng.uniform(-2, 0)
        taus = [0.0, 0.5 * c if rng.random() < .5 else -0.3 * c]
        xs = [T.x_ne(N, s, lam, eta, c + t) for t in taus]
        sh, ch = identify(taus, xs, N, lam, eta)
        worst = max(worst, abs(sh - s), abs(ch - c) / c)
    print('identification error with exact rates (max over 200):', worst)
    # uniqueness of the s-root: is the residual curve single-dipped? check sign changes of y1-y2-(tau1-tau2)
    bad = 0
    for _ in range(300):
        N = int(rng.integers(2, 200)); s = rng.uniform(0, 1); lam = 1.0; eta = rng.uniform(.2, 5); c = 10 ** rng.uniform(-2, 0)
        t2 = 0.5 * c; x1 = T.x_ne(N, s, lam, eta, c); x2 = T.x_ne(N, s, lam, eta, c + t2)
        g = np.array([y(q, x1, N, lam, eta) - y(q, x2, N, lam, eta) - (0 - t2) for q in np.linspace(0, 1, 4001)])
        bad += int(np.sum(np.diff(np.sign(g)) != 0) != 1)
    print('cases where the s-equation has != 1 root:', bad, 'of 300')
