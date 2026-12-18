"""Multi-object game: agent i fetches object m at rate x_im; one shared server p(L), L = sum of all rates.
Cost_i = sum_m w_m lam_m / r_im + c sum_m x_im,  r_im = p(L) (x_im + s L_{-i,m}).
Claim: NE and optimum split each agent's rate across objects in proportion to sqrt(w_m lam_m), and the totals equal
the one-object game with lam_eff = (sum_m sqrt(w_m lam_m))^2."""
import numpy as np
from scipy.optimize import least_squares, minimize
import theory as T1

def foc(z, N, M, s, w, lam, eta, c):
    x = np.exp(z).reshape(N, M); L = x.sum(); P = eta / (eta + L); dP = -eta / (eta + L) ** 2
    Lm = x.sum(0); Z = x + s * (Lm[None, :] - x); R = P * Z
    out = np.empty((N, M))
    for i in range(N):
        for m in range(M):
            # d r_{i m'} / d x_{i m} = dP * Z_{i m'} + P * [m'==m]
            dr = dP * Z[i] ; dr[m] += P
            out[i, m] = (np.sum(w * lam * dr / R[i] ** 2) - c) / c
    return out.ravel()

def social(z, N, M, s, w, lam, eta, c):
    x = np.exp(z).reshape(N, M); L = x.sum(); P = eta / (eta + L); Lm = x.sum(0); Z = x + s * (Lm[None, :] - x)
    return float(np.sum(w * lam / (P * Z)) + c * L)

if __name__ == '__main__':
    rng = np.random.default_rng(0); worst = 0
    for trial in range(12):
        N = int(rng.integers(2, 6)); M = int(rng.integers(2, 5)); s = float(rng.uniform(0, 0.95))
        w = rng.uniform(0.2, 3, M); lam = rng.uniform(0.2, 3, M); eta = float(rng.uniform(0.5, 4)); c = float(rng.uniform(0.05, 0.5))
        S = np.sum(np.sqrt(w * lam)); share = np.sqrt(w * lam) / S; Leff = S ** 2
        Xne = T1.x_ne(N, s, Leff, eta, c); Xo = T1.x_opt(N, s, Leff, eta, c)
        pred_ne = np.tile(Xne * share, (N, 1)); pred_o = np.tile(Xo * share, (N, 1))
        for t in range(4):   # brute-force NE from random starts
            sol = least_squares(foc, np.log(rng.uniform(0.3, 3, N * M) * pred_ne.ravel()), args=(N, M, s, w, lam, eta, c), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=50000)
            if np.max(np.abs(sol.fun)) < 1e-7:
                worst = max(worst, np.max(np.abs(np.exp(sol.x) - pred_ne.ravel()) / pred_ne.ravel()))
        res = minimize(social, np.log(pred_o.ravel() * rng.uniform(0.5, 2, N * M)), args=(N, M, s, w, lam, eta, c), method='L-BFGS-B', options=dict(ftol=1e-15, gtol=1e-12, maxiter=20000))
        worst = max(worst, max(0, social(np.log(pred_o.ravel()), N, M, s, w, lam, eta, c) - res.fun) / res.fun)
        print(trial, N, M, round(s, 3), 'ok so far, worst rel err', worst)
    print('MAX', worst)
