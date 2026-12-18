"""Many objects: global best-reply test and a search for boundary equilibria.

Claim proved in the revision: for a fixed own total rate t, an agent's reachable
total  sum_l z_il = (1-s) t + s L  does not depend on how it splits t across
objects, so Cauchy-Schwarz gives  min_split sum_l w_l lam_l / z_il = S^2 / ((1-s)t + sL)
with S = sum_l sqrt(w_l lam_l), attained at z_il proportional to sqrt(w_l lam_l).
The M-object best reply is therefore sandwiched by the one-object best reply with
lam_eff = S^2, which is convex by Lemma 2.  Here we check that numerically and
look for equilibria in which some agent skips some object.
"""
import numpy as np, json, itertools
from scipy.optimize import minimize, brentq
np.seterr(all='ignore')

def p_of(L, eta): return eta/(eta+L)

def cost_i(xi, Xothers, s, w, lam, eta, c):
    """Cost of agent i with own vector xi (length M), others fixed."""
    Lm_oth = Xothers.sum(0)
    L = xi.sum() + Lm_oth.sum()
    z  = xi + s*Lm_oth
    if np.any(z <= 0): return 1e18
    return float(np.sum(w*lam/(p_of(L,eta)*z)) + c*xi.sum())

def one_object_ne(N, s, lam_eff, eta, c):
    k = 1+s*(N-1); m = (1-s)*(N-1)
    return (lam_eff*m + np.sqrt(lam_eff**2*m**2 + 4*c*eta**2*k**2*lam_eff))/(2*c*eta*k**2)

def best_reply(Xothers, s, w, lam, eta, c, M, n_starts=40, rng=None):
    """Global-ish minimisation of agent i's cost over its whole rate vector."""
    rng = rng or np.random.default_rng(0)
    best = (1e18, None)
    scale = max(Xothers.mean(), 1e-3)
    starts = [np.full(M, scale)]
    for _ in range(n_starts):
        v = rng.uniform(0, 6*scale, M)
        if rng.random() < 0.4:                     # starts that skip objects
            v[rng.integers(0, M, size=rng.integers(1, M))] = 0.0
        starts.append(v)
    for s0 in starts:
        r = minimize(cost_i, s0, args=(Xothers, s, w, lam, eta, c), method='L-BFGS-B',
                     bounds=[(0.0, None)]*M, options=dict(ftol=1e-16, gtol=1e-14, maxiter=20000))
        if r.fun < best[0]: best = (float(r.fun), r.x.copy())
    return best

def run(seed, N, M, s, verbose=False):
    rng = np.random.default_rng(seed)
    w   = rng.uniform(0.2, 3.0, M); lam = rng.uniform(0.2, 3.0, M)
    eta = float(rng.uniform(0.5, 4.0)); c = float(rng.uniform(0.05, 0.5))
    S = float(np.sum(np.sqrt(w*lam))); share = np.sqrt(w*lam)/S
    t_pred = one_object_ne(N, s, S**2, eta, c)
    X = np.tile(t_pred*share, (N, 1))

    # (a) is the predicted profile a global best reply for agent 0?
    f0 = cost_i(X[0], X[1:], s, w, lam, eta, c)
    fb, xb = best_reply(X[1:], s, w, lam, eta, c, M, rng=rng)
    gain = (f0-fb)/abs(f0)

    # (b) best-response dynamics from random, asymmetric, partly-zero starts
    conv, skipped = [], 0
    for trial in range(3):
        Y = rng.uniform(0.01, 4.0*t_pred, (N, M))
        if trial: Y[rng.integers(0,N,size=N//2+1)[:,None], rng.integers(0,M,size=1)] = 0.0
        for sweep in range(60):
            Yo = Y.copy()
            for i in range(N):
                _, xi = best_reply(np.delete(Y, i, 0), s, w, lam, eta, c, M, n_starts=8, rng=rng)
                Y[i] = xi
            if np.max(np.abs(Y-Yo)) < 1e-10*max(1,t_pred): break
        conv.append(float(np.max(np.abs(Y-X)/np.maximum(X,1e-12))))
        skipped += int(np.sum(Y < 1e-9))
    return dict(seed=seed, N=N, M=M, s=round(s,3), br_gain=float(gain),
                bd_dev=float(max(conv)), zeros_found=skipped)

if __name__ == "__main__":
    rng = np.random.default_rng(7); rows = []
    grid = [(N, M, s) for N in (2,3,5) for M in (2,3,4) for s in (0.0, 0.3, 0.6, 0.9, 0.98)]
    for j,(N,M,s) in enumerate(grid):
        r = run(1000+j, N, M, s); rows.append(r)
        print(f"N={N} M={M} s={s:4.2f}  best-reply gain={r['br_gain']:.2e}  "
              f"BR-dynamics dev from predicted={r['bd_dev']:.2e}  zeros={r['zeros_found']}")
    print("\nmax best-reply gain  :", max(r['br_gain'] for r in rows))
    print("max deviation of BR dynamics from the predicted profile:",
          max(r['bd_dev'] for r in rows))
    print("equilibria with a skipped object:", sum(r['zeros_found'] for r in rows))
    json.dump(rows, open("../results/multiobj2.json","w"), indent=1)
