"""Fast, exact version of the many-objects check.

The revision proves:  for a fixed own total rate t, sum_l z_il = (1-s) t + s L
is independent of the split, so by Cauchy-Schwarz
    phi(t) := min_split sum_l w_l lam_l / z_il  >=  S^2 / ((1-s) t + s L),
with equality exactly when z_il is proportional to sqrt(w_l lam_l) and that
split is feasible.  Hence the M-object best reply is bounded below by the
one-object best reply with lam_eff = S^2, which is convex (Lemma 2); the two
agree at the candidate profile, so the candidate is a GLOBAL best reply.

This script checks (a) the sandwich, (b) global optimality by a dense scan,
(c) whether the aggregate rate is still pinned down when s is close to 1.
"""
import numpy as np, json
from scipy.optimize import minimize, brentq
np.seterr(all='ignore')

def inner(t, Lm_oth, s, w, lam):
    """min_x>=0, sum x = t  of  sum_l w_l lam_l / (x_l + s Lm_oth_l).  Water filling."""
    a = w*lam; b = s*Lm_oth                      # z_l = x_l + b_l,  sum z = t + sum b
    f = lambda nu: np.sum(np.maximum(b, np.sqrt(a/nu))) - (t + b.sum())
    lo, hi = 1e-18, 1.0                          # bracket the multiplier nu, then bisect
    while f(hi) > 0:
        hi *= 4.0
        if hi > 1e300: return np.inf, None
    while f(lo) < 0:
        lo /= 4.0
        if lo < 1e-300: return np.inf, None
    nu = brentq(f, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=500)
    z = np.maximum(b, np.sqrt(a/nu))
    return float(np.sum(a/z)), z - b

def run(seed, N, M, s):
    rng = np.random.default_rng(seed)
    w  = rng.uniform(0.2,3,M); lam = rng.uniform(0.2,3,M)
    eta= float(rng.uniform(0.5,4)); c = float(rng.uniform(0.05,0.5))
    S  = float(np.sum(np.sqrt(w*lam))); share = np.sqrt(w*lam)/S; leff = S**2
    k  = 1+s*(N-1); m = (1-s)*(N-1)
    t_pred = (leff*m + np.sqrt(leff**2*m**2 + 4*c*eta**2*k**2*leff))/(2*c*eta*k**2)
    X = np.tile(t_pred*share, (N,1))
    Lm_oth = X[1:].sum(0); v = Lm_oth.sum()

    def g(t):                                    # agent 0's cost at own total rate t
        val, _ = inner(t, Lm_oth, s, w, lam)
        L = t + v
        return val*(eta+L)/eta + c*t
    def ghat(t):                                 # one-object lower bound, lam_eff = S^2
        z = (1-s)*t + s*(t+v); L = t+v
        return leff/z*(eta+L)/eta + c*t

    ts = np.unique(np.concatenate([np.linspace(1e-6, 20*t_pred, 4000), [t_pred]]))
    G  = np.array([g(t) for t in ts]); GH = np.array([ghat(t) for t in ts])
    sandwich = float(np.min(G-GH))               # must be >= 0
    tight    = float(g(t_pred)-ghat(t_pred))     # must be ~0
    gain     = float((g(t_pred) - G.min())/abs(g(t_pred)))
    t_best   = float(ts[G.argmin()])
    return dict(seed=seed,N=N,M=M,s=round(s,4), sandwich=sandwich, tight=tight,
                gain=gain, t_rel_err=float(abs(t_best-t_pred)/t_pred))

if __name__ == "__main__":
    rows=[]; j=0
    for N in (2,3,5,10,20):
        for M in (2,3,5,8):
            for s in (0.0,0.1,0.3,0.6,0.9,0.98,0.999):
                j+=1; rows.append(run(2000+j,N,M,s))
    print(f"settings tested                                : {len(rows)}")
    print(f"min of  phi(t)-lower bound  (must be >= 0)     : {min(r['sandwich'] for r in rows):.3e}")
    print(f"max gap at the candidate    (must be ~ 0)      : {max(abs(r['tight']) for r in rows):.3e}")
    print(f"max gain from any deviation (must be ~ 0)      : {max(r['gain'] for r in rows):.3e}")
    print(f"max relative error in the best own total rate  : {max(r['t_rel_err'] for r in rows):.3e}")
    for s in (0.9,0.98,0.999):
        sub=[r for r in rows if r['s']==s]
        print(f"   at s={s}: max deviation gain {max(r['gain'] for r in sub):.2e}, "
              f"max rate error {max(r['t_rel_err'] for r in sub):.2e}")
    json.dump(rows, open("../results/multiobj3.json","w"), indent=1)
