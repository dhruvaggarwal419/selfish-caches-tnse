"""Does the drift of best-response dynamics near s=1 change the AGGREGATE rate,
or only who fetches?  (The s=1 degeneracy of Theorem 1 predicts the latter.)"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from multiobj3 import inner
np.seterr(all='ignore')

def best_reply_total(Lm_oth, s, w, lam, eta, c, hi):
    v = Lm_oth.sum()
    def g(t):
        val,_ = inner(max(t,1e-15), Lm_oth, s, w, lam); return val*(eta+t+v)/eta + c*t
    r = minimize_scalar(g, bounds=(1e-12, hi), method='bounded', options={'xatol':1e-14})
    val, x = inner(r.x, Lm_oth, s, w, lam)
    return r.x, x

for s in (0.9, 0.98, 0.999):
    rng = np.random.default_rng(11); N, M = 5, 3
    w = rng.uniform(.2,3,M); lam = rng.uniform(.2,3,M); eta=2.0; c=0.2
    S = float(np.sum(np.sqrt(w*lam))); share=np.sqrt(w*lam)/S; leff=S**2
    k, m = 1+s*(N-1), (1-s)*(N-1)
    t_pred=(leff*m+np.sqrt(leff**2*m**2+4*c*eta**2*k**2*leff))/(2*c*eta*k**2)
    X = np.tile(t_pred*share,(N,1))
    for trial in range(3):
        Y = X*rng.uniform(0.2, 5.0, (N,1))             # asymmetric start, same split
        for sweep in range(400):
            Yo=Y.copy()
            for i in range(N):
                oth = np.delete(Y,i,0).sum(0)
                t,xi = best_reply_total(oth, s, w, lam, eta, c, 100*t_pred)
                Y[i]=xi
            if np.max(np.abs(Y-Yo)) < 1e-13*t_pred: break
        split_err = np.max(np.abs(Y/Y.sum(1,keepdims=True) - share))
        print(f"s={s:6.3f} trial {trial}: total rate {Y.sum():.8f} vs predicted {N*t_pred:.8f} "
              f"(rel {abs(Y.sum()-N*t_pred)/(N*t_pred):.2e}), "
              f"per-agent spread {np.ptp(Y.sum(1))/t_pred:.2e}, split error {split_err:.2e}, sweeps {sweep+1}")
