"""Sharing networks: what the uniqueness condition really needs, and what happens
when it fails.

Equilibrium shares solve the LCP  y >= 0,  w = (I+S) y - 1 >= 0,  y'w = 0.
For symmetric S, (I+S) is a P-matrix exactly when it is positive definite, i.e.
lambda_min(S) > -1, so positive definiteness is not a convenience assumption but
the sharp condition.  The series  y = 1 - S1 + S^2 1 - ...  is a different claim:
it needs the spectral radius of S below one AND every agent fetching.
Here we measure lambda_min(S) and rho(S) for every network in the paper, and for
the ones outside the condition we look for several equilibria.
"""
import numpy as np, json, itertools
from scipy.optimize import brentq
np.seterr(all='ignore')

def graph(kind, N, sbar, rng):
    A = np.zeros((N, N))
    if kind == 'complete': A = 1 - np.eye(N)
    elif kind == 'ring':
        for i in range(N):
            A[i,(i+1)%N]=A[(i+1)%N,i]=A[i,(i+2)%N]=A[(i+2)%N,i]=1
    elif kind == 'star': A[0,1:]=A[1:,0]=1
    elif kind == 'er':
        while True:
            U = np.triu((rng.random((N,N)) < 0.2).astype(float),1); A = U+U.T
            if A.sum(1).min() > 0: break
    elif kind == 'ba':
        A[0,1]=A[1,0]=1
        for v in range(2,N):
            deg=A.sum(1)[:v]; tgt=rng.choice(v,size=min(2,v),replace=False,p=deg/deg.sum())
            A[v,tgt]=A[tgt,v]=1
    return A*sbar

def fb(a, b):                      # Fischer-Burmeister
    return np.sqrt(a*a+b*b) - a - b

def lcp_solve(S, y0, iters=500):
    """Semismooth Newton on FB(y, (I+S)y-1)=0; returns y or None."""
    n = len(S); M = np.eye(n)+S; y = y0.copy()
    for _ in range(iters):
        w = M@y - 1.0
        F = fb(y, w)
        if np.max(np.abs(F)) < 1e-12: break
        r = np.sqrt(y*y + w*w); r = np.where(r < 1e-14, 1e-14, r)
        da = y/r - 1.0; db = w/r - 1.0
        J = np.diag(da) + db[:,None]*M
        try: step = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError: return None
        t = 1.0
        for _ls in range(30):
            yn = y + t*step
            if np.max(np.abs(fb(yn, M@yn-1.0))) < np.max(np.abs(F))*(1-1e-4*t) + 1e-16: break
            t *= 0.5
        y = y + t*step
    w = M@y - 1.0
    if (np.min(y) > -1e-9 and np.min(w) > -1e-9 and abs(float(y@w)) < 1e-8
        and np.max(np.abs(fb(y, w))) < 1e-9):
        return np.maximum(y, 0.0)
    return None

def count_equilibria(S, rng, tries=400):
    sols = []
    n = len(S)
    starts = [np.ones(n)/(1+S.sum(1)), np.zeros(n), np.ones(n)]
    starts += [rng.uniform(0, 2, n) for _ in range(tries)]
    starts += [(rng.random(n) < 0.5).astype(float)*rng.uniform(0,2,n) for _ in range(tries)]
    for y0 in starts:
        y = lcp_solve(S, y0)
        if y is None: continue
        if not any(np.max(np.abs(y-u)) < 1e-6 for u in sols): sols.append(y)
    return sols

if __name__ == "__main__":
    rng = np.random.default_rng(3); rows = []
    for kind in ['complete','ring','er','ba','star']:
        for N in [20, 50]:
            for sbar in [0.05, 0.1, 0.2]:
                S = graph(kind, N, sbar, np.random.default_rng(100+N))
                ev = np.linalg.eigvalsh(S)
                lmin, rho = float(ev.min()), float(np.abs(ev).max())
                sols = count_equilibria(S, rng)
                rows.append(dict(kind=kind, N=N, s_e=sbar, lam_min=lmin, rho_S=rho,
                                 pd=bool(lmin > -1), series_ok=bool(rho < 1),
                                 n_equilibria=len(sols),
                                 idle=int((sols[0] < 1e-9).sum()) if sols else -1))
                print(f"{kind:9s} N={N:3d} s_e={sbar:4.2f}  lam_min(S)={lmin:7.3f}  rho(S)={rho:6.3f}  "
                      f"I+S PD={str(lmin>-1):5s}  series valid={str(rho<1):5s}  "
                      f"equilibria found={len(sols)}")
    json.dump(rows, open("../results/net2.json","w"), indent=1)
    nd = [r for r in rows if not r['pd']]
    print(f"\nnetworks outside the positive-definite condition: {len(nd)} of {len(rows)}")
    for r in nd: print("   ", r['kind'], r['N'], r['s_e'], "equilibria found:", r['n_equilibria'])
    ns = [r for r in rows if r['pd'] and not r['series_ok']]
    print(f"networks where I+S is PD but the Neumann series does not converge: {len(ns)}")
    for r in ns: print("   ", r['kind'], r['N'], r['s_e'], "rho(S)=", round(r['rho_S'],3))
