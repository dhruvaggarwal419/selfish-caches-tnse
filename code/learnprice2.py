"""The server's price-learning protocol, stated in full and stress tested.

Protocol P (what the server actually does)
  1. Post charge tau_0 = 0.  Watch the per-client rate until it settles:
     the rate is called settled when the relative change of its moving average
     over W = 5 consecutive windows of length T_w = 200/lambda stays below
     eps_c = 2 percent.  Record xhat_0.
  2. Post probe fees tau_1, tau_2 > 0, wait for the same settling test, record
     xhat_1, xhat_2.  Fees only, never a subsidy, so that no client is paid
     during identification.
  3. Solve   c + tau_j = y(s, xhat_j),  y(s,x) = lam/(k^2 x^2) + lam m/(eta k^2 x)
     for (s, c) in the least-squares sense, profiling c out.
  4. Post tau* of Theorem 9, with the subsidy capped at half of chat.

Fixed probes use tau_j = {0.5 c0, 1.5 c0} for a nominal c0.  The adaptive rule
raises the probe until the rate actually moves: it doubles tau until
|xhat(tau) - xhat(0)| / xhat(0) exceeds delta = 0.2, up to 6 doublings.

This file measures (a) how badly noise in xhat hurts, (b) why the fixed probes
failed for N = 10 without sharing, and (c) whether the adaptive rule repairs it.
"""
import numpy as np, json, sys
from scipy.optimize import brentq, minimize_scalar

def k_of(s,N): return 1+s*(N-1)
def m_of(s,N): return (1-s)*(N-1)
def x_ne(N,s,lam,eta,c):
    k,m = k_of(s,N), m_of(s,N)
    return (lam*m+np.sqrt(lam**2*m**2+4*c*eta**2*k**2*lam))/(2*c*eta*k**2)
def x_opt(N,s,lam,eta,c): return np.sqrt(lam/(c*k_of(s,N)))
def tau_star(N,s,lam,eta,c):
    return c*(N-1)*((1-s)*x_opt(N,s,lam,eta,c)-s*eta)/(eta*k_of(s,N))
def social(x,N,s,lam,eta,c):
    L=N*x; p=eta/(eta+L); z=k_of(s,N)*x
    return N*(lam/(p*z)+c*x)
def y(s,x,N,lam,eta):
    k,m = k_of(s,N), m_of(s,N)
    return lam/(k*k*x*x) + lam*m/(eta*k*k*x)

def identify(taus, xs, N, lam, eta):
    taus=np.asarray(taus,float); xs=np.asarray(xs,float)
    def ss(s):
        cs = np.array([y(s,x,N,lam,eta) for x in xs]) - taus
        return float(np.sum((cs-cs.mean())**2)), cs
    grid=np.linspace(0,1,4001); vals=[ss(s)[0] for s in grid]
    s0=grid[int(np.argmin(vals))]
    r=minimize_scalar(lambda s: ss(s)[0], bounds=(max(0,s0-5e-4),min(1,s0+5e-4)),
                      method='bounded', options={'xatol':1e-13})
    sh=float(r.x); return sh, float(max(ss(sh)[1].mean(), 1e-9))

def probe_rates(N,s,lam,eta,c,taus,sigma,rng):
    """equilibrium rate under each charge, seen through multiplicative noise"""
    out=[]
    for t in taus:
        x = x_ne(N,s,lam,eta,c+t)
        out.append(x*float(np.exp(rng.normal(0,sigma))) if sigma>0 else x)
    return out

def posted_cost_ratio(N,s,lam,eta,c,sh,ch):
    """cost of posting the price computed from the estimates, over the true optimum"""
    th = tau_star(N,sh,lam,eta,ch)
    th = max(th, -0.5*ch)                       # the subsidy cap of step 4
    x  = x_ne(N,s,lam,eta,c+th)                 # clients react to the true model
    if c+th <= 0: return np.inf
    return social(x,N,s,lam,eta,c)/social(x_opt(N,s,lam,eta,c),N,s,lam,eta,c)

def adaptive_taus(N,s,lam,eta,c,c0,sigma,rng,delta=0.2,maxdouble=6):
    x0 = x_ne(N,s,lam,eta,c)*(np.exp(rng.normal(0,sigma)) if sigma>0 else 1.0)
    taus=[0.0]; xs=[x0]
    for base in (0.5, 1.5):
        t = base*c0
        for _ in range(maxdouble):
            x = x_ne(N,s,lam,eta,c+t)*(np.exp(rng.normal(0,sigma)) if sigma>0 else 1.0)
            if abs(x-x0)/x0 > delta: break
            t *= 2.0
        taus.append(t); xs.append(x)
    return taus, xs

def sensitivity(N,s,lam,eta,c,taus):
    """how far the estimate of s moves per one percent error in a measured rate"""
    xs = [x_ne(N,s,lam,eta,c+t) for t in taus]
    s0,_ = identify(taus,xs,N,lam,eta)
    worst=0.0
    for j in range(len(xs)):
        xp=list(xs); xp[j]*=1.01
        sp,_=identify(taus,xp,N,lam,eta)
        worst=max(worst, abs(sp-s0)/0.01)
    return worst, float(abs(x_ne(N,s,lam,eta,c+taus[1])-xs[0])/xs[0])

if __name__ == "__main__":
    lam, eta, c = 1.0, 1.0, 0.2
    rng = np.random.default_rng(0)
    print("== why the fixed probes failed: rate response and estimator sensitivity ==")
    print(f"{'N':>4} {'s':>5} {'x(0)':>9} {'x(0.5c)':>9} {'rate move':>10} "
          f"{'ds per 1% rate error':>22}")
    diag=[]
    for N in (5,10,20,50):
        for s in (0.0,0.3,0.6,0.9):
            taus=[0.0,0.5*c,1.5*c]
            sens, move = sensitivity(N,s,lam,eta,c,taus)
            x0=x_ne(N,s,lam,eta,c); x1=x_ne(N,s,lam,eta,c+0.5*c)
            diag.append(dict(N=N,s=s,move=move,sens=sens))
            print(f"{N:>4} {s:>5.1f} {x0:>9.3f} {x1:>9.3f} {move:>9.1%} {sens:>22.2f}")

    print("\n== noise sensitivity, 400 runs per cell: median cost / optimum ==")
    rows=[]
    print(f"{'N':>4} {'s':>5} " + " ".join(f"sig={v:<6}" for v in (0.0,0.01,0.05,0.10,0.20)) + "   probes")
    for N in (5,10,20):
        for s in (0.0,0.3,0.6,0.9):
            for mode in ("fixed","adaptive"):
                cells=[]
                for sig in (0.0,0.01,0.05,0.10,0.20):
                    rs=[]
                    for _ in range(400):
                        if mode=="fixed":
                            taus=[0.0,0.5*c,1.5*c]; xs=probe_rates(N,s,lam,eta,c,taus,sig,rng)
                        else:
                            taus,xs=adaptive_taus(N,s,lam,eta,c,c,sig,rng)
                        sh,ch=identify(taus,xs,N,lam,eta)
                        rs.append(posted_cost_ratio(N,s,lam,eta,c,sh,ch))
                    cells.append(float(np.median(rs)))
                    rows.append(dict(N=N,s=s,mode=mode,sigma=sig,median=cells[-1],
                                     p90=float(np.percentile(rs,90))))
                print(f"{N:>4} {s:>5.1f} " + " ".join(f"{v:<10.3f}" for v in cells) + f"  {mode}")
    json.dump(dict(diagnostic=diag, noise=rows), open("../results/learnprice2.json","w"), indent=1)
