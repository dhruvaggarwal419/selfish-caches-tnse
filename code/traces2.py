"""RQ6 on real edit histories, with a held-out split and a trace-based benchmark.

Dividing a trace cost by the cost at the rate the theory calls optimal makes
some entries one by construction, because the denominator is then the output
of the rule being scored.  This version avoids that:

  * The change rate is fitted on the FIRST half of each page's history.  Every
    rule that needs lambda uses the fitted value, never the true rate of the
    second half.
  * The second half is replayed, and the denominator is a benchmark optimised
    ON THE REPLAYED SECOND HALF by a grid search over the common rate.  That
    benchmark sees the test data, so it is an oracle and no rule can beat it,
    but it is not the output of any rule being scored.

Both the theory denominator and the trace oracle are reported, so the gap
between them is visible.
"""
import os, json, numpy as np, collections, sys
from multiprocessing import Pool
from datetime import datetime
from scipy.optimize import brentq

LAM_UNIT = 1.0        # rates are measured in units of the fitted change rate
ETA, C, N = 1.0, 0.2, 10

def k_of(s): return 1+s*(N-1)
def x_ne(s, lam, eta, c):
    k, m = k_of(s), (1-s)*(N-1)
    return (lam*m+np.sqrt(lam**2*m**2+4*c*eta**2*k**2*lam))/(2*c*eta*k**2)
def x_opt(s, lam, eta, c): return np.sqrt(lam/(c*k_of(s)))
def x_quota(s, lam, eta, c):
    k=k_of(s); e=eta/N
    return brentq(lambda x: lam*(e/(e+x))**2 - c*(k*x*e/(e+x))**2, 1e-12, 1e7, xtol=1e-14)
def tau_star(s, lam, eta, c):
    return c*(N-1)*((1-s)*x_opt(s,lam,eta,c)-s*eta)/(eta*k_of(s))
def s_star(lam, eta, c):
    f=lambda s: x_ne(s,lam,eta,c)-x_opt(s,lam,eta,c)
    if f(1e-9)<=0: return 0.0
    if f(1-1e-9)>=0: return 1.0
    return brentq(f,1e-9,1-1e-9,xtol=1e-13)

def replay(ctimes, x, s, eta, c, T, seed, quota=False):
    """Replay one page's real edit times against N clients that fetch at rate x.

    Rejections are independent coin flips, so only accepted requests are drawn.
    """
    rng = np.random.default_rng(seed)
    xs = np.full(N, x)
    if quota:
        e = eta/N; acc = xs*(e/(e+xs))
    else:
        acc = xs*(eta/(eta+xs.sum()))
    A = acc.sum()
    n = rng.poisson(A*T)
    ft = np.sort(rng.uniform(0, T, n))
    who = rng.choice(N, n, p=acc/A) if n else np.array([], int)
    copy = np.zeros(N, np.int64); area = np.zeros(N)
    ver = 0; last = 0.0; ci = 0
    for j in range(n):
        tt = ft[j]
        while ci < len(ctimes) and ctimes[ci] <= tt:
            area += (ver-copy)*(ctimes[ci]-last); last = ctimes[ci]; ver += 1; ci += 1
        area += (ver-copy)*(tt-last); last = tt
        i = who[j]; copy[i] = ver
        sh = rng.random(N) < s; sh[i] = False
        copy[sh] = np.maximum(copy[sh], ver)
    while ci < len(ctimes):
        area += (ver-copy)*(ctimes[ci]-last); last = ctimes[ci]; ver += 1; ci += 1
    area += (ver-copy)*(T-last)
    return float(area.sum()/T + c*xs.sum())

def one(job):
    page, ts, s = job
    t = np.array(sorted(datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ").timestamp() for v in ts))
    t -= t[0]
    half = len(t)//2
    t_tr, t_te = t[:half], t[half:]
    T_tr = t_tr[-1]-t_tr[0]; T_te = t_te[-1]-t_te[0]
    if T_tr <= 0 or T_te <= 0: return None
    lam_tr = (len(t_tr)-1)/T_tr          # fitted on the training half only
    lam_te = (len(t_te)-1)/T_te          # true rate of the held-out half, for reporting only
    # work in units where the FITTED rate is one
    ct = (t_te - t_te[0])*lam_tr
    T  = T_te*lam_tr
    eta, c = ETA, C
    rules = {
        "Shared pool, no charge": (x_ne(s,1.0,eta,c), False),
        "Equal per-client quotas": (x_quota(s,1.0,eta,c), True),
        "Charge of Theorem 9":    (x_ne(s,1.0,eta,c+tau_star(s,1.0,eta,c)), False),
    }
    out = dict(page=page, s=s, lam_train=lam_tr, lam_test=lam_te,
               drift=float(lam_te/lam_tr), costs={})
    for name,(x,q) in rules.items():
        out["costs"][name] = float(np.mean([replay(ct,x,s,eta,c,T,seed,q) for seed in range(3)]))
    # benchmark 1: theory optimum under the fitted rate
    out["costs"]["Optimum from the fitted rate"] = float(np.mean(
        [replay(ct,x_opt(s,1.0,eta,c),s,eta,c,T,seed) for seed in range(3)]))
    # benchmark 2: oracle tuned on the replayed held-out trace itself
    grid = np.exp(np.linspace(np.log(0.05), np.log(60), 30))
    vals = [np.mean([replay(ct,float(x),s,eta,c,T,seed) for seed in range(3)]) for x in grid]
    j = int(np.argmin(vals))
    out["costs"]["Oracle tuned on the held-out trace"] = float(vals[j])
    out["oracle_rate"] = float(grid[j])
    return out

if __name__ == "__main__":
    data = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "wiki_snapshot_20261002.json")))
    pages = [(p, v["ts"]) for p, v in data.items() if len(v["ts"]) >= 500]
    ss = s_star(1.0, ETA, C)
    jobs = [(p, ts, s) for p, ts in pages for s in (0.0, round(ss,4), 1.0)]
    print(f"pages: {len(pages)}   s values: 0, {ss:.4f} (s*), 1")
    with Pool(9) as pool: res = [r for r in pool.map(one, jobs) if r]
    json.dump(res, open("../results/traces2.json","w"), indent=1)
    drift = np.array([r["drift"] for r in res])
    print(f"change rate of the held-out half divided by the fitted rate: "
          f"median {np.median(drift):.3f}, quartiles {np.percentile(drift,25):.3f} to {np.percentile(drift,75):.3f}")
    names = ["Shared pool, no charge","Equal per-client quotas","Charge of Theorem 9",
             "Optimum from the fitted rate"]
    for s in (0.0, round(ss,4), 1.0):
        sub = [r for r in res if r["s"]==s]
        print(f"\n s = {s}   ({len(sub)} pages)")
        print(f"   {'rule':38s} {'/ oracle':>10s} {'/ fitted optimum':>18s}")
        for nm in names:
            a = np.array([r["costs"][nm]/r["costs"]["Oracle tuned on the held-out trace"] for r in sub])
            b = np.array([r["costs"][nm]/r["costs"]["Optimum from the fitted rate"] for r in sub])
            print(f"   {nm:38s} {np.median(a):10.3f} {np.median(b):18.3f}")
        orc = np.array([r["oracle_rate"] for r in sub])
        print(f"   oracle rate on the trace: median {np.median(orc):.3f}, "
              f"theory optimum from the fitted rate {x_opt(s,1.0,ETA,C):.3f}")
