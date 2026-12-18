"""RQ5. Every benchmark is recomputed under the same rate limiter.

A reviewer pointed out that the first version compared the behaviour under one
limiter against an optimum derived for random load shedding.  Here the
equilibrium, the social optimum, the best single flat charge and the exact
charge are all computed under whichever limiter is in force.
"""
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from theory2 import LIMITERS

LAM, ETA, C = 1.0, 1.0, 0.2

def age(xi, xrest, s, N, p):
    """version age of one agent given its own rate and the common rate of the rest"""
    L = xi + (N-1)*xrest
    z = xi + s*(N-1)*xrest
    return LAM/(p(L, ETA)*max(z, 1e-12))

def own_cost(xi, xrest, s, N, p, tau=0.0):
    return age(xi, xrest, s, N, p) + (C+tau)*xi

def social(x, s, N, p):
    return N*(age(x, x, s, N, p) + C*x)

def best_reply(xrest, s, N, p, tau=0.0):
    f = lambda lx: own_cost(np.exp(lx), xrest, s, N, p, tau)
    r = minimize_scalar(f, bounds=(np.log(1e-8), np.log(1e6)), method="bounded",
                        options=dict(xatol=1e-10))
    return float(np.exp(r.x))

def equilibrium(s, N, p, tau=0.0):
    """Symmetric equilibrium rate.

    Best-reply iteration does not work here.  With heavy sharing the best
    reply has slope about -(N-1), so the iteration walks to the boundary even
    though an interior fixed point exists.  We solve the first-order condition
    of a symmetric profile directly and then check that no agent wants to move.
    """
    def g(x):                      # derivative of own cost at x_i = x
        h = x*1e-6
        return (own_cost(x+h, x, s, N, p, tau) - own_cost(x-h, x, s, N, p, tau))/(2*h)
    lo, hi = 1e-9, 1e9
    if g(lo) > 0: return lo        # cost rises from the start, nobody fetches
    for _ in range(200):
        if g(hi) > 0: break
        hi *= 2
    x = brentq(g, lo, hi, xtol=1e-14, rtol=1e-14)
    return float(x)

def deviation_gain(x, s, N, p, tau=0.0):
    """how much one agent gains by moving away from the symmetric profile x"""
    here = own_cost(x, x, s, N, p, tau)
    best = own_cost(best_reply(x, s, N, p, tau), x, s, N, p, tau)
    return float((here-best)/max(here, 1e-12))

def optimum(s, N, p):
    f = lambda lx: social(np.exp(lx), s, N, p)
    r = minimize_scalar(f, bounds=(np.log(1e-6), np.log(1e6)), method="bounded",
                        options=dict(xatol=1e-10))
    return float(np.exp(r.x))

def best_flat_charge(s, N, p):
    """one number tau, the same for every agent, chosen to minimise social cost
    at the equilibrium it induces"""
    def loss(tau):
        return social(equilibrium(s, N, p, tau), s, N, p)
    lo, hi = -0.9*C, 20*C
    r = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-9))
    return float(r.x), float(r.fun)

if __name__ == "__main__":
    rows = []
    for name, p in LIMITERS.items():
        for N in (10, 50):
            for s in (0.0, 0.3, 0.6, 1.0):
                xo = optimum(s, N, p); co = social(xo, s, N, p)
                xe = equilibrium(s, N, p); ce = social(xe, s, N, p)
                dev = deviation_gain(xe, s, N, p)
                tau, ct = best_flat_charge(s, N, p)
                rows.append(dict(limiter=name, N=N, s=s, x_opt=xo, x_ne=xe,
                                 poa=ce/co, tau=tau, charged=ct/co, dev_gain=dev,
                                 regime=("racing" if xe > xo*1.001 else
                                         "free riding" if xe < xo*0.999 else "at the optimum")))
                print(f"{name[:34]:34s} N={N:3d} s={s:4.2f}  xNE={xe:9.3f} xOPT={xo:7.3f}  "
                      f"PoA={ce/co:7.3f}  charge {tau:+7.4f} -> {ct/co:6.4f}  dev {dev:.1e}  {rows[-1]['regime']}",
                      flush=True)
    json.dump(rows, open("../results/rq5.json","w"), indent=1)
    # threshold s* under each limiter
    print("\nsharing level where racing turns into free riding, by limiter")
    for name, p in LIMITERS.items():
        for N in (10, 50):
            f = lambda s: equilibrium(s, N, p) - optimum(s, N, p)
            try:
                ss = brentq(f, 1e-6, 0.999999, xtol=1e-10)
            except ValueError:
                ss = float("nan")
            print(f"  {name[:34]:34s} N={N:3d}  s* = {ss:.4f}")
