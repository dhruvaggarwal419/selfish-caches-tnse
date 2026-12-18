"""Check whether the flat-charge losses of RQ5 come from the search bounds."""
import json, numpy as np
from scipy.optimize import minimize_scalar
import rq5 as R
from theory2 import LIMITERS

def best_flat_wide(s, N, p, lo, hi):
    loss = lambda tau: R.social(R.equilibrium(s, N, p, tau), s, N, p)
    r = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    return float(r.x), float(r.fun)

if __name__ == "__main__":
    rows = json.load(open("../results/rq5.json"))
    out = []
    for r in rows:
        if r["charged"] <= 1.001: continue
        p = LIMITERS[r["limiter"]]; s, N = r["s"], r["N"]
        co = R.social(r["x_opt"], s, N, p)
        lo, hi = -0.999*R.C, 1e4*R.C
        tau, ct = best_flat_wide(s, N, p, lo, hi)
        out.append(dict(r, tau_wide=tau, charged_wide=ct/co))
        print(f"{r['limiter'][:34]:34s} N={N:3d} s={s:4.2f}  narrow {r['tau']:+8.4f} -> {r['charged']:6.4f}   "
              f"wide {tau:+10.4f} -> {ct/co:6.4f}", flush=True)
    json.dump(out, open("../results/rq5b.json","w"), indent=1)
