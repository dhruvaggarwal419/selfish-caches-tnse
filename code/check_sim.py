import sys, json, numpy as np; sys.path.insert(0, '.')
from multiprocessing import Pool
from theory import *; from sim import simulate
cases = [(N, s, lam, eta, c) for N in (2, 5, 10) for s in (0, .3, .7, 1) for lam, eta, c in ((1, 1, .5), (2, 4, .1))]
def run(cs):
    N, s, lam, eta, c = cs; out = {}
    for name, x in (('ne', x_ne(N, s, lam, eta, c)), ('opt', x_opt(N, s, lam, eta, c))):
        a, _ = simulate([x] * N, s, lam, eta, T=3000 * age(x, N, s, lam, eta) / lam, seed=hash(cs) % 2**31)
        out[name] = dict(sim=float(a.mean()), se=float(a.std() / np.sqrt(N)), th=float(age(x, N, s, lam, eta)))
    xq = x_ne_quota(N, s, lam, eta, c)
    a, _ = simulate([xq] * N, s, lam, eta, T=3000 * age(xq, N, s, lam, eta) / lam, server='quota', seed=1)
    out['quota'] = dict(sim=float(a.mean()), th=float(age(xq, N, s, lam, eta)))
    return dict(case=cs, **out)
if __name__ == "__main__":
    with Pool(12) as p: res = p.map(run, cases)
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
    worst = max(abs(r[k]['sim'] - r[k]['th']) / r[k]['th'] for r in res for k in ('ne', 'opt', 'quota'))
    print("cases", len(res), "max rel gap sim vs theory", round(worst, 4))
