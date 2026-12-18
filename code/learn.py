"""Model-free learning caches. Each agent runs EXP3 over a grid of fetch rates and sees only
its own epoch cost (age + c*rate + tax*requests). Does play settle at the NE or the optimum?"""
import sys, json, numpy as np
from multiprocessing import Pool
from theory import *; from sim import simulate

def run(cfg):
    N, s, lam, eta, c, rule, seed = cfg
    rng = np.random.default_rng(seed)
    xo = x_opt(N, s, lam, eta, c)
    grid = xo * np.logspace(-1.5, 1.5, 31)          # grid around the optimum, wide
    K = len(grid); E = 6000; Tep = 60.0 / max(lam, 1e-9)
    tx = tax(N, s, lam, eta, c) if rule == 'tax' else 0.0
    server = 'quota' if rule == 'quota' else 'shed'
    gam = min(1, np.sqrt(K * np.log(K) / (E * (np.e - 1))))
    w = np.zeros((N, K)); hist = []
    cmax = None; lag = None
    for e in range(E):
        P = np.exp(w - w.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); P = (1 - gam) * P + gam / K
        a = np.array([rng.choice(K, p=P[i]) for i in range(N)]); x = grid[a]
        ages, _, lag = simulate(x, s, lam, eta, Tep, server=server, seed=int(rng.integers(2**31)), lag0=lag, return_lag=True)
        costs = ages + (c + tx) * x
        if cmax is None: cmax = 3 * float(np.median(costs)) + 1e-9
        rew = 1 - np.clip(costs / cmax, 0, 1)
        for i in range(N): w[i, a[i]] += gam * rew[i] / P[i, a[i]] / K
        hist.append(float(np.exp(np.log(x).mean())))
    tail = np.array(hist[-1000:])
    xn = x_ne_quota(N, s, lam, eta, c) if rule == 'quota' else x_ne(N, s, lam, eta, c + tx)
    return dict(N=N, s=s, rule=rule, seed=seed, x_ne=float(xn), x_opt=float(xo),
                x_learned=float(np.exp(np.log(tail).mean())), hist=hist[::20])

if __name__ == "__main__":
    lam, eta, c, N = 1.0, 1.0, 0.2, 5
    ss = s_star(N, lam, eta, c)
    cfgs = [(N, s, lam, eta, c, rule, seed) for s in (0.0, round(ss, 4), 1.0)
            for rule in ('pool', 'quota', 'tax') for seed in range(4)]
    with Pool(12) as p: res = p.map(run, cfgs)
    json.dump(dict(s_star=ss, runs=res), open(sys.argv[1], 'w'))
    for r in res: print(r['s'], r['rule'], r['seed'], 'NE %.3f opt %.3f learned %.3f' % (r['x_ne'], r['x_opt'], r['x_learned']))
