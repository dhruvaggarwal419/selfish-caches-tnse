"""Model-free learning caches: two-point bandit gradient play on log fetch rate.
Each agent sees only its own measured cost (age + (c+tax)*rate) in two short epochs that share
random numbers and start state; it never sees the model or the other agents' rates."""
import sys, json, numpy as np
from multiprocessing import Pool
from theory import *; from sim import simulate

def run(cfg):
    N, s, lam, eta, c, rule, server, seed, R = cfg
    rng = np.random.default_rng(seed)
    tx = tax(N, s, lam, eta, c) if rule == 'tax' else 0.0
    srv = 'quota' if rule == 'quota' else server
    z = np.log(np.sqrt(lam / c)) + rng.normal(0, 1, N)       # random start, far from the target
    Tep = 100.0 / lam; d = 0.15; lag = None; traj = []
    c0 = None
    for t in range(R):
        D = rng.choice([-1.0, 1.0], N); sd = int(rng.integers(2**31))
        cA = cB = None
        outs = []
        for sign in (1, -1):
            x = np.exp(z + sign * d * D)
            a, _, lg = simulate(x, s, lam, eta, Tep, server=srv, seed=sd, lag0=lag, return_lag=True)
            outs.append((a + (c + tx) * x, lg))
        (cA, lagA), (cB, _) = outs; lag = lagA
        if c0 is None: c0 = float(np.mean(cA))
        g = (cA - cB) / (2 * d) * D / c0
        z -= 0.5 / (t + 10) ** 0.6 * np.clip(g, -5, 5)
        traj.append(float(np.exp(z.mean())))
    xn = x_ne_quota(N, s, lam, eta, c) if rule == 'quota' else x_ne(N, s, lam, eta, c + tx)
    return dict(N=N, s=s, rule=rule, server=server, seed=seed, x_ne_theory=float(xn),
                x_opt=float(x_opt(N, s, lam, eta, c)), x_learned=float(np.exp(z).mean()),
                x_learned_each=np.exp(z).tolist(), traj=traj[::10])

if __name__ == "__main__":
    lam, eta, c, N, R = 1.0, 1.0, 0.2, 5, int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    ss = s_star(N, lam, eta, c)
    cfgs = [(N, s, lam, eta, c, rule, 'shed', seed, R) for s in (0.0, round(ss, 4), 1.0)
            for rule in ('pool', 'quota', 'tax') for seed in range(5)]
    cfgs += [(N, s, lam, eta, c, 'pool', srv, seed, R) for srv in ('loss', 'bucket')
             for s in (0.0, round(ss, 4), 1.0) for seed in range(3)]
    with Pool(16) as p: res = p.map(run, cfgs)
    json.dump(dict(s_star=ss, runs=res), open(sys.argv[1], 'w'))
    for r in res: print(r['server'], r['s'], r['rule'], r['seed'], 'NE %.3f opt %.3f learned %.3f' % (r['x_ne_theory'], r['x_opt'], r['x_learned']))
