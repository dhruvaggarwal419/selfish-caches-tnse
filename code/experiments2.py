"""Journal experiments. usage: experiments2.py <X2|X3|X4|X6> out.json"""
import sys, json, numpy as np
from multiprocessing import Pool
from scipy import stats
import theory as T
from sim import simulate
from adaptive import identify, y

def tci(v):  # mean and t-based 95% half-width
    v = np.asarray(v, float); n = len(v)
    return float(v.mean()), float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

# ---------- learning core (two-point bandit gradient on log rate, as in learn2.py) ----------
def learn(N, s, lam, eta, c, tau_fn, R, seed, z0=None, server='shed', d=0.15, a0=0.5, Tep=None):
    rng = np.random.default_rng(seed)
    z = (np.log(np.sqrt(lam / c)) + rng.normal(0, 1, N)) if z0 is None else z0.copy()
    Tep = Tep or 100.0 / lam; lag = None; c0 = None; tot = []
    for t in range(R):
        tau = tau_fn(t); D = rng.choice([-1.0, 1.0], N); sd = int(rng.integers(2**31)); outs = []
        for sign in (1, -1):
            x = np.exp(z + sign * d * D)
            a, _, lg = simulate(x, s, lam, eta, Tep, server=server, seed=sd, lag0=lag, return_lag=True)
            outs.append((a + (c + tau) * x, lg))
        (cA, lag), (cB, _) = outs
        if c0 is None: c0 = float(np.mean(cA))
        z -= a0 / (t + 10) ** 0.6 * np.clip((cA - cB) / (2 * d) * D / c0, -5, 5)
        tot.append(float(np.exp(z).sum()))
    return z, np.array(tot)

# ---------- X2: baselines, simulated social cost / optimum, t-intervals over 10 seeds ----------
def x2(cfg):
    N, s, rho = cfg; lam, c = 1.0, 0.2; eta = rho * np.sqrt(lam / c); out = dict(N=N, s=s, rho=rho)
    pols = {'pool (no coordination)': (T.x_ne(N, s, lam, eta, c), 'shed'),
            'fetch at change rate': (lam, 'shed'),
            'single-agent optimum': (np.sqrt(lam / c), 'shed'),
            'equal quotas': (T.x_ne_quota(N, s, lam, eta, c), 'quota'),
            'price rule': (T.x_ne(N, s, lam, eta, c + T.tax(N, s, lam, eta, c)), 'shed'),
            'central optimum': (T.x_opt(N, s, lam, eta, c), 'shed')}
    xo = pols['central optimum'][0]; opt_th = T.cost(xo, N, s, lam, eta, c)
    for name, (x, srv) in pols.items():
        reps = []
        for r in range(10):
            a, _ = simulate([x] * N, s, lam, eta, T=1000 * T.age(x, N, s, lam, eta) / lam, server=srv, seed=100 * r + 1)
            reps.append((a.mean() + c * x) / opt_th)
        m, h = tci(reps); out[name] = dict(x=float(x), ratio=m, ci=h, ratio_theory=float(T.cost(x, N, s, lam, eta, c) / opt_th))
    return out

# ---------- X3: empirical s* from learning agents ----------
def x3(cfg):
    N, s, seed = cfg[:3]; R = cfg[3] if len(cfg) > 3 else 3000; a0 = cfg[4] if len(cfg) > 4 else 0.5
    lam, eta, c = 1.0, 1.0, 0.2
    _, tot = learn(N, s, lam, eta, c, lambda t: 0.0, R, seed, a0=a0)
    return dict(N=N, s=s, seed=seed, R=R, a0=a0, learned_total=float(tot[-300:].mean()), traj=tot[::50].tolist(),
                ne_total=float(N * T.x_ne(N, s, lam, eta, c)), opt_total=float(N * T.x_opt(N, s, lam, eta, c)))

# ---------- X4: adaptive price with learning agents ----------
def x4(cfg):
    N, s, seed = cfg; lam, eta, c = 1.0, 1.0, 0.2; R = 6000; A0 = 1.0; avg = lambda v: float(np.mean(v[-R // 2:]))
    # baseline: no price, same total learning time (4R rounds)
    _, tot_np = learn(N, s, lam, eta, c, lambda t: 0.0, 4 * R, seed + 100, a0=A0)
    x_np = float(np.mean(tot_np[-R // 2:])) / N
    # adaptive: phase 0 no price, then two fee probes (never a subsidy), then the estimated price
    z, tot = learn(N, s, lam, eta, c, lambda t: 0.0, R, seed, a0=A0); taus = [0.0]; xs = [avg(tot) / N]; trajs = [tot]
    scale = y(0.5, xs[0], N, lam, eta)                     # price scale from a crude guess; no knowledge of s or c
    for j, f in enumerate((0.5, 1.0)):
        z, tot = learn(N, s, lam, eta, c, lambda t, f=f: f * scale, R, seed + 1 + j, z0=z, a0=A0)
        taus.append(f * scale); xs.append(avg(tot) / N); trajs.append(tot)
    s_hat, c_hat = identify(taus, xs, N, lam, eta)
    tau_hat = T.tax(N, s_hat, lam, eta, max(c_hat, 1e-6))
    tau_hat = max(tau_hat, -0.5 * max(c_hat, 1e-6))        # subsidy cap: at most half of the estimated cost
    z, tot = learn(N, s, lam, eta, c, lambda t: tau_hat, R, seed + 9, z0=z, a0=A0); trajs.append(tot)
    xf = avg(tot) / N; xo = T.x_opt(N, s, lam, eta, c); co = T.cost(xo, N, s, lam, eta, c)
    return dict(N=N, s=s, seed=seed, taus=taus, xs=xs, s_hat=s_hat, c_hat=c_hat, tau_hat=tau_hat,
                tau_true=float(T.tax(N, s, lam, eta, c)), x_noprice=x_np, x_adaptive=xf, x_opt=float(xo),
                x_ne=float(T.x_ne(N, s, lam, eta, c)), x_price_theory=float(T.x_ne(N, s, lam, eta, c + tau_hat)),
                cost_noprice=float(T.cost(x_np, N, s, lam, eta, c) / co), cost_adaptive=float(T.cost(xf, N, s, lam, eta, c) / co),
                cost_ne=float(T.cost(T.x_ne(N, s, lam, eta, c), N, s, lam, eta, c) / co),
                traj=np.concatenate(trajs)[::40].tolist(), traj_np=tot_np[::40].tolist())

# ---------- X6: many objects on real edit histories: split rules ----------
def x6(cfg):
    seed, M, N, s = cfg
    from experiments import load_pages
    P = load_pages(); rng = np.random.default_rng(seed); names = rng.choice(sorted(P), M, replace=False)
    lam_m = []; tests = []; lam_te = []
    for pg in names:
        t = P[pg]['t']; n = len(t); tr, te = t[: n // 2], t[n // 2:] - t[n // 2]
        lam_m.append(len(tr) / tr[-1]); tests.append(te); lam_te.append(len(te) / te[-1])
    lam_m = np.array(lam_m); lam_te = np.array(lam_te); w = np.ones(M); Leff = np.sum(np.sqrt(w * lam_m)) ** 2
    eta = 0.5 * lam_m.sum(); c = 0.2 / lam_m.mean()
    X = T.x_opt(N, s, Leff, eta, c)                              # per-agent total rate at the optimum
    Tend = min(te[-1] for te in tests)
    splits = {'square root': np.sqrt(w * lam_m), 'square root (test-half rates)': np.sqrt(w * lam_te),
              'proportional': w * lam_m, 'uniform': np.ones(M)}
    out = dict(seed=seed, M=M, N=N, s=s)
    for name, v in splits.items():
        xm = X * v / v.sum(); L = N * X; age_sum = 0.0
        for m in range(M):   # capacity eta*x_m/X gives every object the same acceptance eta/(eta+N X) as the shared server
            a = np.mean([simulate([xm[m]] * N, s, lam_m[m], eta * xm[m] / X, Tend, server='shed', changes=tests[m], seed=seed + 31 * m + r)[0].mean() for r in range(3)])
            age_sum += a
        out[name] = float(age_sum + c * X)
    return out

if __name__ == '__main__':
    which, path = sys.argv[1], sys.argv[2]
    with Pool(24) as p:
        if which == 'X2':
            cfgs = [(N, s, rho) for N in (2, 10, 50, 200) for s in (0, .1, .25, .5, .75, 1) for rho in (0.5, 2.0)]
            res = p.map(x2, cfgs)
        elif which == 'X3':
            cfgs = [(N, float(s), sd, 12000, 1.0) for N in (20, 50) for s in np.round(np.linspace(0.05, 0.95, 10), 3) for sd in range(3)]
            res = p.map(x3, cfgs)
        elif which == 'X4':
            cfgs = [(N, s, sd) for N in (5, 10) for s in (0.0, 0.3, 0.6, 0.9) for sd in range(4)]
            res = p.map(x4, cfgs)
        elif which == 'X6':
            cfgs = [(sd, M, 10, s) for sd in range(40) for M in (5, 20) for s in (0.0, 0.5)]
            res = p.map(x6, cfgs)
    json.dump(res, open(path, 'w'), default=float); print('done', which, len(res))
