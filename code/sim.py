"""Event simulation of N caches and one rate-limited server.
server='shed'   : random load shedding, accept w.p. eta/(eta+L) (the analysed model)
server='loss'   : M/M/1/1 loss server, service rate eta (robustness check)
server='bucket' : token bucket, size B, token rate eta (robustness check)
server='quota'  : N private shedding servers, accept w.p. (eta/N)/(eta/N + x_i)
changes='poisson' or an array of change times (real edit history).
Returns time-average version age per agent and success counts."""
import numpy as np

def simulate(x, s, lam, eta, T, server='shed', B=5, changes='poisson', seed=0, lag0=None, return_lag=False):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); N = len(x); X = x.sum()
    if isinstance(changes, str):
        nchg = rng.poisson(lam * T); ctimes = np.sort(rng.uniform(0, T, nchg))
    else:
        ctimes = np.asarray(changes); ctimes = ctimes[ctimes < T]
    # with random shedding, rejections are independent: simulate only accepted requests (same law)
    if server == 'shed':   Xe = X * eta / (eta + X); wts = x / X
    elif server == 'quota': acc = x * (eta / N) / (eta / N + x); Xe = acc.sum(); wts = acc / Xe
    else:                   Xe = X; wts = x / X
    nf = rng.poisson(Xe * T); ftimes = np.sort(rng.uniform(0, T, nf))
    who = rng.choice(N, nf, p=wts)
    copy = np.zeros(N, np.int64) if lag0 is None else -np.asarray(lag0, np.int64)  # version held by each agent
    area = np.zeros(N); last_t = 0.0; ver = 0
    busy_until = 0.0 if server != 'quota' else np.zeros(N)
    tokens = float(B); tok_t = 0.0
    succ = np.zeros(N, np.int64); ci = 0
    for t, i in zip(ftimes, who):
        # advance changes up to t, integrate age
        while ci < len(ctimes) and ctimes[ci] <= t:
            area += (ver - copy) * (ctimes[ci] - last_t); last_t = ctimes[ci]; ver += 1; ci += 1
        area += (ver - copy) * (t - last_t); last_t = t
        ok = False
        if server == 'shed':
            ok = True
        elif server == 'loss':
            if t >= busy_until: ok = True; busy_until = t + rng.exponential(1 / eta)
        elif server == 'quota':
            ok = True
        else:  # token bucket, deterministic refill
            tokens = min(B, tokens + eta * (t - tok_t)); tok_t = t
            if tokens >= 1: tokens -= 1; ok = True
        if ok:
            succ[i] += 1; copy[i] = ver
            share = rng.random(N) < s; share[i] = False; copy[share] = ver
    while ci < len(ctimes):
        area += (ver - copy) * (ctimes[ci] - last_t); last_t = ctimes[ci]; ver += 1; ci += 1
    area += (ver - copy) * (T - last_t)
    if return_lag: return area / T, succ / T, ver - copy
    return area / T, succ / T
