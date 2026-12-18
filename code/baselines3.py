"""RQ2, wider: dynamic refresh policies and pricing baselines, with the
information each one uses stated explicitly.

Simulation note.  Under random load shedding a rejection is an independent coin
flip, so the accepted requests form a Poisson process of rate T(L)=L p(L).  The
simulator draws only those, which makes the cost of a run independent of how
fast the clients fetch.  Sent counts are drawn separately, so rejections are
counted without being enumerated.  The adaptive policies update once per epoch
of length T_e, which is also how a real client would retune its polling period.

Information labels
  lam        the version rate of the source
  c          the client's own cost per request
  own        the client's own observations only
  N, eta     server-side knowledge
  s          the sharing probability, private to the clients
  oracle     needs the social optimum itself
"""
import numpy as np, json, sys, collections
from multiprocessing import Pool
from scipy.optimize import brentq

def k_of(s,N): return 1+s*(N-1)
def x_ne(N,s,lam,eta,c):
    k,m = k_of(s,N), (1-s)*(N-1)
    return (lam*m+np.sqrt(lam**2*m**2+4*c*eta**2*k**2*lam))/(2*c*eta*k**2)
def x_opt(N,s,lam,eta,c): return np.sqrt(lam/(c*k_of(s,N)))
def x_quota(N,s,lam,eta,c):
    k=k_of(s,N); e=eta/N
    return brentq(lambda x: lam*(e/(e+x))**2 - c*(k*x*e/(e+x))**2, 1e-12, 1e7, xtol=1e-14)
def tau_star(N,s,lam,eta,c):
    return c*(N-1)*((1-s)*x_opt(N,s,lam,eta,c)-s*eta)/(eta*k_of(s,N))
def tau_cong(N,s,lam,eta,c):
    return c*(N-1)*x_opt(N,0.0,lam,eta,c)/eta
def s_star(N,lam,eta,c):
    f=lambda s: x_ne(N,s,lam,eta,c)-x_opt(N,s,lam,eta,c)
    if f(1e-9)<=0: return 0.0
    if f(1-1e-9)>=0: return 1.0
    return brentq(f,1e-9,1-1e-9,xtol=1e-13)

def epoch_cost(x, s, lam, eta, c, tau, te, seed, ver0, copy0, quota=False):
    """Run one epoch at fixed rates and return (per-client cost, new ver, new copy).

    The epoch draws its own randomness from `seed`, so two epochs given the same
    seed and the same starting state face the same version arrivals and the same
    acceptance luck.  That is the common-random-numbers trick, and it is what
    makes a two-point gradient estimate usable here.
    """
    rng = np.random.default_rng(seed)
    N = len(x); ver = ver0; copy = copy0.copy()
    L = x.sum()
    if quota:
        e = eta/N; acc_rate = x*(e/(e+x))
    else:
        acc_rate = x*(eta/(eta+L))
    A = acc_rate.sum()
    n_acc = rng.poisson(A*te); n_ver = rng.poisson(lam*te)
    ev_t = np.sort(rng.uniform(0, te, n_acc))
    who = rng.choice(N, n_acc, p=acc_rate/A) if A > 0 and n_acc > 0 else np.array([], int)
    vt = np.sort(rng.uniform(0, te, n_ver))
    area = np.zeros(N); last = 0.0; vi = 0
    for j in range(n_acc):
        tt = ev_t[j]
        while vi < n_ver and vt[vi] <= tt:
            area += (ver-copy)*(vt[vi]-last); last = vt[vi]; ver += 1; vi += 1
        area += (ver-copy)*(tt-last); last = tt
        i = who[j]; copy[i] = ver
        sh = rng.random(N) < s; sh[i] = False
        copy[sh] = np.maximum(copy[sh], ver)
    while vi < n_ver:
        area += (ver-copy)*(vt[vi]-last); last = vt[vi]; ver += 1; vi += 1
    area += (ver-copy)*(te-last)
    sent = rng.poisson(x*te)
    return area/te + (c+tau)*(sent/te), ver, copy


def learn_rates(N, s, lam, eta, c, seed, tau=0.0, quota=False, rounds=4000,
                te=100.0, delta=0.15, a0=0.5, x0=None):
    """Two-point bandit gradient play on the log rate.

    Each client sees only its own measured cost in two short epochs.  It never
    sees the model, the charge formula, or the rates of the others.
    """
    rng = np.random.default_rng(seed)
    z = np.log(np.full(N, np.sqrt(lam/c)) if x0 is None else np.asarray(x0, float))
    ver = 0; copy = np.zeros(N, np.int64); scale = None
    for t in range(rounds):
        d = rng.choice([-1.0, 1.0], N)
        sd = int(rng.integers(2**31))
        cA, verA, copyA = epoch_cost(np.exp(z+delta*d), s, lam, eta, c, tau, te, sd, ver, copy, quota)
        cB, _, _        = epoch_cost(np.exp(z-delta*d), s, lam, eta, c, tau, te, sd, ver, copy, quota)
        ver, copy = verA, copyA
        if scale is None: scale = max(float(np.mean(np.abs(cA))), 1e-9)
        g = (cA-cB)/(2*delta)*d/scale
        z -= a0/(t+10)**0.6*np.clip(g, -5, 5)
        z = np.clip(z, np.log(1e-4), np.log(1e5))
    return np.exp(z)


def run(policy, N, s, lam, eta, c, T, seed, tau=0.0, quota=False, x0=None,
        Te=100.0, warm=0.2, alpha=0.1, beta=0.8, rej_target=0.5):
    rng = np.random.default_rng(seed)
    x = np.array(x0, float).copy() if x0 is not None else np.full(N, np.sqrt(lam/c))
    x = np.clip(x, 1e-4, 1e5)
    ver = 0; copy = np.zeros(N, np.int64)
    area = np.zeros(N); sent_tot = np.zeros(N); t = 0.0
    ep_area = np.zeros(N); ep_sent = np.zeros(N)
    lam_hat = np.full(N, lam); seen_jumps = np.zeros(N); seen_time = 1e-9
    zlog = np.log(x.copy()); gdir = rng.choice([-1.0,1.0], N); gstep = 0; delta = 0.15
    phase = 0; cost_plus = None
    x_base = x.copy(); x_floor = np.maximum(x_base*1e-3, 1e-4)
    if policy == 'gradient': x = np.exp(zlog + delta*gdir)
    warm_t = warm*T
    while t < T:
        te = min(Te, T-t)
        L = x.sum()
        if quota:
            e = eta/N; pacc = e/(e+x); acc_rate = x*pacc
        else:
            p = eta/(eta+L); pacc = np.full(N, p); acc_rate = x*p
        A = acc_rate.sum()
        n_acc = rng.poisson(A*te); n_ver = rng.poisson(lam*te)
        ev_t = np.sort(rng.uniform(0, te, n_acc))
        who  = rng.choice(N, n_acc, p=acc_rate/A) if A > 0 and n_acc > 0 else np.array([],int)
        vt   = np.sort(rng.uniform(0, te, n_ver))
        # walk the merged event stream, integrating version age
        ep_area[:] = 0.0; ep_sent[:] = 0.0
        last = 0.0; vi = 0
        for j in range(n_acc):
            tt = ev_t[j]
            while vi < n_ver and vt[vi] <= tt:
                if t+vt[vi] > warm_t: area += (ver-copy)*(t+vt[vi]-max(t+last,warm_t))
                ep_area += (ver-copy)*(vt[vi]-last)
                last = vt[vi]; ver += 1; vi += 1
            ep_area += (ver-copy)*(tt-last)
            if t+tt > warm_t: area += (ver-copy)*(t+tt-max(t+last,warm_t))
            last = tt
            i = who[j]
            if copy[i] < ver: seen_jumps[i] += ver-copy[i]
            copy[i] = ver
            sh = rng.random(N) < s; sh[i] = False
            copy[sh] = np.maximum(copy[sh], ver)
        while vi < n_ver:
            if t+vt[vi] > warm_t: area += (ver-copy)*(t+vt[vi]-max(t+last,warm_t))
            ep_area += (ver-copy)*(vt[vi]-last)
            last = vt[vi]; ver += 1; vi += 1
        if t+te > warm_t: area += (ver-copy)*(t+te-max(t+last,warm_t))
        ep_area += (ver-copy)*(te-last)
        sent = rng.poisson(x*te)
        acc_i = np.bincount(who, minlength=N) if n_acc else np.zeros(N,int)
        if t+te > warm_t: sent_tot += sent
        seen_time += te
        # ---- policy update, from what the client can see in this epoch
        rej_ratio = np.where(sent > 0, 1.0 - np.minimum(acc_i, sent)/np.maximum(sent,1), 0.0)
        if policy == 'aimd':
            x = np.where(rej_ratio > rej_target, x*beta, x + alpha*np.sqrt(lam/c))
        elif policy == 'backoff':
            # textbook exponential backoff with reset: the polling interval
            # doubles after an epoch whose rejection ratio is above the target
            # and returns to the base interval after an epoch below it
            x = np.where(rej_ratio > rej_target, np.maximum(x*0.5, x_floor), x_base)
        elif policy == 'ttl':
            lam_hat = 0.7*lam_hat + 0.3*(seen_jumps/seen_time)
            x = np.sqrt(np.maximum(lam_hat,1e-6)/(c+tau))
        elif policy == 'gradient':
            # two-point bandit gradient on log rate.  One round is two epochs,
            # the first at +delta and the second at -delta along the same
            # random direction, and only the two epoch costs are compared.
            ep_cost = ep_area/te + (c+tau)*(sent/te)
            if phase == 0:
                cost_plus = ep_cost.copy(); phase = 1
                x = np.exp(zlog - delta*gdir)
            else:
                g = (cost_plus - ep_cost)/(2*delta)*gdir
                scale = max(float(np.mean(np.abs(cost_plus))), 1e-9)
                zlog -= 0.5/(gstep+10)**0.6*np.clip(g/scale, -5, 5)
                gstep += 1; phase = 0
                gdir = rng.choice([-1.0,1.0], N)
                x = np.exp(zlog + delta*gdir)
        x = np.clip(x, 1e-4, 1e5)
        t += te
    span = T - warm_t
    return area/span, sent_tot/span

METHODS = [
    ("Fetch at the change rate, $x=\\lambda$",      "lam"),
    ("Single-client optimum, $x=\\sqrt{\\lambda/c}$","lam, c"),
    ("AIMD on rejections",                            "own"),
    ("Exponential backoff on rejections",             "own"),
    ("Adaptive TTL from the observed change rate",    "own"),
    ("Bandit-gradient learner",                       "own"),
    ("Shared pool, no charge",                        "lam, c"),
    ("Equal per-client quotas",                       "lam, c, N, eta"),
    ("Congestion-only Pigouvian charge",              "lam, c, N, eta"),
    ("Charge of Theorem 9",                           "lam, c, N, eta, s"),
    ("Central optimum",                               "oracle"),
]

def one(cfg):
    name, N, s, lam, eta, c, seed, T = cfg
    kw = dict(N=N, s=s, lam=lam, eta=eta, c=c, T=T, seed=seed)
    if   name == METHODS[0][0]: a,r = run('fixed', x0=np.full(N,lam), **kw)
    elif name == METHODS[1][0]: a,r = run('fixed', x0=np.full(N,np.sqrt(lam/c)), **kw)
    elif name == METHODS[2][0]: a,r = run('aimd',  x0=np.full(N,np.sqrt(lam/c)), **kw)
    elif name == METHODS[3][0]: a,r = run('backoff',x0=np.full(N,np.sqrt(lam/c)), **kw)
    elif name == METHODS[4][0]: a,r = run('ttl',   x0=np.full(N,np.sqrt(lam/c)), **kw)
    elif name == METHODS[5][0]:
        learned = learn_rates(N, s, lam, eta, c, 900+seed)
        a,r = run('fixed', x0=learned, **kw)
    elif name == METHODS[6][0]: a,r = run('fixed', x0=np.full(N,x_ne(N,s,lam,eta,c)), **kw)
    elif name == METHODS[7][0]: a,r = run('fixed', x0=np.full(N,x_quota(N,s,lam,eta,c)), quota=True, **kw)
    elif name == METHODS[8][0]:
        tp=tau_cong(N,s,lam,eta,c); a,r = run('fixed', x0=np.full(N,x_ne(N,s,lam,eta,c+tp)), tau=tp, **kw)
    elif name == METHODS[9][0]:
        tp=tau_star(N,s,lam,eta,c); a,r = run('fixed', x0=np.full(N,x_ne(N,s,lam,eta,c+tp)), tau=tp, **kw)
    else: a,r = run('fixed', x0=np.full(N,x_opt(N,s,lam,eta,c)), **kw)
    return dict(method=name, N=N, s=s, seed=seed,
                cost=float(a.sum()+c*r.sum()), rate=float(r.mean()), age=float(a.mean()))

if __name__ == "__main__":
    lam, eta, c = 1.0, 1.0, 0.2
    T = float(sys.argv[1]) if len(sys.argv)>1 else 20000.0
    cfgs=[]
    for N in (10,50):
        ss=round(s_star(N,lam,eta,c),4)
        for s in (0.0, ss, 0.6, 1.0):
            for name,_ in METHODS:
                for seed in range(5):
                    cfgs.append((name,N,s,lam,eta,c,seed,T))
    with Pool(9) as p: res=p.map(one,cfgs)
    json.dump(res, open("../results/baselines3_runs.json","w"), indent=1)
    byk=collections.defaultdict(list); tbl={}
    for r in res: byk[(r['N'],r['s'],r['method'])].append(r['cost'])
    for N in (10,50):
        ss=round(s_star(N,lam,eta,c),4); hdr=[0.0,ss,0.6,1.0]
        print(f"\n=== N={N} (s*={ss}) social cost / simulated optimum ===")
        print(f"{'method':46s}" + "".join(f"  s={h:<13}" for h in hdr) + "  information")
        opt={h: np.mean(byk[(N,h,METHODS[-1][0])]) for h in hdr}
        for name,info in METHODS:
            cells=""
            for h in hdr:
                v=np.array(byk[(N,h,name)])/opt[h]
                hw=1.96*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else 0.0
                cells+=f"  {v.mean():.3f} +-{hw:.3f} "
            print(f"{name:46s}{cells}  {info}")
        tbl[N]={name:{h:[float(np.mean(np.array(byk[(N,h,name)])/opt[h])),
                           float(1.96*np.std(np.array(byk[(N,h,name)])/opt[h],ddof=1)/np.sqrt(len(byk[(N,h,name)])))]
                        for h in hdr} for name,_ in METHODS}

    json.dump({str(k):v for k,v in tbl.items()}, open("../results/baselines3.json","w"), indent=1)
