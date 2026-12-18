"""Drives the packet-level ns-3 scenario.

Three questions:
  A. Does the packet-level system reproduce the acceptance probability and the
     version-age formula, and how much staleness does response delay add?
  B. Measured at packet level, where is the equilibrium, where is the optimum,
     and how large is the loss -- with the benchmark re-optimised under the
     same mechanism rather than under the idealised one?
  C. Does making sharing expensive (a slow, long-delay peer link) move the
     racing / free-riding threshold?
"""
import json, os, subprocess, hashlib, itertools, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

NS3 = os.environ.get("NS3_DIR", os.path.expanduser("~/ns-allinone-3.45/ns-3.45"))  # set NS3_DIR to your ns-3 source directory
BIN = f"{NS3}/build/scratch/ns3.45-cache-game-optimized"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "ns3_cache")
os.makedirs(CACHE, exist_ok=True)
LAM, C, ETA, N = 1.0, 0.2, 1.0, 10

def run_one(kw):
    key = hashlib.sha1(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:20]
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        try: return json.load(open(path))
        except Exception: pass
    args = [BIN] + [f"--{k}={v}" for k, v in kw.items()]
    r = subprocess.run(args, capture_output=True, text=True, timeout=7200, cwd=NS3)
    out = r.stdout
    line = [l for l in out.splitlines() if l.startswith("RESULT")]
    if not line:
        raise RuntimeError(f"no RESULT for {kw}\nstdout: {out[-400:]}\nstderr: {r.stderr[-400:]}")
    d = {}
    for tok in line[-1].split(",")[1:]:
        k, v = tok.split("=")
        try: d[k] = float(v)
        except ValueError: d[k] = v
    d["_args"] = kw
    json.dump(d, open(path, "w"))
    return d

def batch(kws, workers=9):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(run_one, kws))

def agg(ds, n=N):
    """mean age, mean sent rate and social cost per run set."""
    ages = np.array([[d[f"age{i}"] for i in range(n)] for d in ds])
    sent = np.array([[d[f"sent{i}"] for i in range(n)] for d in ds])
    recvs = np.array([[d[f"recv{i}"] for i in range(n)] for d in ds])
    cost = ages.sum(1) + C*sent.sum(1)
    return dict(age=float(ages.mean()), sent=float(sent.mean()),
                cost=float(cost.mean()), cost_sd=float(cost.std(ddof=1)) if len(ds)>1 else 0.0,
                pacc=float(sent.sum() and recvs.sum()/sent.sum()),
                delay=float(np.mean([d["meandelay"] for d in ds])),
                age0=float(ages[:,0].mean()), sent0=float(sent[:,0].mean()),
                cost0=float(np.mean(ages[:,0] + C*sent[:,0])))

def base(**kw):
    d = dict(N=N, lambda_=LAM, rate=ETA, time=3000, warmup=300, mech="loss",
             stampAtArrival=1, s=0.0)
    d.update(kw)
    d["lambda"] = d.pop("lambda_") if "lambda_" in d else d.get("lambda", LAM)
    return d

SEEDS = [1,2,3]

def theory_x_ne(s):
    k, m = 1+s*(N-1), (1-s)*(N-1)
    return (LAM*m + np.sqrt(LAM**2*m**2 + 4*C*ETA**2*k**2*LAM))/(2*C*ETA*k**2)
def theory_x_opt(s):
    return np.sqrt(LAM/(C*(1+s*(N-1))))
def theory_age(x, s):
    L = N*x; p = ETA/(ETA+L); z = (1+s*(N-1))*x
    return LAM/(p*z)
def theory_cost(x, s):
    return N*(theory_age(x,s) + C*x)

# ----------------------------------------------------------------- experiment A
def expA():
    rows = []
    for s in (0.0, 0.3, 1.0):
        for x in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
            ds = batch([base(s=s, x=x, seed=sd) for sd in SEEDS])
            a = agg(ds)
            L = N*x
            rows.append(dict(s=s, x=x, pacc_meas=a["pacc"], pacc_th=ETA/(ETA+L),
                             age_meas=a["age"], age_th=theory_age(x,s),
                             delay=a["delay"], lam_delay=LAM*a["delay"]))
            print(f"A s={s} x={x:5.1f}  p accept {a['pacc']:.4f} vs {ETA/(ETA+L):.4f}   "
                  f"age {a['age']:8.3f} vs {theory_age(x,s):8.3f}   "
                  f"delay {a['delay']:.3f}s  lam*delay {LAM*a['delay']:.3f}")
    json.dump(rows, open("../results/ns3_A.json","w"), indent=1)
    err = [abs(r["age_meas"]-r["age_th"]-r["lam_delay"])/r["age_meas"] for r in rows]
    print(f"A: max relative error after the lambda*delay correction: {max(err):.3f}")
    raw = [abs(r["age_meas"]-r["age_th"])/r["age_meas"] for r in rows]
    print(f"A: max relative error of the plain formula:              {max(raw):.3f}")

# ----------------------------------------------------------------- experiment B
def best_response(x_others, s, mech, K=1, grid=None, extra=None):
    """agent 0's best own rate when every other cache uses x_others."""
    if grid is None:
        grid = np.unique(np.round(x_others*np.array([0.25,0.4,0.6,0.8,1.0,1.3,1.8,2.6,4.0]), 6))
    kws = []
    for xd in grid:
        for sd in SEEDS:
            kw = base(s=s, x=x_others, xdev=float(xd), seed=sd, mech=mech, K=K)
            if extra: kw.update(extra)
            kws.append(kw)
    ds = batch(kws)
    cost = []
    for i, xd in enumerate(grid):
        sub = ds[i*len(SEEDS):(i+1)*len(SEEDS)]
        cost.append(agg(sub)["cost0"])
    cost = np.array(cost)
    j = int(cost.argmin())
    lo, hi = max(j-1,0), min(j+1,len(grid)-1)
    if hi-lo == 2:                                   # parabola through three points
        g = np.log(grid[lo:hi+1]); cst = cost[lo:hi+1]
        a2, a1, _ = np.polyfit(g, cst, 2)
        if a2 > 0: return float(np.exp(np.clip(-a1/(2*a2), g[0], g[-1]))), cost
    return float(grid[j]), cost

def expB():
    out = []
    for mech, K in (("loss",1), ("queue",5), ("tbf",1)):
        for s in (0.0, 0.33, 1.0):
            # social optimum under THIS mechanism, by a sweep of the symmetric rate
            grid = np.exp(np.linspace(np.log(0.15), np.log(40), 14))
            ds = [agg(batch([base(s=s, x=float(x), seed=sd, mech=mech, K=K) for sd in SEEDS]))
                  for x in grid]
            cost = np.array([d["cost"] for d in ds])
            jo = int(cost.argmin())
            lo, hi = max(jo-1,0), min(jo+1,len(grid)-1)
            x_opt = float(grid[jo]); c_opt = float(cost[jo])
            if hi-lo == 2:
                g = np.log(grid[lo:hi+1]); a2,a1,a0 = np.polyfit(g, cost[lo:hi+1], 2)
                if a2 > 0:
                    x_opt = float(np.exp(np.clip(-a1/(2*a2), g[0], g[-1])))
                    c_opt = float(a2*np.log(x_opt)**2 + a1*np.log(x_opt) + a0)
            # equilibrium: fixed point of the best reply
            x = theory_x_ne(s)
            for _ in range(4):
                br, _ = best_response(float(x), s, mech, K)
                x = float(np.exp(0.5*np.log(x) + 0.5*np.log(max(br,1e-6))))
            c_ne = agg(batch([base(s=s, x=float(x), seed=sd, mech=mech, K=K) for sd in SEEDS]))["cost"]
            r = dict(mech=mech, s=s, x_ne=float(x), x_opt=x_opt, cost_ne=float(c_ne),
                     cost_opt=c_opt, poa=float(c_ne/c_opt),
                     x_ne_th=theory_x_ne(s), x_opt_th=theory_x_opt(s),
                     poa_th=float(theory_cost(theory_x_ne(s),s)/theory_cost(theory_x_opt(s),s)))
            out.append(r)
            print(f"B {mech:5s} s={s:4.2f}  ns-3 xNE={x:8.3f} (theory {theory_x_ne(s):8.3f})  "
                  f"ns-3 xOPT={x_opt:7.3f} (theory {theory_x_opt(s):6.3f})  "
                  f"ns-3 PoA={c_ne/c_opt:5.3f} (theory {r['poa_th']:5.3f})")
    json.dump(out, open("../results/ns3_B.json","w"), indent=1)

# ----------------------------------------------------------------- experiment C
def expC():
    out = []
    links = [("10Mbps","1ms","fast peer link"), ("1Mbps","20ms","slow peer link"),
             ("200kbps","100ms","very slow peer link")]
    for bwv, dlv, label in links:
        for s in (0.1, 0.33, 0.6, 1.0):
            extra = dict(lanBw=bwv, lanDelay=dlv)
            kws = [dict(base(s=s, x=float(theory_x_opt(s)), seed=sd), **extra) for sd in SEEDS]
            a_opt = agg(batch(kws))
            x = theory_x_ne(s)
            for _ in range(3):
                br,_ = best_response(float(x), s, "loss", 1, extra=extra)
                x = float(np.exp(0.5*np.log(x)+0.5*np.log(max(br,1e-6))))
            out.append(dict(link=label, bw=bwv, delay=dlv, s=s, x_ne=float(x),
                            x_opt_th=theory_x_opt(s), ratio=float(x/theory_x_opt(s)),
                            age_at_opt=a_opt["age"]))
            print(f"C {label:20s} s={s:4.2f}  xNE/xOPT = {x/theory_x_opt(s):6.3f}   "
                  f"(>1 racing, <1 free riding)")
    json.dump(out, open("../results/ns3_C.json","w"), indent=1)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    {"A": expA, "B": expB, "C": expC}[which]()
