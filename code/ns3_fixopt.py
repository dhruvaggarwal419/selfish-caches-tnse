"""Redo only the social-optimum sweep of experiment B on a wider rate grid.
The first sweep ran from 0.15 to 40 and the queueing mechanism pushed the
optimum below the low end, so the reported optimum was the grid floor."""
import json, numpy as np, ns3_driver as D

if __name__ == "__main__":
    rows = json.load(open("../results/ns3_B.json"))
    grid = np.exp(np.linspace(np.log(0.02), np.log(60), 20))
    for r in rows:
        mech, s = r["mech"], r["s"]
        K = 5 if mech == "queue" else 1
        ds = [D.agg(D.batch([D.base(s=s, x=float(x), seed=sd, mech=mech, K=K) for sd in D.SEEDS]))
              for x in grid]
        cost = np.array([d["cost"] for d in ds])
        j = int(cost.argmin()); lo, hi = max(j-1,0), min(j+1,len(grid)-1)
        x_opt, c_opt = float(grid[j]), float(cost[j])
        if hi-lo == 2:
            g = np.log(grid[lo:hi+1]); a2,a1,a0 = np.polyfit(g, cost[lo:hi+1], 2)
            if a2 > 0:
                x_opt = float(np.exp(np.clip(-a1/(2*a2), g[0], g[-1])))
                c_opt = float(a2*np.log(x_opt)**2 + a1*np.log(x_opt) + a0)
        r["x_opt"], r["cost_opt"] = x_opt, c_opt
        r["poa"] = float(r["cost_ne"]/c_opt)
        r["opt_at_edge"] = bool(j in (0, len(grid)-1))
        print(f"B2 {mech:5s} s={s:4.2f}  xNE={r['x_ne']:8.3f} ({r['x_ne_th']:8.3f})  "
              f"xOPT={x_opt:7.3f} ({r['x_opt_th']:6.3f})  PoA={r['poa']:5.3f} ({r['poa_th']:5.3f})"
              f"{'  EDGE' if r['opt_at_edge'] else ''}", flush=True)
    json.dump(rows, open("../results/ns3_B.json","w"), indent=1)
