"""Experiment D. The server rules compared at packet level.

Reviewer-facing question: do the rules keep their ranking when requests are
real packets that queue and come back after a delay?  Each rule fixes a
symmetric rate, the scenario is run with that rate, and the social cost is
measured in the simulator.  The denominator is the optimum measured in the
same simulator under the same limiter, so nothing is one by construction.
"""
import json, numpy as np, ns3_driver as D

LAM, ETA, C, N = D.LAM, D.ETA, D.C, D.N

def rules(s, mech):
    k = 1 + s*(N-1)
    return {
        "Fetch at the change rate":        LAM,
        "Single-client optimum":           np.sqrt(LAM/C),
        "Shared pool, no charge":          D.theory_x_ne(s),
        "Equal per-client quotas":         float(np.sqrt(LAM/C)/k),
        "Charge of the price theorem":     D.theory_x_opt(s),
    }

if __name__ == "__main__":
    B = {(r["mech"], r["s"]): r for r in json.load(open("../results/ns3_B.json"))}
    out = []
    for mech, K in (("loss",1), ("queue",5)):
        for s in (0.0, 0.33, 1.0):
            ref = B[(mech, s)]
            c_opt = ref["cost_opt"]
            row = dict(mech=mech, s=s, x_opt=ref["x_opt"], cost_opt=c_opt)
            for name, x in rules(s, mech).items():
                a = D.agg(D.batch([D.base(s=s, x=float(x), seed=sd, mech=mech, K=K)
                                   for sd in D.SEEDS]))
                row[name] = dict(x=float(x), cost=a["cost"], ratio=a["cost"]/c_opt)
                print(f"D {mech:5s} s={s:4.2f}  {name:30s} x={x:8.3f}  "
                      f"cost/opt = {a['cost']/c_opt:6.3f}", flush=True)
            out.append(row)
            print(flush=True)
    json.dump(out, open("../results/ns3_D.json","w"), indent=1)
