# Where each number in the paper comes from

Run every script from inside `code/`. Each one writes to `../results/` and
prints the same numbers.

| Paper item | Script | Output file |
|---|---|---|
| Table of rate limiters checked against Assumption 1 | `theory2.py` | printed |
| Closed-form price of anarchy and both regime bounds | `verify_new_theory.py` | printed |
| Costly sharing, the equilibrium and optimum conditions | `theory2.py` | printed |
| Many objects: the sandwich and the deviation check | `multiobj3.py`, `multiobj4.py` | `multiobj3.json` |
| Sharing networks: positive definiteness, spectral radius, uniqueness | `net2.py` | `net2.json` |
| RQ1, formulas against the event simulator | `check_sim.py`, `theory_general.py` | printed |
| RQ2, the baseline table | `baselines3.py` | `baselines3.json`, `baselines3.log` |
| RQ3, learning agents and the measured threshold | `learn2.py` | printed |
| RQ4, the price-learning protocol, its diagnostics and its noise sweep | `learnprice2.py` | `learnprice2.json` |
| RQ5, every rate limiter with its own benchmarks | `rq5.py` then `rq5b.py` | `rq5.json`, `rq5b.json` |
| RQ5, unequal agents | `hetero.py` | printed |
| RQ6, the Wikipedia replay with a held-out half | `traces2.py` | `traces2.json`, `traces2.log` |
| RQ6, many objects on real pages | `multiobj.py` | printed |
| RQ7, the sharing-network table | `network.py` | printed |
| RQ8, packet-level acceptance and age | `ns3_driver.py A` | `ns3_A.json` |
| RQ8, equilibrium and optimum under three limiters | `ns3_driver.py B` then `ns3_fixopt.py` | `ns3_B.json` |
| RQ8, the cost of the sharing link | `ns3_driver.py C` | `ns3_C.json` |
| RQ8, five server rules at packet level | `ns3_rules.py` | `ns3_D.json` |
| Fig. 3, the measured threshold against theory | `learn2.py`, `plots_tnse.py` | `figs/fig_learn.pdf` |

## Seeds

`baselines3.py` uses seeds 0 to 4 for the five runs of each cell.
`learnprice2.py` uses seeds 0 to 3. `net2.py` builds each random graph from a
seed equal to its row index. `ns3_driver.py` uses ns-3 run numbers 1, 2 and 3.
Each seed is set in the script, not on the command line, so there is nothing to
pass in.

## Timing

On an Apple M-series laptop, the python scripts together take about 40 minutes.
`rq5.py` is the slowest at about 8 minutes. The ns-3 sweeps take about 3 hours
in total with nine runs in parallel; the cache under `results/ns3_cache/` makes
a repeat run almost free.

## Known limits of this artifact

The ns-3 numbers depend on the ns-3 version. They were produced with ns-3.45.
The python numbers depend on the numpy random generator; a different numpy
major version can shift the last digit of a simulated mean, though not any
conclusion in the paper.
