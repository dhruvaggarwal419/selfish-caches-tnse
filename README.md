# Racing and free riding for fresh copies

Code and data for the paper "Racing and Free Riding for Fresh Copies: Selfish
Caches That Share a Rate-Limited Server".

Every table and figure in the paper can be regenerated from this repository.
The map from a result in the paper to the script that produces it is in
`RESULTS.md`.

## What is here

```
code/     python scripts: theory checks, event simulator, learners, traces
ns3/      the packet-level scenario, one C++ file for ns-3
data/     the Wikipedia edit histories, as collected on 2 October 2026
results/  the output of every run reported in the paper, as json and as text
figs/     the figures used in the paper
```

## Running the python part

Python 3.11 with numpy and scipy is enough.

```
pip install -r requirements.txt
cd code
python3 verify_new_theory.py      # the closed-form price of anarchy and both bounds
python3 theory2.py                # the rate-limiter table and the costly-sharing table
python3 multiobj3.py              # the many-object sandwich check
python3 net2.py                   # sharing networks: positive definiteness and uniqueness
python3 baselines3.py             # the baseline comparison
python3 learnprice2.py            # the price-learning protocol and its noise sweep
python3 rq5.py && python3 rq5b.py # every limiter with its own benchmarks
python3 traces2.py                # the Wikipedia replay
```

Each script writes its numbers to `../results/` and prints the same numbers to
the terminal. Seeds are fixed inside the scripts, so a rerun reproduces the
published numbers exactly on the same version of numpy.

## Running the ns-3 part

The packet-level results need ns-3. They were produced with ns-3.45 on macOS
with an optimized build.

```
# from the ns-3 source directory
cp /path/to/this/repo/ns3/cache-game.cc scratch/
./ns3 configure --build-profile=optimized --disable-werror \
     --enable-modules=core,network,internet,point-to-point,applications,\
traffic-control,flow-monitor,stats,internet-apps,csma
./ns3 build
```

Then point `NS3_DIR` at that directory and run

```
export NS3_DIR=/path/to/ns-3.45
cd code
python3 ns3_driver.py A     # the acceptance and age check
python3 ns3_driver.py B     # equilibrium and optimum under three limiters
python3 ns3_fixopt.py       # the optimum sweep on the wider rate grid
python3 ns3_driver.py C     # the cost of the sharing link
python3 ns3_rules.py        # five server rules at packet level
```

The driver caches each ns-3 run under `results/ns3_cache/`, keyed by its
arguments, so an interrupted sweep resumes where it stopped.

## Data

`data/wiki_snapshot_20261002.json` holds the revision timestamps of 121
Wikipedia pages with 500 to 2000 edits each, up to 1 September 2026, collected
through the MediaWiki API on 2 October 2026. `code/fetch_wiki_large.py` is the
collector. Wikipedia text and metadata are under CC BY-SA 4.0.

## License

The code is released under the MIT license. See `LICENSE`.
