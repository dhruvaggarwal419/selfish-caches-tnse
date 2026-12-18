"""Build a larger set of English Wikipedia edit timestamps (public API).

Selection (deterministic given the API responses):
  * top_YYYY_MM: for months 2026/08, 2026/07, 2026/06 (in that order), walk the
    Wikimedia Pageviews "top" list in rank order, skip non-article pages, resolve
    redirects to the canonical title, skip titles already chosen (original 50 or an
    earlier month), and take the first TOP_PER_MONTH new titles.
  * steady_<topic>: a fixed hand-picked list of less popular but long-lived
    articles (science, places, companies, software), checked to exist via the API.
For each page: up to MAX_REV revision timestamps older than CUTOFF (following
rvcontinue). Pages with fewer than MIN_REV revisions are dropped.
Output: wiki_revisions_large.json = {title: {"category": str, "ts": [ISO, newest first]}},
merged with the original 50 pages of wiki_revisions_many.json (read-only).
"""
import json, os, sys, time, urllib.error, urllib.request, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "wiki_revisions_many.json")
OUT = os.path.join(HERE, "wiki_revisions_large.json")
CKPT = sys.argv[1] if len(sys.argv) > 1 else OUT + ".partial"   # resume file
UA = {"User-Agent": "freshness-game-research/0.1 (academic study of edit timing)"}
CUTOFF = "2026-09-01T00:00:00Z"
MONTHS = ["2026/08", "2026/07", "2026/06"]
TOP_PER_MONTH = 100
MAX_REV, MIN_REV = 2000, 500
SKIP_PREFIX = ("Special:", "Wikipedia:", "File:", "Portal:", "Help:", "Template:", "Category:",
               "Talk:", "User:", "User_talk:", "Draft:", "Module:", "MediaWiki:", "Book:", "TimedText:")
SKIP_EXACT = {"Main_Page", "-"}
STEADY = {
    "steady_science": ["Mitochondrion", "Plate tectonics", "Periodic table", "Entropy", "Higgs boson",
                       "Graphene", "CRISPR gene editing", "Neutron star", "Enzyme", "Photon",
                       "Superconductivity", "Quantum entanglement"],
    "steady_places": ["Dehradun", "Roorkee", "Reykjavík", "Tasmania", "Lake Baikal", "Kyoto", "Patagonia",
                      "Uttarakhand", "Ljubljana", "Mount Kilimanjaro", "Bhutan", "Andorra"],
    "steady_companies": ["Siemens", "Nestlé", "Tata Motors", "Infosys", "Maersk", "Unilever", "Toyota",
                         "Boeing", "Samsung Electronics", "Volvo Cars", "IKEA", "Nokia", "Intel"],
    "steady_software": ["Git", "PostgreSQL", "Vim (text editor)", "Firefox", "LibreOffice", "Emacs",
                        "Apache HTTP Server", "SQLite", "Docker (software)", "Kubernetes", "GIMP",
                        "Blender (software)", "VLC media player"],
}


DELAY = [0.5]   # base pause between requests; grows after a 429 (adaptive politeness)


def get(url):
    for attempt in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                d = json.load(r)
            time.sleep(DELAY[0])
            return d
        except urllib.error.HTTPError as e:
            wait = 2 ** attempt
            if e.code == 429:
                wait = max(wait, int(e.headers.get("Retry-After", "5") or 5))
                DELAY[0] = min(DELAY[0] * 1.5, 10.0)
            print(f"  retry {attempt + 1} after {wait}s: {e} (delay now {DELAY[0]:.1f}s)", flush=True)
            time.sleep(wait)
        except Exception as e:
            wait = 2 ** attempt
            print(f"  retry {attempt + 1} after {wait}s: {e}", flush=True)
            time.sleep(wait)
    raise RuntimeError("giving up on " + url)


def api(params):
    params = dict(params, format="json", formatversion="2")
    return get("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params))


def canonical(titles):
    """Map each input title -> canonical article title (None if missing / not namespace 0)."""
    res = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        d = api({"action": "query", "titles": "|".join(chunk), "redirects": "1"})["query"]
        step = {}
        for k in ("normalized", "redirects"):
            for x in d.get(k, []):
                step[x["from"]] = x["to"]
        ok = {p["title"] for p in d.get("pages", []) if "missing" not in p and "invalid" not in p and p.get("ns") == 0}
        for t in chunk:
            c, seen = t, set()
            while c in step and c not in seen:
                seen.add(c); c = step[c]
            res[t] = c if c in ok else None
    return res


def fetch_ts(title):
    ts, cont = [], {}
    while len(ts) < MAX_REV:
        q = {"action": "query", "prop": "revisions", "titles": title, "rvprop": "timestamp",
             "rvlimit": "500", "rvstart": CUTOFF, "rvdir": "older"}
        q.update(cont)
        d = api(q)
        page = d["query"]["pages"][0]
        ts += [r["timestamp"] for r in page.get("revisions", [])]
        if "continue" not in d:
            break
        cont = {"rvcontinue": d["continue"]["rvcontinue"]}
    return ts[:MAX_REV]


def select():
    orig = json.load(open(ORIG))
    chosen = {}                      # title -> (category, how)
    taken = set(orig)
    for m in MONTHS:
        cat = "top_" + m.replace("/", "_")
        arts = get(f"https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/{m}/all-days")
        arts = arts["items"][0]["articles"]
        cands = [a for a in arts if a["article"] not in SKIP_EXACT and not a["article"].startswith(SKIP_PREFIX)]
        canon = canonical([a["article"].replace("_", " ") for a in cands])
        n = 0
        for a in cands:
            c = canon[a["article"].replace("_", " ")]
            if c is None or c in taken:
                continue
            taken.add(c); chosen[c] = (cat, f"pageviews top {m} rank {a['rank']} ({a['article']})")
            n += 1
            if n == TOP_PER_MONTH:
                break
    for cat, titles in STEADY.items():
        canon = canonical(titles)
        for t in titles:
            c = canon[t]
            if c is None:
                print("  steady title missing:", t, flush=True); continue
            if c in taken:
                print("  steady title already chosen:", t, flush=True); continue
            taken.add(c); chosen[c] = (cat, "hand-picked steady page")
    return orig, chosen


def main():
    orig, chosen = select()
    print(len(chosen), "new pages selected", flush=True)
    state = json.load(open(CKPT)) if os.path.exists(CKPT) else {}
    for i, (t, (cat, how)) in enumerate(chosen.items()):
        if t not in state:
            ts = fetch_ts(t)
            state[t] = {"category": cat, "how": how, "ts": ts}
            json.dump(state, open(CKPT, "w"))
            print(i + 1, cat, t, len(ts), ts[-1] if ts else None, flush=True)
    out = {k: v for k, v in orig.items()}
    for t, v in state.items():
        if t in chosen and len(v["ts"]) >= MIN_REV and t not in out:
            out[t] = {"category": v["category"], "ts": v["ts"]}
    json.dump(out, open(OUT, "w"))
    sel = {t: {"how": v["how"], "n": len(v["ts"]), "kept": t in out} for t, v in state.items() if t in chosen}
    json.dump(sel, open(CKPT + ".selection.json", "w"), indent=0, ensure_ascii=False)
    print("saved", len(out), "pages to", OUT, flush=True)


if __name__ == "__main__":
    main()
