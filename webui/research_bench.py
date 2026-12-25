"""Benchmark of Parallel Web Research on a fixed, synthetic document set (reproducible, with known ground truth).

  python3 research_bench.py --port 8100 --missions 32 --n 1,2,4,8 --modes sequential,independent,kv,kv+dedupe

The corpus describes fictional space missions. Every mission has a page with four facts (launch year, agency, instrument,
target); some pages have a mirror (same content, other URL), agencies and news pages repeat facts (independent
confirmation), some news pages carry a wrong value. Network latency is simulated per URL (--latency).
"""
import argparse
import json
import random
import re
import sys
import threading
import time

import research
from research import norm

AGENCIES = ["Helio Space Agency", "Northern Orbital Authority", "Meridian Aerospace Council", "Pacific Rim Space Office",
            "Atlas Federation Space Program", "Southern Cross Spaceflight Board"]
INSTRUMENTS = ["coronagraph", "transit photometer", "spectrograph", "interferometer", "microwave radiometer",
               "infrared bolometer", "polarimeter", "astrometric camera", "radial velocity unit", "occultation shade"]
STARS = ["HD 40117", "Gliese 886", "Tau Vela", "Kappa Lyrae", "Wolf 1271", "Ross 903", "Epsilon Corvi", "Lacaille 77",
         "HD 91234", "Struve 2398", "Luyten 726", "Gamma Pavonis", "Zeta Reticuli", "Mu Arae", "HD 17051", "Kruger 60"]
NAMES = ["Orrery", "Halcyon", "Meridian", "Cinder", "Lantern", "Quill", "Borealis", "Tessera", "Vesper", "Argent", "Mistral",
         "Cobalt", "Ember", "Fathom", "Glacier", "Harrier", "Isthmus", "Juniper", "Kestrel", "Lodestar", "Monsoon", "Nimbus",
         "Obsidian", "Pennant", "Quasar", "Ripple", "Sable", "Talon", "Umbra", "Verity", "Willow", "Xenon", "Yonder", "Zephyr",
         "Anvil", "Beacon", "Corsair", "Drift", "Eddy", "Flint", "Garnet", "Harbor", "Ivory", "Jasper", "Keystone", "Larch",
         "Mantle", "Nectar", "Onyx", "Pylon", "Quartz", "Rampart", "Sextant", "Thistle", "Updraft", "Vortex", "Wren", "Yarrow",
         "Zenith", "Aurora", "Basalt", "Caldera", "Dune", "Estuary"]


def make_corpus(m, seed=7):
    rnd = random.Random(seed)
    docs, truth = {}, {}
    missions = []
    for i in range(m):
        name = f"{NAMES[i % len(NAMES)]}-{rnd.randint(2, 9)}"
        t = {"launch year": str(rnd.randint(2031, 2048)), "agency": rnd.choice(AGENCIES),
             "instrument": rnd.choice(INSTRUMENTS), "target": rnd.choice(STARS)}
        truth[name] = t
        missions.append(name)
        slug = name.lower()
        body = (f"Mission {name}\n{name} was launched in {t['launch year']} by the {t['agency']}. Its principal instrument "
                f"is the {t['instrument']}. The mission observes {t['target']}. "
                f"{name} operates from a halo orbit and sends weekly data packages to the ground segment.")
        url = f"https://spacearchive.example/missions/{slug}"
        docs[url] = {"title": f"Mission {name}", "text": body}
        if rnd.random() < 0.4:   # mirror: the same content at another address
            docs[f"https://mirror.example/archive/{slug}"] = {"title": f"Mission {name}", "text": body}
    by_ag = {}
    for n, t in truth.items():
        by_ag.setdefault(t["agency"], []).append(n)
    for ag, ns in by_ag.items():
        lines = "\n".join(f"- {n}, launched in {truth[n]['launch year']}" for n in ns)
        docs[f"https://spacearchive.example/agencies/{ag.lower().replace(' ', '-')}"] = {
            "title": ag, "text": f"{ag}\nMissions flown by the {ag}:\n{lines}"}
    wrong = 0
    for n in missions:
        if rnd.random() < 0.35:
            t = truth[n]
            yr = t["launch year"]
            if rnd.random() < 0.2:
                yr = str(int(yr) + 1)
                wrong += 1
            docs[f"https://spacenews.example/{n.lower()}-update"] = {
                "title": f"News: {n} update",
                "text": f"News: {n} update\nThe {n} spacecraft, launched in {yr}, carries a {t['instrument']} to study {t['target']}."}
    hub = "\n".join(f"- {n}: https://spacearchive.example/missions/{n.lower()}" for n in missions)
    docs["https://spacearchive.example/index"] = {
        "title": "Space mission archive: index of exoplanet missions",
        "text": "Archive of exoplanet survey missions. Each mission page lists launch year, agency, instrument and target.\n" + hub}
    for k in range(10):   # distractors with similar words
        docs[f"https://blog.example/post-{k}"] = {"title": f"Notes on survey missions {k}",
                                                  "text": f"A general essay about exoplanet survey missions number {k}, with no mission data."}
    return docs, truth, missions


def goal_for(m):
    return (f"Collect launch year, agency, instrument and target for each of the {m} exoplanet survey missions listed in "
            "the space mission archive, and report where the sources disagree.")


def score(res, truth):
    """Coverage, citation accuracy and false-fact rate against the ground truth."""
    facts = res.ev.all_facts()
    found, total = set(), 0
    for n, t in truth.items():
        for at, v in t.items():
            total += 1
    wrong = 0
    n_ok = 0
    for s, at, v, url, q, ag, h in facts:
        mission = next((n for n in truth if norm(n) in s or s in norm(n)), None)
        if not mission:
            wrong += 0
            continue
        n_ok += 1
        hit = [a for a, tv in truth[mission].items() if norm(tv) in v or v in norm(tv)]
        if hit:
            for a in hit:
                found.add((mission, a))
        else:
            wrong += 1
    return {"coverage": round(len(found) / total, 3), "facts": len(facts), "false_facts": wrong,
            "false_rate": round(wrong / max(1, n_ok), 3)}


class Monitor(threading.Thread):
    def __init__(self, h):
        super().__init__(daemon=True)
        self.h, self.stop_, self.samples = h, threading.Event(), []

    def run(self):
        while not self.stop_.wait(1.0):
            try:
                s = self.h.stats()
                self.samples.append((s["gpu_util"], s["gpu_process_used"], s["cells_unique"], s["cells_logical"], s["live_contexts"]))
            except Exception:
                pass


def run_one(h, mode, n, m, latency, seed, docs, truth, missions):
    flags = {"sequential": dict(n=1, kv_share=False, dedupe=False, shared=False),
             "independent": dict(n=n, kv_share=False, dedupe=False, shared=False),
             "kv": dict(n=n, kv_share=True, dedupe=False, shared=True),
             "kv+dedupe": dict(n=n, kv_share=True, dedupe=True, shared=True)}[mode]
    web = research.CorpusWeb(docs, latency=latency)
    nn = flags["n"]
    # the lead's background is the archive index (the same text for every mode)
    idx = docs["https://spacearchive.example/index"]
    bg = research.web_block("https://spacearchive.example/index", idx["title"], idx["text"], 6000)
    # assignments: missions dealt round-robin, so that agencies are shared between researchers
    per = [[] for _ in range(max(1, nn))]
    for i, mi in enumerate(missions):
        per[i % len(per)].append(mi)
    assignments = [{"name": f"missions {', '.join(p[:3])}{'...' if len(p) > 3 else ''}",
                    "focus": "For each of these missions find launch year, agency, instrument, target: " + ", ".join(p)
                             + ". Mission pages are at https://spacearchive.example/missions/<name in lowercase>. Confirm each launch year "
                             "with a second source: the agency page https://spacearchive.example/agencies/<agency name in lowercase, spaces as hyphens>.",
                    "queries": [p[0]]} for p in per if p]
    st0 = h.stats()
    mon = Monitor(h)
    mon.start()
    t0 = time.time()
    res = research.Research(goal_for(m), h, web, background=bg, assignments=assignments, max_rounds=10, seed=seed,
                            max_agents=len(assignments), doc_chars=1500, **{k: v for k, v in flags.items()})
    res.run()
    dt = time.time() - t0
    mon.stop_.set()
    st1 = h.stats()
    f = res.fetcher.stat
    mem = max((x[1] for x in mon.samples), default=0)
    util = [x[0] for x in mon.samples]
    kv_ratio = [1 - x[2] / x[3] for x in mon.samples if x[3]]
    sc = score(res, truth)
    srcs = res.ev.counts()
    out = {"mode": mode, "n": nn, "missions": m, "seconds": round(dt, 1),
           "valid_sources": srcs["sources"], "unique_sources": srcs["unique_sources"],
           "http_requested": f["requested"] + f["search_requested"], "http_network": web.requests,
           "dup_http_reduction": round(1 - web.requests / max(1, f["requested"] + f["search_requested"]), 3),
           "prefill_rows": st1["prefill_tokens"] - st0["prefill_tokens"],
           "cached_rows": st1["cached_tokens"] - st0["cached_tokens"],
           "gen_tokens": st1["decode_tokens"] - st0["decode_tokens"],
           "tok_s": round((st1["decode_tokens"] - st0["decode_tokens"]) / dt, 1),
           "gpu_mem_mib_peak": round(mem / 2**20) if mem > 1e6 else mem,
           "gpu_util_avg": round(sum(util) / max(1, len(util)), 1),
           "kv_shared_peak": round(max(kv_ratio, default=0), 3),
           "mem_waits": st1["mem_waits"] - st0["mem_waits"],
           "errors": len(res.errors), "facts_verified": srcs["facts"], "conflicts": srcs["conflicts"], **sc}
    out["success"] = int(sc["coverage"] >= 0.9 and sc["false_rate"] <= 0.1)
    out["success_per_gpu_hour"] = round(out["success"] * 3600 / dt, 2)
    return out, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--missions", type=int, default=32)
    ap.add_argument("--n", default="1,2,4,8")
    ap.add_argument("--modes", default="sequential,independent,kv,kv+dedupe")
    ap.add_argument("--latency", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="research-bench.jsonl")
    a = ap.parse_args()
    h = research.Housho(a.port)
    docs, truth, missions = make_corpus(a.missions)
    done = set()
    plan = [(m, n) for n in [int(x) for x in a.n.split(",")] for m in a.modes.split(",") if m != "sequential"]
    if "sequential" in a.modes.split(","):
        plan.append(("sequential", 1))
    for mode, n in plan:
        if True:
            r, res = run_one(h, mode, n, a.missions, a.latency, a.seed, docs, truth, missions)
            print(json.dumps(r), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            if res.errors:
                print("  errors:", res.errors[:3], flush=True)


if __name__ == "__main__":
    main()
