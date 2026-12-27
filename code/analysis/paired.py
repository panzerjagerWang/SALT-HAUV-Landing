"""Paired differences of the strict success rate with bootstrap intervals over scenarios.

For every comparison of the manuscript's paired tables: the scenarios won by each method alone, the difference of the
strict success rates in percentage points, and its 95 % percentile interval from 20,000 bootstrap resamples of the
scenarios (fixed seed). The p-values stay those of runs/report/numbers.json and followup.json (exact McNemar, Holm).

  python code/analysis/paired.py      -> runs/report/paired.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/analysis"))
B = 20000


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def batch(name):
    rows = []
    for part in ("L12", "L3"):
        rows += load(ROOT/f"runs/test/{name}_{part}.jsonl")
    return {int(r["seed"]): r for r in rows}


def hil():
    out = {}
    for path in sorted((ROOT/"runs/hil_main").glob("block*.jsonl")):
        for r in load(path):
            if "seed" in r and "method" in r and r["outcome"] != "void":
                out.setdefault(r["method"], {})[int(r["seed"])] = r
    for path in sorted((ROOT/"runs/hil_hold24").glob("block*.jsonl")):
        for r in load(path):
            if "seed" in r and r["outcome"] != "void":
                out.setdefault("ours_hold24", {})[int(r["seed"])] = r
    for path in sorted((ROOT/"runs/followup/hil_vgate").glob("block*.jsonl")):
        for r in load(path):
            if "seed" in r and r["outcome"] != "void":
                out.setdefault("vgate", {})[int(r["seed"])] = r
    return out


def diff(a, b, rng, levels=None):
    seeds = sorted(set(a) & set(b))
    if levels is not None:
        seeds = [s for s in seeds if int(round(a[s]["level"])) in levels]
    x = np.array([bool(a[s]["strict"]) for s in seeds], float)
    y = np.array([bool(b[s]["strict"]) for s in seeds], float)
    d = x - y
    boot = rng.integers(0, len(d), (B, len(d)))
    means = d[boot].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=len(d), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()), diff=100*float(d.mean()),
                lo=100*float(lo), hi=100*float(hi))


def main():
    rng = np.random.default_rng(20261227)
    out = {"batch": {}, "batch_L3": {}, "hil": {}}
    ours = batch("ours_s0")
    for name in ("vgate", "gate", "track", "sac_timing", "sac_hybrid", "sac_g1_s0", "sac_g1_s1", "sac_g1_s2", "random",
                 "abl_nocritic", "abl_nowaveoff", "abl_hold24", "abl_bootstrap", "abl_single", "abl_data1500"):
        other = {int(r["seed"]): r for part in ("L12", "L3")
                 for r in load(ROOT/f"runs/test/{'sens/' if name == 'random' else ''}{name}_{part}.jsonl")}
        out["batch"][name] = diff(ours, other, rng)
        out["batch_L3"][name] = diff(ours, other, rng, levels={3})
    vg = batch("vgate")
    for name in ("gate", "track"):
        out["batch"][f"vgate_vs_{name}"] = diff(vg, batch(name), rng)
    H = hil()
    for name in ("gate", "track", "vgate", "ours_hold24"):
        out["hil"][name] = diff(H["ours"], H[name], rng)
    out["hil"]["vgate_vs_gate"] = diff(H["vgate"], H["gate"], rng)
    # the counts must agree with the McNemar counts of the report
    N = json.loads((ROOT/"runs/report/numbers.json").read_text())
    for name, row in out["batch"].items():
        key = f"ours_s0_vs_{name}"
        if key in N["batch_tests"]:
            t = N["batch_tests"][key]
            assert (t["a_only"], t["b_only"]) == (row["a_only"], row["b_only"]), (name, t, row)
    for name in ("gate", "track"):
        t = N["hil_tests"][f"ours_vs_{name}"]
        assert (t["a_only"], t["b_only"]) == (out["hil"][name]["a_only"], out["hil"][name]["b_only"]), name
    (ROOT/"runs/report/paired.json").write_text(json.dumps(out, indent=1))
    for part, rows in out.items():
        for name, r in rows.items():
            print(part, name, f"{r['a_only']}/{r['b_only']} {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]")


if __name__ == "__main__":
    main()
