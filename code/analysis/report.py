"""Collect every number of the result tables from the run files into runs/report/numbers.json.

Sources: runs/hil_main/block*.jsonl (hardware in the loop, pulled from the HIL machine), runs/test/*.jsonl (batch test
set), runs/test/gen, runs/test/sitl and runs/test/vision. Nothing is typed by hand.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/analysis"))
from stats import holm, load, mcnemar, wilson  # noqa: E402

TEST = ROOT/"runs/test"
HIL = ROOT/"runs/hil_main"
HIL2 = ROOT/"runs/hil_hold24"
OUT = ROOT/"runs/report"
REST = ("landed",)


def clean(path):
    """Rows of one result file. A flight that stopped with a technical error has no outcome; it is replaced by its
    repeat flight (<name>.refly.jsonl) when there is one and left out otherwise."""
    rows = [r for r in load(path) if "seed" in r]
    again = Path(path).with_suffix(".refly.jsonl")
    repeat = {r["seed"]: r for r in load(again)} if again.exists() else {}
    return [repeat.get(r["seed"], r) for r in rows if r["outcome"] != "error" or r["seed"] in repeat]


def summary(rows):
    n = len(rows)
    if n == 0:
        return None
    k = sum(bool(r["strict"]) for r in rows)
    p, lo, hi = wilson(k, n)
    landed = [r for r in rows if r["outcome"] in REST]
    times = np.array([r["time"] for r in rows])
    out = dict(n=n, strict=k, rate=p, lo=lo, hi=hi, landed=len(landed)/n,
               outcomes={o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
               time_mean=float(times.mean()), time_median=float(np.median(times)), time_p90=float(np.quantile(times, .9)))
    td = [r for r in rows if "td_vn" in r]
    if td:
        out.update(td_vn_median=float(np.median([abs(r["td_vn"]) for r in td])), td_vt_median=float(np.median([r["td_vxy"] for r in td])),
                   td_tilt_median=float(np.median([r["td_tilt"] for r in td])),
                   fail_vn=sum(abs(r["td_vn"]) >= .45 for r in td)/len(td), fail_vt=sum(r["td_vxy"] >= .30 for r in td)/len(td),
                   fail_tilt=sum(r["td_tilt"] >= 8. for r in td)/len(td))
    if rows and "wave_offs" in rows[0]:
        out["wave_offs_mean"] = float(np.mean([r.get("wave_offs", 0) for r in rows]))
    return out


def by_level(rows):
    levels = sorted({int(r["level"]) for r in rows})
    out = {f"L{lv}": summary([r for r in rows if int(r["level"]) == lv]) for lv in levels}
    out["all"] = summary(rows)
    return out


def pair(rows_a, rows_b):
    index = {r["seed"]: r for r in rows_b}
    a = [bool(r["strict"]) for r in rows_a if r["seed"] in index]
    b = [bool(index[r["seed"]]["strict"]) for r in rows_a if r["seed"] in index]
    only_a, only_b, p = mcnemar(a, b)
    return dict(n=len(a), a_only=only_a, b_only=only_b, p=p)


def batch(name):
    rows = []
    for part in ("L12", "L3"):
        path = TEST/f"{name}_{part}.jsonl"
        if path.exists():
            rows += clean(path)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = {}

    # ---- hardware in the loop, main comparison
    hil = {}
    for path in sorted(HIL.glob("block*.jsonl")):
        for r in load(path):
            if "seed" in r and "method" in r and r["outcome"] != "void":
                hil.setdefault(r["method"], {})[r["seed"]] = r      # the last valid attempt of a scenario counts
    # SALT is the original rule (wave-off until 30 s, runs/hil_main; 2026-12-27). The rule of 2026-12-18 that
    # ends the wave-off at 24.1 s was flown on the same 100 scenarios (runs/hil_hold24) and is kept as ours_hold24.
    if len(list(HIL2.glob("block*.jsonl"))) == 4:
        for path in sorted(HIL2.glob("block*.jsonl")):
            for r in load(path):
                if "seed" in r and r["outcome"] != "void":
                    hil.setdefault("ours_hold24", {})[r["seed"]] = r
    hil = {m: list(v.values()) for m, v in hil.items()}
    if hil:
        numbers["hil"] = {m: by_level(rows) for m, rows in hil.items()}
        if {"ours", "gate", "track"} <= set(hil):
            tests = {"ours_vs_gate": pair(hil["ours"], hil["gate"]), "ours_vs_track": pair(hil["ours"], hil["track"])}
            adjusted = holm([tests["ours_vs_gate"]["p"], tests["ours_vs_track"]["p"]])
            tests["ours_vs_gate"]["p_holm"], tests["ours_vs_track"]["p_holm"] = adjusted
            numbers["hil_tests"] = tests
        numbers["hil_estimator"] = {m: dict(position_rms=float(np.median([r["own_position_rms"] for r in rows if "own_position_rms" in r])),
                                            velocity_rms=float(np.median([r["own_velocity_rms"] for r in rows if "own_velocity_rms" in r])))
                                    for m, rows in hil.items()}
        late = [r["timing"]["late_p99_ms"] for rows in hil.values() for r in rows if "timing" in r]
        numbers["hil_timing"] = dict(late_p99_median=float(np.median(late)), late_p99_max=float(np.max(late)), flights=len(late))
        # batch twins: the same scenarios in the batch simulation
        twins = {}
        for m, name in (("ours", "ours_s0"), ("gate", "gate"), ("track", "track"), ("ours_hold24", "abl_hold24")):
            seeds = {r["seed"] for r in hil.get(m, [])}
            rows = [r for r in batch(name) if r["seed"] in seeds]
            twins[m] = by_level(rows) if rows else None
        numbers["hil_twins"] = twins

    # ---- batch test set
    names = ["ours_s0", "ours_fit1", "ours_fit2", "gate", "track", "sac_hybrid", "sac_timing", "abl_nowaveoff", "abl_nocritic",
             "abl_bootstrap", "abl_single", "abl_data1500", "ours_r1", "ours_r2"]
    # added after the first round of tests (2026-12-16, fixed before the runs): the velocity gate, SAC without discount
    # (three seeds) and the decision-rule variants V1 and V2; copied from runs/followup into runs/test
    # abl_hold24 is SALT with the wave-off ended at 24.1 s (the rule of 2026-12-18)
    names += [n for n in ("vgate", "sac_g1_s0", "sac_g1_s1", "sac_g1_s2", "abl_v1", "abl_v2", "abl_hold24")
              if (TEST/f"{n}_L12.jsonl").exists() and (TEST/f"{n}_L3.jsonl").exists()]
    rows = {n: batch(n) for n in names}
    control = []
    for part in ("L12", "L3"):                       # control without a critic: commit after a random delay
        if (TEST/f"sens/random_{part}.jsonl").exists():
            control += clean(TEST/f"sens/random_{part}.jsonl")
    if len(control) == 400:
        rows["random"] = control
        names.append("random")
    numbers["batch"] = {n: by_level(r) for n, r in rows.items() if r}
    # The Holm correction is applied within each family of comparisons: the compared methods, and the ablation variants.
    families = dict(methods=("gate", "track", "sac_hybrid", "sac_timing", "vgate", "sac_g1_s0", "sac_g1_s1", "sac_g1_s2"),
                    ablation=("abl_nowaveoff", "abl_nocritic", "abl_bootstrap", "abl_single", "abl_data1500", "random", "abl_v1", "abl_v2",
                              "abl_hold24"),
                    fits=("ours_r1", "ours_r2"))
    tests = {}
    for family in families.values():
        block = {f"ours_s0_vs_{o}": pair(rows["ours_s0"], rows[o]) for o in family if rows.get(o)}
        for key, value in zip(block, holm([t["p"] for t in block.values()])):
            block[key]["p_holm"] = value
        tests.update(block)
    numbers["batch_tests"] = tests
    # level 3 only, paired
    numbers["batch_tests_L3"] = {f"ours_s0_vs_{o}": pair([r for r in rows["ours_s0"] if int(r["level"]) == 3], [r for r in rows[o] if int(r["level"]) == 3])
                                 for o in names[3:] if rows.get(o)}

    # ---- generalization, firmware in the loop (lockstep), rendered frames in the loop
    for folder in ("gen", "sitl", "vision"):
        block = {}
        for path in sorted((TEST/folder).glob("*.jsonl")):
            if path.name.endswith(".refly.jsonl"):
                continue
            r = clean(path)
            if r:
                block[path.stem] = summary(r)
        numbers[folder] = block
    for folder in ("sitl", "vision"):       # pooled over the levels
        pooled = {}
        for path in sorted((TEST/folder).glob("*.jsonl")):
            if path.name.endswith(".refly.jsonl"):
                continue
            key = path.stem.rsplit("_L", 1)[0]
            pooled.setdefault(key, []).extend(clean(path))
        numbers[folder + "_pooled"] = {k: summary(v) for k, v in pooled.items()}

    (OUT/"numbers.json").write_text(json.dumps(numbers, indent=1))
    return numbers


def show(numbers):
    def line(name, block):
        parts = []
        for key in ("L1", "L2", "L3", "all"):
            s = block.get(key)
            if s:
                parts.append(f"{key} {s['strict']}/{s['n']}={s['rate']:.3f} [{s['lo']:.2f},{s['hi']:.2f}] t={s['time_mean']:.1f}")
        print(f"  {name:16s}", " | ".join(parts))
    for group in ("hil", "hil_twins", "batch"):
        if group in numbers:
            print(group)
            for name, block in numbers[group].items():
                if block:
                    line(name, block)
    for group in ("hil_tests", "batch_tests", "batch_tests_L3"):
        if group in numbers:
            print(group)
            for name, t in numbers[group].items():
                print(f"  {name:28s} n={t['n']} a_only={t['a_only']} b_only={t['b_only']} p={t['p']:.4g}" + (f" holm={t['p_holm']:.4g}" if "p_holm" in t else ""))
    for group in ("hil_estimator", "hil_timing"):
        if group in numbers:
            print(group, numbers[group])
    for group in ("gen", "sitl_pooled", "vision_pooled"):
        print(group)
        for name, s in numbers.get(group, {}).items():
            print(f"  {name:22s} {s['strict']}/{s['n']}={s['rate']:.3f} [{s['lo']:.2f},{s['hi']:.2f}] t={s['time_mean']:.1f}")


if __name__ == "__main__":
    show(main())
