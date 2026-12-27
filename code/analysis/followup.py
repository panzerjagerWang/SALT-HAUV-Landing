"""Numbers of the supplementary tests after the first round of tests (2026-12-16, fixed before the runs).

Families: A matched landing time, D BEM vessel on the 200 level 3 test scenarios, E commit and wave-off events of SALT
and the rule variants V1 and V2, F analyses of the existing logs (limits, physical outcomes, agreement of HIL and batch
per scenario), and the paired tests of the changed conditions under one Holm family. B (velocity gate) and C (SAC
without discount) enter the method family of report.py. Writes runs/report/followup.json. Nothing is typed by hand.
python code/analysis/followup.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/analysis"))
from stats import holm, load, mcnemar, wilson  # noqa: E402

TEST, RV, OUT = ROOT/"runs/test", ROOT/"runs/followup", ROOT/"runs/report"
LIMITS = dict(tilt=8., vn=.45, vt=.30)


def rows(*paths):
    out = []
    for p in paths:
        out += [r for r in load(p) if "seed" in r]
    return out


def test_set(folder, name):
    return rows(folder/f"{name}_L12.jsonl", folder/f"{name}_L3.jsonl")


def level(rs, lev):
    return [r for r in rs if int(r["level"]) == lev]


def rate(rs):
    k, n = sum(bool(r["strict"]) for r in rs), len(rs)
    p, lo, hi = wilson(k, n)
    return dict(strict=k, n=n, rate=p, lo=lo, hi=hi, time_mean=float(np.mean([r["time"] for r in rs])),
                timeouts=sum(r["outcome"] == "timeout" for r in rs))


def pair(a, b):
    index = {r["seed"]: r for r in b}
    common = [r for r in a if r["seed"] in index]
    x, y, p = mcnemar([bool(r["strict"]) for r in common], [bool(index[r["seed"]]["strict"]) for r in common])
    return dict(a_only=x, b_only=y, p=p, n=len(common))


def family(tests):
    for key, value in zip(tests, holm([t["p"] for t in tests.values()])):
        tests[key]["p_holm"] = value
    return tests


def strict_with(r, tilt=1., vn=1., vt=1.):
    return r["outcome"] == "landed" and r.get("bounces", 0) == 0 and abs(r.get("td_tilt", 99.)) < LIMITS["tilt"]*tilt \
        and abs(r.get("td_vn", 9.)) < LIMITS["vn"]*vn and r.get("td_vxy", 9.) < LIMITS["vt"]*vt


def main():
    out = {}
    salt = test_set(TEST, "ours_s0")

    # E: events of SALT (a rerun of its test flights with the events logged, which must equal the stored flights), of the
    # variant that ends the wave-off at 24.1 s (its test flights log the events), and the variants V1 and V2
    events = test_set(RV, "ours_events")
    hold24 = test_set(TEST, "abl_hold24")
    stored = {r["seed"]: r for r in salt}
    assert all(all(r[k] == stored[r["seed"]][k] for k in stored[r["seed"]]) for r in events), "event rerun differs"
    out["events"] = events_of(events)
    out["events_hold24"] = events_of(hold24)
    ev = out["events"]
    ev["L3"]["quick_after_24"] = quick_late(level(events, 3))
    variants = {}
    for name in ("v1_nodither", "v2_nodeadline"):
        if (RV/f"{name}_L3.jsonl").exists() and (RV/f"{name}_L12.jsonl").exists():
            rs = test_set(RV, name)
            variants[name] = dict(all=rate(rs), L3=rate(level(rs, 3)), L1=rate(level(rs, 1)), L2=rate(level(rs, 2)),
                                  quick_after_24=quick_late(rs), quick_after_24_L3=quick_late(level(rs, 3)))
    out["variants"] = variants

    # A: matched landing time at level 3
    front = {}
    for path in sorted(RV.glob("gate_t*_L3.jsonl")) + sorted(RV.glob("ours_c*_L3.jsonl")):
        name = path.name[:-len("_L3.jsonl")]
        rs = test_set(RV, name) if (RV/f"{name}_L12.jsonl").exists() else load(path)
        front[name] = dict(L3=rate(level(rs, 3)), all=rate(rs) if len(rs) == 400 else None)
    for name, sub in (("gate_t4", TEST/"gate"), ("ours_c0.94", TEST/"ours_s0")):
        rs = rows(Path(str(sub) + "_L12.jsonl"), Path(str(sub) + "_L3.jsonl"))
        front[name] = dict(L3=rate(level(rs, 3)), all=rate(rs))
    for path in sorted((TEST/"sens").glob("commit_*_L3.jsonl")):
        th = path.name.split("_")[1]
        front[f"ours_nowave_c{th}"] = dict(L3=rate(load(path)), all=None)
    front["ours_nowave_c0.94"] = dict(L3=rate(rows(TEST/"abl_nowaveoff_L3.jsonl")), all=None)
    front["ours_nowave_c0"] = dict(L3=rate(rows(TEST/"abl_nocritic_L3.jsonl")), all=None)
    front = {k.replace(".", "p"): v for k, v in front.items()}                 # no dots in keys (build.py splits paths at dots)
    out["front"] = front
    if all((RV/f"gate_t{t}_L3.jsonl").exists() for t in (1, 2, 3, 6)) and all((RV/f"gate_t{t}_deadline_L3.jsonl").exists() for t in (1, 2)):
        gates = [k for k in front if k.startswith("gate_t")]
        salt_time = front["ours_c0p94"]["L3"]["time_mean"]
        gate_time = front["gate_t4"]["L3"]["time_mean"]
        g_star = min(gates, key=lambda k: abs(front[k]["L3"]["time_mean"] - salt_time))
        critics = [k for k in front if k.startswith("ours_")]
        c_star = min(critics, key=lambda k: abs(front[k]["L3"]["time_mean"] - gate_time))
        def L3rows(name):
            if name == "gate_t4":
                return rows(TEST/"gate_L3.jsonl")
            if name == "ours_c0p94":
                return rows(TEST/"ours_s0_L3.jsonl")
            if name.startswith("ours_nowave_c"):
                th = name[len("ours_nowave_c"):].replace("p", ".")
                return rows(TEST/"abl_nocritic_L3.jsonl") if th == "0" else rows(TEST/"abl_nowaveoff_L3.jsonl") if th == "0.94" \
                    else rows(TEST/"sens"/f"commit_{th}_L3.jsonl")
            return rows(RV/f"{name.replace('p', '.')}_L3.jsonl") if name.startswith("ours_c") else rows(RV/f"{name}_L3.jsonl")
        matched = family({"salt_vs_gate_at_salt_time": dict(pair(L3rows("ours_c0p94"), L3rows(g_star)), other=g_star),
                          "gate_vs_critic_at_gate_time": dict(pair(L3rows("gate_t4"), L3rows(c_star)), other=c_star)})
        out["matched"] = matched

    # D: BEM vessel, 200 level 3 test scenarios
    names = ("ours", "oursbem", "gate", "track", "vgate")
    if all((RV/f"bem_{n}_L3.jsonl").exists() for n in names):
        bem = {n: rows(RV/f"bem_{n}_L3.jsonl") for n in names}
        out["bem200"] = {n: rate(r) for n, r in bem.items()}
        out["bem200_tests"] = family({"ours_vs_gate": pair(bem["ours"], bem["gate"]), "ours_vs_track": pair(bem["ours"], bem["track"]),
                                      "ours_vs_vgate": pair(bem["ours"], bem["vgate"]), "oursbem_vs_gate": pair(bem["oursbem"], bem["gate"]),
                                      "vgate_vs_gate": pair(bem["vgate"], bem["gate"])})      # added 2026-12-28

    # changed conditions of Fig. 8(e): SALT against both rules, one Holm family over all conditions
    gen = {}
    for cond in ("nominal", "swell", "fresh", "light", "heavy", "bem", "way1", "way2"):
        o = load(TEST/"gen"/f"ours_{cond}.jsonl")
        gen[f"{cond}_gate"] = pair(o, load(TEST/"gen"/f"gate_{cond}.jsonl"))
        gen[f"{cond}_track"] = pair(o, load(TEST/"gen"/f"track_{cond}.jsonl"))
    out["gen_tests"] = family(gen)
    out["gen_tests_summary"] = dict(sig_gate=[k[:-5] for k, t in gen.items() if k.endswith("_gate") and t["p_holm"] < .05],
                                    sig_track=[k[:-6] for k, t in gen.items() if k.endswith("_track") and t["p_holm"] < .05])

    # F: limits, physical outcomes, HIL against batch per scenario
    methods = {"ours_s0": salt, "gate": test_set(TEST, "gate"), "track": test_set(TEST, "track"),
               "sac_timing": test_set(TEST, "sac_timing"), "sac_hybrid": test_set(TEST, "sac_hybrid")}
    for name in ("vgate",):
        if (TEST/f"{name}_L3.jsonl").exists():
            methods[name] = test_set(TEST, name)
    seeds = [k for k in ("sac_g1_s0", "sac_g1_s1", "sac_g1_s2") if (TEST/f"{k}_L3.jsonl").exists()]
    if seeds:                                   # the strongest undiscounted SAC seed over all levels, as in Table IV
        best = max(seeds, key=lambda k: sum(bool(r["strict"]) for r in test_set(TEST, k)))
        methods["sac_g1_best"] = test_set(TEST, best)
        out["sac_g1_best"] = best
    for m, rs in methods.items():
        assert all(strict_with(r) == bool(r["strict"]) for r in rs), m
    cases = {"nominal": (1, 1, 1), "tilt_lo": (.75, 1, 1), "tilt_hi": (1.25, 1, 1), "vn_lo": (1, .75, 1), "vn_hi": (1, 1.25, 1),
             "vt_lo": (1, 1, .75), "vt_hi": (1, 1, 1.25), "all_lo": (.75, .75, .75), "all_hi": (1.25, 1.25, 1.25)}
    limits = {}
    for case, f in cases.items():
        limits[case] = {m: dict(L3=float(np.mean([strict_with(r, *f) for r in level(rs, 3)])),
                            all=float(np.mean([strict_with(r, *f) for r in rs]))) for m, rs in methods.items()}
        best = max(limits[case], key=lambda m: limits[case][m]["L3"])
        limits[case]["best_L3"] = best
        limits[case]["best_all"] = max((m for m in limits[case] if m in methods), key=lambda m: limits[case][m]["all"])
    out["limits"] = limits
    out["limits_salt_best"] = all(v["best_L3"] == "ours_s0" and v["best_all"] == "ours_s0" for v in limits.values())
    out["physical"] = {m: {o: sum(r["outcome"] == o for r in rs) for o in sorted({r["outcome"] for r in rs})} |
                       dict(bounce=sum(r.get("bounces", 0) > 0 for r in rs if r["outcome"] == "landed"), n=len(rs))
                       for m, rs in methods.items()}
    hil = {}
    for path in sorted(glob.glob(str(ROOT/"runs/hil_main/block*.jsonl"))):
        for r in load(path):
            if "seed" in r and not r.get("void"):
                hil.setdefault(r["method"], {})[r["seed"]] = r
    # SALT with the wave-off ended at 24.1 s, flown on the same scenarios on 2026-12-18 (as in report.py)
    hil2 = sorted(glob.glob(str(ROOT/"runs/hil_hold24/block*.jsonl")))
    if len(hil2) == 4:
        for path in hil2:
            for r in load(path):
                if "seed" in r and r.get("outcome") != "void":
                    hil.setdefault("ours_hold24", {})[r["seed"]] = r
        methods["abl_hold24"] = hold24
    agree, pooled = {}, np.zeros(4)
    for m, name in (("ours", "ours_s0"), ("gate", "gate"), ("track", "track"), ("ours_hold24", "abl_hold24")):
        if m not in hil:
            continue
        twin = {r["seed"]: r for r in methods[name]}
        c = np.zeros(4)
        for s, r in hil[m].items():
            h, b = bool(r["strict"]), bool(twin[s]["strict"])
            c += [h and b, h and not b, b and not h, not (h or b)]
        if m != "ours_hold24":
            pooled += c
        agree[m] = dict(both=int(c[0]), hil_only=int(c[1]), batch_only=int(c[2]), neither=int(c[3]), **kappa(c))
        agree[m]["outcomes"] = {o: sum(r["outcome"] == o for r in hil[m].values()) for o in sorted({r["outcome"] for r in hil[m].values()})}
    agree["pooled"] = kappa(pooled)
    out["hil_agreement"] = agree

    # velocity gate with the board in the loop (pre-registered 2026-12-17), against the main HIL flights of SALT and the gate
    hv = {}
    for path in sorted(glob.glob(str(RV/"hil_vgate/block*.jsonl"))):
        for r in load(path):
            if "seed" in r and r.get("outcome") != "void" and not r.get("void"):
                hv[r["seed"]] = r
    if len(hv) == 100:
        flights = list(hv.values())
        out["hil_vgate"] = dict(all=rate(flights), **{f"L{l}": rate(level(flights, l)) for l in (1, 2, 3)},
                                time_median_L3=float(np.median([r["time"] for r in level(flights, 3)])),
                                outcomes={o: sum(r["outcome"] == o for r in flights) for o in sorted({r["outcome"] for r in flights})})
        twin = {r["seed"]: r for r in test_set(TEST, "vgate")}            # the same 100 scenarios in batch simulation
        out["hil_vgate"]["twin_strict"] = sum(bool(twin[r["seed"]]["strict"]) for r in flights)
        out["hil_vgate"]["twin_ours_strict"] = sum(bool(r["strict"]) for r in test_set(TEST, "ours_s0") if r["seed"] in hv)
        out["hil_vgate"]["twin_gate_strict"] = sum(bool(r["strict"]) for r in test_set(TEST, "gate") if r["seed"] in hv)
        out["hil_vgate"]["twin_drop"] = out["hil_vgate"]["twin_strict"] - out["hil_vgate"]["all"]["strict"]
        out["hil_vgate_tests"] = family({"ours_vs_vgate": pair(list(hil["ours"].values()), flights),
                                         "vgate_vs_gate": pair(flights, list(hil["gate"].values()))})
    # velocity gate against the tilt gates of family A (test set, all levels)
    if (TEST/"vgate_L3.jsonl").exists():
        vg = test_set(TEST, "vgate")
        out["vgate_vs_tilt"] = {f"t{t}": pair(vg, test_set(RV, f"gate_t{t}")) for t in (1, 2, 3, 6)} | {"t4": pair(vg, methods["gate"])}

    # largest difference between HIL and batch over all levels, the velocity gate included
    if "hil_vgate" in out:
        N0 = json.loads((OUT/"numbers.json").read_text())
        diffs = [abs(N0["hil"][m]["all"]["strict"] - N0["hil_twins"][m]["all"]["strict"]) for m in ("ours", "gate", "track")]
        diffs.append(out["hil_vgate"]["twin_drop"])
        out["hil_max_abs"] = max(abs(d) for d in diffs)
    # reliability diagram in ten groups of held-out commits (code/analysis/calibration.py)
    cal = json.loads((OUT/"calibration.json").read_text())["validation"]
    out["calib10"] = dict(low=cal["groups"][0]["rate"], high=cal["groups"][-1]["rate"], ece=cal["ece"], groups=cal["groups"])

    # the level 3 flight of Fig. 7: largest critic value while waiting once the window is full
    d = np.load(ROOT/"runs/hil_traces/flight_ours_503010.npz", allow_pickle=True)
    t, q, mode = d["t"], d["critic"], d["mode"]
    first = t[np.flatnonzero(np.isfinite(q))[0]]
    commit = t[np.flatnonzero(np.diff(mode) != 0)[0] + 1]
    sel = np.isfinite(q) & (t >= first + 3.2 - 1e-6) & (t < commit)
    out["fig7"] = dict(q_max_full_window=float(q[sel].max()), t_max=float(t[sel][np.argmax(q[sel])]), first_decision=float(first))

    # SAC without discount: the range over its three seeds (numbers.json of report.py, which must run first)
    N = json.loads((OUT/"numbers.json").read_text())
    seeds = [f"sac_g1_s{k}" for k in range(3) if f"sac_g1_s{k}" in N["batch"]]
    if len(seeds) == 3:
        B, T = N["batch"], N["batch_tests"]
        out["sac_g1"] = dict(all_min=min(B[k]["all"]["rate"] for k in seeds), all_max=max(B[k]["all"]["rate"] for k in seeds),
                             L3_min=min(B[k]["L3"]["rate"] for k in seeds), L3_max=max(B[k]["L3"]["rate"] for k in seeds),
                             time_L3_min=min(B[k]["L3"]["time_mean"] for k in seeds), time_L3_max=max(B[k]["L3"]["time_mean"] for k in seeds),
                             p_holm_max=max(T[f"ours_s0_vs_{k}"]["p_holm"] for k in seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"followup.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("events", "variants", "gen_tests_summary", "limits_salt_best", "fig7")}, indent=1, default=float))
    if "matched" in out:
        print(json.dumps(out["matched"], indent=1))
    if "bem200" in out:
        print(json.dumps(out["bem200"], indent=1), json.dumps(out["bem200_tests"], indent=1))


def events_of(flights):
    ev = {}
    for lev in (1, 2, 3):
        rs = level(flights, lev)
        offs = [e for r in rs for e in r["events"] if e[1] == "wave_off"]
        quick = sum(1 for r in rs for a, b in zip(r["events"], r["events"][1:])
                    if a[1] == "commit" and b[1] == "wave_off" and b[0] - a[0] <= .2 + 1e-6)
        commits = [e for r in rs for e in r["events"] if e[1] == "commit"]
        ev[f"L{lev}"] = dict(flights=len(rs), wave_offs=len(offs), per_flight=len(offs)/len(rs),
                            flights_with=sum(r["wave_offs"] > 0 for r in rs), after_24=sum(e[0] >= 24.1 for e in offs),
                            quick=quick, max_per_flight=max(r["wave_offs"] for r in rs),
                            min_clearance=float(min(e[3] for e in offs)) if offs else None,
                            commits=len(commits), commits_after_24=sum(e[0] >= 24.1 for e in commits),
                            quick_after_24=quick_late(rs))
    return ev


def quick_late(rs):
    """Commits waved off at the next decision after 24.1 s, when the commit threshold lies below the wave-off threshold."""
    return sum(1 for r in rs for a, b in zip(r.get("events", []), r.get("events", [])[1:])
               if a[1] == "commit" and b[1] == "wave_off" and b[0] - a[0] <= .2 + 1e-6 and b[0] >= 24.1)


def kappa(c):
    a, b, cc, d = c
    n = a + b + cc + d
    po = (a + d)/n
    pe = ((a + b)*(a + cc) + (cc + d)*(b + d))/n**2
    return dict(agreement=float(po), kappa=float((po - pe)/(1 - pe)))


if __name__ == "__main__":
    main()
