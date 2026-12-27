"""Calibration of the commit critic and the check of Proposition 1 on logged flights.

(1) Held-out training flights (the 15% validation split of code/scripts/train_commit.py, seed 0): critic value at the
    commit instant against the outcome, in ten groups of equal size; calibration error eps = largest shortfall of the
    success rate below the mean value among the groups whose values reach the commit threshold.
(2) Test flights without wave-off (runs/test/abl_nowaveoff_*.jsonl): every descent is held to the touchdown, and a
    commit before 20 s happens at a critic value of at least theta_c = 0.94. The strict rate of these descents is the
    success probability of a commit at the threshold on the states that the decision rule reaches.
Writes runs/report/calibration.json.
python calibration.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))
from hauvland.window import CommitCritic, WINDOW  # noqa: E402

THETA_C = .94


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")]*2
    p = k/n
    c = (p + z*z/(2*n))/(1 + z*z/n)
    h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return [float(c - h), float(c + h)]


def validation():
    d = np.load(ROOT/"runs/training_flights/r0.npz")
    obs, mode, episode, info = d["seq_obs"], d["seq_mode"], d["seq_episode"], d["info"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = len(obs)
    start = np.concatenate([[0], np.flatnonzero(np.diff(episode)) + 1])
    first = np.zeros(n, np.int64)
    first[start] = start
    first = np.maximum.accumulate(first)
    strict = info[episode, 0]
    onset = (mode > .5) & (np.concatenate([[0], mode[:-1]]) < .5)
    held = rng.random(len(info)) < .15
    idx = np.flatnonzero(onset & held[episode])
    offsets = np.arange(WINDOW - 1, -1, -1)
    win = obs[np.maximum(idx[:, None] - offsets[None], first[idx][:, None])]
    net = CommitCritic(obs.shape[1])
    net.load_state_dict(torch.load(ROOT/"runs/window/c_r0.pt", map_location="cpu"))
    net.eval()
    with torch.no_grad():
        q = torch.sigmoid(net(torch.as_tensor(win, dtype=torch.float32))).numpy()
    y = strict[idx]
    report = json.loads((ROOT/"runs/window/c_r0.json").read_text())
    assert len(y) == report["val_onsets"], (len(y), report["val_onsets"])
    edges = np.quantile(q, np.linspace(0, 1, 11))
    groups = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (q >= lo) & (q <= hi)
        k, m = int(y[sel].sum()), int(sel.sum())
        groups.append(dict(lo=float(lo), hi=float(hi), mean_q=float(q[sel].mean()), rate=k/m, n=m, ci=wilson(k, m)))
    top = [g for g in groups if g["hi"] >= THETA_C]
    eps = max(0., max(g["mean_q"] - g["rate"] for g in top))
    above = q >= THETA_C
    k, m = int(y[above].sum()), int(above.sum())
    level = info[episode[idx], 3]
    by_level = {}
    for lv in (1, 2, 3):
        sel = (level > lv - .5) & (level <= lv + .5)
        a = sel & above
        by_level[f"L{lv}"] = dict(n=int(sel.sum()), above=int(a.sum()), above_strict=int(y[a].sum()))
    return dict(n=int(len(y)), groups=groups, eps_top=float(eps), ece=float(sum(g["n"]*abs(g["mean_q"] - g["rate"]) for g in groups)/len(y)),
                above=dict(n=m, strict=k, rate=k/m, ci=wilson(k, m), mean_q=float(q[above].mean())), by_level=by_level)


def test_flights():
    out = {}
    rows = []
    for part in ("L12", "L3"):
        rows += [json.loads(line) for line in open(ROOT/f"runs/test/abl_nowaveoff_{part}.jsonl")]
    for name, sel in (("all", lambda r: True), ("L3", lambda r: r["level"] > 2.5), ("L12", lambda r: r["level"] < 2.5)):
        early = [r for r in rows if sel(r) and r.get("td_time") is not None and r["switches"] == 1
                 and r["td_time"] - r["commit_steps"]/25. < 20.]
        k, m = sum(bool(r["strict"]) for r in early), len(early)
        out[name] = dict(n=m, strict=k, rate=k/m if m else float("nan"), ci=wilson(k, m))
    out["flights"] = len(rows)
    out["one_commit"] = sum(r["switches"] == 1 for r in rows)
    return out


if __name__ == "__main__":
    res = dict(theta_c=THETA_C, validation=validation(), test_nowaveoff=test_flights())
    (ROOT/"runs/report/calibration.json").write_text(json.dumps(res, indent=1))
    v, t = res["validation"], res["test_nowaveoff"]
    print("validation commits", v["n"], "eps_top", round(v["eps_top"], 3), "ece", round(v["ece"], 3))
    for g in v["groups"]:
        print(f"  q {g['lo']:.3f}-{g['hi']:.3f} mean {g['mean_q']:.3f} rate {g['rate']:.3f} n {g['n']}")
    print("validation q>=0.94", v["above"])
    print("test no wave-off, commits before 20 s", {k: t[k] for k in ("all", "L3", "L12", "flights", "one_commit")})
