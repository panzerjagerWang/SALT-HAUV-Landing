"""What the commit critic has learned: value against outcome, frames and true deck state, and the inputs it relies on.

(1) Held-out training flights (the 15% validation split of code/scripts/train_commit.py, seed 0, as in calibration.py):
    critic value at the commit against the touchdown speeds of the descent, in five groups of equal size; permutation
    importance of each group of observation entries, i.e. the drop of the area under the ROC curve when that group is
    shuffled across the commit windows (30 repetitions).
(2) Flights with rendered fisheye frames and the tag pipeline in the loop (code/scripts/critic_validity.py, runs/validity):
    the critic is evaluated on the window of observations from the frames and on the window in which the deck position,
    velocity, normal and rate are the true values. Reports the agreement of the two values over the phase above the pad
    and during the descent, and the area under the ROC curve of both values at the commit.
Writes runs/report/validity.json and runs/report/validity_flight.npz (the flight drawn in the figure).
python code/analysis/critic_validity.py          (ml environment: torch)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))
from hauvland.window import CommitCritic, WINDOW  # noqa: E402
torch.set_num_threads(2)

GROUPS = [("Relative position", [0, 1, 2]), ("Relative velocity", [3, 4, 5]), ("Deck normal", [6, 7]),
          ("Deck rate", [8, 9, 10]), ("Deck state age", [11, 12]), ("Own velocity", [13, 14, 15]),
          ("Gravity direction", [16, 17]), ("Body rates", [18, 19, 20]), ("Forecast change", [24, 25, 26]),
          ("Mode and age", [27, 28])]
LIMIT_VN, LIMIT_VT = .45, .30


def critic():
    net = CommitCritic(29)
    net.load_state_dict(torch.load(ROOT/"runs/window/c_r0.pt", map_location="cpu"))
    net.eval()
    return net


def values(net, windows):
    with torch.no_grad():
        return torch.sigmoid(net(torch.as_tensor(np.asarray(windows), dtype=torch.float32))).numpy()


def auc(score, label):
    """Area under the ROC curve by the rank statistic, ties counted half."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = .5*(i + j) + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos)*(len(pos) + 1)/2)/(len(pos)*len(neg)))


def held_out(net):
    d = np.load(ROOT/"runs/training_flights/r0.npz")
    obs, mode, episode, info = d["seq_obs"], d["seq_mode"], d["seq_episode"], d["info"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = len(obs)
    start = np.concatenate([[0], np.flatnonzero(np.diff(episode)) + 1])
    first = np.zeros(n, np.int64)
    first[start] = start
    first = np.maximum.accumulate(first)
    onset = (mode > .5) & (np.concatenate([[0], mode[:-1]]) < .5)
    held = rng.random(len(info)) < .15
    idx = np.flatnonzero(onset & held[episode])
    offsets = np.arange(WINDOW - 1, -1, -1)
    win = obs[np.maximum(idx[:, None] - offsets[None], first[idx][:, None])]
    q = values(net, win)
    ep = episode[idx]
    y = info[ep, 0] > .5
    landed = info[ep, 1] > .5
    vn, vt, tilt = info[ep, 6], info[ep, 7], info[ep, 8]
    base = auc(q, y)
    # touchdown speeds against the critic value, landed descents, five groups of equal size
    ql = q[landed]
    edges = np.quantile(ql, np.linspace(0, 1, 6))
    groups = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = landed & (q >= a) & (q <= b)
        groups.append(dict(lo=float(a), hi=float(b), mean_q=float(q[sel].mean()), n=int(sel.sum()), strict=float(y[sel].mean()),
                           vn=[float(np.percentile(vn[sel], p)) for p in (25, 50, 75)],
                           vt=[float(np.percentile(vt[sel], p)) for p in (25, 50, 75)],
                           tilt=[float(np.percentile(tilt[sel], p)) for p in (25, 50, 75)],
                           over_vn=float((vn[sel] > LIMIT_VN).mean()), over_vt=float((vt[sel] > LIMIT_VT).mean())))
    # permutation importance per observation group
    perm = np.random.default_rng(1)
    importance = []
    for name, cols in GROUPS:
        drops = []
        for _ in range(30):
            w = win.copy()
            order = perm.permutation(len(w))
            w[:, :, cols] = win[order][:, :, cols]
            drops.append(base - auc(values(net, w), y))
        importance.append(dict(group=name, drop=float(np.mean(drops)), sd=float(np.std(drops, ddof=1))))
    rho_vn = float(np.corrcoef(np.argsort(np.argsort(q[landed])), np.argsort(np.argsort(vn[landed])))[0, 1])
    rho_vt = float(np.corrcoef(np.argsort(np.argsort(q[landed])), np.argsort(np.argsort(vt[landed])))[0, 1])
    return dict(n=int(len(q)), n_landed=int(landed.sum()), auc=base, groups=groups, importance=importance,
                spearman_vn=rho_vn, spearman_vt=rho_vt)


def vision(net):
    rows, flights = [], {}
    for path in sorted((ROOT/"runs/validity").glob("flight_*.npz")):
        d = np.load(path, allow_pickle=True)
        out = json.loads(str(d["outcome"]))
        obs, true, mode = d["obs"], d["true"], d["mode"].astype(int)
        n = len(obs)
        if n < 2 or out["outcome"] in (None, "error"):
            continue
        index = np.array([[max(k - j, 0) for j in range(WINDOW - 1, -1, -1)] for k in range(n)])
        qv, qt = values(net, obs[index]), values(net, true[index])
        aligned = d["aligned"].astype(bool)
        commit = np.flatnonzero(mode == 1)
        start = int(np.flatnonzero(aligned)[0]) if aligned.any() else n
        phase = np.zeros(n, bool)
        phase[start:] = True
        rows.append(dict(seed=out["seed"], level=out["level"], strict=bool(out["strict"]), landed=out["outcome"] == "landed",
                         k=int(commit[0]) if len(commit) else -1, qv=qv, qt=qt, phase=phase, detection=out["detection_rate"],
                         td_vn=out["td_vn"], td_vt=out["td_vt"], frames=len(d["frames"]) > 0, t=d["time"]))
        flights[out["seed"]] = path
    committed = [r for r in rows if r["k"] >= 0]
    qv_c = np.array([r["qv"][r["k"]] for r in committed])
    qt_c = np.array([r["qt"][r["k"]] for r in committed])
    y_c = np.array([r["strict"] for r in committed])
    lv = np.array([r["level"] for r in committed])
    allv = np.concatenate([r["qv"][r["phase"]] for r in rows])
    allt = np.concatenate([r["qt"][r["phase"]] for r in rows])
    result = dict(flights=len(rows), committed=len(committed), strict=int(y_c.sum()),
                  detection=float(np.mean([r["detection"] for r in rows])),
                  pearson=float(np.corrcoef(allv, allt)[0, 1]), mad=float(np.mean(np.abs(allv - allt))),
                  p90=float(np.percentile(np.abs(allv - allt), 90)), steps=int(len(allv)),
                  pearson_commit=float(np.corrcoef(qv_c, qt_c)[0, 1]),
                  auc_frames=auc(qv_c, y_c), auc_true=auc(qt_c, y_c),
                  by_level={f"L{int(L)}": dict(n=int((lv == L).sum()), strict=int(y_c[lv == L].sum()),
                                                auc_frames=auc(qv_c[lv == L], y_c[lv == L])) for L in (1, 2, 3)})
    # five groups of equal size of the value from the frames at the commit
    edges = np.quantile(qv_c, np.linspace(0, 1, 6))
    result["groups"] = [dict(lo=float(a), hi=float(b), mean_q=float(qv_c[(qv_c >= a) & (qv_c <= b)].mean()),
                             n=int(((qv_c >= a) & (qv_c <= b)).sum()), rate=float(y_c[(qv_c >= a) & (qv_c <= b)].mean()))
                        for a, b in zip(edges[:-1], edges[1:])]
    # flight for the figure: a level 3 flight with frames, a descent held to a strict touchdown, and the widest range of
    # the value above the pad before the commit
    best, score = None, -1.
    top = max((r["level"] for r in rows if r["frames"]), default=3)       # level 3 once those flights exist
    for r in rows:
        if not (r["frames"] and r["level"] == top and r["k"] > 0 and r["landed"]):
            continue
        a0 = int(np.argmax(r["phase"]))
        pre = r["qv"][min(a0 + 15, r["k"] - 2):r["k"]]            # waiting above the pad, window inside this phase
        s = float(pre.max() - pre.min()) if len(pre) > 3 else 0.
        if s > score:
            best, score = r, s
    if best is not None:
        d = np.load(flights[best["seed"]], allow_pickle=True)
        np.savez_compressed(ROOT/"runs/report/validity_flight.npz", qv=best["qv"], qt=best["qt"], t=d["time"], mode=d["mode"],
                            aligned=d["aligned"], clearance=d["clearance"], frames=d["frames"],
                            outcome=str(d["outcome"]), k=best["k"])
        result["figure_flight"] = dict(seed=best["seed"], strict=best["strict"], k=best["k"], t_commit=float(d["time"][best["k"]]),
                                       q_commit=float(best["qv"][best["k"]]), td_vn=best["td_vn"], td_vt=best["td_vt"])
    return result


def main():
    net = critic()
    out = dict(held_out=held_out(net))
    if (ROOT/"runs/validity").exists():
        out["vision"] = vision(net)
    path = ROOT/"runs/report/validity.json"
    path.write_text(json.dumps(out, indent=1))
    h = out["held_out"]
    print("held-out auc %.3f, n %d; spearman vn %.2f vt %.2f" % (h["auc"], h["n"], h["spearman_vn"], h["spearman_vt"]))
    for g in h["groups"]:
        print("  q %.2f-%.2f strict %.2f vn %.2f vt %.2f" % (g["lo"], g["hi"], g["strict"], g["vn"][1], g["vt"][1]))
    for i in sorted(h["importance"], key=lambda r: -r["drop"]):
        print("  %-18s %.3f +- %.3f" % (i["group"], i["drop"], i["sd"]))
    if "vision" in out:
        v = out["vision"]
        print({k: v[k] for k in v if k not in ("groups", "by_level")})
        print(v["by_level"], v["groups"])


if __name__ == "__main__":
    main()
