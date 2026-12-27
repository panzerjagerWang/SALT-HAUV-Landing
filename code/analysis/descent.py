"""Analysis along the descent: velocity loop, forecast, relative velocity at the contact and the touchdown window.

Reads the full flight histories of runs/descent/flights/<method>/flight_<seed>.npz (code/scripts/record.py, replica of the
velocity cascade, fixed on 2026-12-27 before the runs) and the open-loop response of the replica
(runs/descent/loop_response.json, code/analysis/loop_response.py). Writes runs/report/descent.json.

Every recorded flight must reproduce the batch result of the same scenario in runs/test (outcome, strict, touchdown
speeds, tilt and time); the script asserts this before it computes anything else.

  python code/analysis/descent.py
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))
REC = ROOT/"runs/descent/flights"
DT = .04
LEAD = .6                                   # forecast lead of the tracking controller (base_lead, gate, velocity gate)
DESCENT = .2                                # commanded descent rate relative to the deck
GUARD_TIME = .5/.2                          # guard clearance over descent rate: time from commit to contact
LIMIT_N, LIMIT_T, LIMIT_TILT = .45, .30, 8.
HORIZONS = (.6, 1., 1.5, 2.5)
BATCH = {"ours": "ours_s0", "gate": "gate", "track": "track", "vgate": "vgate", "random": "sens/random"}


def batch_results():
    out = {}
    for method, name in BATCH.items():
        for part in ("L12", "L3"):
            path = ROOT/f"runs/test/{name}_{part}.jsonl"
            if path.exists():
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    out[(method, int(row["seed"]))] = row
    return out


def quat_matrix(q):
    return Rot.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


def yaw_of(q):
    return Rot.from_quat(np.asarray(q)[:, [1, 2, 3, 0]]).as_euler("ZYX")[:, 0]


def runs_of(mask):
    """Lengths of the runs of True in a boolean array (in samples)."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def one(job):
    method, path = job
    from hauvland.baselines import ARPredictor
    r = np.load(path, allow_pickle=True)
    info = json.loads(str(r["info"]))
    t = r["t"]
    out = dict(method=method, seed=int(info["seed"]), level=int(round(info["level"])), info=info)
    yaw = yaw_of(r["qu"])
    c, s = np.cos(yaw), np.sin(yaw)
    vd = r["vd"]

    # ---- relative velocity at the contact --------------------------------------------------------------------------
    if info.get("td_time") is not None and info.get("td_vn") is not None:
        tc = float(info["td_time"])
        i = int(np.searchsorted(t, tc)) - 1
        if i >= 20:
            Rd = quat_matrix(r["qd"][i])
            n = Rd[:, 2]
            rel_deck = r["v_rel"][i]
            rel = Rd @ rel_deck
            acc = np.array([np.interp(tc, t, np.gradient(vd[:, k], t)) for k in range(3)])
            vtc = np.array([np.interp(tc, t, vd[:, k]) for k in range(3)])
            change = {}
            for T in (.2, .4, .6, .8, 1., 1.5, 2., 2.5):
                dv = vtc - np.array([np.interp(tc - T, t, vd[:, k]) for k in range(3)])
                change[f"{T:g}"] = [float(np.linalg.norm(dv - (dv @ n)*n)), float(dv @ n)]
            out["contact"] = dict(rel_deck=rel_deck.tolist(), rel=rel.tolist(), acc=acc.tolist(), normal=n.tolist(),
                                  change=change, heave=float(vtc @ n),
                                  rot=float(np.cross(r["wd"][i], Rd @ r["r"][i]) @ n))

    # ---- forecast delivered by the tracking controller (deck_lead, flights with the deck-tracking prior) --------
    lead = r["deck_lead"] if "deck_lead" in r.files else None
    if lead is not None and np.isfinite(lead[:, 0]).sum() > 100:
        vdh = np.column_stack([c*vd[:, 0] + s*vd[:, 1], -s*vd[:, 0] + c*vd[:, 1], vd[:, 2]])
        k = int(round(LEAD/DT))
        ok = np.isfinite(lead[:, 0]) & (r["est_valid"] > 0)
        idx = np.where(ok[:-k])[0]
        x = lead[idx] - vdh[idx]
        y = vdh[idx + k] - vdh[idx]
        out["lead_pairs"] = dict(sxx=(x*x).sum(0).tolist(), syy=(y*y).sum(0).tolist(), sxy=(x*y).sum(0).tolist(),
                                 sx=x.sum(0).tolist(), sy=y.sum(0).tolist(), n=int(len(idx)))
        # Offline replay of the same autoregressive forecast on the estimated deck velocity (world frame), at longer horizons.
        own = r["vu"]
        est_world = np.column_stack([c*r["est_velocity"][:, 0] - s*r["est_velocity"][:, 1],
                                     s*r["est_velocity"][:, 0] + c*r["est_velocity"][:, 1], r["est_velocity"][:, 2]]) + own
        pred = ARPredictor(3)
        steps = np.array([h/DT for h in HORIZONS])
        rows = []
        for j in range(len(t)):
            if not r["est_valid"][j] > 0:
                continue
            pred.push(est_world[j])
            if pred.coefficients is None:
                continue
            f = pred.predict(steps)
            rows.append((j, f))
        acc_h = {}
        for m, h in enumerate(HORIZONS):
            kk = int(round(h/DT))
            xs, ys = [], []
            for j, f in rows:
                if j + kk < len(t):
                    xs.append(f[m] - est_world[j])
                    ys.append(vd[j + kk] - vd[j])
            if xs:
                xs, ys = np.array(xs), np.array(ys)
                acc_h[f"{h:g}"] = dict(sxx=(xs*xs).sum(0).tolist(), syy=(ys*ys).sum(0).tolist(),
                                       sxy=(xs*ys).sum(0).tolist(), sx=xs.sum(0).tolist(), sy=ys.sum(0).tolist(),
                                       n=int(len(xs)))
        out["horizon_pairs"] = acc_h
        # The replay reproduces the logged 0.6 s forecast where both exist (sanity check of the offline replay).
        logged = {j: np.array([c[j]*lead[j, 0] - s[j]*lead[j, 1], s[j]*lead[j, 0] + c[j]*lead[j, 1], lead[j, 2]])
                  for j, _ in rows if np.isfinite(lead[j, 0])}
        if logged:
            a = np.array([f[0] for j, f in rows if j in logged])
            b = np.array([logged[j] for j, _ in rows if j in logged])
            out["replay_corr"] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    # ---- touchdown window while waiting over the pad -------------------------------------------------------------
    mode = r["mode"]
    over = (mode == 0) & (np.hypot(r["r"][:, 0], r["r"][:, 1]) < .2) & (r["est_valid"] > 0)
    if over.sum() > 50:
        vn = r["v_rel"][:, 2] - DESCENT
        open_ = (r["v_planar"] < LIMIT_T) & (np.abs(vn) < LIMIT_N) & (r["deck_tilt"] < LIMIT_TILT)
        lag = int(round(GUARD_TIME/DT))
        both = over[:-lag] & over[lag:]
        out["window"] = dict(over=int(over.sum()), open=int((open_ & over).sum()),
                             open_runs=runs_of(open_ & over).tolist(), closed_runs=runs_of(~open_ & over).tolist(),
                             pairs=int(both.sum()), open_then=int((open_[:-lag] & both).sum()),
                             open_then_open=int((open_[:-lag] & open_[lag:] & both).sum()),
                             open_later=int((open_[lag:] & both).sum()))
    return out


def ratio_stats(acc):
    sxx, syy, sxy, sx, sy, n = (np.array(acc[k], float) for k in ("sxx", "syy", "sxy", "sx", "sy", "n"))
    cov = sxy/n - sx*sy/n**2
    vx, vy = sxx/n - (sx/n)**2, syy/n - (sy/n)**2
    corr = cov/np.sqrt(vx*vy)
    delivered = cov/vy                       # regression of the forecast change on the realized change
    return corr, delivered


def add(acc, new):
    for key in ("sxx", "syy", "sxy", "sx", "sy"):
        acc[key] = (np.array(acc.get(key, np.zeros(3))) + np.array(new[key])).tolist()
    acc["n"] = acc.get("n", 0) + new["n"]


def main():
    jobs = [(m, p) for m in ("ours", "gate", "track", "vgate", "random") for p in sorted((REC/m).glob("flight_*.npz"))]
    cache = ROOT/"runs/descent/descent_flights.json"
    if cache.exists() and "--fresh" not in sys.argv:
        flights = json.loads(cache.read_text())
    else:
        with mp.get_context("spawn").Pool(12) as pool:
            flights = pool.map(one, jobs, chunksize=4)
        cache.write_text(json.dumps(flights))
    batch = batch_results()
    # ---- reproduction of the batch results --------------------------------------------------------------------------
    mismatch = []
    for f in flights:
        b = batch[(f["method"], f["seed"])]
        a = f["info"]
        same = a["outcome"] == b["outcome"] and a["strict"] == b["strict"] and abs(a["time"] - b["time"]) < 1e-6
        for key in ("td_vn", "td_vxy", "td_tilt"):
            if (a.get(key) is None) != (b.get(key) is None) or (a.get(key) is not None and abs(a[key] - b[key]) > 1e-6):
                same = False
        if not same:
            mismatch.append((f["method"], f["seed"]))
    counts = {m: sum(f["method"] == m for f in flights) for m in BATCH}
    assert counts == {"ours": 200, "gate": 200, "track": 400, "vgate": 200, "random": 400}, counts
    assert not mismatch, mismatch[:10]
    res = dict(flights=counts, reproduced=len(flights))

    # ---- velocity loop ------------------------------------------------------------------------------------------------
    loop = json.loads((ROOT/"runs/descent/loop_response.json").read_text())
    # Delay of the loop at the frequencies of the deck motion: the phase delay of the measured frequency response,
    # weighted by the power spectrum of the deck velocity at level 3 (random delay and SALT flights).
    from scipy.signal import welch
    pxy = pz = 0.
    for m in ("random", "ours"):
        for path in sorted((REC/m).glob("flight_5030*.npz")):
            vd = np.load(path, allow_pickle=True)["vd"]
            if len(vd) < 300:
                continue
            f, a = welch(vd[:, 0] - vd[:, 0].mean(), fs=1/DT, nperseg=256)
            _, b = welch(vd[:, 1] - vd[:, 1].mean(), fs=1/DT, nperseg=256)
            _, c = welch(vd[:, 2] - vd[:, 2].mean(), fs=1/DT, nperseg=256)
            pxy, pz = pxy + a + b, pz + c
    band = (f >= .05) & (f <= 2.)

    def weighted(key, power):
        fl = np.array(loop[key]["freq_hz"])
        return float(np.sum(np.interp(f[band], fl, loop[key]["phase_delay"])*power[band])/power[band].sum())
    xy = lambda scale: .5*(weighted(f"x_{scale}", pxy) + weighted(f"y_{scale}", pxy))
    cum = np.cumsum(pxy)/pxy.sum()
    res["loop"] = {
        "xy_delay": xy("1"), "z_delay": weighted("z_1", pz),
        "xy_delay_lo": xy("1.2"), "xy_delay_hi": xy("0.8"),
        "xy_delay_lowf": .5*(loop["x_1"]["mean_delay"] + loop["y_1"]["mean_delay"]), "z_delay_lowf": loop["z_1"]["mean_delay"],
        "deck_band_share": float(min(pxy[band].sum()/pxy.sum(), pz[band].sum()/pz.sum())),
        "deck_median_hz": float(f[np.searchsorted(cum, .5)]),
        "xy_gain": .5*(loop["x_1"]["gain"] + loop["y_1"]["gain"]), "z_gain": loop["z_1"]["gain"],
        "r2_min": min(v["r2"] for v in loop.values()),
        "psd_f": f[band].tolist(), "psd_xy": (pxy[band]/pxy[band].max()).tolist(), "psd_z": (pz[band]/pz[band].max()).tolist(),
    }

    # ---- forecast: delivered share of the change over the lead, and at longer horizons --------------------------
    acc = {}
    for f in flights:
        if f["level"] == 3 and "lead_pairs" in f:
            add(acc, f["lead_pairs"])
    corr, delivered = ratio_stats(acc)
    res["forecast"] = dict(n=acc["n"], corr_xy=float(corr[:2].mean()), corr_z=float(corr[2]),
                           delivered_xy=float(delivered[:2].mean()), delivered_z=float(delivered[2]))
    res["forecast"]["replay_corr_min"] = float(min(f["replay_corr"] for f in flights if "replay_corr" in f))
    hz = {}
    for h in HORIZONS:
        h_key = f"{h:g}".replace(".", "p")
        a = {}
        for f in flights:
            if f["level"] == 3 and f.get("horizon_pairs", {}).get(f"{h:g}"):
                add(a, f["horizon_pairs"][f"{h:g}"])
        cr, dl = ratio_stats(a)
        hz[h_key] = dict(corr_xy=float(cr[:2].mean()), corr_z=float(cr[2]), delivered_xy=float(dl[:2].mean()),
                            delivered_z=float(dl[2]), n=a["n"])
    res["forecast"]["horizon_replay"] = hz          # offline replay; does not reproduce the logged forecast, not used
    L = res["loop"]
    res["effective"] = dict(xy=res["forecast"]["delivered_xy"]*LEAD - L["xy_delay"],
                            z=res["forecast"]["delivered_z"]*LEAD - L["z_delay"],
                            xy_track=-L["xy_delay"], z_track=-L["z_delay"])

    # ---- relative velocity at the contact ------------------------------------------------------------------------
    con = {}
    for m in BATCH:
        C = [f["contact"] for f in flights if f["method"] == m and f["level"] == 3 and "contact" in f]
        rel = np.array([c["rel"] for c in C])
        acc_ = np.array([c["acc"] for c in C])
        normal = np.array([c["normal"] for c in C])
        rel_n = np.einsum("ij,ij->i", rel, normal)
        acc_n = np.einsum("ij,ij->i", acc_, normal)
        rel_t = rel - rel_n[:, None]*normal
        acc_t = acc_ - acc_n[:, None]*normal
        vt = np.linalg.norm(rel_t, axis=1)
        row = dict(n=len(C))
        row["slope_t"] = float(np.sum(rel_t*acc_t)/np.sum(acc_t*acc_t))
        row["corr_t_acc"] = float(np.corrcoef(rel_t.ravel(), acc_t.ravel())[0, 1])
        A = np.column_stack([acc_n, np.ones_like(acc_n)])
        coef, *_ = np.linalg.lstsq(A, rel_n, rcond=None)
        row["slope_n"], row["intercept_n"] = float(coef[0]), float(coef[1])
        row["corr_n_acc"] = float(np.corrcoef(rel_n, acc_n)[0, 1])
        for T in ("0.4", "0.6", "1", "2.5"):
            ch = np.array([c["change"][T] for c in C])
            key = T.replace(".", "p")
            row[f"corr_t_change_{key}"] = float(np.corrcoef(vt, ch[:, 0])[0, 1])
            row[f"corr_n_change_{key}"] = float(np.corrcoef(rel_n, ch[:, 1])[0, 1])
        heave = np.array([c["heave"] for c in C])
        rot = np.array([c["rot"] for c in C])
        row["std_heave"], row["std_rot"] = float(heave.std()), float(rot.std())
        row["mean_rel_n"] = float(rel_n.mean())
        row["mean_heave"] = float(heave.mean())
        row["share_rising"] = float(np.mean(heave > 0.))
        row["vt_mean"] = float(vt.mean())
        A = np.column_stack([heave, np.ones_like(heave)])
        coef, *_ = np.linalg.lstsq(A, rel_n, rcond=None)
        row["slope_n_heave"], row["intercept_n_heave"] = float(coef[0]), float(coef[1])
        row["r2_n_heave"] = float(1. - np.var(rel_n - A @ coef)/np.var(rel_n))
        con[m] = row
    res["contact"] = con

    # ---- which limit binds (batch results at level 3, share of all flights) ----------------------------------
    lim = {}
    for m in BATCH:
        rows = [b for (mm, s), b in batch.items() if mm == m and int(round(b["level"])) == 3]
        td = [b for b in rows if b.get("td_vn") is not None]
        lim[m] = dict(n=len(rows), vn=sum(abs(b["td_vn"]) >= LIMIT_N for b in td)/len(rows),
                      vt=sum(b["td_vxy"] >= LIMIT_T for b in td)/len(rows),
                      tilt=sum(b["td_tilt"] >= LIMIT_TILT for b in td)/len(rows),
                      deck_tilt=sum(b["td_deck_tilt"] >= LIMIT_TILT for b in td)/len(rows),
                      strict=float(np.mean([b["strict"] for b in rows])))
    res["limits"] = lim

    # ---- touchdown window while waiting over the pad --------------------------------------------------------
    win = {}
    for m in ("ours", "gate", "vgate", "random"):
        W = [f["window"] for f in flights if f["method"] == m and f["level"] == 3 and "window" in f]
        if not W:
            continue
        over = sum(w["over"] for w in W)
        opened = sum(w["open"] for w in W)
        runs_open = np.concatenate([w["open_runs"] for w in W])*DT
        runs_closed = np.concatenate([w["closed_runs"] for w in W])*DT
        pairs = sum(w["pairs"] for w in W)
        win[m] = dict(flights=len(W), seconds=over*DT, open_share=opened/over,
                      open_mean=float(runs_open.mean()), open_median=float(np.median(runs_open)),
                      closed_mean=float(runs_closed.mean()),
                      p_open_later=sum(w["open_later"] for w in W)/pairs,
                      p_open_later_given_open=sum(w["open_then_open"] for w in W)/max(sum(w["open_then"] for w in W), 1))
    res["window"] = win
    path = ROOT/"runs/report/descent.json"
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("flights", "loop", "effective")}, indent=1))
    print(json.dumps(res["forecast"], indent=1))
    for m, row in con.items():
        print(m, {k: round(v, 3) for k, v in row.items()})
    for m, row in lim.items():
        print(m, {k: round(v, 3) for k, v in row.items()})
    for m, row in win.items():
        print(m, {k: round(v, 3) for k, v in row.items()})


if __name__ == "__main__":
    main()
