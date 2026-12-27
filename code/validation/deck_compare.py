"""Deck motion of the simulated hull against the BEM-prescribed motion on the same wave fields (added 2026-12-12).

For the 100 level 3 scenarios of the changed-condition experiment (extra seed set) the vessel floats alone for 40 s, once
with the simulated hull and once with the motion of code/hauvland/bem_vessel.py. Both are sampled at 50 Hz after 2 s.
Reported per scenario: the RMS and peak deck tilt, the peak heave speed, the peak planar speed of the pad centre, the RMS
tilt rate, and the correlation of the two heave-speed and deck-normal time series.

python deck_compare.py        writes runs/validation/deck_compare.jsonl
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))


def series(seed, motion):
    from hauvland import params as P
    from hauvland import scenario as S
    from hauvland.world import DeckWorld
    from hauvland.bem_vessel import BemMotion
    sc = S.sample(seed, 3.)
    block = P.wave_block(sc.hs, sc.tp, sc.wave_direction_deg, sc.wave_seed)
    world = DeckWorld(block, uav_position=(60., 0., 40.), usv_yaw=sc.usv_yaw, wind_speed=0., seed=seed)
    if motion == "bem":
        world.prescribed = BemMotion(world.pscs["usv"].wave(), block, [0., 0., world.usv_rest_z], sc.usv_yaw)
        world.set_body("usv", *world.prescribed.state(world.time))
    world.hover_rotors()
    rows = []
    for i in range(int(42./.004)):
        if i % 250 == 0:
            world.set_body("uav", [60., 0., 40.], [1., 0., 0., 0.])
        world.tick()
        if i >= 500 and i % 5 == 0:
            pd, Rd, vd, wd = world.deck()
            local = Rd.T @ wd
            rows.append([math.degrees(math.acos(min(1., Rd[2, 2]))), math.degrees(math.hypot(local[0], local[1])),
                         vd[2], math.hypot(vd[0], vd[1]), Rd[0, 2], Rd[1, 2]])
    world.close()
    return sc, np.array(rows)


def one(seed):
    sc, a = series(seed, "sim")
    _, b = series(seed, "bem")

    def stats(x):
        return dict(tilt_rms=float(np.sqrt(np.mean(x[:, 0]**2))), tilt_peak=float(x[:, 0].max()),
                    rate_rms=float(np.sqrt(np.mean(x[:, 1]**2))), heave_speed_peak=float(np.abs(x[:, 2]).max()),
                    heave_speed_rms=float(np.sqrt(np.mean(x[:, 2]**2))), planar_speed_peak=float(x[:, 3].max()))
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    return dict(seed=seed, hs=sc.hs, tp=sc.tp, sim=stats(a), bem=stats(b), corr_heave_speed=corr(a[:, 2], b[:, 2]),
                corr_normal_x=corr(a[:, 4], b[:, 4]), corr_normal_y=corr(a[:, 5], b[:, 5]))


def main():
    from hauvland.scenario import SEED_SETS
    seeds = [SEED_SETS["extra"] + 3000 + k for k in range(100)]
    with mp.get_context("spawn").Pool(int(os.environ.get("WORKERS", 8))) as pool:
        rows = pool.map(one, seeds, chunksize=2)
    out = ROOT/"runs/validation/deck_compare.jsonl"
    with open(out, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    keys = ("tilt_rms", "tilt_peak", "rate_rms", "heave_speed_rms", "heave_speed_peak", "planar_speed_peak")
    for k in keys:
        s, b = np.array([r["sim"][k] for r in rows]), np.array([r["bem"][k] for r in rows])
        print(f"{k:18s} sim median {np.median(s):.3f}  bem median {np.median(b):.3f}  ratio median {np.median(s/b):.3f}")
    for k in ("corr_heave_speed", "corr_normal_x", "corr_normal_y"):
        print(k, "median %.3f  min %.3f" % (np.median([r[k] for r in rows]), min(r[k] for r in rows)))


if __name__ == "__main__":
    main()
