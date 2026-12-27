"""Peak deck responses of the evaluation scenarios, without the vehicle (for the scenario table)."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def one(job):
    seed, level = job
    from hauvland import params as P
    from hauvland import scenario as S
    from hauvland.world import DeckWorld
    sc = S.sample(seed, level)
    world = DeckWorld(P.wave_block(sc.hs, sc.tp, sc.wave_direction_deg, sc.wave_seed), uav_position=(60., 0., 40.),
                      usv_yaw=sc.usv_yaw, wind_speed=0., seed=seed)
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
                         pd[2], vd[2], math.hypot(vd[0], vd[1]), pd[0], pd[1]])
    world.close()
    a = np.array(rows)
    return dict(seed=seed, level=level, hs=sc.hs, tp=sc.tp, wind=sc.wind_speed, tilt_peak=float(a[:, 0].max()),
                tilt_rms=float(np.sqrt(np.mean(a[:, 0]**2))), rate_peak=float(a[:, 1].max()),
                heave_peak=float(np.abs(a[:, 2] - a[:, 2].mean()).max()), heave_speed_peak=float(np.abs(a[:, 3]).max()),
                planar_speed_peak=float(a[:, 4].max()), excursion=float(np.hypot(a[:, 5], a[:, 6]).max()),
                calm_fraction=float((a[:, 0] < 8.).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="test")
    parser.add_argument("--levels", default="1,2,3")
    parser.add_argument("--counts", default="100,100,200")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="runs/deck_stats/test.jsonl")
    args = parser.parse_args()
    from hauvland.scenario import SEED_SETS
    base = SEED_SETS[args.set]
    jobs = [(base + int(1000*float(level)) + k, float(level))
            for level, count in zip(args.levels.split(","), args.counts.split(",")) for k in range(int(count))]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    for level in sorted({r["level"] for r in rows}):
        sel = [r for r in rows if r["level"] == level]
        line = f"level {level:g} n {len(sel)}:"
        for key in ("tilt_peak", "rate_peak", "heave_peak", "heave_speed_peak", "planar_speed_peak", "calm_fraction"):
            v = np.array([r[key] for r in sel])
            line += f" {key} {v.min():.2f}/{np.median(v):.2f}/{v.max():.2f}"
        print(line)


if __name__ == "__main__":
    main()
