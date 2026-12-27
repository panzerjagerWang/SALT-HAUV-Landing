"""Velocity step and sine responses of PX4 (firmware in the loop) against the cascade replica.

Writes the traces and the replica gain scales that minimize the velocity error to PX4.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hauvland import params as P
from hauvland.world import DeckWorld
from hauvland.px4_replica import Px4Replica

DT = .004


def command(t):
    v = np.zeros(3)
    if 2. <= t < 5.:
        v[0] = 1.
    elif 8. <= t < 11.:
        v[1] = -1.
    elif 14. <= t < 17.:
        v[2] = .6
    elif 17. <= t < 20.:
        v[2] = -.6
    elif 23. <= t < 31.:
        v[0] = .8*math.sin(2*math.pi*.25*(t - 23.))
        v[1] = .8*math.sin(2*math.pi*.4*(t - 23.))
        v[2] = .5*math.sin(2*math.pi*.4*(t - 23.))
    return v


def fly(kind, scales=None, z_scale=1., duration=32.):
    world = DeckWorld(P.wave_block(0., 4., 0., 1), uav_position=(20., 0., 12.), wind_speed=0., seed=1)
    hold = np.array([20., 0., 12.])
    world.hover_rotors()
    if kind == "sitl":
        from hauvland.px4_sitl_pilot import SitlPilot
        pilot = SitlPilot(world.rotor, DT)
        pilot.takeover(world, hold, 0.)
    else:
        pilot = Px4Replica(world.rotor, DT, **(scales or {}))
        pilot.z_scale = z_scale
        for _ in range(500):
            p, R, v, w = world.body("uav")
            vel_sp, yaw_rate = pilot.hold(p, hold, math.atan2(R[1, 0], R[0, 0]), 0.)
            world.set_rotor_targets(pilot.update(R, v, w, vel_sp, yaw_rate))
            world.tick()
    rows = []
    for i in range(int(duration/DT)):
        t = i*DT
        sp = command(t)
        p, R, v, w = world.body("uav")
        yaw = math.atan2(R[1, 0], R[0, 0])
        if kind == "sitl":
            controls = pilot.update(p, R, v, w, sp, -2.8*yaw)
        else:
            controls = pilot.update(R, v, w, sp, -2.8*yaw)
        world.set_rotor_targets(controls)
        world.tick()
        rows.append([t, *sp, *v, math.degrees(math.asin(-R[2, 0])), math.degrees(math.asin(R[2, 1]))])
    if hasattr(pilot, "close"):
        pilot.close()
    world.close()
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/calib_replica")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reference = fly("sitl")
    np.save(out / "px4_sitl.npy", reference)
    error = lambda trace: np.sqrt(np.mean((trace[:, 4:7] - reference[:, 4:7])**2, 0))
    results = []
    for xy, attitude, rate, z in itertools.product((.7, .85, 1., 1.2), (.8, 1., 1.2), (.75, 1.), (.6, .8, 1.)):
        scales = dict(xy=xy, attitude=attitude, rate=rate)
        e = error(fly("replica", scales, z))
        results.append((float(np.sqrt(np.mean(e**2))), scales, z, e.tolist()))
        print(scales, "z", z, "rmse xyz", np.round(e, 3), flush=True)
    results.sort(key=lambda r: r[0])
    best = results[0]
    np.save(out / "replica_best.npy", fly("replica", best[1], best[2]))
    (out / "fit.json").write_text(json.dumps(dict(best=dict(scales=best[1], z_scale=best[2], rmse_xyz=best[3]),
                                                   top=[dict(rmse=r[0], scales=r[1], z_scale=r[2]) for r in results[:8]]), indent=1))
    print("best", best)


if __name__ == "__main__":
    main()
