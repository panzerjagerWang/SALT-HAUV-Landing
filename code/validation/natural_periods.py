"""Natural periods of the vessel in heave, roll and pitch (added 2026-12-12, Table of the vessel model).

Simulated hull: free decay in calm water after a heave offset of 2 cm or a tilt of 2 deg, mean period between
downward zero crossings over 4 s. BEM hull: the frequency at which omega^2 (M + A(omega)) equals the hydrostatic
stiffness, with the added mass A of runs/validation/bem_grid.npz.

python natural_periods.py      writes runs/validation/natural_periods.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))


def decay(dof):
    from hauvland import params as P
    from hauvland.world import DeckWorld
    world = DeckWorld(P.wave_block(0., 3., 0., 1), uav_position=(60., 0., 40.), usv_yaw=0., seed=1, turbulence=False)
    world.hover_rotors()
    for i in range(500):
        if i % 250 == 0:
            world.set_body("uav", [60., 0., 40.], [1., 0., 0., 0.])
        world.tick()
    p, _, _, _ = world.body("usv")
    half = math.radians(2.)/2
    start = dict(heave=([p[0], p[1], p[2] + .02], [1., 0., 0., 0.]), roll=(p, [math.cos(half), math.sin(half), 0., 0.]),
                 pitch=(p, [math.cos(half), 0., math.sin(half), 0.]))[dof]
    world.set_body("usv", *start)
    values, times = [], []
    for i in range(int(4./.004)):
        if i % 250 == 0:
            world.set_body("uav", [60., 0., 40.], [1., 0., 0., 0.])
        world.tick()
        p, R, _, _ = world.body("usv")
        values.append(p[2] if dof == "heave" else (math.atan2(R[2, 1], R[2, 2]) if dof == "roll" else -math.asin(R[2, 0])))
        times.append(world.time)
    world.close()
    v, t = np.array(values), np.array(times)
    v -= v[-200:].mean()
    crossings = t[1:][(v[:-1] > 0) & (v[1:] <= 0)]
    return float(np.diff(crossings).mean())


def main():
    grid = np.load(ROOT/"runs/validation/bem_grid.npz")
    omegas, added, stiffness = grid["omegas"], grid["added_mass"], np.diag(grid["stiffness"])
    rigid = [110., 110., 110., 22., 55., 70.]
    out = dict(stiffness_heave=float(stiffness[2]), stiffness_roll=float(stiffness[3]), stiffness_pitch=float(stiffness[4]))
    for j, dof in ((2, "heave"), (3, "roll"), (4, "pitch")):
        f = omegas**2*(rigid[j] + added[:, j]) - stiffness[j]
        k = int(np.flatnonzero(np.diff(np.sign(f)))[0])
        w0 = omegas[k] - f[k]*(omegas[k + 1] - omegas[k])/(f[k + 1] - f[k])
        out[f"bem_{dof}"] = float(2*math.pi/w0)
        out[f"sim_{dof}"] = decay(dof)
    (ROOT/"runs/validation/natural_periods.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
