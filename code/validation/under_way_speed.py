"""Mean speed of the vessel under way along its heading (added 2026-12-12, supplement section on the vessel models).

The vessel floats alone for 40 s in the level 3 test scenario 503010 at a commanded speed of 0, 1 and 2 m/s; the deck
velocity along the heading is averaged after 4 s.

python under_way_speed.py      writes runs/validation/under_way_speed.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))


def main():
    from hauvland import params as P, scenario as S
    from hauvland.world import DeckWorld
    out = {}
    for speed in (0., 1., 2.):
        sc = S.sample(503010, 3.)
        world = DeckWorld(P.wave_block(sc.hs, sc.tp, sc.wave_direction_deg, sc.wave_seed), uav_position=(60., 0., 40.),
                          usv_yaw=sc.usv_yaw, seed=1, usv_speed=speed)
        if speed:
            p, _, _, _ = world.body("usv")
            world.set_body("usv", p, [math.cos(.5*sc.usv_yaw), 0., 0., math.sin(.5*sc.usv_yaw)],
                           velocity=[*(world.usv_heading*speed), 0.])
        world.hover_rotors()
        along = []
        for i in range(int(40./.004)):
            if i % 250 == 0:
                world.set_body("uav", [60. + world.time*speed*world.usv_heading[0], world.time*speed*world.usv_heading[1], 40.],
                               [1., 0., 0., 0.])
            world.tick()
            if i % 25 == 0 and world.time >= 4.:
                along.append(float(world.deck()[2][:2] @ world.usv_heading))
        world.close()
        out[f"{speed:.0f}"] = dict(mean=float(np.mean(along)), std=float(np.std(along)))
    (ROOT/"runs/validation/under_way_speed.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
