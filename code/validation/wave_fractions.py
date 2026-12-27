"""Share of the wave energy and of the wave slope variance in components shorter than 2 s (added 2026-12-12).

For the 100 level 3 scenarios of the changed-condition experiment (extra seed set) the wave components of the NezhaSim2
field are identified as in code/hauvland/bem_vessel.py. Energy ~ a^2, slope variance ~ (k a)^2.

python wave_fractions.py      writes runs/validation/wave_fractions.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))


def main():
    from hauvland import params as P, scenario as S
    from hauvland.world import DeckWorld
    from hauvland.bem_vessel import components
    energy, slope = [], []
    for k in range(100):
        sc = S.sample(S.SEED_SETS["extra"] + 3000 + k, 3.)
        block = P.wave_block(sc.hs, sc.tp, sc.wave_direction_deg, sc.wave_seed)
        world = DeckWorld(block, uav_position=(60., 0., 40.), usv_yaw=0., seed=1)
        omegas, ks, amplitude, _ = components(world.pscs["usv"].wave(), block)
        world.close()
        short = 2*np.pi/omegas < 2.
        a2 = np.abs(amplitude)**2
        energy.append(float(a2[short].sum()/a2.sum()))
        slope.append(float((ks**2*a2)[short].sum()/(ks**2*a2).sum()))
    out = dict(energy_below2_median=float(np.median(energy)), energy_below2_max=float(max(energy)),
               slope_below2_median=float(np.median(slope)), slope_below2_max=float(max(slope)), energy=energy, slope=slope)
    (ROOT/"runs/validation/wave_fractions.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
