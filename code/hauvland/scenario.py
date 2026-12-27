"""Sea, wind and start conditions of one landing episode.

Levels follow the disturbance table of the draft: level 0 calm, level 1 light air, level 2
light breeze, level 3 Beaufort force 3 wind with sea-state 3 waves. Waves are prescribed
independently of the local wind, so level 3 is a mixed sea. Fractional levels interpolate.
"""
import math
from dataclasses import dataclass, asdict

import numpy as np

# level: (U10 low, U10 high, Hs low, Hs high, Tp low, Tp high)
LEVELS = np.array([
    [0.0, 1.5, 0.00, 0.10, 2.0, 5.0],
    [1.6, 2.5, 0.10, 0.30, 1.5, 3.5],
    [2.6, 3.3, 0.30, 0.50, 2.0, 5.0],
    [3.4, 5.15, 0.50, 1.25, 2.5, 6.0],
])
STEEPNESS_MAX = .055     # significant steepness 2 pi Hs / (g Tp^2)


@dataclass
class Scenario:
    seed: int
    level: float
    hs: float
    tp: float
    wave_direction_deg: float
    wave_seed: int
    wind_speed: float
    wind_direction: float
    usv_yaw: float
    start_radius: float
    start_bearing: float
    start_height: float
    uav_yaw: float

    def as_dict(self):
        return asdict(self)


def level_ranges(level):
    level = float(np.clip(level, 0., 3.))
    low = int(min(math.floor(level), 2))
    fraction = level - low
    return (1. - fraction)*LEVELS[low] + fraction*LEVELS[low + 1]


# Conditions outside the training range, for the generalization experiment (applied on top of level 3).
VARIANTS = dict(
    swell=dict(hs=(.8, 1.5), tp=(6., 9.)),          # longer and higher waves than sea state 3 of the training
    fresh=dict(wind=(5.5, 7.9)),                    # Beaufort force 4 wind
)


def sample(seed, level, variant=None):
    """Deterministic scenario of a seed at a level."""
    rng = np.random.default_rng([int(seed), 7919])
    u_lo, u_hi, h_lo, h_hi, t_lo, t_hi = level_ranges(level)
    if variant in VARIANTS:
        v = VARIANTS[variant]
        h_lo, h_hi = v.get("hs", (h_lo, h_hi))
        t_lo, t_hi = v.get("tp", (t_lo, t_hi))
        u_lo, u_hi = v.get("wind", (u_lo, u_hi))
    hs = rng.uniform(h_lo, h_hi)
    t_min = max(t_lo, math.sqrt(2*math.pi*hs/(STEEPNESS_MAX*9.81)))
    tp = rng.uniform(t_min, max(t_hi, t_min + .2))
    bearing = float(rng.uniform(-math.pi, math.pi))
    # The nose points at the pad within 20 degrees, so the nose camera sees the markers.
    heading = bearing + math.pi + float(rng.uniform(-.35, .35))
    heading = (heading + math.pi) % (2*math.pi) - math.pi
    return Scenario(
        seed=int(seed), level=float(level), hs=float(hs), tp=float(tp),
        wave_direction_deg=float(rng.uniform(0., 360.)), wave_seed=int(rng.integers(1, 2**31 - 1)),
        wind_speed=float(rng.uniform(u_lo, u_hi)), wind_direction=float(rng.uniform(-math.pi, math.pi)),
        usv_yaw=float(rng.uniform(-math.pi, math.pi)),
        start_radius=float(rng.uniform(1., 3.)), start_bearing=bearing,
        start_height=float(rng.uniform(1.5, 2.5)), uav_yaw=heading)


# Scenario seeds. Training draws from 10,000,000 upwards. Development seeds tune and select.
# Test seeds are flown once per frozen method.
SEED_SETS = dict(dev=900_000, test=500_000, extra=700_000)
