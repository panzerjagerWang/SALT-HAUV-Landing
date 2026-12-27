"""Response of the simulated vessel to regular waves (added 2026-12-12 after the R1 notes of H. Zhou on the vessel model).

The vessel of the landing task floats alone in one regular Airy wave of amplitude a and period T (NezhaSim2 regular wave,
same hull, hydrostatics, Froude-Krylov pressure, added mass, damping and station keeping as in every landing flight).
The heave, roll and pitch amplitudes are fitted at the wave frequency after a settling time and divided by a (heave) or
by the wave slope k*a (roll, pitch). code/validation/vessel_rao_bem.py computes the same quantities with a boundary
element method (Capytaine) for comparison.

python vessel_rao_sim.py            writes runs/validation/rao_sim.json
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

PERIODS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
HEADINGS = [0., 90.]           # direction of wave travel relative to the vessel x axis: head (pitch) and beam (roll) seas
DEPTH = 50.                    # water depth of the landing scenarios (params.wave_block)


def one(job):
    period, heading, amplitude, kind = job
    from hauvland import params as P
    from hauvland.ns2 import core
    import nezhasim_mujoco.multi as M
    from hauvland.world import DeckWorld
    regular = core.WaveField(core.WaveSpectrumParams.regular(amplitude, period, heading, 0., DEPTH))
    original = M.load_psc

    def load(path, wave=None):
        return original(path, wave=regular if wave is None else wave)
    M.load_psc = load
    try:
        world = DeckWorld(P.wave_block(0., period, heading, 1), uav_position=(60., 0., 40.), usv_yaw=0., seed=1,
                          usv=P.vessel(kind), turbulence=False)
    finally:
        M.load_psc = original
    world.hover_rotors()
    settle = 15.
    duration = max(30., 8*period)
    rows = []
    dt = .004
    for i in range(int((settle + duration)/dt)):
        if i % 250 == 0:
            world.set_body("uav", [60., 0., 40.], [1., 0., 0., 0.])
        world.tick()
        if world.time >= settle and i % 5 == 0:
            p, R, _, _ = world.body("usv")
            rows.append([world.time, p[2], math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1., min(1., R[2, 0]))),
                         world.wave_eta(p[0], p[1]), p[0], p[1]])
    world.close()
    a = np.array(rows)
    omega = 2*math.pi/period
    basis = np.column_stack((np.cos(omega*a[:, 0]), np.sin(omega*a[:, 0]), np.ones(len(a))))

    def fit(column):
        c, s, _ = np.linalg.lstsq(basis, a[:, column], rcond=None)[0]
        return math.hypot(c, s), math.atan2(-s, c)
    k = regular.components()[0].k if hasattr(regular, "components") else None
    if k is None:   # deep-water dispersion corrected for the finite depth by iteration
        k = omega**2/9.81
        for _ in range(50):
            k = omega**2/(9.81*math.tanh(k*DEPTH))
    heave, phase_heave = fit(1)
    roll, _ = fit(2)
    pitch, _ = fit(3)
    eta, phase_eta = fit(4)
    return dict(period=period, heading=heading, amplitude=amplitude, kind=kind, k=k, eta_fit=eta,
                heave=heave/amplitude, roll=roll/(k*amplitude), pitch=pitch/(k*amplitude),
                heave_phase_deg=math.degrees((phase_heave - phase_eta + math.pi) % (2*math.pi) - math.pi),
                drift=float(np.hypot(a[:, 5] - a[0, 5], a[:, 6] - a[0, 6]).max()))


def main():
    jobs = [(T, h, .02, kind) for kind in ("nominal", "hydro_half", "hydro_double") for h in HEADINGS for T in PERIODS]
    jobs += [(T, h, .01, "nominal") for h in HEADINGS for T in PERIODS]
    with mp.get_context("spawn").Pool(int(os.environ.get("RAO_WORKERS", 4))) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    out = ROOT/"runs/validation/rao_sim.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['kind']:13s} a={r['amplitude']:.2f} beta={r['heading']:4.0f} T={r['period']:4.2f}  heave {r['heave']:.3f}  "
              f"roll {r['roll']:.3f}  pitch {r['pitch']:.3f}  eta fit {r['eta_fit']:.4f}  drift {r['drift']:.2f}")


if __name__ == "__main__":
    main()
