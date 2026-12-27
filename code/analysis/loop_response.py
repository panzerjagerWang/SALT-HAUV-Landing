"""Velocity response of the PX4 cascade replica to its setpoint, measured open loop (vehicle in free air).

The vehicle hovers 40 m above the sea and 60 m from the vessel. A random multisine setpoint (0.05 to 2 Hz) drives one
axis at a time; the other axes hold zero. The response is identified as a finite impulse response at the decision
rate (25 Hz), from which the static gain, the mean delay and the spread of the delay follow. The replica runs with
the board scales (P_REPLICA), and with every scale at 0.8 and 1.2 times its value, the spread of training.

  python code/analysis/loop_response.py          -> runs/descent/loop_response.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code"))
from hauvland import params as P                       # noqa: E402
from hauvland.px4_replica import BOARD_SCALE, Px4Replica  # noqa: E402
from hauvland.world import DeckWorld                   # noqa: E402

DT, PHYS = .04, .004
K = 50                                                 # impulse response length, 2 s


def multisine(rng, n, amplitude=.35):
    t = np.arange(n)*DT
    freqs = np.linspace(.05, 2., 40)
    phases = rng.uniform(0., 2*math.pi, len(freqs))
    u = sum(np.sin(2*math.pi*f*t + p) for f, p in zip(freqs, phases))
    return amplitude*u/np.abs(u).max()


def run(axis, scale, seconds=160., seed=1):
    world = DeckWorld(P.wave_block(.05, 3., 0., 7), uav_position=(60., 0., 40.), wind_speed=0., seed=seed,
                      timestep=PHYS, turbulence=False)
    world.hover_rotors()
    scales = {k: v*scale for k, v in BOARD_SCALE.items()}
    pilot = Px4Replica(world.rotor, PHYS, **scales)
    n = int(seconds/DT)
    sp = np.zeros((n, 3))
    sp[:, axis] = multisine(np.random.default_rng(seed + 10*axis), n)
    v_log = np.zeros((n, 3))
    sub = int(round(DT/PHYS))
    for i in range(n):
        p, R, v, w = world.body("uav")
        v_log[i] = v
        for _ in range(sub):
            p, R, v, w = world.body("uav")
            yaw = math.atan2(R[1, 0], R[0, 0])
            world.set_rotor_targets(pilot.update(R, v, w, sp[i], -2.8*yaw))
            world.tick()
    world.close()
    return sp[:, axis], v_log[:, axis]


def identify(u, y, start=1000, periods=6):
    """Frequency response at the excited frequencies (the multisine repeats every 20 s), and a smooth impulse response.

    The finite impulse response of the earlier version was ill-conditioned above the excited band (coefficients of
    1e6 that cancel); here it is fitted with a penalty on its second difference, and the delays are taken from the
    frequency response, which the multisine determines."""
    m = int(round(periods*20./DT))
    U = np.fft.rfft(u[start:start + m])
    Y = np.fft.rfft(y[start:start + m])
    f = np.fft.rfftfreq(m, DT)
    bins = [int(round(fk*m*DT)) for fk in np.linspace(.05, 2., 40)]
    H = Y[bins]/U[bins]
    freq = f[bins]
    phase = np.unwrap(np.angle(H))
    phase_delay = -phase/(2*math.pi*freq)
    low = freq <= .15
    mean = float(np.mean(phase_delay[low]))
    gain = float(np.mean(np.abs(H[low])))
    # smooth impulse response (2 s) by penalized least squares
    X = np.stack([u[250 - k:len(u) - k] for k in range(K + 1)], 1)
    Yt = y[250:]
    D = np.diff(np.eye(K + 1), 2, axis=0)
    lam = 1e-2*np.trace(X.T @ X)/(K + 1)
    h = np.linalg.solve(X.T @ X + lam*(D.T @ D), X.T @ Yt)
    fit = 1. - np.mean((Yt - X @ h)**2)/np.var(Yt)
    s = np.arange(K + 1)*DT
    spread = float(math.sqrt(max((s*s*h).sum()/h.sum() - ((s*h).sum()/h.sum())**2, 0.)))
    return dict(gain=gain, mean_delay=mean, delay_spread=spread, r2=float(fit), h=h.tolist(),
                h_mean_delay=float((s*h).sum()/h.sum()), freq_hz=freq.tolist(), mag=np.abs(H).tolist(),
                phase_delay=phase_delay.tolist())


def main():
    out = {}
    for scale in (1., .8, 1.2):
        for axis, name in enumerate("xyz"):
            u, y = run(axis, scale)
            r = identify(u, y)
            out[f"{name}_{scale:g}"] = r
            print(name, scale, f"gain {r['gain']:.3f} mean delay {r['mean_delay']:.3f} s spread {r['delay_spread']:.3f} s"
                  f" R2 {r['r2']:.4f}", flush=True)
    path = ROOT/"runs/descent/loop_response.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
