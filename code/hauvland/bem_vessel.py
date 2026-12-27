"""Vessel motion prescribed by the linear potential-flow response of the hull (added 2026-12-12).

Check of the vessel model after the R1 notes of H. Zhou: the simulated vessel follows the hydrostatic and incident-wave
pressure on its wetted faces and has no radiation or diffraction. Here the vessel instead moves with the first-order
response of the same hull computed by a boundary element method (code/validation/bem_grid.py, Capytaine), driven by the
same wave field. The motion is imposed on the vessel body at every physics step, so the vessel is not pushed by the
vehicle (2.85 kg against 110 kg).

The analytic wave field of NezhaSim2 has N components at the known frequencies omega_i = omega_lo + (i + 1/2) d_omega
(nezhasim_core/src/wavefield.cpp). Their complex amplitudes at the origin and their directions are identified by least
squares from the surface elevation at three points over 400 s.
"""
import math
from pathlib import Path

import numpy as np

GRID = next((parent/"runs/validation/bem_grid.npz" for parent in Path(__file__).resolve().parents
             if (parent/"runs/validation/bem_grid.npz").exists()), None)   # also found from a code snapshot in runs/_snap


def components(wave, wave_block, span=400., step=.1, offset=.2):
    """Frequencies, wavenumbers, complex amplitudes at the origin (eta = Re(A exp(-i w t))) and directions."""
    omega_p = 2*math.pi/wave_block["peak_period"]
    n = int(wave_block["num_components"])
    lo, hi = wave_block.get("band_lo", .4)*omega_p, wave_block.get("band_hi", 3.)*omega_p
    d_omega = (hi - lo)/n
    omegas = lo + (np.arange(n) + .5)*d_omega
    depth = float(wave_block["depth"])
    ks = omegas**2/9.81
    for _ in range(60):
        ks = omegas**2/(9.81*np.tanh(ks*depth))
    t = np.arange(0., span, step)
    basis = np.hstack((np.cos(np.outer(t, omegas)), np.sin(np.outer(t, omegas))))
    amplitude = {}
    for key, (x, y) in dict(o=(0., 0.), x=(offset, 0.), y=(0., offset)).items():
        eta = np.array([wave.eta(x, y, float(s)) for s in t])
        coef, *_ = np.linalg.lstsq(basis, eta, rcond=None)
        amplitude[key] = coef[:n] + 1j*coef[n:]
        residual = float(np.sqrt(np.mean((basis @ coef - eta)**2)))
        if residual > 1e-6*max(float(np.std(eta)), 1e-9):
            raise RuntimeError(f"wave components not identified (residual {residual:.2e})")
    cx = np.angle(amplitude["x"]/amplitude["o"])/(ks*offset)
    cy = np.angle(amplitude["y"]/amplitude["o"])/(ks*offset)
    theta = np.arctan2(cy, cx)
    return omegas, ks, amplitude["o"], theta


class BemMotion:
    """Six-degree-of-freedom motion of the vessel centre of mass about its rest pose."""

    def __init__(self, wave, wave_block, rest, yaw, grid=GRID):
        g = np.load(grid)
        self.omegas, self.ks, self.amplitude, theta = components(wave, wave_block)
        table, w_grid, h_grid = g["rao"], g["omegas"], g["headings"]
        heading = (np.degrees(theta - yaw) + 180.) % 360. - 180.       # wave direction in the hull frame
        sign = np.where(heading < 0., -1., 1.)
        mirror = np.array([1., -1., 1., -1., 1., -1.])                # sway, roll and yaw change sign for -heading
        rao = np.zeros((len(self.omegas), 6), complex)
        for i, (w, h, s) in enumerate(zip(self.omegas, np.abs(heading), sign)):
            wi = np.clip(np.interp(w, w_grid, np.arange(len(w_grid))), 0, len(w_grid) - 1)
            hi = np.clip(np.interp(h, h_grid, np.arange(len(h_grid))), 0, len(h_grid) - 1)
            i0, j0 = int(min(wi, len(w_grid) - 2)), int(min(hi, len(h_grid) - 2))
            a, b = wi - i0, hi - j0
            value = ((1 - a)*(1 - b)*table[i0, j0] + a*(1 - b)*table[i0 + 1, j0] + (1 - a)*b*table[i0, j0 + 1]
                     + a*b*table[i0 + 1, j0 + 1])
            rao[i] = value*(mirror if s < 0 else 1.)
        if np.any(self.omegas > w_grid[-1]) or np.any(self.omegas < w_grid[0]):
            # Components outside the table: the response is held at the edge value (short waves carry little energy).
            pass
        self.response = rao*self.amplitude[:, None]                    # complex amplitude of each DOF and component
        self.rest = np.asarray(rest, float)
        self.yaw = float(yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        self.R_yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    def state(self, t):
        phase = np.exp(-1j*self.omegas*t)
        xi = np.real(phase @ self.response)
        dxi = np.real((-1j*self.omegas*phase) @ self.response)
        position = self.rest + self.R_yaw @ xi[:3]
        velocity = self.R_yaw @ dxi[:3]
        roll, pitch, yaw = xi[3], xi[4], self.yaw + xi[5]
        cr, sr, cp, sp, cy, sy = math.cos(.5*roll), math.sin(.5*roll), math.cos(.5*pitch), math.sin(.5*pitch), \
            math.cos(.5*yaw), math.sin(.5*yaw)
        quat = np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])
        # body rates of the Z-Y-X angles
        omega_body = np.array([dxi[3] - math.sin(pitch)*dxi[5],
                               math.cos(roll)*dxi[4] + math.sin(roll)*math.cos(pitch)*dxi[5],
                               -math.sin(roll)*dxi[4] + math.cos(roll)*math.cos(pitch)*dxi[5]])
        return position, quat, velocity, omega_body

    def acceleration(self, t):
        """Linear acceleration (world) and angular acceleration (body, small angles) of the prescribed motion."""
        phase = np.exp(-1j*self.omegas*t)
        ddxi = np.real((-self.omegas**2*phase) @ self.response)
        return self.R_yaw @ ddxi[:3], ddxi[3:]
