"""Complex response amplitude operators of the vessel hull on a grid of frequencies and headings (added 2026-12-12).

Potential-flow solution of Capytaine 3.1 for the box hull of code/hauvland/params.py (see vessel_rao_bem.py), six rigid
degrees of freedom about the centre of mass, water depth 50 m. The table drives the prescribed BEM vessel motion of
code/hauvland/bem_vessel.py. Headings 0 to 180 deg are solved; the hull is symmetric about its x axis, so a heading -b
gives the same response with sway, roll and yaw of opposite sign.

~/.venvs/capytaine/bin/python bem_grid.py      writes runs/validation/bem_grid.npz
"""
import math
from pathlib import Path

import numpy as np
import capytaine as cpt

from vessel_rao_bem import body, DEPTH, RHO, G

ROOT = Path(__file__).resolve().parents[2]
OMEGAS = np.round(np.arange(.3, 8.01, .1), 3)
HEADINGS = np.arange(0., 180.1, 15.)


def main():
    b, inertia, draft, centre = body((48, 28, 60))
    stiffness = np.asarray(b.compute_hydrostatic_stiffness(rho=RHO, g=G)).reshape(6, 6)
    problems = [cpt.RadiationProblem(body=b, radiating_dof=dof, omega=w, water_depth=DEPTH, rho=RHO, g=G)
                for dof in b.dofs for w in OMEGAS]
    problems += [cpt.DiffractionProblem(body=b, wave_direction=math.radians(h), omega=w, water_depth=DEPTH, rho=RHO, g=G)
                 for h in HEADINGS for w in OMEGAS]
    results = cpt.BEMSolver().solve_all(problems, progress_bar=False)
    data = cpt.assemble_dataset(results)
    dofs = list(b.dofs)
    rao = np.zeros((len(OMEGAS), len(HEADINGS), 6), complex)
    added = np.zeros((len(OMEGAS), 6))
    damping = np.zeros((len(OMEGAS), 6))
    for i, w in enumerate(OMEGAS):
        A = data["added_mass"].sel(omega=w, method="nearest").sel(radiating_dof=dofs, influenced_dof=dofs).values
        B = data["radiation_damping"].sel(omega=w, method="nearest").sel(radiating_dof=dofs, influenced_dof=dofs).values
        added[i], damping[i] = np.diag(A), np.diag(B)
        H = -w**2*(inertia + A) - 1j*w*B + stiffness
        for j, h in enumerate(HEADINGS):
            F = (data["Froude_Krylov_force"] + data["diffraction_force"]).sel(omega=w, method="nearest").sel(
                wave_direction=math.radians(h), method="nearest").sel(influenced_dof=dofs).values
            rao[i, j] = np.linalg.solve(H, F)
    out = ROOT/"runs/validation/bem_grid.npz"
    np.savez(out, omegas=OMEGAS, headings=HEADINGS, rao=rao, added_mass=added, radiation_damping=damping,
             stiffness=stiffness, draft=draft, centre=centre)
    print("saved", out, rao.shape)
    for i in (5, 20, 40, 60):
        print(f"omega {OMEGAS[i]:.1f}: |heave| head {abs(rao[i,0,2]):.3f} beam {abs(rao[i,6,2]):.3f}  A33 {added[i,2]:.0f}  B33 {damping[i,2]:.0f}")


if __name__ == "__main__":
    main()
