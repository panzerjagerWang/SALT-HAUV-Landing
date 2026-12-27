"""Linear response of the vessel hull to regular waves from a boundary element method (added 2026-12-12).

Capytaine 3.1 solves the radiation and diffraction problems of the box hull of the landing task (2.4 m x 1.4 m, mass
110 kg, draft 0.032 m, centre of mass at the box centre 0.193 m above the waterline, inertia 22, 55, 70 kg m^2) in water of
50 m depth. The response amplitude operators include the frequency-dependent added mass and radiation damping, the
diffraction force and the hydrostatic stiffness of the hull. Two variants:
  potential   potential flow only
  sim_damping the linear damping of the simulated vessel added as dissipation, and the station keeping as stiffness
The heave amplitude is divided by the wave amplitude, the roll and pitch amplitudes by the wave slope k*a, as in
code/validation/vessel_rao_sim.py.

~/.venvs/capytaine/bin/python vessel_rao_bem.py      writes runs/validation/rao_bem.json
"""
import json
import math
from pathlib import Path

import numpy as np
import capytaine as cpt

ROOT = Path(__file__).resolve().parents[2]
PERIODS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
HEADINGS = [0., 90.]
DEPTH = 50.
RHO, G = 1025., 9.81
MASS, BOX, INERTIA = 110., (2.4, 1.4, .45), (22., 55., 70.)          # code/hauvland/params.py USV
LINEAR_DAMPING = [25., 90., 1450., 220., 640., 70.]
ADDED_MASS_SIM = [12., 60., 140., 14., 45., 30.]
STATION_PERIOD, STATION_DAMPING = 20., .7


def body(resolution):
    draft = MASS/(RHO*BOX[0]*BOX[1])
    centre = .5*BOX[2] - draft                         # box centre above the waterline (code/hauvland/world.py)
    mesh = cpt.mesh_parallelepiped(size=BOX, center=(0., 0., centre), resolution=resolution).immersed_part()
    lid = mesh.generate_lid(z=-.25*draft)
    b = cpt.FloatingBody(mesh=mesh, lid_mesh=lid, dofs=cpt.rigid_body_dofs(rotation_center=(0., 0., centre)),
                         center_of_mass=(0., 0., centre), mass=MASS, name="vessel")
    inertia = np.diag([MASS, MASS, MASS, *INERTIA])
    return b, inertia, draft, centre


def main(resolution=(48, 28, 60)):
    b, inertia, draft, centre = body(resolution)
    stiffness = np.asarray(b.compute_hydrostatic_stiffness(rho=RHO, g=G)).reshape(6, 6) if hasattr(b, "compute_hydrostatic_stiffness") else None
    print("faces", b.mesh.nb_faces, "draft", round(draft, 4), "centre", round(centre, 4))
    print("hydrostatic stiffness heave %.0f N/m roll %.0f pitch %.0f N m/rad" % (stiffness[2, 2], stiffness[3, 3], stiffness[4, 4]))
    omegas = [2*math.pi/T for T in PERIODS]
    problems = [cpt.RadiationProblem(body=b, radiating_dof=dof, omega=w, water_depth=DEPTH, rho=RHO, g=G)
                for dof in b.dofs for w in omegas]
    problems += [cpt.DiffractionProblem(body=b, wave_direction=math.radians(h), omega=w, water_depth=DEPTH, rho=RHO, g=G)
                 for h in HEADINGS for w in omegas]
    solver = cpt.BEMSolver()
    results = solver.solve_all(problems, progress_bar=False)
    data = cpt.assemble_dataset(results)
    dofs = list(b.dofs)
    m_eff = MASS + .5*sum(ADDED_MASS_SIM[:2])
    i_eff = INERTIA[2] + ADDED_MASS_SIM[5]
    ws = 2*math.pi/STATION_PERIOD
    station = np.zeros((6, 6))
    station[0, 0] = station[1, 1] = m_eff*ws**2
    station[5, 5] = i_eff*ws**2
    station_c = np.zeros((6, 6))
    station_c[0, 0] = station_c[1, 1] = 2*STATION_DAMPING*m_eff*ws
    station_c[5, 5] = 2*STATION_DAMPING*i_eff*ws
    rows = []
    for variant in ("potential", "sim_damping"):
        for h in HEADINGS:
            for T, w in zip(PERIODS, omegas):
                A = data["added_mass"].sel(omega=w, method="nearest").sel(radiating_dof=dofs, influenced_dof=dofs).values
                B = data["radiation_damping"].sel(omega=w, method="nearest").sel(radiating_dof=dofs, influenced_dof=dofs).values
                F = (data["Froude_Krylov_force"] + data["diffraction_force"]).sel(
                    omega=w, method="nearest").sel(wave_direction=math.radians(h), method="nearest").sel(influenced_dof=dofs).values
                Bt, Ct = B.copy(), stiffness.copy()
                if variant == "sim_damping":
                    Bt = Bt + np.diag(LINEAR_DAMPING) + station_c
                    Ct = Ct + station
                H = -w**2*(inertia + A) - 1j*w*Bt + Ct
                xi = np.linalg.solve(H, F)
                k = w**2/G
                for _ in range(50):
                    k = w**2/(G*math.tanh(k*DEPTH))
                rows.append(dict(variant=variant, heading=h, period=T, k=k, heave=abs(xi[2]), roll=abs(xi[3])/k,
                                 pitch=abs(xi[4])/k, added_mass_heave=float(A[2, 2]), added_mass_roll=float(A[3, 3]),
                                 added_mass_pitch=float(A[4, 4]), damping_heave=float(B[2, 2]),
                                 fk_heave=abs(complex(data["Froude_Krylov_force"].sel(omega=w, method="nearest").sel(
                                     wave_direction=math.radians(h), method="nearest").sel(influenced_dof="Heave").values)),
                                 diff_heave=abs(complex(data["diffraction_force"].sel(omega=w, method="nearest").sel(
                                     wave_direction=math.radians(h), method="nearest").sel(influenced_dof="Heave").values))))
    out = ROOT/"runs/validation/rao_bem.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(resolution=list(resolution), faces=int(b.mesh.nb_faces), draft=draft, centre=centre,
                                   stiffness=[stiffness[2, 2], stiffness[3, 3], stiffness[4, 4]], rows=rows), indent=1))
    for r in rows:
        print(f"{r['variant']:11s} beta={r['heading']:4.0f} T={r['period']:4.2f}  heave {r['heave']:.3f}  roll {r['roll']:.3f}  "
              f"pitch {r['pitch']:.3f}  A33 {r['added_mass_heave']:.0f}  A44 {r['added_mass_roll']:.1f}  A55 {r['added_mass_pitch']:.1f}  "
              f"FK {r['fk_heave']:.0f} diff {r['diff_heave']:.0f}")


if __name__ == "__main__":
    main()
