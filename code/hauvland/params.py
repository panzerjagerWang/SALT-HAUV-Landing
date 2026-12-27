"""Vehicle, vessel and environment parameters, each with its provenance.

Frames: world ENU, body FLU, SI units. `measured` values come from the user's vehicle or
the flight-controller board. `cad` values come from the SolidWorks import in NezhaSim2.
`nominal` values are estimates that still need a measurement.
"""
import copy
from pathlib import Path

import numpy as np
import yaml

from .ns2 import DATA_DIR

GRAVITY = 9.81
RHO_AIR = 1.225
HAUV_SOURCE = Path.home() / ".nezhasim" / "vehicles" / "hauv_front" / "vehicle.yaml"

# Airborne model of the hybrid vehicle. The rigid-body block is read from the NezhaSim2 asset.
UAV = dict(
    feet=[[.18, .18, -.12], [.18, -.18, -.12], [-.18, -.18, -.12], [-.18, .18, -.12]],  # nominal, assumed fitted
    foot_radius=.02,
    airframe_box=[.50, .52, .08],          # cad bounding box without the propellers
    airframe_box_z=.03,
    rotor_tau_up=.06, rotor_tau_down=.08,   # nominal, needs a rotor step test
    aerodynamics=dict(                      # nominal
        quadratic_drag_cd_area_m2=[.04, .04, .10],
        linear_drag_n_s_m=[.25, .25, .0],
        angular_drag_n_m_s=[.01, .01, .01],
        center_of_pressure_flu_m=[0., 0., .02]),
    ground_effect_cap=1.25,
)

# Box-hull surrogate of a small catamaran-type surface vessel. Not calibrated to a real craft.
USV = dict(
    mass=110.,
    box=[2.4, 1.4, .45],                    # length, beam, hull depth
    inertia=[22., 55., 70.],                # uniform box of that mass plus deck gear, nominal
    cob_z=0.,
    pad=[1.0, 1.0],                         # landing square on the deck centre
    deck_friction=.7,
    fossen=dict(added_mass=[12., 60., 140., 14., 45., 30.],
                # heave, roll and pitch damping ratios of about 0.25 against the hydrostatic stiffness
                linear_damping=[25., 90., 1450., 220., 640., 70.],
                quadratic_damping=[40., 140., 380., 45., 120., 100.]),
    station_period_s=20., station_damping=.7,   # slow position and heading hold
)


def wave_block(significant_height, peak_period, direction_deg, seed, *, spread_s=10.,
               num_components=32, band_hi=3.0):
    return dict(num_components=int(num_components), significant_height=float(significant_height),
                peak_period=float(peak_period), direction_deg=float(direction_deg),
                spread_s=float(spread_s), gamma=3.3, depth=50., seed=int(seed),
                band_lo=.4, band_hi=float(band_hi))


def uav_yaml(wave):
    cfg = yaml.safe_load(HAUV_SOURCE.read_text())
    cfg = {key: cfg[key] for key in ("vehicle", "hull", "fossen", "leap", "px4")}
    cfg["name"] = "hauv_deck"
    cfg["data_dir"] = str(DATA_DIR)
    cfg["aerodynamics"] = copy.deepcopy(UAV["aerodynamics"])
    cfg["wave"] = wave
    return cfg


def usv_yaml(wave, usv=None):
    usv = USV if usv is None else usv
    return dict(
        name="usv_deck", data_dir=str(DATA_DIR),
        vehicle=dict(mass=float(usv["mass"]), inertia=[float(x) for x in usv["inertia"]],
                     rotor_radius=.05, ref_length=float(usv["box"][0]),
                     ref_area=float(usv["box"][1] * usv["box"][2]), thrust_axis=[0, 0, 1],
                     rotor_positions=[]),
        hull=dict(box=[float(x) for x in usv["box"]], rho=1025., cob_z=float(usv["cob_z"])),
        fossen=copy.deepcopy(usv["fossen"]),
        wave=wave,
        leap=dict(nse="NWE_thin.json", tr_entry="Water_Entry_v1.json", tr_exit="Water_Exit_v1.json"))


def rotor_geometry():
    cfg = yaml.safe_load(HAUV_SOURCE.read_text())
    v = cfg["vehicle"]
    return dict(mass=float(v["mass"]), inertia=np.asarray(v["inertia"], float),
                positions=np.asarray(v["rotor_positions"], float),
                directions=np.asarray(v["rotor_directions"], float),
                radius=float(v["rotor_radius"]),
                max_thrust=float(cfg["px4"]["max_thrust_per_rotor_n"]),
                moment_ratio=float(cfg["px4"]["moment_ratio_m"]))


def vessel(kind="nominal"):
    """Hull variants for the generalization experiment. Damping and added mass scale with the hull."""
    if kind == "nominal":
        return USV
    if kind in ("hydro_half", "hydro_double"):
        # Sensitivity to the unmeasured hydrodynamic coefficients (added 2026-12-12): the hull, mass and inertia
        # stay nominal, and the added mass and both damping matrices are halved or doubled.
        factor = .5 if kind == "hydro_half" else 2.
        hull = copy.deepcopy(USV)
        for key in ("added_mass", "linear_damping", "quadratic_damping"):
            hull["fossen"][key] = [factor*c for c in USV["fossen"][key]]
        return hull
    scale = dict(light=(60., [2.0, 1.2, .40]), heavy=(220., [3.0, 1.6, .50]))[kind]
    mass, box = scale
    hull = copy.deepcopy(USV)
    ratio = mass/USV["mass"]
    length = box[0]/USV["box"][0]
    hull.update(mass=mass, box=box, inertia=[i*ratio*length**2 for i in USV["inertia"]])
    area = box[0]*box[1]/(USV["box"][0]*USV["box"][1])
    for key in ("added_mass", "linear_damping", "quadratic_damping"):
        hull["fossen"][key] = [c*(area if k in (2,) else ratio if k < 3 else area*length**2) for k, c in enumerate(USV["fossen"][key])]
    return hull
