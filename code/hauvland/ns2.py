"""Locate the NezhaSim2 workspace and put its Python packages on the path.

The workspace is `~/NezhaSim2_ws` unless NEZHASIM_WS is set. The same package list as the
`./nezha` launcher is used, so the physics core loaded here is the simulator's own binding.
"""
import os
import sys
from pathlib import Path

WORKSPACE = Path(os.environ.get("NEZHASIM_WS", Path.home() / "NezhaSim2_ws"))
SOURCE = WORKSPACE / "src" / "nezhasim2"
DATA_DIR = SOURCE / "nezhasim_core" / "data"

for package in ("nezhasim_py", "nezhasim_isaac", "nezhasim_mujoco", "nezhasim_sensors"):
    entry = str(SOURCE / package)
    if entry not in sys.path:
        sys.path.insert(0, entry)
os.environ.setdefault("NEZHASIM_DATA_DIR", str(DATA_DIR))

from nezhasim import _nezhasim_core as core  # noqa: E402
from nezhasim_mujoco.multi import MultiRobotWorld, _MotorWaterForces  # noqa: E402
from nezhasim_mujoco.substrate import MujocoSubstrate  # noqa: E402
from nezhasim_mujoco.contact_inertia import reserve_added_mass_pattern  # noqa: E402

__all__ = ["core", "MultiRobotWorld", "_MotorWaterForces", "MujocoSubstrate",
           "reserve_added_mass_pattern", "WORKSPACE", "SOURCE", "DATA_DIR"]
