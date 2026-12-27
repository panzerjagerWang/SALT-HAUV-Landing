"""Deck-landing world on the NezhaSim2 shared MuJoCo world.

NezhaSim2 supplies the wave field, the wave response of the vessel hull, the rotor wrench,
the air drag and the contact solve. This module adds what a deck landing needs on top of
`MultiRobotWorld`: landing feet and propeller discs as contact geometry, a rotor speed lag,
turbulent wind, the ground effect over the deck, and a slow station-keeping wrench on the vessel.
"""
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .ns2 import (core, MultiRobotWorld, _MotorWaterForces, MujocoSubstrate,
                  reserve_added_mass_pattern)
from . import params as P


def quat_to_rot(q):
    """Rotation matrix of a (w, x, y, z) quaternion."""
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def yaw_quat(yaw):
    return np.array([math.cos(.5*yaw), 0., 0., math.sin(.5*yaw)])


class _HookedForces(_MotorWaterForces):
    """NezhaSim2 force assembly plus one extra world wrench about the body origin."""

    def __init__(self, psc, configuration):
        super().__init__(psc, configuration)
        self.hook = None
        self.last_extra = np.zeros(6)

    def compute_wrench(self, state, controls, env):
        wb = super().compute_wrench(state, controls, env)
        wrench = self.replace(state) if getattr(self, "replace", None) is not None else None
        if wrench is not None:
            # Prescribed vessel (2026-12-12): the fluid wrench is replaced by the wrench of the prescribed acceleration.
            total = core.Wrench()
            total.force, total.torque = wrench[:3], wrench[3:]
            self.last_total = np.asarray(wrench, float)
            wb.total = total
            return wb
        if self.hook is None:
            return wb
        extra = self.hook(state, controls, env)
        self.last_extra = extra
        total = core.Wrench()
        total.force = np.asarray(wb.total.force) + extra[:3]
        total.torque = np.asarray(wb.total.torque) + extra[3:]
        self.last_total = np.concatenate((total.force, total.torque))
        wb.total = total
        return wb


class DeckWorld(MultiRobotWorld):
    """One vessel (`usv`) and one hybrid vehicle (`uav`) in the same wave field."""

    def __init__(self, wave, *, uav_position=(0., 0., 3.), uav_yaw=0., usv_yaw=0.,
                 timestep=.004, usv=None, wind_speed=0., wind_direction=0., seed=0,
                 turbulence=True, workdir=None, usv_speed=0.):
        self.usv_params = P.USV if usv is None else usv
        self.rng = np.random.default_rng(seed)
        self._tmp = None
        if workdir is None:
            base = "/dev/shm" if os.path.isdir("/dev/shm") else None
            self._tmp = tempfile.TemporaryDirectory(prefix="hauvland_", dir=base)
            workdir = self._tmp.name
        workdir = Path(workdir)
        paths = {"usv": workdir / "usv.yaml", "uav": workdir / "uav.yaml"}
        paths["usv"].write_text(yaml.safe_dump(P.usv_yaml(wave, self.usv_params)))
        paths["uav"].write_text(yaml.safe_dump(P.uav_yaml(wave)))
        box = np.asarray(self.usv_params["box"], float)
        self.deck_offset = np.array([0., 0., float(self.usv_params["cob_z"]) + .5*box[2]])
        self.deck_half = .5*box[:2]
        self.pad_half = .5*np.asarray(self.usv_params["pad"], float)
        draft = self.usv_params["mass"]/(1025.*box[0]*box[1])
        self.usv_rest_z = .5*box[2] - draft - float(self.usv_params["cob_z"])
        poses = {"usv": {"position_m": [0., 0., self.usv_rest_z],
                         "orientation_rpy_rad": [0., 0., float(usv_yaw)]},
                 "uav": {"position_m": list(map(float, uav_position)),
                         "orientation_rpy_rad": [0., 0., float(uav_yaw)]}}
        super().__init__(paths, poses=poses, timestep=timestep)
        for key in ("usv", "uav"):
            self.forces[key] = _HookedForces(self.pscs[key], self.configurations[key])
        self._rebuild_model()
        self.rotor = P.rotor_geometry()
        self.feet = np.asarray(P.UAV["feet"], float)
        self.allocation = self.forces["uav"].motor.max_thrust*np.asarray(self.forces["uav"].motor.body_allocation)
        self.rotor_speed = np.zeros(4)
        self.rotor_target = np.zeros(4)
        self.ground_gain = np.ones(4)
        self.wind_mean = wind_speed*np.array([math.cos(wind_direction), math.sin(wind_direction), 0.])
        self.wind_speed = float(wind_speed)
        self.turbulence = bool(turbulence)
        self.gust = np.zeros(3)
        self.gust_tau = float(np.clip(20./max(self.wind_speed, .1), 1.5, 8.))
        self.gust_sigma = self.wind_speed*np.array([.18, .18, .09])
        self.station_origin = np.array([0., 0.])
        self.station_yaw = float(usv_yaw)
        # Vessel under way (added 2026-12-12): the station point moves along the heading at usv_speed, and a surge
        # force equal to the hull damping at that speed is fed forward. Zero speed gives the station-keeping vessel.
        self.usv_speed = float(usv_speed)
        self.prescribed = None
        self.forces["usv"].replace = self._prescribed_wrench
        self.usv_heading = np.array([math.cos(usv_yaw), math.sin(usv_yaw)])
        fo = self.usv_params["fossen"]
        self.usv_thrust = fo["linear_damping"][0]*self.usv_speed + fo["quadratic_damping"][0]*self.usv_speed**2
        m_eff = self.usv_params["mass"] + .5*sum(self.usv_params["fossen"]["added_mass"][:2])
        i_eff = self.usv_params["inertia"][2] + self.usv_params["fossen"]["added_mass"][5]
        omega = 2*math.pi/self.usv_params["station_period_s"]
        zeta = self.usv_params["station_damping"]
        self._station = (m_eff*omega**2, 2*zeta*m_eff*omega, i_eff*omega**2, 2*zeta*i_eff*omega)
        self.forces["usv"].hook = self._station_wrench
        self.forces["uav"].hook = self._ground_effect_wrench
        self._adr = {key: (int(self.model.jnt_qposadr[self.model.body_jntadr[self.bodies[key].body_id]]),
                           int(self.model.jnt_dofadr[self.model.body_jntadr[self.bodies[key].body_id]]))
                     for key in ("usv", "uav")}
        self._cache_time = -1.
        self._cache = {}

    # ----- model -----------------------------------------------------------------------
    def _rebuild_model(self):
        root = ET.fromstring(self.xml)
        world = root.find("worldbody")
        bodies = {body.get("name"): body for body in world.findall("body")}
        deck = bodies["usv"].find("geom")
        deck.set("friction", f"{self.usv_params['deck_friction']} .005 .0001")
        uav = bodies["uav"]
        frame = uav.find("geom")
        frame.set("size", " ".join(str(.5*x) for x in P.UAV["airframe_box"]))
        frame.set("pos", f"0 0 {P.UAV['airframe_box_z']}")
        for index, foot in enumerate(P.UAV["feet"]):
            ET.SubElement(uav, "geom", {"name": f"uav_foot{index}", "type": "sphere",
                "size": str(P.UAV["foot_radius"]), "pos": " ".join(map(str, foot)),
                "friction": f"{self.usv_params['deck_friction']} .005 .0001",
                "solref": ".03 1.", "condim": "3"})
        geometry = P.rotor_geometry()
        for index, position in enumerate(geometry["positions"]):
            ET.SubElement(uav, "geom", {"name": f"uav_prop{index}", "type": "cylinder",
                "size": f"{geometry['radius']} .008", "pos": " ".join(map(str, position))})
        self.xml = ET.tostring(root, encoding="unicode")
        spec = mujoco.MjSpec.from_string(self.xml)
        for key in ("usv", "uav"):
            reserve_added_mass_pattern(spec, key)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.bodies = {key: MujocoSubstrate(self.model, self.data, self.forces[key], key,
                                           contact_inertia="effective") for key in ("usv", "uav")}
        self._native_timestep_s = float(self.model.opt.timestep)
        name = lambda text: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, text)
        self.geom_deck = name("usv_collision")
        self.geom_feet = [name(f"uav_foot{i}") for i in range(4)]
        self.geom_props = [name(f"uav_prop{i}") for i in range(4)]
        self.geom_frame = name("uav_collision")

    # ----- states ----------------------------------------------------------------------
    def body(self, key):
        """(position, rotation, linear velocity world, angular velocity body) of a body."""
        qadr, vadr = self._adr[key]
        qpos, qvel = self.data.qpos, self.data.qvel
        rotation = quat_to_rot(qpos[qadr+3:qadr+7])
        return qpos[qadr:qadr+3].copy(), rotation, qvel[vadr:vadr+3].copy(), qvel[vadr+3:vadr+6].copy()

    def set_body(self, key, position, quat_wxyz, velocity=(0., 0., 0.), angular=(0., 0., 0.)):
        qadr, vadr = self._adr[key]
        self.data.qpos[qadr:qadr+3] = position
        self.data.qpos[qadr+3:qadr+7] = quat_wxyz
        self.data.qvel[vadr:vadr+3] = velocity
        self.data.qvel[vadr+3:vadr+6] = angular
        mujoco.mj_forward(self.model, self.data)

    def deck(self):
        """Deck frame at the pad centre: origin, rotation, linear and angular velocity (world)."""
        p, R, v, w_body = self.body("usv")
        w_world = R @ w_body
        offset = R @ self.deck_offset
        return p + offset, R, v + cross(w_world, offset), w_world

    def relative(self):
        """Vehicle state in the deck frame, and the quantities of the landing criteria."""
        pd, Rd, vd, wd = self.deck()
        pu, Ru, vu, wu_body = self.body("uav")
        r_world = pu - pd
        r = Rd.T @ r_world
        v_point = vd + cross(wd, r_world)      # deck point under the vehicle, rigid extension
        v_rel_world = vu - v_point
        v_rel = Rd.T @ v_rel_world
        normal = Rd[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(Ru[:, 2] @ normal, -1., 1.))))
        feet_world = pu + (Ru @ self.feet.T).T
        feet_deck = (Rd.T @ (feet_world - pd).T).T
        return dict(r=r, v_rel=v_rel, tilt_deg=tilt, normal=normal,
                    v_normal=float(v_rel[2]), v_planar=float(np.hypot(v_rel[0], v_rel[1])),
                    feet_deck=feet_deck, clearance=float(feet_deck[:, 2].min() - P.UAV["foot_radius"]),
                    deck_tilt_deg=math.degrees(math.acos(float(np.clip(normal[2], -1., 1.)))))

    # ----- hooks -----------------------------------------------------------------------
    def _station_wrench(self, state, controls, env):
        k, c, k_yaw, c_yaw = self._station
        p, v = np.asarray(state.p), np.asarray(state.v)
        x, y, z, w = np.asarray(state.q)
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        error = (yaw - self.station_yaw + math.pi) % (2*math.pi) - math.pi
        rotation = quat_to_rot((w, x, y, z))
        yaw_rate = float((rotation @ np.asarray(state.w))[2])
        if self.usv_speed > 0.:
            target = self.station_origin + self.usv_heading*self.usv_speed*self.time
            force = -k*(p[:2] - target) - c*(v[:2] - self.usv_heading*self.usv_speed) + self.usv_heading*self.usv_thrust
        else:
            force = -k*(p[:2] - self.station_origin) - c*v[:2]
        return np.array([force[0], force[1], 0., 0., 0., -k_yaw*error - c_yaw*yaw_rate])

    def _prescribed_wrench(self, state):
        """None for the simulated hull; for a prescribed vessel the wrench that gives the prescribed acceleration
        against gravity (the state is reset to the prescribed motion before every step)."""
        if self.prescribed is None:
            return None
        accel, alpha = self.prescribed.acceleration(self.time)
        mass = float(self.usv_params["mass"])
        inertia = np.asarray(self.usv_params["inertia"], float)
        x, y, z, w = np.asarray(state.q)
        rotation = quat_to_rot((w, x, y, z))
        force = mass*(np.asarray(accel) + np.array([0., 0., P.GRAVITY]))
        return np.concatenate((force, rotation @ (inertia*np.asarray(alpha))))

    def _ground_effect_wrench(self, state, controls, env):
        gain = self.ground_gain
        if not np.any(gain > 1.):
            return np.zeros(6)
        x, y, z, w = np.asarray(state.q)
        rotation = quat_to_rot((w, x, y, z))
        effectiveness = core.propulsion_effectiveness(float(env.submergence), self.forces["uav"].curve).aerial
        body = self.allocation @ (np.clip(controls.rotor_throttle, 0., 1.)*(gain - 1.))*effectiveness
        return np.concatenate((rotation @ body[:3], rotation @ body[3:]))

    def _update_ground_gain(self):
        qu, qd = self._adr["uav"][0], self._adr["usv"][0]
        if self.data.qpos[qu+2] - self.data.qpos[qd+2] > 1.5:
            if self.ground_gain.max() != 1.:
                self.ground_gain = np.ones(4)
            return
        pd, Rd, _, _ = self.deck()
        pu, Ru, _, _ = self.body("uav")
        rotors = pu + (Ru @ self.rotor["positions"].T).T
        local = (Rd.T @ (rotors - pd).T).T
        over = (np.abs(local[:, 0]) <= self.deck_half[0]) & (np.abs(local[:, 1]) <= self.deck_half[1])
        height = np.where(over, local[:, 2], np.inf)
        ratio = self.rotor["radius"]/(4.*np.maximum(height, 1e-3))
        gain = 1./(1. - np.minimum(ratio, .9)**2)
        self.ground_gain = np.where(over & (height > 0.), np.minimum(gain, P.UAV["ground_effect_cap"]), 1.)

    # ----- stepping --------------------------------------------------------------------
    def set_rotor_targets(self, controls):
        """Normalized thrust commands in [0, 1], as PX4 sends them in HIL_ACTUATOR_CONTROLS."""
        self.rotor_target = np.sqrt(np.clip(np.asarray(controls, float), 0., 1.))

    def hover_rotors(self):
        hover = self.rotor["mass"]*P.GRAVITY/(4.*self.rotor["max_thrust"])
        self.rotor_speed[:] = math.sqrt(hover)
        self.rotor_target[:] = math.sqrt(hover)

    def tick(self):
        h = self._native_timestep_s
        tau = np.where(self.rotor_target > self.rotor_speed, P.UAV["rotor_tau_up"], P.UAV["rotor_tau_down"])
        self.rotor_speed = self.rotor_speed + (self.rotor_target - self.rotor_speed)*np.minimum(h/tau, 1.)
        self.set_command("uav", rotors=np.clip(self.rotor_speed**2, 0., 1.))
        if self.turbulence and self.wind_speed > 0.:
            alpha = h/self.gust_tau
            self.gust += -alpha*self.gust + self.gust_sigma*math.sqrt(2*alpha)*self.rng.standard_normal(3)
        height = max(float(self.data.qpos[self._adr["uav"][0]+2]), .1)
        profile = min(max(math.log(height/2e-4)/math.log(10./2e-4), 0.), 1.2)
        self.wind = self.wind_mean*profile + self.gust
        self.forces["uav"].drag.wind[:] = self.wind
        self._update_ground_gain()
        if self.prescribed is not None:
            # Vessel motion imposed from the BEM response (hauvland/bem_vessel.py), added 2026-12-12.
            position, quat, velocity, rate = self.prescribed.state(self.time)
            qadr, vadr = self._adr["usv"]
            self.data.qpos[qadr:qadr+3] = position
            self.data.qpos[qadr+3:qadr+7] = quat
            self.data.qvel[vadr:vadr+3] = velocity
            self.data.qvel[vadr+3:vadr+6] = rate
        self.step(snapshot=False)

    def contacts_now(self):
        """Feet on the deck, and whether the airframe or a propeller disc touches the vessel."""
        feet = np.zeros(4, bool)
        strike = False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = (int(contact.geom1), int(contact.geom2))
            if self.geom_deck not in pair:
                continue
            other = pair[0] if pair[1] == self.geom_deck else pair[1]
            if other in self.geom_feet:
                feet[self.geom_feet.index(other)] = True
            elif other == self.geom_frame or other in self.geom_props:
                strike = True
        return feet, strike

    def wave_eta(self, x, y):
        return float(self.pscs["usv"].wave().eta(float(x), float(y), self.time))

    def close(self):
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
