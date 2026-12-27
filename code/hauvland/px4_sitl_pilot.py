"""PX4 firmware in the loop (software-in-the-loop, lockstep) as the velocity controller.

The flight controller is the PX4 binary of the NezhaSim2 workspace. NezhaSim2's bridge sends
HIL_SENSOR and HIL_GPS at 250 Hz of simulation time and returns the motor outputs of PX4.
This module adds the OFFBOARD velocity and yaw-rate setpoints that the landing policy sends,
and the take-over sequence: PX4 arms on a support, climbs to the start point and holds it.
"""
import math
import tempfile

import numpy as np

from . import ns2  # noqa: F401  (puts the NezhaSim2 packages on the path)
from nezhasim_isaac.px4_sitl import Px4SITL, ENU_NED

VELOCITY_YAWRATE_MASK = 0b010111000111
POSITION_YAW_MASK = 0b100111111000


class VelocitySITL(Px4SITL):
    """Px4SITL with a velocity setpoint stream in place of the fixed position target."""

    def __init__(self, *args, **kwargs):
        self.messages = []
        super().__init__(*args, **kwargs)
        self.velocity_command = None       # (north, east, down, yaw rate) in NED
        self.hold_yaw_ned = math.pi/2
        self.local_position = None         # LOCAL_POSITION_NED of the estimator: (time, ned, vned)
        self.attitude = None               # ATTITUDE of the estimator: (time, roll, pitch, yaw, rates FRD)

    def _receive(self):
        # Same as the parent, plus the estimator messages that an onboard computer reads.
        while (msg := self.sim.recv_match(blocking=False)) is not None:
            if msg.get_type() == "HIL_ACTUATOR_CONTROLS":
                if msg.get_srcSystem() != self.instance + 1:
                    continue
                self.last_motor_usec = msg.time_usec
                self.armed = bool(msg.mode & 128)
                self.controls = np.clip(np.asarray(msg.controls[:self.plant.count], float), 0, 1) \
                    if self.armed else np.zeros(self.plant.count)
                self.motor_frames += 1
                if self.armed and not self.ever_armed:
                    self.ever_armed = True
                    self.arm_time = self.sim_time
        while (msg := self.offboard.recv_match(blocking=False)) is not None:
            if msg.get_srcSystem() != self.instance + 1:
                continue
            kind = msg.get_type()
            if kind == "HEARTBEAT":
                self.heartbeat_seen = True
                self.offboard_mode = ((msg.custom_mode >> 16) & 255) == 6
            elif kind == "LOCAL_POSITION_NED":
                self.local_position = (self.sim_time, np.array([msg.x, msg.y, msg.z]), np.array([msg.vx, msg.vy, msg.vz]))
            elif kind == "ATTITUDE":
                self.attitude = (self.sim_time, msg.roll, msg.pitch, msg.yaw,
                                 np.array([msg.rollspeed, msg.pitchspeed, msg.yawspeed]))
            elif kind == "STATUSTEXT":
                self.messages.append((round(self.sim_time, 2), msg.text))

    def _guidance(self, target, allow_arm):
        if self.tick_count % 10:
            return
        mav = self.offboard.mav
        system = self.instance + 1
        if not self.heartbeat_seen:
            return
        mav.heartbeat_send(6, 8, 0, 0, 4)
        if self.velocity_command is not None:
            vn, ve, vd, yaw_rate = self.velocity_command
            mav.set_position_target_local_ned_send(int(self.sim_time*1000), system, 1, 1, VELOCITY_YAWRATE_MASK,
                                                   0., 0., 0., vn, ve, vd, 0., 0., 0., 0., yaw_rate)
        else:
            ned = ENU_NED @ (np.asarray(target) - self.origin)
            mav.set_position_target_local_ned_send(int(self.sim_time*1000), system, 1, 1, POSITION_YAW_MASK,
                                                   *ned, 0, 0, 0, 0, 0, 0, self.hold_yaw_ned, 0)
        if self.tick_count % 250 == 0:
            # Estimator streams for the onboard side: LOCAL_POSITION_NED and ATTITUDE at 50 Hz.
            mav.command_long_send(system, 1, 511, 0, 32, 20000, 0, 0, 0, 0, 0)
            mav.command_long_send(system, 1, 511, 0, 30, 20000, 0, 0, 0, 0, 0)
            if allow_arm and not self.ever_armed and self.sim_time > 5:
                mav.command_long_send(system, 1, 176, 0, 1, 6, 0, 0, 0, 0, 0)
                mav.command_long_send(system, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)


def quat_wxyz(R):
    """Quaternion (w, x, y, z) of a rotation matrix."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.:
        s = 2.*math.sqrt(trace + 1.)
        return np.array([.25*s, (R[2, 1] - R[1, 2])/s, (R[0, 2] - R[2, 0])/s, (R[1, 0] - R[0, 1])/s])
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.*math.sqrt(1. + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k])/s
    q[1 + i] = .25*s
    q[1 + j] = (R[j, i] + R[i, j])/s
    q[1 + k] = (R[k, i] + R[i, k])/s
    return q


class SitlPilot:
    """Drop-in for the cascade replica: `update` returns the motor outputs of PX4 for one 4 ms tick."""

    def __init__(self, geometry, dt, instance=0, run_dir=None, seed=1):
        if abs(dt - .004) > 1e-9:
            raise ValueError("the PX4 bridge runs at 250 Hz")
        self.dt = dt
        profile = dict(mass=geometry["mass"], rotor_positions=geometry["positions"], rotor_dirs=geometry["directions"],
                       thrust_axis=[0., 0., 1.], px4=dict(max_thrust_per_rotor_n=geometry["max_thrust"],
                                                           moment_ratio_m=geometry["moment_ratio"]))
        self._tmp = None
        if run_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="hauvland_px4_")
            run_dir = self._tmp.name
        self.px4 = VelocitySITL(profile, run_dir, instance=instance, seed=seed)

    def takeover(self, world, hold, yaw, settle=6., on_tick=None):
        """Arm on a support at the hold point, then let PX4 hold it. The world keeps running."""
        px4 = self.px4
        px4.hold_yaw_ned = math.pi/2 - yaw
        q = np.array([math.cos(.5*yaw), 0., 0., math.sin(.5*yaw)])
        hover = px4.plant.mass*9.80665/(px4.plant.count*px4.plant.max_thrust)
        start = px4.sim_time
        above = np.asarray(hold, float) + np.array([0., 0., 1.])
        # On the support PX4 is asked for a point above it, so its thrust rises to the hover level.
        while not (px4.armed and px4.offboard_mode and float(px4.controls.mean()) >= hover):
            world.set_body("uav", hold, q)
            world.hover_rotors()
            px4.step(hold, q, np.zeros(3), np.zeros(3), above, allow_arm=True)
            world.tick()
            if on_tick is not None:
                on_tick()
            if px4.sim_time - start > 90.:
                raise TimeoutError("PX4 did not arm in OFFBOARD")
        px4.previous_velocity[:] = 0.
        world.set_body("uav", hold, q)
        for _ in range(int(settle/self.dt)):
            p, R, v, w = world.body("uav")
            world.set_rotor_targets(px4.step(p, quat_wxyz(R), v, R @ w, hold))
            world.tick()
            if on_tick is not None:
                on_tick()

    def update(self, p, R, v, w_body, vel_sp, yaw_rate_sp=0.):
        """Velocity setpoint (ENU) and yaw rate (about up) to motor outputs, through PX4."""
        ned = ENU_NED @ np.asarray(vel_sp)
        self.px4.velocity_command = (float(ned[0]), float(ned[1]), float(ned[2]), -float(yaw_rate_sp))
        return self.px4.step(p, quat_wxyz(R), v, R @ w_body, None)

    def estimate(self):
        """Own state from the PX4 estimator in ENU and FLU, or None before the streams start.

        The position is in the local frame of PX4, whose origin is where the estimator started.
        """
        px4 = self.px4
        if px4.local_position is None or px4.attitude is None:
            return None
        t_p, ned, vned = px4.local_position
        t_a, roll, pitch, yaw, rates = px4.attitude
        cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        R_ned_frd = np.array([[cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy],
                              [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy],
                              [-sp, sr*cp, cr*cp]])
        flip = np.diag([1., -1., -1.])
        return dict(p=ENU_NED @ ned + px4.origin, v=ENU_NED @ vned, R=ENU_NED @ R_ned_frd @ flip, w=flip @ rates,
                    age=px4.sim_time - min(t_p, t_a))

    def close(self):
        self.px4.close()
        if self._tmp is not None:
            self._tmp.cleanup()
