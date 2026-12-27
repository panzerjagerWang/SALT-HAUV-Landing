"""Replica of the PX4 multicopter velocity cascade for training.

Velocity loop with integral action, thrust vector with a tilt limit, attitude loop and a
rate loop written as a torque law. The base gains are the PX4 parameters of the board
(MPC_XY_VEL_*_ACC, MPC_Z_VEL_*_ACC, MC_ROLL_P). Three scale factors match the replica to
step responses of the board. The evaluation flights use the real firmware instead.
"""
import math

import numpy as np

from .params import GRAVITY

XY_P, XY_I, XY_D = 1.8, .4, .2
Z_P, Z_I = 4., 2.
ATT_P = 4.
YAW_P = 2.8
DERIVATIVE_TAU = 1/(2*math.pi*5.)
TILT_MAX = math.radians(45.)
RATE_MAX = math.radians(220.)
YAW_RATE_MAX = math.radians(200.)
RATE_GAIN = np.array([15., 15., 2.7])
POS_P = np.array([.95, .95, 1.])
BOARD_SCALE = dict(xy=1.0, attitude=1.2, rate=.75)   # fitted to the Pixhawk 6C board


class Px4Replica:
    def __init__(self, geometry, dt, *, xy=BOARD_SCALE["xy"], attitude=BOARD_SCALE["attitude"],
                 rate=BOARD_SCALE["rate"]):
        self.dt = float(dt)
        self.mass = float(geometry["mass"])
        self.inertia = np.asarray(geometry["inertia"], float)
        self.max_thrust = float(geometry["max_thrust"])
        r, spin, ratio = geometry["positions"], geometry["directions"], geometry["moment_ratio"]
        allocation = np.stack([np.ones(4), r[:, 1], -r[:, 0], -ratio*spin])
        self.mix = np.linalg.inv(allocation)
        self.xy, self.attitude, self.rate = float(xy), float(attitude), float(rate)
        self.z_scale = 1.
        self.reset(np.zeros(3))

    def reset(self, velocity):
        self.vel_int = np.zeros(3)
        self.accel_xy = np.zeros(2)
        self.last_v = np.asarray(velocity, float).copy()
        self.rate_sp = np.zeros(3)
        self.thrust_sp = np.array([0., 0., 1.])

    def update(self, R, v, w_body, vel_sp, yaw_rate_sp=0.):
        """Rotor thrust commands in [0, 1] for a world velocity and a yaw-rate setpoint."""
        h = self.dt
        error = vel_sp - v
        self.accel_xy += ((v[:2] - self.last_v[:2])/h - self.accel_xy)*h/(DERIVATIVE_TAU + h)
        self.last_v = v.copy()
        accel_xy = self.xy*XY_P*error[:2] + XY_I*self.vel_int[:2] - XY_D*self.accel_xy
        accel_z = float(np.clip(self.z_scale*Z_P*error[2] + Z_I*self.vel_int[2], -.8*GRAVITY, GRAVITY))
        limit = GRAVITY*math.tan(TILT_MAX)
        norm = math.hypot(accel_xy[0], accel_xy[1])
        if norm > limit:
            accel_xy = accel_xy*limit/norm
        else:
            self.vel_int[:2] += h*error[:2]
        self.vel_int[2] += h*error[2]
        np.clip(self.vel_int, -5., 5., out=self.vel_int)
        thrust_world = np.array([accel_xy[0], accel_xy[1], accel_z + GRAVITY])
        body_z = thrust_world/max(np.linalg.norm(thrust_world), 1e-3)
        collective = self.mass*max(float(thrust_world @ R[:, 2]), .5)
        z = R[:, 2]
        axis_body = R.T @ np.array([z[1]*body_z[2] - z[2]*body_z[1], z[2]*body_z[0] - z[0]*body_z[2],
                                    z[0]*body_z[1] - z[1]*body_z[0]])
        rate_sp = np.array([self.attitude*ATT_P*axis_body[0], self.attitude*ATT_P*axis_body[1], yaw_rate_sp])
        rate_sp[:2] = np.clip(rate_sp[:2], -RATE_MAX, RATE_MAX)
        rate_sp[2] = float(np.clip(rate_sp[2], -YAW_RATE_MAX, YAW_RATE_MAX))
        self.rate_sp, self.thrust_sp = rate_sp, body_z
        moment = self.inertia*RATE_GAIN*self.rate*(rate_sp - w_body)
        thrust = self.mix @ np.array([collective, moment[0], moment[1], moment[2]])
        return np.clip(thrust/self.max_thrust, 0., 1.)

    @staticmethod
    def hold(position, target, yaw, yaw_target, v_max=(3., 3., 1.5)):
        """Position and heading hold as velocity and yaw-rate setpoints (PX4 position gains)."""
        vel_sp = np.clip(POS_P*(np.asarray(target) - position), -np.asarray(v_max), np.asarray(v_max))
        error = (yaw_target - yaw + math.pi) % (2*math.pi) - math.pi
        return vel_sp, YAW_P*error
