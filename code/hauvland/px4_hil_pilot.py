"""PX4 on the Pixhawk 6C board in hardware-in-the-loop as the velocity controller.

The board runs its own firmware with SYS_HITL=1. Every 4 ms of wall-clock time this link
sends HIL_SENSOR from the simulated vehicle, every 40 ms HIL_GPS with the delay that the
estimator assumes, and it returns the latest HIL_ACTUATOR_CONTROLS. The landing policy reads
the estimator of the board (LOCAL_POSITION_NED, ATTITUDE) and sends OFFBOARD velocity
setpoints over the same port. No parameter is written.

The protocol follows the link that the other vehicle projects use on this board: the
sensor noise of the vehicle at rest (2026-11-10) and the compensation of the calibration
slot of the simulated IMU, which PX4 rewrites at every disarm.
"""
import math
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

DEVICE = "/dev/serial/by-id/usb-Auterion_PX4_FMU_v6C.x_0-if00"
ENU_NED = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
FLU_FRD = np.diag([1., -1., -1.])
G = 9.80665
LAT, LON, ALT = 47.397742, 8.545594, 488.
MAG_NED = np.array([.215, .008, .427])
SYSTEM = 1
TICK = .004
GPS_DELAY_TICKS = int(round(.11/TICK))
VELOCITY_YAWRATE_MASK = 0b010111000111
POSITION_YAW_MASK = 0b100111111000
SIMULATION_BUS = 4
INT32 = 6
# Measured on the vehicle at rest: accelerometer, gyroscope, magnetometer, barometer (1 sigma).
NOISE = dict(acc=.022, gyro=.0036, mag=.0035, baro=.017)


def gps_velocity_fields(vned):
    speed = float(np.hypot(vned[0], vned[1]))
    course = math.degrees(math.atan2(vned[1], vned[0])) % 360.
    clip = lambda value: int(np.clip(round(value), -32768, 32767))
    return (int(min(round(speed*100.), 65535)), clip(vned[0]*100.), clip(vned[1]*100.), clip(vned[2]*100.),
            int(round(course*100.)) % 36000)


def read_params(link, names, timeout=5.):
    """Read parameters with PARAM_REQUEST_READ. Returns the values that answered in time."""
    values, pending = {}, list(names)
    deadline = time.monotonic() + timeout
    while pending and time.monotonic() < deadline:
        for name in pending:
            link.mav.param_request_read_send(SYSTEM, 1, name.encode(), -1)
        until = time.monotonic() + .3
        while pending and time.monotonic() < until:
            msg = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=.05)
            if msg is None:
                continue
            name = (msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode()).rstrip("\x00")
            if name in pending:
                # PX4 sends integer parameters bytewise in the float field.
                values[name] = struct.unpack("<i", struct.pack("<f", msg.param_value))[0] \
                    if msg.param_type == INT32 else float(msg.param_value)
                pending.remove(name)
    return values


def dump_params(link, timeout=60.):
    """All parameters of the board (PARAM_REQUEST_LIST), for the before and after records of a job."""
    link.mav.param_request_list_send(SYSTEM, 1)
    values, count, deadline, last = {}, None, time.monotonic() + timeout, time.monotonic()
    while time.monotonic() < deadline:
        msg = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=.5)
        if msg is None:
            if count is not None and (len(values) >= count or time.monotonic() - last > 3.):
                break
            continue
        last = time.monotonic()
        name = (msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode()).rstrip("\x00")
        values[name] = struct.unpack("<i", struct.pack("<f", msg.param_value))[0] \
            if msg.param_type == INT32 else float(msg.param_value)
        count = msg.param_count
    return values


class HilPilot:
    """Same interface as the lockstep pilot, but in real time on the board."""

    def __init__(self, geometry, dt, device=DEVICE, baud=921600, seed=1):
        if abs(dt - TICK) > 1e-9:
            raise ValueError("the board link runs at 250 Hz")
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.device, self.baud = device, baud
        self.mass, self.max_thrust = float(geometry["mass"]), float(geometry["max_thrust"])
        self.rng = np.random.default_rng(seed)
        self.link = None
        self.late = []
        self.reset_state()

    # ----- link ------------------------------------------------------------------------
    def reset_state(self):
        self.controls = np.zeros(4)
        self.armed = self.ever_armed = self.offboard_mode = self.heartbeat_seen = False
        self.velocity_command = None
        self.hold_yaw_ned = 0.
        self.tick_count = self.motor_frames = 0
        self.previous_velocity = np.zeros(3)
        self.origin = None
        self.messages = []
        self.start = time.monotonic()
        self.next_tick = None
        self.gps_history = deque(maxlen=GPS_DELAY_TICKS + 1)
        self.local_position = self.attitude = None
        self.load = []
        if not hasattr(self, "acc_offset"):
            self.acc_offset, self.acc_scale, self.gyro_offset = np.zeros(3), np.ones(3), np.zeros(3)
            self.sim_calibration = {}

    @property
    def sim_time(self):
        return time.monotonic() - self.start

    def open(self, timeout=60.):
        deadline = time.monotonic() + timeout
        while not Path(self.device).exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.device} did not appear")
            time.sleep(.2)
        while True:
            try:
                self.link = self.mavutil.mavlink_connection(self.device, baud=self.baud, source_system=255,
                                                            source_component=51)
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.5)

    def close(self):
        if self.link is not None:
            try:
                self.disarm()
            finally:
                self.link.close()
                self.link = None

    def disarm(self):
        for _ in range(3):
            self.link.mav.command_long_send(SYSTEM, 1, self.mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                            0, 21196, 0, 0, 0, 0, 0)
            time.sleep(.1)

    def reboot(self):
        """Reboot the board so that its estimator starts from rest, then read the simulated IMU calibration."""
        if self.link is None:
            self.open()
        self.disarm()
        for _ in range(3):
            self.link.mav.command_long_send(SYSTEM, 1, self.mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, 0,
                                            1, 0, 0, 0, 0, 0, 0)
            time.sleep(.1)
        self.link.close()
        self.link = None
        deadline = time.monotonic() + 15.
        while Path(self.device).exists() and time.monotonic() < deadline:
            time.sleep(.1)
        if Path(self.device).exists():
            raise RuntimeError("the board did not reboot")
        time.sleep(1.)
        self.open()
        self.reset_state()
        self.read_sim_calibration()

    def read_sim_calibration(self):
        """PX4 corrects a raw sample as scale*(raw-offset). The offsets drift from flight to flight on the shared board."""
        self.acc_offset, self.acc_scale, self.gyro_offset = np.zeros(3), np.ones(3), np.zeros(3)
        self.sim_calibration = {}
        ids = read_params(self.link, [f"CAL_{kind}{i}_ID" for kind in ("ACC", "GYRO") for i in range(3)])
        for kind in ("ACC", "GYRO"):
            slot = next((i for i in range(3) if int(ids.get(f"CAL_{kind}{i}_ID", 0)) & 7 == SIMULATION_BUS), None)
            if slot is None:
                continue
            names = [f"CAL_{kind}{slot}_{a}OFF" for a in "XYZ"] + \
                ([f"CAL_ACC{slot}_{a}SCALE" for a in "XYZ"] if kind == "ACC" else [])
            values = read_params(self.link, names)
            if len(values) < len(names):
                raise RuntimeError(f"calibration of the simulated {kind} did not answer")
            self.sim_calibration.update({k: round(x, 5) for k, x in values.items()})
            offset = np.array([values[f"CAL_{kind}{slot}_{a}OFF"] for a in "XYZ"])
            if kind == "ACC":
                self.acc_offset, self.acc_scale = offset, np.array([values[f"CAL_ACC{slot}_{a}SCALE"] for a in "XYZ"])
            else:
                self.gyro_offset = offset

    def _receive(self):
        while True:
            try:
                msg = self.link.recv_match(blocking=False)
            except Exception:
                msg = None
            if msg is None:
                break
            kind = msg.get_type()
            if kind == "BAD_DATA" or msg.get_srcSystem() != SYSTEM:
                continue
            if kind == "HIL_ACTUATOR_CONTROLS":
                self.armed = bool(msg.mode & 128)
                self.controls = np.clip(np.asarray(msg.controls[:4], float), 0, 1) if self.armed else np.zeros(4)
                self.motor_frames += 1
                self.ever_armed = self.ever_armed or self.armed
            elif kind == "HEARTBEAT" and msg.get_srcComponent() == 1:
                self.heartbeat_seen = True
                self.offboard_mode = ((msg.custom_mode >> 16) & 255) == 6
            elif kind == "LOCAL_POSITION_NED":
                self.local_position = (self.sim_time, np.array([msg.x, msg.y, msg.z]), np.array([msg.vx, msg.vy, msg.vz]))
            elif kind == "ATTITUDE":
                self.attitude = (self.sim_time, msg.roll, msg.pitch, msg.yaw,
                                 np.array([msg.rollspeed, msg.pitchspeed, msg.yawspeed]))
            elif kind == "STATUSTEXT":
                self.messages.append([round(self.sim_time, 2), msg.text])
            elif kind == "SYS_STATUS":
                self.load.append(msg.load/10.)

    def _guidance(self, target, allow_arm):
        if self.tick_count % 10:
            return
        mav = self.link.mav
        mav.heartbeat_send(6, 8, 0, 0, 4)
        if not self.heartbeat_seen:
            return
        if self.velocity_command is not None:
            vn, ve, vd, yaw_rate = self.velocity_command
            mav.set_position_target_local_ned_send(int(self.sim_time*1000), SYSTEM, 1, 1, VELOCITY_YAWRATE_MASK,
                                                   0., 0., 0., vn, ve, vd, 0., 0., 0., 0., yaw_rate)
        elif target is not None:
            ned = ENU_NED @ (np.asarray(target) - self.origin)
            mav.set_position_target_local_ned_send(int(self.sim_time*1000), SYSTEM, 1, 1, POSITION_YAW_MASK,
                                                   *ned, 0, 0, 0, 0, 0, 0, self.hold_yaw_ned, 0)
        if self.tick_count % 250 == 0:
            mav.command_long_send(SYSTEM, 1, 511, 0, 93, 4000, 0, 0, 0, 0, 0)      # HIL_ACTUATOR_CONTROLS at 250 Hz
            mav.command_long_send(SYSTEM, 1, 511, 0, 32, 20000, 0, 0, 0, 0, 0)     # LOCAL_POSITION_NED at 50 Hz
            mav.command_long_send(SYSTEM, 1, 511, 0, 30, 20000, 0, 0, 0, 0, 0)     # ATTITUDE at 50 Hz
            if allow_arm and not self.ever_armed and self.sim_time > 8.:
                mav.command_long_send(SYSTEM, 1, 176, 0, 1, 6, 0, 0, 0, 0, 0)
                mav.command_long_send(SYSTEM, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)

    def pace(self):
        """Wait for the next 4 ms slot of wall-clock time. A late slot is not made up by a burst."""
        now = time.monotonic()
        if self.next_tick is None or now - self.next_tick > .02:
            self.next_tick = now
        self.late.append(max(0., now - self.next_tick))
        time.sleep(max(0., self.next_tick - now))
        self.next_tick += TICK

    def step(self, position, R, velocity, w_body, target=None, allow_arm=False):
        """One paced sensor exchange with ENU and FLU inputs. Returns the latest motor outputs of the board."""
        self.pace()
        self._receive()
        pos, vel = np.asarray(position, float), np.asarray(velocity, float)
        if self.origin is None:
            self.origin = pos.copy()
        self.gps_history.append((pos.copy(), vel.copy()))
        late_pos, late_vel = self.gps_history[0]
        ned, vned = ENU_NED @ (late_pos - self.origin), ENU_NED @ late_vel
        acceleration = (vel - self.previous_velocity)/TICK
        self.previous_velocity = vel.copy()
        specific = FLU_FRD @ R.T @ (acceleration + np.array([0., 0., G]))
        gyro = FLU_FRD @ np.asarray(w_body)
        mag = FLU_FRD @ R.T @ ENU_NED @ MAG_NED
        tu = int(self.sim_time*1e6)
        altitude = ALT + float(pos[2] - self.origin[2])
        mav, rng = self.link.mav, self.rng
        raw_acc = (specific + rng.normal(0., NOISE["acc"], 3))/self.acc_scale + self.acc_offset
        raw_gyro = gyro + rng.normal(0., NOISE["gyro"], 3) + self.gyro_offset
        mav.hil_sensor_send(tu, *raw_acc, *raw_gyro, *(mag + rng.normal(0., NOISE["mag"], 3)),
                            1013.25*(1 - 2.25577e-5*altitude)**5.25588 + rng.normal(0., NOISE["baro"]), 0., altitude,
                            15., 0x1fff, 0)
        if self.tick_count % 10 == 0:
            late_altitude = ALT + float(late_pos[2] - self.origin[2])
            mav.hil_gps_send(tu, 3, int((LAT + ned[0]/111320)*1e7),
                             int((LON + ned[1]/(111320*math.cos(math.radians(LAT))))*1e7),
                             int(late_altitude*1000), 30, 40, *gps_velocity_fields(vned), 12)
        self._guidance(target, allow_arm)
        self.tick_count += 1
        return self.controls.copy()

    # ----- pilot interface -------------------------------------------------------------
    def takeover(self, world, hold, yaw, settle=8., on_tick=None):
        """Reboot, arm on a support at the hold point, then let PX4 hold it while the world keeps running."""
        self.reboot()
        self.late = []
        self.hold_yaw_ned = math.pi/2 - yaw
        q = np.array([math.cos(.5*yaw), 0., 0., math.sin(.5*yaw)])
        R0 = np.array([[math.cos(yaw), -math.sin(yaw), 0.], [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
        hover = self.mass*G/(4.*self.max_thrust)
        above = np.asarray(hold, float) + np.array([0., 0., 1.])
        start = self.sim_time
        while not (self.armed and self.offboard_mode and float(self.controls.mean()) >= hover):
            world.set_body("uav", hold, q)
            world.hover_rotors()
            self.step(hold, R0, np.zeros(3), np.zeros(3), above, allow_arm=True)
            world.tick()
            if self.sim_time - start > 90.:
                raise TimeoutError("PX4 did not arm in OFFBOARD: " + str(self.messages[-5:]))
        self.previous_velocity[:] = 0.
        world.set_body("uav", hold, q)
        worst_tilt = 0.
        for _ in range(int(settle/TICK)):
            p, R, v, w = world.body("uav")
            world.set_rotor_targets(self.step(p, R, v, w, hold))
            world.tick()
            worst_tilt = max(worst_tilt, math.degrees(math.acos(min(1., max(-1., R[2, 2])))))
        # The flight counts only if PX4 holds the start point with a sound estimate.
        p, R, v, w = world.body("uav")
        estimate = self.estimate()
        if estimate is None:
            raise RuntimeError("takeover failed: no estimator stream")
        yaw_true = math.atan2(R[1, 0], R[0, 0])
        yaw_est = math.atan2(estimate["R"][1, 0], estimate["R"][0, 0])
        self.takeover_check = dict(
            hold_error=float(np.linalg.norm(p - np.asarray(hold))), worst_tilt_deg=float(worst_tilt),
            yaw_error_deg=float(math.degrees((yaw_est - yaw_true + math.pi) % (2*math.pi) - math.pi)),
            position_error=float(np.linalg.norm(estimate["p"] - p)), velocity_error=float(np.linalg.norm(estimate["v"] - v)))
        c = self.takeover_check
        if c["hold_error"] > .6 or c["worst_tilt_deg"] > 30. or abs(c["yaw_error_deg"]) > 15.:
            raise RuntimeError(f"takeover failed: {c}")

    def update(self, p, R, v, w_body, vel_sp, yaw_rate_sp=0.):
        ned = ENU_NED @ np.asarray(vel_sp)
        self.velocity_command = (float(ned[0]), float(ned[1]), float(ned[2]), -float(yaw_rate_sp))
        controls = self.step(p, R, v, w_body, None)
        if self.ever_armed and not self.armed:
            raise RuntimeError("PX4 disarmed during flight")
        return controls

    def idle(self, p, R, v, w_body):
        """Keep the sensor stream alive after the motors are cut."""
        self.step(p, R, v, w_body, None)

    def estimate(self):
        """Own state from the estimator of the board in ENU and FLU, in the simulation frame."""
        if self.local_position is None or self.attitude is None:
            return None
        t_p, ned, vned = self.local_position
        t_a, roll, pitch, yaw, rates = self.attitude
        cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        R_ned_frd = np.array([[cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy],
                              [cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy],
                              [-sp, sr*cp, cr*cp]])
        return dict(p=ENU_NED @ ned + self.origin, v=ENU_NED @ vned, R=ENU_NED @ R_ned_frd @ FLU_FRD, w=FLU_FRD @ rates,
                    age=self.sim_time - min(t_p, t_a))

    def timing(self):
        late = np.asarray(self.late) if self.late else np.zeros(1)
        return dict(ticks=len(late), late_p50_ms=float(np.percentile(late, 50)*1e3),
                    late_p99_ms=float(np.percentile(late, 99)*1e3), late_max_ms=float(late.max()*1e3),
                    board_load=float(np.mean(self.load)) if self.load else None)
