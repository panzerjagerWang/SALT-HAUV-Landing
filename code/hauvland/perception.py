"""Deck state seen by the vehicle: a fiducial pose from the camera plus the autopilot estimate.

The camera gives the pose of the deck pad in the body frame at the decision rate, with an
acquisition delay. Each pose is moved into the local frame of the autopilot with the vehicle
pose at acquisition time. A constant-velocity Kalman filter per axis then gives the deck
position and velocity, and a second one gives the deck normal and its rate. A deck state
older than `max_age` is treated as unavailable.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraModel:
    """Pose error of the tag bundle against range.

    The defaults are fitted to the rendered fisheye pipeline with a calibrated camera
    (`scripts/fit_camera.py`, 5062 frames of 42 approach flights, `runs/camera_fit/calibrated`).
    """
    bearing_sigma: float = .0015      # rad
    depth_coeff: float = .006         # m per m^2 of range
    position_floor: float = .002      # m
    rotation_coeff: float = .006      # rad per m of range
    rotation_floor: float = .002      # rad
    single_tag_range: float = 1.6     # m, beyond it only the central tag is decoded
    single_tag_rotation: float = .12  # rad, deck attitude noise from one tag
    scale_sigma: float = .007         # per-episode range scale error of the camera model
    bias_sigma: float = .012          # rad, per-episode bearing and attitude bias of the camera model
    max_range: float = 5.
    dropout: float = .005
    dropout_far: float = .2           # beyond 1.5 m
    latency_steps: int = 2
    max_age: float = .5
    accel_sigma: float = 2.5          # m/s^2, deck acceleration assumed by the position filter
    tilt_accel_sigma: float = 3.      # rad/s^2, assumed by the normal filter


def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def small_rotation(vector):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = math.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2)
    if angle < 1e-9:
        return np.eye(3)
    k = vector/angle
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + math.sin(angle)*K + (1. - math.cos(angle))*(K @ K)


class AxisFilter:
    """Constant-velocity Kalman filter with one covariance shared by all axes."""

    def __init__(self, axes, dt, process_sigma):
        self.dt, self.q = float(dt), float(process_sigma)**2
        self.axes = axes
        self.reset()

    def reset(self):
        self.x = np.zeros(self.axes)
        self.v = np.zeros(self.axes)
        self.P = np.array([[1e4, 0.], [0., 1e2]])
        self.ready = False

    def predict(self):
        T, P = self.dt, self.P
        self.x = self.x + T*self.v
        p00 = P[0, 0] + T*(P[1, 0] + P[0, 1]) + T*T*P[1, 1] + self.q*T**4/4.
        p01 = P[0, 1] + T*P[1, 1] + self.q*T**3/2.
        p11 = P[1, 1] + self.q*T*T
        self.P = np.array([[p00, p01], [p01, p11]])

    def update(self, z, sigma):
        if not self.ready:
            self.x, self.v = np.array(z, float), np.zeros(self.axes)
            self.P = np.array([[sigma*sigma, 0.], [0., 1.]])
            self.ready = True
            return
        P = self.P
        s = P[0, 0] + sigma*sigma
        k0, k1 = P[0, 0]/s, P[1, 0]/s
        innovation = z - self.x
        self.x = self.x + k0*innovation
        self.v = self.v + k1*innovation
        self.P = np.array([[(1. - k0)*P[0, 0], (1. - k0)*P[0, 1]],
                           [P[1, 0] - k1*P[0, 0], P[1, 1] - k1*P[0, 1]]])


class DeckObserver:
    def __init__(self, rng, dt, camera=None):
        self.rng, self.dt = rng, float(dt)
        self.camera = CameraModel() if camera is None else camera
        self.position = AxisFilter(3, dt, self.camera.accel_sigma)
        self.normal = AxisFilter(2, dt, self.camera.tilt_accel_sigma)
        self.reset()

    def reset(self):
        self.scale = 1. + self.camera.scale_sigma*float(np.clip(self.rng.standard_normal(), -2., 2.))
        self.bias = small_rotation(self.camera.bias_sigma*np.clip(self.rng.standard_normal(3), -2., 2.))
        self.queue = []
        self.position.reset()
        self.normal.reset()
        self.age = 9.

    def sigmas(self, distance):
        c = self.camera
        sigma_lateral = c.position_floor + c.bearing_sigma*distance
        sigma_depth = c.position_floor + c.depth_coeff*distance**2
        sigma_rotation = c.rotation_floor + c.rotation_coeff*distance
        if distance > c.single_tag_range:
            sigma_rotation = c.single_tag_rotation
        return sigma_lateral, sigma_depth, sigma_rotation

    def measure(self, r_body, R_rel, visible, truth=None):
        """Camera measurement of the pad: position and deck normal in the body frame, or None."""
        c, rng = self.camera, self.rng
        distance = math.sqrt(r_body[0]**2 + r_body[1]**2 + r_body[2]**2)
        if not visible or distance >= c.max_range or rng.random() <= (c.dropout if distance < 1.5 else c.dropout_far):
            return None
        direction = r_body/max(distance, 1e-6)
        sigma_lateral, sigma_depth, sigma_rotation = self.sigmas(distance)
        lateral = rng.standard_normal(3)*sigma_lateral
        lateral -= direction*(lateral @ direction)
        position = self.bias @ (self.scale*r_body) + lateral + direction*(rng.standard_normal()*sigma_depth)
        rotation = small_rotation(rng.standard_normal(3)*sigma_rotation) @ self.bias @ R_rel
        return position, rotation[:, 2]

    def update(self, r_body, R_rel, p_est, R_est, visible=True, truth=None):
        """Advance one decision step.

        r_body: pad centre minus vehicle in the body frame (truth).
        R_rel: deck rotation in the body frame (truth).
        p_est, R_est: vehicle position and attitude from the autopilot at acquisition time.
        truth: world poses of the vehicle and the deck, used by the image-based observer.
        """
        c = self.camera
        measurement = None
        measured = self.measure(r_body, R_rel, visible, truth)
        if measured is not None:
            position, normal_body = measured
            sigma_lateral, sigma_depth, sigma_rotation = self.sigmas(float(np.linalg.norm(position)))
            normal = R_est @ normal_body
            sigma = math.sqrt((2.*sigma_lateral**2 + sigma_depth**2)/3.)
            measurement = (p_est + R_est @ position, normal[:2]/max(normal[2], .2), sigma, sigma_rotation)
        self.queue.append(measurement)
        delivered = self.queue.pop(0) if len(self.queue) > c.latency_steps else None
        if self.position.ready:
            self.position.predict()
            self.normal.predict()
        if delivered is None:
            self.age += self.dt
        else:
            self.position.update(delivered[0], delivered[2])
            self.normal.update(delivered[1], delivered[3])
            self.age = c.latency_steps*self.dt

    def estimate(self, p_est, Rh):
        """Deck state now, relative to the vehicle, in the heading frame given by Rh."""
        c = self.camera
        lag = c.latency_steps*self.dt
        valid = self.position.ready and self.age <= c.max_age
        deck = self.position.x + self.position.v*lag
        slope = self.normal.x + self.normal.v*lag
        normal = np.array([slope[0], slope[1], 1.])
        normal /= math.sqrt(normal @ normal)
        rate = cross(normal, np.array([self.normal.v[0], self.normal.v[1], 0.]))
        return dict(position=Rh.T @ (deck - p_est), deck_velocity=Rh.T @ self.position.v,
                    normal=Rh.T @ normal, rate=Rh.T @ rate, valid=bool(valid), age=float(min(self.age, 2.)))


class VisionObserver(DeckObserver):
    """Same filters, but the measurement is the tag pose found in a rendered fisheye frame."""

    def __init__(self, rng, dt, camera=None, condition="calibrated"):
        from . import vision
        self.vision, self.condition = vision, condition
        self.estimator = vision.TagPoseEstimator(vision.Fisheye())
        super().__init__(rng, dt, camera)

    def reset(self):
        super().reset()
        true_camera = self.vision.Fisheye().perturbed(self.rng, self.condition)
        self.renderer = self.vision.DeckRenderer(true_camera, seed=int(self.rng.integers(2**31)))
        self.estimator.last = None
        self.frames = self.detections = 0
        self.last_frame = None

    def measure(self, r_body, R_rel, visible, truth=None):
        v = self.vision
        R, p = v.camera_pose_in_deck(truth["pu"], truth["Ru"], truth["pd"], truth["Rd"])
        self.last_frame = frame = self.renderer.render(R, p)
        self.frames += 1
        result = self.estimator.estimate(frame)
        if result is None:
            return None
        self.detections += 1
        position = v.R_BODY_CAMERA @ result["t"] + v.CAMERA_POSITION
        normal = v.R_BODY_CAMERA @ result["R"][:, 2]
        return position, normal
