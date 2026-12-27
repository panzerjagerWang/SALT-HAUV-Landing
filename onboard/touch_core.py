"""The TOUCH landing controller without the simulator and without PyTorch (NumPy only).

It repeats, step for step, what the simulation code of the paper does between the estimates and the
velocity setpoint:

  hauvland/perception.py  DeckObserver   -> DeckTracker   deck position and deck normal filters
  hauvland/baselines.py   ARPredictor    -> ARPredictor   autoregressive forecast of the deck velocity
  hauvland/env.py         _measure, _observation, base_velocity, guard_velocity, step
                                          -> own_state, TouchCore.measure, TouchCore.observation, TouchCore.step
  hauvland/window.py      WindowController -> the decision part of TouchCore.step

tests/closed_loop_equivalence.py flies the simulator with the original classes and feeds these classes
the same inputs at every step. `Guard` holds the rules that exist only on the vehicle.

Frames: world east-north-up, body forward-left-up. The heading frame is the world frame turned by the
yaw of the vehicle. One control step is 0.04 s (25 Hz), one decision every 5 control steps (5 Hz).
"""
import json
import math

import numpy as np

from numpy_critic import NumpyCritic, WINDOW


def load_config(path):
    with open(path) as handle:
        return json.load(handle)


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def descent_rate(clearance, slow, fast, flare_height=.15, flare_gain=1.5):
    """Sink rate against the clearance: fast high above the deck, flared to the slow rate near contact."""
    return float(min(max(slow + flare_gain*(clearance - flare_height), slow), max(fast, slow)))


class ARPredictor:
    """Autoregressive forecast of each deck signal, refitted from the recent history.

    The history is decimated by two (12.5 Hz). A ridge-regularized least-squares fit of order
    `order` is renewed every `refit` control steps and iterated to the requested horizon.
    """

    def __init__(self, signals, order=14, history=250, refit=10, ridge=1e-3):
        self.signals, self.order, self.history, self.refit, self.ridge = signals, order, history, refit, ridge
        self.reset()

    def reset(self):
        self.buffer = []
        self.coefficients = None
        self.mean = np.zeros(self.signals)
        self.count = 0

    def push(self, value):
        self.buffer.append(np.asarray(value, float))
        if len(self.buffer) > self.history:
            self.buffer.pop(0)
        self.count += 1
        if self.count % self.refit == 0 and len(self.buffer) >= 6*self.order:
            self._fit()

    def _fit(self):
        data = np.asarray(self.buffer)[::-1][::2][::-1]          # decimate, keeping the newest sample
        self.mean = data.mean(0)
        data = data - self.mean
        p = self.order
        coefficients = []
        for k in range(self.signals):
            x = data[:, k]
            A = np.stack([x[p-1-j:len(x)-1-j] for j in range(p)], 1)
            b = x[p:]
            coefficients.append(np.linalg.solve(A.T @ A + self.ridge*len(b)*np.eye(p)*max(x.var(), 1e-9), A.T @ b))
        self.coefficients = np.asarray(coefficients)

    def predict(self, steps):
        """Forecast at each of the given control steps ahead (ascending). Falls back to persistence."""
        steps = np.atleast_1d(steps)
        now = self.buffer[-1] if self.buffer else np.zeros(self.signals)
        if self.coefficients is None:
            return np.repeat(now[None], len(steps), 0)
        data = np.asarray(self.buffer)[::-1][::2][::-1] - self.mean
        p = self.order
        window = data[-p:][::-1].copy()                         # newest first, (p, signals)
        horizon = int(math.ceil(steps.max()/2.))
        path = [data[-1]]
        for _ in range(horizon):
            nxt = np.einsum("kp,pk->k", self.coefficients, window)
            window = np.concatenate([nxt[None], window[:-1]])
            path.append(nxt)
        path = np.asarray(path) + self.mean
        index = steps/2.
        lo = np.floor(index).astype(int)
        frac = (index - lo)[:, None]
        hi = np.minimum(lo + 1, len(path) - 1)
        return (1. - frac)*path[lo] + frac*path[hi]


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


class DeckTracker:
    """Deck position and deck normal in the local frame of the autopilot, from the camera poses.

    A pose of the pad in the body frame is moved into the local frame with the vehicle pose at the time
    the frame was taken (`to_local`). It reaches the filters some time later (`advance`). The estimate is
    carried forward over that delay (`estimate`). A deck state older than `max_age` is not valid.
    """

    def __init__(self, dt, observer):
        self.dt, self.c = float(dt), observer
        self.position = AxisFilter(3, dt, observer["accel_sigma"])
        self.normal = AxisFilter(2, dt, observer["tilt_accel_sigma"])
        self.reset()

    def reset(self):
        self.position.reset()
        self.normal.reset()
        self.age = 9.
        self.lag = self.c["latency_steps"]*self.dt

    def sigmas(self, distance):
        c = self.c
        sigma_lateral = c["position_floor"] + c["bearing_sigma"]*distance
        sigma_depth = c["position_floor"] + c["depth_coeff"]*distance**2
        sigma_rotation = c["rotation_floor"] + c["rotation_coeff"]*distance
        if distance > c["single_tag_range"]:
            sigma_rotation = c["single_tag_rotation"]
        return sigma_lateral, sigma_depth, sigma_rotation

    def to_local(self, position_body, normal_body, p_est, R_est):
        """Pad centre and deck normal seen in the body frame, with the vehicle pose of the same instant."""
        position_body = np.asarray(position_body, float)
        sigma_lateral, sigma_depth, sigma_rotation = self.sigmas(float(np.linalg.norm(position_body)))
        normal = R_est @ np.asarray(normal_body, float)
        sigma = math.sqrt((2.*sigma_lateral**2 + sigma_depth**2)/3.)
        return (p_est + R_est @ position_body, normal[:2]/max(normal[2], .2), sigma, sigma_rotation)

    def advance(self, delivered=None, lag=None):
        """One control step. `delivered` is the output of `to_local` that arrives in this step, or None.
        `lag` is the time since that frame was taken (default: the latency of the simulation)."""
        if self.position.ready:
            self.position.predict()
            self.normal.predict()
        if delivered is None:
            self.age += self.dt
        else:
            self.position.update(delivered[0], delivered[2])
            self.normal.update(delivered[1], delivered[3])
            self.lag = self.c["latency_steps"]*self.dt if lag is None else float(lag)
            self.age = self.lag

    def estimate(self, p_est, Rh):
        """Deck state now, relative to the vehicle, in the heading frame given by Rh."""
        lag = self.lag
        valid = self.position.ready and self.age <= self.c["max_age"]
        deck = self.position.x + self.position.v*lag
        slope = self.normal.x + self.normal.v*lag
        normal = np.array([slope[0], slope[1], 1.])
        normal /= math.sqrt(normal @ normal)
        rate = cross(normal, np.array([self.normal.v[0], self.normal.v[1], 0.]))
        return dict(position=Rh.T @ (deck - p_est), deck_velocity=Rh.T @ self.position.v,
                    normal=Rh.T @ normal, rate=Rh.T @ rate, valid=bool(valid), age=float(min(self.age, 2.)))


def own_state(R_est, v_est, w_est):
    """Own velocity (heading frame), gravity direction and body rates from the autopilot estimate."""
    Rh = rot_z(math.atan2(R_est[1, 0], R_est[0, 0]))
    return dict(velocity=Rh.T @ v_est, gravity=(Rh.T @ R_est)[2, :2].copy(), rate=np.asarray(w_est, float), Rh=Rh)


class TouchCore:
    """Observation, forecast, tracking prior and the wait, commit or wave-off decision.

    Per control step: `measure(est, own)` with the deck estimate of `DeckTracker.estimate` and the own
    state of `own_state`, then `step()`, which returns the velocity setpoint.
    """
    WAIT, COMMIT = 0, 1

    def __init__(self, critic, config):
        self.critic = critic
        self.k, self.p, self.f = config["controller"], config["prior"], config["forecast"]
        self.dt = config["timing"]["physics_dt"]*config["timing"]["substeps"]
        self.repeat = int(self.k["repeat"])
        self.reset()

    def reset(self):
        """Start of an episode of the simulation: empty forecast history and a new landing."""
        f = self.f
        self.predictor = ARPredictor(3, order=f["order"], history=f["history"], refit=f["refit"], ridge=f["ridge"])
        self.deck_lead = None
        self.est = self.own = None
        self.engage()

    def engage(self):
        """Start of a landing. The forecast keeps the history it has from `measure` calls made so far."""
        self.prev_action = np.zeros(3)          # the method has no learned residual, so this entry stays zero
        self.prev_mode, self.mode_age = 0, 0
        self.history = []
        self.count, self.mode = 0, 0
        self.q, self.threshold, self.wave_offs = 0., float(self.k["commit_threshold"]), 0

    # ----- estimates of this step -------------------------------------------------------
    def measure(self, est, own):
        est = dict(est)
        est["velocity"] = est["deck_velocity"] - own["velocity"]
        if est["valid"]:
            # The forecast runs in the world frame of the estimator, so a heading change does not disturb it.
            self.predictor.push(own["Rh"] @ est["deck_velocity"])
            lead = self.predictor.predict(np.array([self.p["base_lead"]/self.dt]))[0]
            self.deck_lead = own["Rh"].T @ lead
        else:
            self.deck_lead = None
        self.est, self.own = est, own

    def observation(self):
        e, o, hold = self.est, self.own, self.p["hold_steps"]
        obs = np.concatenate((
            e["position"]/2., e["velocity"], e["normal"][:2]*5., e["rate"],
            [1. if e["valid"] else 0., e["age"]],
            o["velocity"], o["gravity"]*5., o["rate"], self.prev_action,
            (self.deck_lead - e["deck_velocity"]) if self.deck_lead is not None else np.zeros(3),
            [float(self.prev_mode), min(self.mode_age, hold)/hold])).astype(np.float32)
        return np.clip(obs, -10., 10.)

    # ----- tracking prior ---------------------------------------------------------------
    def clearance(self):
        """Estimated height of the feet above the pad centre."""
        return -self.est["position"][2] - self.k["foot_drop"]

    def guard_velocity(self):
        """Vertical velocity that holds the guard clearance over the heaving deck (WAIT)."""
        p, e = self.p, self.est
        if not e["valid"]:
            return p["invalid_climb"]
        height = -e["position"][2] - p["foot_drop"]
        deck_vz = e["deck_velocity"][2] if self.deck_lead is None else self.deck_lead[2]
        return float(np.clip(deck_vz + p["guard_gain"]*(p["guard_clearance"] - height), -p["v_down"], p["v_up"]))

    def base_velocity(self):
        """Deck-tracking prior: follow the deck velocity, close the position error, sink at a fixed rate."""
        p, e = self.p, self.est
        if not e["valid"]:
            return np.array([0., 0., p["invalid_climb"]])
        deck = e["deck_velocity"] if self.deck_lead is None else self.deck_lead
        vertical = deck[2] - descent_rate(-e["position"][2] - p["foot_drop"], p["base_descent"], p["base_fast"],
                                          p["flare_height"], p["flare_gain"])
        return np.array([deck[0] + p["base_kp"]*e["position"][0], deck[1] + p["base_kp"]*e["position"][1], vertical])

    # ----- one control step -------------------------------------------------------------
    def step(self):
        k, p, est = self.k, self.p, self.est
        obs = self.observation()
        decided = self.count % self.repeat == 0
        self.count += 1
        elapsed = self.count*self.dt
        if decided:
            self.history.append(obs)
            if len(self.history) > WINDOW:
                self.history.pop(0)
            last = len(self.history) - 1
            window = np.stack([self.history[max(last - j, 0)] for j in range(WINDOW - 1, -1, -1)])
            self.q = self.critic.q(window)
            if self.mode == 0:
                aligned = est["valid"] and np.hypot(est["position"][0], est["position"][1]) < k["align"]
                # After `patience` the commit threshold falls linearly and reaches zero at `relax_end`.
                self.threshold = k["commit_threshold"]*float(
                    np.clip((k["relax_end"] - elapsed)/(k["relax_end"] - k["patience"]), 0., 1.))
                if aligned and self.q >= self.threshold:
                    self.mode = 1
            elif k["wave_off_threshold"] > 0. and est["valid"] and -est["position"][2] - k["foot_drop"] > k["wave_off_floor"] \
                    and self.q < k["wave_off_threshold"] and elapsed < k["wave_off_time_limit"]:
                self.mode = 0
                self.wave_offs += 1
        mode = self.mode
        command = self.base_velocity()
        command[:2] = np.clip(command[:2], -p["v_xy"], p["v_xy"])
        command[2] = float(np.clip(command[2], -p["v_down"], p["v_up"]))
        if mode == 0:
            command[2] = self.guard_velocity()
        setpoint = self.own["Rh"] @ command
        if mode != self.prev_mode:
            self.mode_age = 0
        self.mode_age += 1
        self.prev_mode = mode
        return dict(obs=obs, decided=decided, q=self.q, threshold=self.threshold, mode=mode, elapsed=elapsed,
                    command=command, setpoint=setpoint, valid=bool(est["valid"]),
                    clearance=float(self.clearance()))


class Guard:
    """Rules of the vehicle program that the simulation does not have. They only ever replace the
    setpoint of `TouchCore` by a slower one.

    ceiling    With no valid deck estimate the controller climbs at 0.3 m/s, as in the simulation. On the
               vehicle this climb stops at the altitude at which the pilot handed over (zero velocity there).
    touchdown  The simulation stops the rotors 20 ms after the first foot touches the deck. The vehicle has
               no contact sensor and this program never disarms. If the deck estimate is lost during a
               descent below the wave-off floor, where the method no longer aborts, the program takes this
               as the touchdown and keeps a slow descent command with zero horizontal velocity until the
               pilot leaves OFFBOARD, so the vehicle does not lift off again.
    """
    NONE, CEILING, TOUCHDOWN = 0, 1, 2

    def __init__(self, config):
        self.floor = config["controller"]["wave_off_floor"]
        self.descent = config["prior"]["base_descent"]
        self.reset(0.)

    def reset(self, altitude):
        self.entry_altitude = float(altitude)
        self.landed = False
        self.last_clearance = None

    def apply(self, out, altitude):
        """out: result of TouchCore.step. Returns (world velocity setpoint, rule that acted)."""
        if out["valid"]:
            self.last_clearance = out["clearance"]
        elif out["mode"] == TouchCore.COMMIT and self.last_clearance is not None and self.last_clearance < self.floor:
            self.landed = True
        if self.landed:
            return np.array([0., 0., -self.descent]), self.TOUCHDOWN
        if not out["valid"] and altitude >= self.entry_altitude:
            return np.zeros(3), self.CEILING
        return out["setpoint"], self.NONE


def load_controller(model_dir):
    """Critic, configuration, tracker and core from the model folder of the package."""
    config = load_config(f"{model_dir}/controller_config.json")
    critic = NumpyCritic(f"{model_dir}/critic.npz")
    dt = config["timing"]["physics_dt"]*config["timing"]["substeps"]
    return config, critic, DeckTracker(dt, config["observer"]), TouchCore(critic, config)
