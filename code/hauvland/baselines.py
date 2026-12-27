"""Rule-based landing controllers that read the same estimates as the learned policy."""
import math

import numpy as np

FOOT_DROP = .14


def descent_rate(clearance, slow, fast, flare_height=.15, flare_gain=1.5):
    """Sink rate against the clearance: fast high above the deck, flared to the slow rate near contact."""
    return float(min(max(slow + flare_gain*(clearance - flare_height), slow), max(fast, slow)))


def descent_time(clearance, slow, fast, steps=12):
    """Time to sink through a clearance with that profile."""
    if clearance <= 0.:
        return 0.
    dh = clearance/steps
    return sum(dh/descent_rate((k + .5)*dh, slow, fast) for k in range(steps))


def to_action(velocity, cfg):
    """Velocity setpoint in the heading frame to the normalized action of the task."""
    vz = velocity[2]/(cfg.v_up if velocity[2] > 0. else cfg.v_down)
    return np.clip(np.array([velocity[0]/cfg.v_xy, velocity[1]/cfg.v_xy, vz]), -1., 1.)


class TrackDescend:
    """Proportional deck tracking with velocity feedforward and a constant-rate descent.

    The vehicle holds a standoff height until it is over the pad, then descends at a fixed
    speed relative to the deck. It does not look at the deck attitude.
    """

    def __init__(self, cfg, kp=1.2, kz=1.5, descent=.3, standoff=.8, align=.25, modes=1, fast=0.):
        self.cfg, self.kp, self.kz, self.modes, self.fast = cfg, kp, kz, modes, fast
        self.descent, self.standoff, self.align = descent, standoff, align

    def reset(self):
        pass

    def act(self, est, own):
        deck_velocity = own["velocity"] + est["velocity"]
        position = est["position"]
        height = -position[2]
        velocity = np.zeros(3)
        velocity[:2] = deck_velocity[:2] + self.kp*position[:2]
        mode = 1
        if not est["valid"]:
            velocity[:] = 0.
            velocity[2] = .3
            mode = 0 if self.modes > 1 else 1
        elif np.hypot(position[0], position[1]) < self.align:
            velocity[2] = deck_velocity[2] - descent_rate(height - FOOT_DROP, self.descent, self.fast)
        else:
            velocity[2] = deck_velocity[2] + self.kz*(self.standoff - height)
            mode = 0 if self.modes > 1 else 1
        return to_action(velocity, self.cfg), mode


class ARPredictor:
    """Autoregressive forecast of each deck signal, refitted from the recent history.

    The history is decimated by two (12.5 Hz). A ridge-regularized least-squares fit of order
    `order` is renewed every `refit` decision steps and iterated to the requested horizon.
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
        """Forecast at each of the given decision steps ahead (ascending). Falls back to persistence."""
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


class PredictiveGate:
    """Model-based landing: forecast the deck, lead the tracking, descend into a calm window.

    The deck velocity and slope are forecast with an autoregressive model. Tracking uses the
    forecast one actuator lag ahead. The vehicle waits at the guard clearance and commits
    when the forecast deck tilt at the expected contact time is below `tilt_commit`. It waves
    off when the forecast rises above `tilt_abort` before the last part of the descent.
    """

    def __init__(self, cfg, kp=1.5, kz=2., lead=.6, descent=.2, tilt_commit=4., tilt_abort=8.,
                 align=.15, align_abort=.35, floor=.15, modes=2, fast=0., deadline=False):
        self.fast, self.deadline = fast, deadline
        self.cfg, self.kp, self.kz, self.lead = cfg, kp, kz, lead
        self.descent, self.tilt_commit, self.tilt_abort = descent, tilt_commit, tilt_abort
        self.align, self.align_abort, self.floor, self.modes = align, align_abort, floor, modes
        self.predictor = ARPredictor(5)
        self.dt = cfg.physics_dt*cfg.substeps
        self.reset()

    def reset(self):
        self.predictor.reset()
        self.committed = False
        self.steps = 0

    def relax(self):
        """Deadline schedule of SALT (2026-12-16): after 20 s the thresholds are divided by (36 - t)/16."""
        if not self.deadline:
            return 1.
        return float(np.clip((36. - self.steps*self.dt)/16., 1e-9, 1.))

    def act(self, est, own):
        cfg = self.cfg
        self.steps += 1
        if not est["valid"]:
            self.committed = False
            return to_action(np.array([0., 0., .3]), cfg), 1
        normal = est["normal"]
        self.predictor.push(np.concatenate((est["deck_velocity"], normal[:2]/max(normal[2], .2))))
        position = est["position"]
        clearance = -position[2] - FOOT_DROP
        error = float(np.hypot(position[0], position[1]))
        contact_steps = descent_time(max(clearance, 0.), self.descent, self.fast)/self.dt
        lead_steps = self.lead/self.dt
        ahead = self.predictor.predict(np.array([lead_steps, max(contact_steps, 1.)]))
        deck_lead, slope_contact = ahead[0, :3], ahead[1, 3:]
        tilt_contact = math.degrees(math.atan(float(np.hypot(slope_contact[0], slope_contact[1]))))
        s = self.relax()
        late = self.deadline and self.steps*self.dt >= 30.
        if self.committed:
            if (tilt_contact > self.tilt_abort/s or error > self.align_abort) and clearance > self.floor and not late:
                self.committed = False
        elif error < self.align and tilt_contact < self.tilt_commit/s and clearance < cfg.guard_clearance + .25:
            self.committed = True
        velocity = np.zeros(3)
        velocity[:2] = deck_lead[:2] + self.kp*position[:2]
        if self.committed:
            velocity[2] = deck_lead[2] - descent_rate(clearance, self.descent, self.fast)
        else:
            velocity[2] = deck_lead[2] + self.kz*(cfg.guard_clearance - clearance)
        return to_action(velocity, cfg), 1


class VelocityGate(PredictiveGate):
    """Forecast gate on the deck velocity (2026-12-16): commit when the forecast change of the deck velocity
    over the lead time at the expected contact is small, vertically below `dv_n` and horizontally below `dv_t`,
    optionally together with the tilt condition of the forecast gate. Waves off when the forecast change exceeds
    `abort_factor` times these limits. Tracking, lead, descent and the deadline option are those of the forecast gate.
    """

    def __init__(self, cfg, dv_n=.2, dv_t=.18, use_tilt=True, abort_factor=2., **kwargs):
        super().__init__(cfg, **kwargs)
        self.dv_n, self.dv_t, self.use_tilt, self.abort_factor = dv_n, dv_t, use_tilt, abort_factor

    def act(self, est, own):
        cfg = self.cfg
        self.steps += 1
        if not est["valid"]:
            self.committed = False
            return to_action(np.array([0., 0., .3]), cfg), 1
        normal = est["normal"]
        self.predictor.push(np.concatenate((est["deck_velocity"], normal[:2]/max(normal[2], .2))))
        position = est["position"]
        clearance = -position[2] - FOOT_DROP
        error = float(np.hypot(position[0], position[1]))
        contact_steps = max(descent_time(max(clearance, 0.), self.descent, self.fast)/self.dt, 1.)
        lead_steps = self.lead/self.dt
        ahead = self.predictor.predict(np.array([lead_steps, max(contact_steps - lead_steps, 0.), contact_steps]))
        deck_lead, before, contact = ahead[0, :3], ahead[1, :3], ahead[2]
        change = contact[:3] - before
        dn, dt_ = abs(float(change[2])), float(np.hypot(change[0], change[1]))
        tilt_contact = math.degrees(math.atan(float(np.hypot(contact[3], contact[4]))))
        s = self.relax()
        late = self.deadline and self.steps*self.dt >= 30.
        calm = dn < self.dv_n/s and dt_ < self.dv_t/s and (not self.use_tilt or tilt_contact < self.tilt_commit/s)
        rough = dn > self.abort_factor*self.dv_n/s or dt_ > self.abort_factor*self.dv_t/s \
            or (self.use_tilt and tilt_contact > self.tilt_abort/s)
        if self.committed:
            if (rough or error > self.align_abort) and clearance > self.floor and not late:
                self.committed = False
        elif error < self.align and calm and clearance < cfg.guard_clearance + .25:
            self.committed = True
        velocity = np.zeros(3)
        velocity[:2] = deck_lead[:2] + self.kp*position[:2]
        if self.committed:
            velocity[2] = deck_lead[2] - descent_rate(clearance, self.descent, self.fast)
        else:
            velocity[2] = deck_lead[2] + self.kz*(cfg.guard_clearance - clearance)
        return to_action(velocity, cfg), 1


RULES = dict(track=TrackDescend, gate=PredictiveGate, vgate=VelocityGate)
