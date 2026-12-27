"""Terminal deck-landing task on the NezhaSim2 deck world.

Decision rate 25 Hz, physics 250 Hz. The action is a velocity setpoint in the heading frame,
sent to the PX4 velocity cascade as in OFFBOARD mode. A land detector cuts the motors when
two feet rest on the deck. The episode ends when the vehicle is at rest on the deck, when
it hits the vessel with the airframe or a propeller, when it reaches the water, when it
leaves the area, or at the time limit.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import params as P
from . import scenario as S
from .perception import DeckObserver, VisionObserver, CameraModel, small_rotation
from .baselines import ARPredictor, descent_rate
from .px4_replica import Px4Replica
from .world import DeckWorld

OBS_DIM = 29
PRIV_DIM = 39
ACT_DIM = 3
OUTCOMES = ("landed", "offpad", "strike", "upset", "ditch", "away", "timeout")


@dataclass
class TaskConfig:
    physics_dt: float = .004
    substeps: int = 10
    time_limit: float = 40.
    warmup: float = 2.
    v_xy: float = 2.5
    v_up: float = 1.5
    v_down: float = 1.2
    residual: bool = False           # the action is added to a deck-tracking velocity command
    residual_scale: tuple = (.6, .6, .4)
    base_lead: float = 0.            # s, the prior tracks an autoregressive forecast this far ahead (0: no forecast)
    hold_steps: int = 5              # control steps over which the mode age in the observation saturates
    repeat: int = 5                  # the policy decides every `repeat` control steps (5 Hz), the prior runs at 25 Hz
    explore_wait: float = 10.        # s, longest random commit delay of training episodes (exploration over timing)
    vessel: str = "nominal"          # hull of the vessel: nominal, light or heavy (generalization experiment)
    vessel_speed: float = 0.         # speed of the vessel under way along its heading in m/s (added 2026-12-12)
    vessel_motion: str = "sim"       # "sim": simulated hull; "bem": motion prescribed by the BEM response (2026-12-12)
    near_start: float = .5           # share of training episodes that start close above the pad
    residual_gate: bool = False      # the prior itself holds a standoff until it is over the pad (no WAIT mode)
    base_kp: float = 1.2
    base_descent: float = .2
    base_fast: float = 0.            # sink rate high above the deck (0: constant rate)
    guard_clearance: float = .5      # held in WAIT by the execution layer
    guard_gain: float = 2.
    w_switch: float = .05
    cut_feet: int = 1                # land detector: feet in contact ...
    cut_time: float = .02            # ... for this long, then the motors stop
    rest_time: float = 1.
    area_radius: float = 8.
    area_height: float = 6.
    # strict touchdown limits of the draft
    tilt_limit: float = 8.
    normal_limit: float = .45
    planar_limit: float = .30
    hard_limit: float = 1.5
    # reward
    w_progress: float = 2.
    w_time: float = .004
    w_action: float = .01
    w_effort: float = .004           # on the squared action, keeps a residual small where it does not help
    w_near: float = .02
    r_landed: float = 0.             # coming to rest on the pad without the strict limits earns only the graded part
    r_quality: float = 5.
    r_strict: float = 25.
    r_offpad: float = -5.
    r_accident: float = -15.
    r_ditch: float = -10.
    r_away: float = -10.
    r_timeout: float = -5.
    replica: dict = field(default_factory=dict)       # gain scales of the PX4 replica
    gain_spread: float = .2                           # per-episode spread of those scales
    camera: CameraModel = field(default_factory=CameraModel)
    own_velocity_sigma: float = .03
    own_position_sigma: float = .05
    own_position_tau: float = 10.
    own_attitude_sigma: float = .005
    own_rate_sigma: float = .01


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class LandingEnv:
    def __init__(self, config=None, seed=0, vision=None, pilot="replica", instance=0):
        """vision: None for the pose-error model, or a camera condition for rendered frames.
        pilot: "replica" for the cascade replica, "sitl" for the PX4 firmware in lockstep."""
        self.pilot_kind, self.instance = pilot, instance
        self.cfg = TaskConfig() if config is None else config
        if isinstance(self.cfg.camera, dict):
            self.cfg.camera = CameraModel(**self.cfg.camera)
        self.rng = np.random.default_rng(seed)
        self.dt = self.cfg.physics_dt*self.cfg.substeps
        self.world = None
        if vision is None:
            self.observer = DeckObserver(self.rng, self.dt, self.cfg.camera)
        else:
            self.observer = VisionObserver(self.rng, self.dt, self.cfg.camera, vision)

    # ----- reset -----------------------------------------------------------------------
    def reset(self, scenario, reseed=False):
        """With reseed the noise of the episode depends on the scenario seed only (paired evaluation)."""
        cfg = self.cfg
        if reseed:
            self.rng = np.random.default_rng([int(scenario.seed), 12345])
            self.observer.rng = self.rng
        if self.world is not None:
            self.world.close()
        self.scenario = sc = scenario
        wave = P.wave_block(sc.hs, sc.tp, sc.wave_direction_deg, sc.wave_seed)
        start = np.array([sc.start_radius*math.cos(sc.start_bearing),
                          sc.start_radius*math.sin(sc.start_bearing), 0.])
        self.world = world = DeckWorld(wave, uav_position=(start[0], start[1], 3.), uav_yaw=sc.uav_yaw,
                                       usv_yaw=sc.usv_yaw, usv=P.vessel(cfg.vessel), timestep=cfg.physics_dt, wind_speed=sc.wind_speed,
                                       wind_direction=sc.wind_direction, seed=int(self.rng.integers(2**31)),
                                       usv_speed=cfg.vessel_speed)
        if cfg.vessel_motion == "bem":
            from .bem_vessel import BemMotion
            world.prescribed = BemMotion(world.pscs["usv"].wave(), wave, [0., 0., world.usv_rest_z], sc.usv_yaw)
            position, quat, velocity, rate = world.prescribed.state(world.time)
            world.set_body("usv", position, quat, velocity, rate)
        deck_z = world.deck()[0][2]
        hold = np.array([start[0], start[1], deck_z + sc.start_height + .12])
        world.set_body("uav", hold, [math.cos(.5*sc.uav_yaw), 0., 0., math.sin(.5*sc.uav_yaw)])
        under_way = np.zeros(3)
        if cfg.vessel_speed > 0.:
            # The vessel starts at its speed, and the vehicle holds its start point beside the moving pad.
            under_way[:2] = world.usv_heading*cfg.vessel_speed
            p, R, _, _ = world.body("usv")
            q = [math.cos(.5*sc.usv_yaw), 0., 0., math.sin(.5*sc.usv_yaw)]
            world.set_body("usv", p, q, velocity=under_way)
            world.set_body("uav", hold, [math.cos(.5*sc.uav_yaw), 0., 0., math.sin(.5*sc.uav_yaw)], velocity=under_way)
        world.hover_rotors()
        scales = dict(P_REPLICA)
        scales.update(cfg.replica)
        if cfg.gain_spread > 0.:
            scales = {key: value*float(self.rng.uniform(1. - cfg.gain_spread, 1. + cfg.gain_spread))
                      for key, value in scales.items()}
        self.yaw_ref = sc.uav_yaw
        if self.pilot_kind == "hil":
            # One link to the board for all flights. Each takeover reboots the board.
            if getattr(self, "pilot", None) is None:
                from .px4_hil_pilot import HilPilot
                self.pilot = HilPilot(world.rotor, cfg.physics_dt, seed=int(sc.seed) % 100000 + 1)
            self.pilot.takeover(world, hold, self.yaw_ref)
        elif getattr(self, "pilot", None) is not None and hasattr(self.pilot, "close"):
            self.pilot.close()
        if self.pilot_kind == "hil":
            pass
        elif self.pilot_kind == "sitl":
            from .px4_sitl_pilot import SitlPilot
            self.pilot = SitlPilot(world.rotor, cfg.physics_dt, instance=self.instance, seed=int(sc.seed) % 100000 + 1)
            self.pilot.takeover(world, hold, self.yaw_ref)
        else:
            self.pilot = Px4Replica(world.rotor, cfg.physics_dt, **scales)
            for _ in range(int(cfg.warmup/cfg.physics_dt)):
                p, R, v, w = world.body("uav")
                target = hold + under_way*world.time
                vel_sp, yaw_rate = self.pilot.hold(p, target, math.atan2(R[1, 0], R[0, 0]), self.yaw_ref)
                vel_sp = vel_sp + under_way
                world.set_rotor_targets(self.pilot.update(R, v, w, vel_sp, yaw_rate))
                world.tick()
        self.t0 = world.time
        self.steps = 0
        self.prev_action = np.zeros(3)
        self.prev_mode = 0
        self.mode_age = 0
        self.predictor = ARPredictor(3) if cfg.base_lead > 0. else None
        self.deck_lead = None
        self.switches = 0
        self.commit_steps = 0
        self.touched = False
        self.bounces = 0
        self.airborne_ticks = 0
        self.contact_ticks = 0
        self.cut = False
        self.rest_ticks = 0
        self.touchdown = None
        self.outcome = None
        self.min_clearance = 9.
        rel = self.rel = world.relative()
        self._last_air = dict(r=rel["r"].copy(), tilt_deg=rel["tilt_deg"], v_normal=rel["v_normal"],
                              v_planar=rel["v_planar"], deck_tilt_deg=rel["deck_tilt_deg"])
        self.observer.reset()
        self.position_bias = np.zeros(3)
        self.own_error = np.zeros(3)
        for _ in range(4):
            self._measure()
        self.potential = self._potential(self.rel)
        return self._observation()

    # ----- observation -----------------------------------------------------------------
    def _frames(self):
        pu, Ru, vu, wu = self.world.body("uav")
        yaw = math.atan2(Ru[1, 0], Ru[0, 0])
        Rh = rot_z(yaw)
        return pu, Ru, vu, wu, yaw, Rh

    def _own_estimate(self, pu, Ru, vu, wu):
        """Own position, attitude, velocity and body rates as the policy gets them.

        With PX4 in the loop they are the estimator outputs of PX4. With the replica they are
        the true values with the estimator error model of the task.
        """
        cfg = self.cfg
        estimate = self.pilot.estimate() if hasattr(self.pilot, "estimate") else None
        if estimate is not None:
            self.own_error[0] += 1.
            self.own_error[1] += float(np.sum((estimate["p"] - pu)**2))
            self.own_error[2] += float(np.sum((estimate["v"] - vu)**2))
            return estimate["p"], estimate["R"], estimate["v"], estimate["w"]
        a = self.dt/cfg.own_position_tau
        self.position_bias += -a*self.position_bias \
            + cfg.own_position_sigma*math.sqrt(2.*a)*self.rng.standard_normal(3)
        return (pu + self.position_bias, small_rotation(self.rng.standard_normal(3)*cfg.own_attitude_sigma) @ Ru,
                vu + self.rng.standard_normal(3)*cfg.own_velocity_sigma,
                wu + self.rng.standard_normal(3)*cfg.own_rate_sigma)

    def _measure(self):
        cfg = self.cfg
        pu, Ru, vu, wu, yaw, Rh = self._frames()
        pd, Rd, vd, wd = self.world.deck()
        p_est, R_est, v_est, w_est = self._own_estimate(pu, Ru, vu, wu)
        Rh_est = rot_z(math.atan2(R_est[1, 0], R_est[0, 0]))
        r_body = Ru.T @ (pd - pu)
        to_pad = r_body - CAMERA_POSITION
        visible = float(to_pad @ CAMERA_AXIS) > math.cos(CAMERA_HALF_ANGLE)*math.sqrt(float(to_pad @ to_pad))
        self.observer.update(r_body, Ru.T @ Rd, p_est, R_est, visible=visible,
                             truth=dict(pu=pu, Ru=Ru, pd=pd, Rd=Rd))
        self.est = self.observer.estimate(p_est, Rh_est)
        self.own = dict(velocity=Rh_est.T @ v_est, gravity=(Rh_est.T @ R_est)[2, :2].copy(), rate=w_est, Rh=Rh_est)
        self.est["velocity"] = self.est["deck_velocity"] - self.own["velocity"]
        if getattr(self, "predictor", None) is not None and self.est["valid"]:
            # The forecast runs in the world frame of the estimator, so a heading change does not disturb it.
            self.predictor.push(Rh_est @ self.est["deck_velocity"])
            lead = self.predictor.predict(np.array([self.cfg.base_lead/self.dt]))[0]
            self.deck_lead = Rh_est.T @ lead
        else:
            self.deck_lead = None
        self.truth = dict(position=Rh.T @ (pd - pu), velocity=Rh.T @ (vd - vu), normal=Rh.T @ Rd[:, 2],
                          rate=Rh.T @ wd, Rh=Rh, pd=pd, yaw=yaw)

    def _observation(self):
        e, o = self.est, self.own
        obs = np.concatenate((
            e["position"]/2., e["velocity"], e["normal"][:2]*5., e["rate"],
            [1. if e["valid"] else 0., e["age"]],
            o["velocity"], o["gravity"]*5., o["rate"], self.prev_action,
            (self.deck_lead - e["deck_velocity"]) if self.deck_lead is not None else np.zeros(3),
            [float(self.prev_mode), min(self.mode_age, self.cfg.hold_steps)/self.cfg.hold_steps])).astype(np.float32)
        return np.clip(obs, -10., 10.)

    def forecast_state(self):
        """True deck position, velocity and normal in the world frame, and the heading (for forecast targets)."""
        pd, Rd, vd, _ = self.world.deck()
        return np.concatenate((pd, vd, Rd[:, 2], [self.truth["yaw"]])).astype(np.float32)

    def privileged(self):
        """True state and a short preview of the wave at the pad, for the critic only."""
        world, t, sc = self.world, self.truth, self.scenario
        rel = self.rel
        Rh = t["Rh"]
        wind = Rh.T @ getattr(world, "wind", np.zeros(3))
        wave = world.pscs["usv"].wave()
        preview = []
        x, y = float(t["pd"][0]), float(t["pd"][1])
        for ahead in (.5, 1., 1.5):
            snap = wave.snapshot(world.time + ahead)
            normal = Rh.T @ np.asarray(snap.normal(x, y))
            preview += [snap.eta(x, y) - self.world.wave_eta(x, y), normal[0]*5., normal[1]*5.]
        feet, _ = world.contacts_now()
        elapsed = (world.time - self.t0)/self.cfg.time_limit
        priv = np.concatenate((
            t["position"]/2., t["velocity"], t["normal"][:2]*5., t["rate"],
            [rel["clearance"], rel["tilt_deg"]/10., rel["v_normal"], rel["v_planar"]],
            wind/3., preview, [sc.hs, sc.tp/5., elapsed, 1. if self.touched else 0.],
            feet.astype(float), world.rotor_speed)).astype(np.float32)
        return np.clip(priv, -10., 10.)

    # ----- reward ----------------------------------------------------------------------
    @staticmethod
    def _potential(rel):
        e = float(np.hypot(rel["r"][0], rel["r"][1]))
        h = max(rel["clearance"], 0.)
        cone = 2.*max(e - .25, 0.)
        return -e - .6*max(h, cone) - 1.*max(cone - h, 0.)

    def _quality(self, td):
        cfg = self.cfg
        # Each term is 1 inside 0.6 of its limit and falls to 0 at 2.5 times the limit.
        score = lambda value, limit: float(np.clip(1. - (value/limit - .6)/1.9, 0., 1.))
        return (.4*score(td["tilt_deg"], cfg.tilt_limit) + .4*score(abs(td["v_normal"]), cfg.normal_limit)
                + .2*score(td["v_planar"], cfg.planar_limit))

    def strict(self, td):
        cfg = self.cfg
        return bool(td is not None and td["tilt_deg"] < cfg.tilt_limit and abs(td["v_normal"]) < cfg.normal_limit
                    and td["v_planar"] < cfg.planar_limit and abs(td["r"][0]) <= self.world.pad_half[0]
                    and abs(td["r"][1]) <= self.world.pad_half[1])

    # ----- step ------------------------------------------------------------------------
    def guard_velocity(self):
        """Vertical velocity that holds the guard clearance over the heaving deck (WAIT)."""
        cfg, e = self.cfg, self.est
        if not e["valid"]:
            return .3
        height = -e["position"][2] - FOOT_DROP
        deck_vz = e["deck_velocity"][2] if self.deck_lead is None else self.deck_lead[2]
        return float(np.clip(deck_vz + cfg.guard_gain*(cfg.guard_clearance - height), -cfg.v_down, cfg.v_up))

    def base_velocity(self):
        """Deck-tracking prior: follow the deck velocity, close the position error, sink at a fixed rate."""
        cfg, e = self.cfg, self.est
        if not e["valid"]:
            return np.array([0., 0., .3])
        deck = e["deck_velocity"] if self.deck_lead is None else self.deck_lead
        vertical = deck[2] - descent_rate(-e["position"][2] - FOOT_DROP, cfg.base_descent, cfg.base_fast)
        if cfg.residual_gate and np.hypot(e["position"][0], e["position"][1]) > .2:
            vertical = deck[2] + 1.5*(.8 + e["position"][2])
        return np.array([deck[0] + cfg.base_kp*e["position"][0], deck[1] + cfg.base_kp*e["position"][1], vertical])

    def step(self, action, mode=1):
        """mode 1 (COMMIT) passes the vertical command through; mode 0 (WAIT) holds the guard clearance."""
        cfg, world = self.cfg, self.world
        action = np.clip(np.asarray(action, float), -1., 1.)
        mode = int(mode)
        Rh = self.own["Rh"]
        if cfg.residual:
            command = self.base_velocity() + action*np.asarray(cfg.residual_scale)
            command[:2] = np.clip(command[:2], -cfg.v_xy, cfg.v_xy)
            command[2] = float(np.clip(command[2], -cfg.v_down, cfg.v_up))
        else:
            command = np.array([action[0]*cfg.v_xy, action[1]*cfg.v_xy,
                                action[2]*(cfg.v_up if action[2] > 0. else cfg.v_down)])
        if mode == 0:
            command[2] = self.guard_velocity()
        else:
            self.commit_steps += 1
        vel_sp = Rh @ command
        near_cost = 0.
        for _ in range(cfg.substeps):
            pu, Ru, vu, wu = world.body("uav")
            if self.cut:
                world.set_rotor_targets(np.zeros(4))
                if hasattr(self.pilot, "idle"):
                    self.pilot.idle(pu, Ru, vu, wu)
            else:
                yaw = math.atan2(Ru[1, 0], Ru[0, 0])
                error = (self.yaw_ref - yaw + math.pi) % (2*math.pi) - math.pi
                if self.pilot_kind in ("sitl", "hil"):
                    world.set_rotor_targets(self.pilot.update(pu, Ru, vu, wu, vel_sp, 2.8*error))
                else:
                    world.set_rotor_targets(self.pilot.update(Ru, vu, wu, vel_sp, 2.8*error))
            world.tick()
            self._after_tick()
            if self.outcome is not None:
                break
        self.steps += 1
        rel = self.rel = world.relative()
        self.min_clearance = min(self.min_clearance, rel["clearance"])
        if self.outcome is None:
            self._decision_checks(rel)
        self._measure()
        potential = self._potential(rel)
        reward = cfg.w_progress*(potential - self.potential) - cfg.w_time \
            - cfg.w_action*float(np.sum((action - self.prev_action)**2)) - cfg.w_effort*float(np.sum(action**2))
        self.potential = potential
        if rel["clearance"] < .4 and not self.cut:
            reward -= cfg.w_near*(max(rel["tilt_deg"]/cfg.tilt_limit - 1., 0.)
                                  + max(abs(rel["v_normal"])/cfg.normal_limit - 1., 0.)
                                  + max(rel["v_planar"]/cfg.planar_limit - 1., 0.))
        if mode != self.prev_mode:
            reward -= cfg.w_switch
            self.switches += 1
            self.mode_age = 0
        self.mode_age += 1
        self.prev_action = action.copy()
        self.prev_mode = mode
        done = self.outcome is not None
        info = {}
        if done:
            reward += self._terminal_reward()
            info = self.summary()
        return self._observation(), float(reward), done, info

    def _after_tick(self):
        cfg, world = self.cfg, self.world
        h = cfg.physics_dt
        if world.data.ncon == 0:
            feet_count, strike = 0, False
        else:
            feet, strike = world.contacts_now()
            feet_count = int(feet.sum())
        if strike and not self.cut:
            self.outcome = "strike"
            return
        if feet_count > 0 and (not self.touched or self.airborne_ticks > int(.1/h)):
            if self.touched:
                self.bounces += 1
            self.touched = True
            self.touchdown = dict(self._last_air, time=world.time - self.t0)
        if feet_count == 0:
            self.airborne_ticks += 1
            self.contact_ticks = 0
            pu = world.data.qpos[world._adr["uav"][0]:world._adr["uav"][0]+3]
            pd = world.data.qpos[world._adr["usv"][0]:world._adr["usv"][0]+3]
            if pu[2] - pd[2] < 1.2:
                rel = world.relative()
                self._last_air = dict(r=rel["r"].copy(), tilt_deg=rel["tilt_deg"], v_normal=rel["v_normal"],
                                      v_planar=rel["v_planar"], deck_tilt_deg=rel["deck_tilt_deg"])
        else:
            self.airborne_ticks = 0
            if feet_count >= cfg.cut_feet:
                self.contact_ticks += 1
            else:
                self.contact_ticks = 0
            if not self.cut and self.contact_ticks >= int(cfg.cut_time/h):
                self.cut = True
        if self.cut:
            self.rest_ticks += 1
            if self.rest_ticks >= int(cfg.rest_time/h):
                rel = world.relative()
                on_pad = abs(rel["r"][0]) <= world.pad_half[0] and abs(rel["r"][1]) <= world.pad_half[1]
                if strike or rel["tilt_deg"] > 30.:
                    self.outcome = "upset"
                elif feet_count >= 3 and on_pad:
                    self.outcome = "landed"
                else:
                    self.outcome = "offpad"

    def _decision_checks(self, rel):
        cfg, world = self.cfg, self.world
        pu, Ru, _, _ = world.body("uav")
        if Ru[2, 2] < math.cos(math.radians(70.)):
            self.outcome = "upset"
        elif not self.touched and pu[2] - .14 < world.wave_eta(pu[0], pu[1]) and \
                (abs(rel["r"][0]) > world.deck_half[0] or abs(rel["r"][1]) > world.deck_half[1]):
            self.outcome = "ditch"
        elif self.cut and pu[2] - .05 < world.wave_eta(pu[0], pu[1]):
            self.outcome = "ditch"
        elif np.hypot(rel["r"][0], rel["r"][1]) > cfg.area_radius or rel["r"][2] > cfg.area_height:
            self.outcome = "away"
        elif world.time - self.t0 >= cfg.time_limit and not self.cut:
            self.outcome = "timeout"

    def _terminal_reward(self):
        cfg, outcome, td = self.cfg, self.outcome, self.touchdown
        if outcome == "landed":
            reward = cfg.r_landed + cfg.r_quality*self._quality(td)
            if self.strict(td) and self.bounces == 0:
                reward += cfg.r_strict
            if abs(td["v_normal"]) > cfg.hard_limit:
                reward += cfg.r_accident
            return reward
        return {"offpad": cfg.r_offpad, "strike": cfg.r_accident, "upset": cfg.r_accident,
                "ditch": cfg.r_ditch, "away": cfg.r_away, "timeout": cfg.r_timeout}[outcome]

    def summary(self):
        td = self.touchdown
        info = dict(outcome=self.outcome, time=self.world.time - self.t0, bounces=self.bounces,
                    min_clearance=self.min_clearance, seed=self.scenario.seed, level=self.scenario.level,
                    hs=self.scenario.hs, tp=self.scenario.tp, wind=self.scenario.wind_speed,
                    switches=self.switches, commit_steps=self.commit_steps,
                    strict=bool(self.outcome == "landed" and self.strict(td) and self.bounces == 0),
                    hard=bool(td is not None and abs(td["v_normal"]) > self.cfg.hard_limit))
        if self.own_error[0] > 0.:
            info.update(own_position_rms=math.sqrt(self.own_error[1]/self.own_error[0]),
                        own_velocity_rms=math.sqrt(self.own_error[2]/self.own_error[0]))
        if td is not None:
            info.update(td_time=td["time"], td_tilt=td["tilt_deg"], td_vn=td["v_normal"], td_vxy=td["v_planar"],
                        td_x=float(td["r"][0]), td_y=float(td["r"][1]), td_deck_tilt=td["deck_tilt_deg"])
        return info

    def close(self):
        if getattr(self, "pilot", None) is not None and hasattr(self.pilot, "close"):
            self.pilot.close()
            self.pilot = None
        if self.world is not None:
            self.world.close()
            self.world = None


P_REPLICA = dict(xy=1.0, attitude=1.2, rate=.75)
FOOT_DROP = .14      # body reference point above the lowest point of the feet
CAMERA_POSITION = np.array([.233, .083, -.056])                               # body FLU, from CAD
CAMERA_AXIS = np.array([math.cos(math.radians(45.)), 0., -math.sin(math.radians(45.))])
CAMERA_HALF_ANGLE = math.radians(120.)       # pad-centre direction up to which the fitted pipeline still finds tags
