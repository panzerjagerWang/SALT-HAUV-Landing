"""Controllers behind one interface, episode rollouts and worker processes."""
import os
import time

import numpy as np
import torch

from . import scenario as S
from .baselines import TrackDescend
from .env import LandingEnv, TaskConfig, OBS_DIM, PRIV_DIM
from .policy import Actor, WINDOW, STRIDE


class PolicyController:
    """The learned actor on the CPU, with its observation window."""

    def __init__(self, actor, deterministic=True, hold=1, repeat=5, explore_wait=0., rng=None):
        """explore_wait: in training, the longest random delay (s) put on the first COMMIT of an episode."""
        self.actor, self.deterministic, self.hold, self.repeat = actor, deterministic, hold, repeat
        self.explore_wait, self.rng = explore_wait, rng
        self.reset()

    def reset(self):
        self.history = []
        self.mode, self.age, self.free = 0, 10**6, True
        self.count, self.last, self.decided = 0, None, True
        # Half of the training episodes postpone the commit by a random time, so that touchdowns
        # are tried at all phases of the deck motion and not only at the moment the vehicle arrives.
        self.delay = 0
        if self.explore_wait > 0. and self.rng.random() < .5:
            self.delay = int(self.rng.uniform(0., self.explore_wait)/(.04*self.repeat))

    def act(self, env, obs):
        """Called at every control step. A new choice is made every `repeat` steps and held in between."""
        self.decided = self.count % self.repeat == 0
        self.count += 1
        if self.decided:
            self.last = self._decide(obs)
        return self.last

    def _decide(self, obs):
        self.history.append(obs)
        last = len(self.history) - 1
        index = [max(last - STRIDE*k, 0) for k in range(WINDOW - 1, -1, -1)]
        window = torch.from_numpy(np.stack([self.history[i] for i in index]))[None]
        if self.actor.modes == 1:
            action, _ = self.actor.act(window, self.deterministic)
            self.free = True
            return action[0].numpy(), 1
        # A WAIT or COMMIT choice is held for `hold` decision steps.
        self.free = self.age >= self.hold
        forced = None if self.free else torch.tensor([self.mode])
        action, mode = self.actor.act(window, self.deterministic, forced)
        if self.delay > 0 and self.mode == 0 and int(mode[0]) == 1:
            self.delay -= 1
            action, mode = self.actor.act(window, self.deterministic, torch.tensor([0]))
        if self.free and int(mode[0]) != self.mode:
            self.age = 0
        self.mode = int(mode[0])
        self.age += 1
        return action[0].numpy(), self.mode


class RuleController:
    free = True
    decided = True

    def __init__(self, rule, noise=0., rng=None, repeat=1):
        self.rule, self.noise, self.rng, self.repeat = rule, noise, rng, repeat
        self.count, self.last = 0, None

    def reset(self):
        self.rule.reset()
        self.count, self.last = 0, None

    def act(self, env, obs):
        """With repeat > 1 (demonstrations for the policy) the choice is held like a policy choice."""
        self.decided = self.count % self.repeat == 0
        self.count += 1
        if self.decided:
            action, mode = self.rule.act(env.est, env.own)
            if self.noise > 0.:
                action = np.clip(action + self.noise*self.rng.standard_normal(3), -1., 1.)
            self.last = (action, mode)
        return self.last


class ZeroResidual:
    """Demonstration for the residual task: the prior alone, committing when over the pad."""

    def __init__(self, cfg, modes):
        self.cfg, self.modes = cfg, modes

    def reset(self):
        pass

    def act(self, est, own):
        aligned = est["valid"] and np.hypot(est["position"][0], est["position"][1]) < .2
        return np.zeros(3), (1 if (aligned or self.modes == 1) else 0)


def run_episode(env, controller, scenario, record=False, reseed=False):
    obs = env.reset(scenario, reseed=reseed)
    controller.reset()
    rows = dict(obs=[], priv=[], act=[], mode=[], rew=[], deck=[], free=[]) if record else None
    done, total, decisions = False, 0., 0
    while not done:
        action, mode = controller.act(env, obs)
        if controller.decided:
            decisions += 1
            if record:
                # One row per policy decision. The reward of the row is the sum over the held steps.
                rows["obs"].append(obs)
                rows["priv"].append(env.privileged())
                rows["deck"].append(env.forecast_state())
                rows["act"].append(np.asarray(action, np.float32))
                rows["mode"].append(mode)
                rows["free"].append(1. if controller.free else 0.)
                rows["rew"].append(0.)
        obs, reward, done, info = env.step(action, mode)
        total += reward
        if record:
            rows["rew"][-1] += reward
    info["return"] = total
    info["steps"] = decisions
    info["control_steps"] = env.steps
    if record:
        rows = {key: np.asarray(value, dtype=np.int64 if key == "mode" else np.float32) for key, value in rows.items()}
    return info, rows


def worker(worker_id, config, shared, queue, weights_path, actor_kwargs, seed, demo_episodes):
    """Collect training episodes forever. Reloads the actor when the weights file changes."""
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng([seed, worker_id])
    env = LandingEnv(config, seed=int(rng.integers(2**31)))
    actor = Actor(OBS_DIM, **actor_kwargs)
    policy = PolicyController(actor, deterministic=False, repeat=config.repeat, explore_wait=config.explore_wait, rng=rng)
    demo = RuleController(ZeroResidual(config, actor_kwargs.get("modes", 2)) if config.residual
                          else TrackDescend(config, modes=actor_kwargs.get("modes", 2)), noise=.15, rng=rng,
                          repeat=config.repeat)
    stamp, episodes, parent = 0., 0, os.getppid()
    while not shared["stop"].value and os.getppid() == parent:
        try:
            if os.path.exists(weights_path) and os.path.getmtime(weights_path) != stamp:
                stamp = os.path.getmtime(weights_path)
                actor.load_state_dict(torch.load(weights_path, map_location="cpu"))
        except Exception:
            time.sleep(.2)
            continue
        top = shared["level"].value
        if shared["uniform"].value or rng.random() < .5:
            level = rng.uniform(0., top) if not shared["uniform"].value else rng.uniform(0., 3.)
        else:
            level = top
        scenario = S.sample(int(rng.integers(10_000_000, 2_000_000_000)), level)
        if rng.random() < config.near_start:
            # Training only: start close above the pad, so that more touchdowns are tried per hour of simulation.
            scenario.start_radius = float(rng.uniform(0., .4))
            scenario.start_height = float(rng.uniform(.7, 1.2))
        use_demo = episodes < demo_episodes
        try:
            info, rows = run_episode(env, demo if use_demo else policy, scenario, record=True)
        except Exception as error:      # a diverged world is rebuilt on the next reset
            info, rows = dict(outcome="error", error=repr(error), level=level), None
            try:
                env.world.close()
            finally:
                env.world = None
        info["top"] = bool(level == top)
        info["demo"] = use_demo
        while os.getppid() == parent:
            try:
                queue.put((info, rows), timeout=5.)
                break
            except Exception:
                continue
        episodes += 1
    env.close()
