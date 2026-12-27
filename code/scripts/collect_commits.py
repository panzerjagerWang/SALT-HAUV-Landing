"""Touchdown outcomes of commits at random times, for studying the landing window.

The tracking prior flies the vehicle. Once the vehicle is over the pad, the commit is delayed
by a random time and then held to the touchdown. Each episode gives one sample: the
observation window at the commit and the outcome.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
WINDOW = 16


class RandomCommit:
    free = True

    def __init__(self, rng, repeat=5, max_delay=25., policy=None, epsilon=.3, abort_prob=0.):
        self.abort_prob = abort_prob
        # policy: optional callable(history, step, aligned) -> bool, the present commit rule (for later rounds).
        self.policy, self.epsilon = policy, epsilon
        self.rng, self.repeat, self.max_delay = rng, repeat, max_delay

    def reset(self):
        self.count, self.last, self.mode = 0, None, 0
        self.delay = int(self.rng.uniform(0., self.max_delay)/(.04*self.repeat))
        self.decided = True
        self.history, self.aligned = [], []
        self.follow = self.policy is not None and self.rng.random() > self.epsilon
        # A quarter of the exploratory episodes wave off once at a random moment of the descent and try again.
        self.abort_after = int(self.rng.integers(1, 10)) if (not self.follow and self.rng.random() < self.abort_prob) else -1
        self.commit_age = 0

    def act(self, env, obs):
        self.decided = self.count % self.repeat == 0
        self.count += 1
        if self.decided:
            est = env.est
            aligned = bool(est["valid"] and np.hypot(est["position"][0], est["position"][1]) < .2)
            self.history.append(obs)
            self.aligned.append(aligned)
            if self.follow:
                clearance = -est["position"][2] - .14
                if self.mode == 0 and aligned:
                    self.mode = int(self.policy(self.history, len(self.history) - 1))
                elif self.mode == 1 and clearance > .12:
                    self.mode = int(self.policy(self.history, len(self.history) - 1))
            elif self.mode == 0 and aligned:
                if self.delay > 0:
                    self.delay -= 1
                else:
                    self.mode = 1
                    self.commit_age = 0
            elif self.mode == 1:
                self.commit_age += 1
                if self.commit_age == self.abort_after:
                    self.mode = 0
                    self.abort_after = -1
                    self.delay = int(self.rng.uniform(0., 6.)/(.04*self.repeat))
            self.last = (np.zeros(3), self.mode)
        return self.last


def job(args):
    worker, count, seed, config_json, levels, critic_path = args
    from hauvland import scenario as S
    from hauvland.env import LandingEnv, TaskConfig
    from hauvland.rollout import run_episode
    rng = np.random.default_rng([seed, worker])
    config = TaskConfig(**json.loads(config_json))
    env = LandingEnv(config, seed=int(rng.integers(2**31)))
    policy = None
    if critic_path:
        import torch
        torch.set_num_threads(1)
        from hauvland.window import WaitCommitQ, greedy_commit
        net = WaitCommitQ(len(env.reset(S.sample(1, 0.))))
        net.load_state_dict(torch.load(critic_path, map_location="cpu"))
        net.eval()
        policy = lambda history, step: greedy_commit(net, history, step)
    controller = RandomCommit(rng, policy=policy)
    windows, privs, labels, infos = [], [], [], []
    sequences = dict(obs=[], mode=[], aligned=[], episode=[], step=[])
    for _ in range(count):
        scenario = S.sample(int(rng.integers(10_000_000, 2_000_000_000)), float(rng.uniform(*levels)))
        if rng.random() < .7:
            scenario.start_radius = float(rng.uniform(0., .4))
            scenario.start_height = float(rng.uniform(.7, 1.2))
        try:
            info, rows = run_episode(env, controller, scenario, record=True)
        except Exception:
            env.world = None
            continue
        commit = np.flatnonzero(rows["mode"] == 1)
        episode = len(infos)
        infos.append([float(info["strict"]), float(info["outcome"] == "landed"), float(info["outcome"] == "timeout"),
                      info["level"], info["hs"], info["tp"], abs(info.get("td_vn", 9.)), info.get("td_vxy", 9.),
                      info.get("td_tilt", 99.), info["time"]])
        n = len(rows["mode"])
        sequences["obs"].append(rows["obs"])
        sequences["mode"].append(rows["mode"])
        sequences["aligned"].append(np.asarray(controller.aligned[:n], np.int8))
        sequences["episode"].append(np.full(n, episode, np.int32))
        sequences["step"].append(np.arange(n, dtype=np.int32))
        if len(commit) == 0:
            continue
        k = int(commit[0])
        index = [max(k - j, 0) for j in range(WINDOW - 1, -1, -1)]
        windows.append(rows["obs"][index])
        privs.append(rows["priv"][k])
        labels.append([float(info["strict"]), float(info["outcome"] == "landed"), abs(info.get("td_vn", 9.)),
                       info.get("td_vxy", 9.), info.get("td_tilt", 99.), info["level"], info["hs"], info["tp"]])
    env.close()
    seq = {k: np.concatenate(v) for k, v in sequences.items()}
    return (np.asarray(windows, np.float32), np.asarray(privs, np.float32), np.asarray(labels, np.float32),
            seq, np.asarray(infos, np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", default="0.5,3")
    parser.add_argument("--config", default='{"residual": true, "base_lead": 0.6, "residual_scale": [0.0, 0.0, 0.0]}')
    parser.add_argument("--out", required=True)
    parser.add_argument("--critic", default=None, help="present wait-or-commit network; 70% of the episodes follow it")
    args = parser.parse_args()
    levels = tuple(float(x) for x in args.levels.split(","))
    per = args.episodes//args.workers
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(job, [(w, per, args.seed, args.config, levels, args.critic) for w in range(args.workers)])
    offset, episodes = 0, []
    for p in parts:
        episodes.append(p[3]["episode"] + offset)
        offset += len(p[4])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, window=np.concatenate([p[0] for p in parts]), priv=np.concatenate([p[1] for p in parts]),
                        label=np.concatenate([p[2] for p in parts]),
                        seq_obs=np.concatenate([p[3]["obs"] for p in parts]), seq_mode=np.concatenate([p[3]["mode"] for p in parts]),
                        seq_aligned=np.concatenate([p[3]["aligned"] for p in parts]), seq_episode=np.concatenate(episodes),
                        seq_step=np.concatenate([p[3]["step"] for p in parts]), info=np.concatenate([p[4] for p in parts]))
    label = np.concatenate([p[2] for p in parts])
    print(len(label), "commits; strict", label[:, 0].mean().round(3), "landed", label[:, 1].mean().round(3))


if __name__ == "__main__":
    main()
