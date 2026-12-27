"""Fly one controller over a fixed list of scenarios and write one JSON line per episode."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def OBS_DIM_LOCAL():
    from hauvland.env import OBS_DIM
    return OBS_DIM


class OnboardController:
    """The NumPy actor of the onboard program behind the controller interface."""
    free = True

    def __init__(self, actor):
        self.actor = actor

    def reset(self):
        self.actor.reset()

    def act(self, env, obs):
        return self.actor.act(obs)


def build(spec, config):
    from hauvland import baselines as B
    if spec["kind"] == "window":
        from hauvland.window import CommitCritic, WindowController
        critic = CommitCritic(OBS_DIM_LOCAL())
        critic.load_state_dict(torch.load(spec["path"], map_location="cpu"))
        critic.eval()
        return WindowController(critic, spec.get("threshold", .5), repeat=config.repeat, patience=spec.get("patience", 20.),
                                abort=spec.get("abort", 0.), single_frame=spec.get("single_frame", False),
                                dither_guard=spec.get("dither_guard", False), waveoff_until=spec.get("waveoff_until", 30.),
                                hold_late=spec.get("hold_late", False))
    if spec["kind"] == "waitcommit":
        from hauvland.window import WaitCommitQ, WaitCommitController
        net = WaitCommitQ(OBS_DIM_LOCAL())
        net.load_state_dict(torch.load(spec["path"], map_location="cpu"))
        net.eval()
        return WaitCommitController(net, repeat=config.repeat, margin=spec.get("margin", 0.), abort=spec.get("abort", False),
                                    abort_margin=spec.get("abort_margin", .05))
    if spec["kind"] == "random":
        from collect_commits import RandomCommit

        class RandomDelay(RandomCommit):
            """Control without a critic: commit after a random delay over the pad. The delay is drawn from the scenario seed."""

            def reset(self):
                super().reset()
                self.fresh = True

            def act(self, env, obs):
                if self.fresh:
                    self.fresh = False
                    rng = np.random.default_rng([int(env.scenario.seed), 77])
                    self.delay = int(rng.uniform(0., self.max_delay)/(.04*self.repeat))
                return super().act(env, obs)
        return RandomDelay(np.random.default_rng(0), repeat=config.repeat, max_delay=spec.get("max_delay", 25.))
    if spec["kind"] == "onboard":
        from hauvland.onboard import NumpyActor
        return OnboardController(NumpyActor(spec["path"]))
    from hauvland.env import OBS_DIM
    from hauvland.policy import Actor
    from hauvland.rollout import PolicyController, RuleController
    if spec["kind"] == "policy":
        state = torch.load(spec["path"], map_location="cpu")
        modes = state["mean.weight"].shape[0]//3
        actor = Actor(OBS_DIM, modes=modes, forecast=any(k.startswith("forecast") for k in state))
        actor.load_state_dict(state)
        actor.eval()
        return PolicyController(actor, deterministic=True, repeat=config.repeat)
    return RuleController(B.RULES[spec["name"]](config, **spec.get("kwargs", {})))


_INSTANCE = 0


def _claim_instance(counter):
    global _INSTANCE
    with counter.get_lock():
        _INSTANCE = counter.value
        counter.value += 1


def job(args):
    spec, config_json, jobs, pilot, vision, variant = args
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    from hauvland import scenario as S
    from hauvland.env import LandingEnv, TaskConfig
    from hauvland.rollout import run_episode
    config = TaskConfig(**json.loads(config_json))
    env = LandingEnv(config, seed=0, pilot=pilot, vision=vision, instance=_INSTANCE)
    controller = build(spec, config)
    out = []
    for seed, level in jobs:
        try:
            info, _ = run_episode(env, controller, S.sample(seed, level, variant), reseed=True)
            if hasattr(controller, "aborts"):
                info["wave_offs"] = controller.aborts
            if getattr(controller, "events", None) is not None and spec.get("log_events"):
                info["events"] = list(controller.events)
            if vision is not None:
                info["detection_rate"] = env.observer.detections/max(env.observer.frames, 1)
        except Exception as error:
            info = dict(outcome="error", error=repr(error), seed=seed, level=level, strict=False)
            try:
                env.close()
            except Exception:
                pass
            env = LandingEnv(config, seed=0, pilot=pilot, vision=vision, instance=_INSTANCE)
        out.append(info)
    env.close()
    return out


def evaluate(spec, jobs, workers=8, config_json="{}", pilot="replica", vision=None, variant=None):
    """pilot "sitl" flies the PX4 firmware in lockstep (at most 9 workers, one PX4 instance each)."""
    if pilot == "sitl":
        workers = min(workers, 9)
    chunks = [jobs[i::workers*4] for i in range(workers*4)]
    chunks = [c for c in chunks if c]
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    with ctx.Pool(workers, initializer=_claim_instance, initargs=(counter,)) as pool:
        results = pool.map(job, [(spec, config_json, c, pilot, vision, variant) for c in chunks])
    rows = [row for chunk in results for row in chunk]
    return sorted(rows, key=lambda r: (r["level"], r["seed"]))


def summarize(rows):
    text = []
    for level in sorted({r["level"] for r in rows}):
        sel = [r for r in rows if r["level"] == level]
        n = len(sel)
        count = lambda key: sum(r["outcome"] == key for r in sel)
        td = [r for r in sel if "td_tilt" in r]
        med = lambda key: float(np.median([abs(r[key]) for r in td])) if td else float("nan")
        text.append(f"level {level:g}: n {n} strict {sum(r['strict'] for r in sel)/n:.3f} landed {count('landed')/n:.3f} "
                    f"offpad {count('offpad')} strike {count('strike')} upset {count('upset')} ditch {count('ditch')} "
                    f"away {count('away')} timeout {count('timeout')} error {count('error')} | td tilt {med('td_tilt'):.1f} "
                    f"vn {med('td_vn'):.2f} vxy {med('td_vxy'):.2f} | time {np.median([r.get('time', 40.) for r in sel]):.1f}")
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy")
    parser.add_argument("--window", help="commit critic weights; flies the window controller")
    parser.add_argument("--waitcommit", help="wait-or-commit network; flies its greedy controller")
    parser.add_argument("--margin", type=float, default=0.)
    parser.add_argument("--abort", action="store_true", help="let the wait-or-commit controller wave off")
    parser.add_argument("--abort-margin", type=float, default=.05)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--patience", type=float, default=None)
    parser.add_argument("--wave-off", type=float, default=0., help="wave-off threshold of the window controller (0: none)")
    parser.add_argument("--rule")
    parser.add_argument("--kwargs", default="{}")
    parser.add_argument("--set", default="dev", help="dev, test or first:count")
    parser.add_argument("--levels", default="1,2,3")
    parser.add_argument("--count", type=int, default=50, help="scenarios per level")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--out")
    parser.add_argument("--pilot", default="replica", choices=("replica", "sitl"))
    parser.add_argument("--vision", default=None, choices=("calibrated", "uncalibrated"))
    parser.add_argument("--variant", default=None, help="scenario variant of the generalization experiment")
    parser.add_argument("--single-frame", action="store_true")
    parser.add_argument("--random-delay", type=float, default=None, help="control: commit after a random delay up to this many seconds")
    parser.add_argument("--no-deadline", action="store_true", help="window controller: commit threshold never falls (variant V2)")
    parser.add_argument("--dither-guard", action="store_true", help="window controller: wave-off threshold at most the commit threshold (V1)")
    parser.add_argument("--waveoff-until", type=float, default=30.)
    parser.add_argument("--hold-late", action="store_true",
                        help="window controller: no wave-off once the commit threshold is below the wave-off threshold (2026-12-18)")
    parser.add_argument("--log-events", action="store_true", help="window controller: write commit and wave-off times")
    args = parser.parse_args()
    from hauvland.scenario import SEED_SETS
    base = SEED_SETS[args.set]
    levels = [float(x) for x in args.levels.split(",")]
    jobs = [(base + int(1000*level) + k, level) for level in levels for k in range(args.count)]
    spec = dict(kind="policy", path=args.policy) if args.policy else dict(kind="rule", name=args.rule, kwargs=json.loads(args.kwargs))
    if args.window:
        spec = dict(kind="window", path=args.window, threshold=args.threshold,
                    patience=None if args.no_deadline else (args.patience or 20.), abort=args.wave_off,
                    single_frame=args.single_frame, dither_guard=args.dither_guard, waveoff_until=args.waveoff_until,
                    hold_late=args.hold_late, log_events=args.log_events)
    if args.random_delay is not None:
        spec = dict(kind="random", max_delay=args.random_delay)
    if args.waitcommit:
        spec = dict(kind="waitcommit", path=args.waitcommit, margin=args.margin, abort=args.abort, abort_margin=args.abort_margin)
    t0 = time.time()
    rows = evaluate(spec, jobs, args.workers, args.config, args.pilot, args.vision, args.variant)
    print(summarize(rows))
    print(f"{len(rows)} episodes in {time.time()-t0:.0f} s")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=float) + "\n")


if __name__ == "__main__":
    main()
