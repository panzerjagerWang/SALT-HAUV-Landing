"""Train a landing policy with hybrid SAC on the NezhaSim2 deck world."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hauvland.env import TaskConfig, OBS_DIM, PRIV_DIM
from hauvland.rollout import worker
from hauvland.sac import HybridSAC, Replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200_000, help="policy decisions (5 per second of flight)")
    parser.add_argument("--modes", type=int, default=2)
    parser.add_argument("--forecast", type=float, default=1.)
    parser.add_argument("--symmetric", action="store_true", help="critic without the privileged state")
    parser.add_argument("--curriculum", choices=("auto", "uniform", "top"), default="auto")
    parser.add_argument("--promote", type=float, default=.5)
    parser.add_argument("--patience", type=int, default=25_000, help="steps at one level before a forced promotion")
    parser.add_argument("--anchor", type=float, default=1.)
    parser.add_argument("--n-step", type=int, default=15, help="decisions summed before the value is bootstrapped")
    parser.add_argument("--demo-episodes", type=int, default=20, help="rule-driven episodes per worker at the start")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--utd", type=float, default=1., help="gradient updates per policy decision")
    parser.add_argument("--start", type=int, default=4_000)
    parser.add_argument("--capacity", type=int, default=400_000)
    parser.add_argument("--gamma", type=float, default=.995)
    parser.add_argument("--save-every", type=int, default=20_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="{}", help="JSON overrides of TaskConfig")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.pt").exists():
        print("final.pt exists, nothing to do")
        return
    config = TaskConfig(**json.loads(args.config))
    (out / "args.json").write_text(json.dumps(dict(vars(args), task={k: v for k, v in asdict(config).items()}),
                                              indent=1, default=str))
    actor_kwargs = dict(modes=args.modes, forecast=args.forecast > 0.)
    agent = HybridSAC(OBS_DIM, PRIV_DIM, modes=args.modes, device=args.device, gamma=args.gamma,
                      forecast_weight=args.forecast, asymmetric=not args.symmetric, seed=args.seed, anchor=args.anchor,
                      n_step=args.n_step)
    replay = Replay(args.capacity, OBS_DIM, PRIV_DIM, 3, args.device, gamma=args.gamma, n_step=args.n_step)
    weights = out / "actor_live.pt"

    def publish():
        tmp = out / "actor_live.tmp"
        torch.save({k: v.cpu() for k, v in agent.actor.state_dict().items()}, tmp)
        os.replace(tmp, weights)

    env_steps, level, next_save = 0, (0. if args.curriculum == "auto" else 3.), args.save_every
    resume = out / "latest.pt"
    if resume.exists():
        state = torch.load(resume, map_location=args.device, weights_only=False)
        agent.load(state["agent"])
        env_steps, level, next_save = state["env_steps"], state["level"], state["env_steps"] + args.save_every
        print(f"resumed at {env_steps} steps, level {level}")
    publish()

    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ctx = mp.get_context("spawn")
    shared = dict(stop=ctx.Value("b", 0), level=ctx.Value("d", level), uniform=ctx.Value("b", args.curriculum == "uniform"))
    queue = ctx.Queue(maxsize=4*args.workers)
    demo = 0 if resume.exists() else args.demo_episodes
    procs = [ctx.Process(target=worker, args=(i, config, shared, queue, str(weights), actor_kwargs, args.seed, demo),
                         daemon=True) for i in range(args.workers)]
    for p in procs:
        p.start()

    log = (out / "train.jsonl").open("a")
    episodes = (out / "episodes.jsonl").open("a")
    recent, top_recent = deque(maxlen=400), deque(maxlen=200)
    debt, t0, last_print, stats, level_start, steps0 = 0., time.time(), time.time(), {}, env_steps, env_steps
    try:
        while env_steps < args.steps:
            info, rows = queue.get()
            if rows is None:
                print("worker error:", info.get("error"), flush=True)
                continue
            replay.add_episode(rows)
            n = len(rows["rew"])
            env_steps += n
            info["env_steps"] = env_steps
            episodes.write(json.dumps(info, default=float) + "\n")
            recent.append(info)
            if info["top"] and not info["demo"]:
                top_recent.append(info["strict"])
            if replay.total >= args.start:
                debt += n*args.utd
                while debt >= 1.:
                    stats = agent.update(replay.sample(args.batch)) or stats
                    debt -= 1.
                    if agent.updates % 200 == 0:
                        publish()
            reached = len(top_recent) >= 100 and np.mean(top_recent) >= args.promote
            if args.curriculum == "auto" and level < 3. and (reached or env_steps - level_start >= args.patience):
                level_start = env_steps
                level = min(level + .5, 3.)
                shared["level"].value = level
                top_recent.clear()
                print(f"[{env_steps}] level -> {level}", flush=True)
            if time.time() - last_print > 60.:
                last_print = time.time()
                r = [e for e in recent if not e["demo"]] or list(recent)
                row = dict(env_steps=env_steps, updates=agent.updates, level=level, sps=(env_steps - steps0)/(time.time() - t0),
                           ret=float(np.mean([e["return"] for e in r])), landed=float(np.mean([e["outcome"] == "landed" for e in r])),
                           strict=float(np.mean([e["strict"] for e in r])),
                           top_strict=float(np.mean(top_recent)) if top_recent else 0.,
                           length=float(np.mean([e["steps"] for e in r])), **stats)
                log.write(json.dumps(row) + "\n")
                log.flush()
                episodes.flush()
                print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if env_steps >= next_save:
                next_save += args.save_every
                torch.save(dict(agent=agent.state(), env_steps=env_steps, level=level), out / "latest.tmp")
                os.replace(out / "latest.tmp", out / "latest.pt")
                torch.save({k: v.cpu() for k, v in agent.actor.state_dict().items()},
                           out / f"actor_{env_steps//1000:05d}k.pt")
    finally:
        shared["stop"].value = 1
        for p in procs:
            p.terminate()
    torch.save(dict(agent=agent.state(), env_steps=env_steps, level=level), out / "final.pt")
    torch.save({k: v.cpu() for k, v in agent.actor.state_dict().items()}, out / "actor_final.pt")
    print("done", env_steps)


if __name__ == "__main__":
    main()
