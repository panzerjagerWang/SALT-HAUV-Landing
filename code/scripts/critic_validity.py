"""Flights with rendered fisheye frames and the tag pipeline in the loop, for checking what the commit critic has learned.

The tracking prior flies the vehicle. Once the vehicle is over the pad, the commit is delayed by a random time between
0 and 25 s and held to the touchdown, as in the training flights. At every decision the script records the observation
built from the rendered frames and a second observation in which the deck position, velocity, normal and rate are the
true values. The commit critic is evaluated on both windows afterwards (code/analysis/critic_validity.py). The fisheye
frames of the first flights of each level are kept for the figure.

python code/scripts/critic_validity.py --out runs/validity --count 100 --workers 6
Scenario seeds start at 610,000, which is outside the training, tuning, test and generalization sets.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
SEED_BASE = 610_000
PRIOR = '{"residual": true, "base_lead": 0.6, "residual_scale": [0.0, 0.0, 0.0]}'


def true_observation(env, obs):
    """The observation with the true deck state in place of the estimate from the tags."""
    t = env.truth
    o = obs.copy()
    o[0:3] = t["position"]/2.
    o[3:6] = t["velocity"]
    o[6:8] = t["normal"][:2]*5.
    o[8:11] = t["rate"]
    o[11], o[12] = 1., 0.
    return np.clip(o, -10., 10.).astype(np.float32)


def job(args):
    seeds, level, frames_for, out = args
    import cv2
    from hauvland import scenario as S
    from hauvland.env import LandingEnv, TaskConfig
    from collect_commits import RandomCommit
    config = TaskConfig(**json.loads(PRIOR))
    env = LandingEnv(config, seed=0, vision="calibrated")
    for seed in seeds:
        path = Path(out)/f"flight_{seed}.npz"
        if path.exists():
            continue
        controller = RandomCommit(np.random.default_rng([seed, 77]), max_delay=25.)
        scenario = S.sample(seed, level)
        try:
            obs = env.reset(scenario, reseed=True)
            controller.reset()
            rows = dict(obs=[], true=[], mode=[], time=[], valid=[], aligned=[], clearance=[], vrel=[])
            jpgs, done = [], False
            while not done:
                action, mode = controller.act(env, obs)
                if controller.decided:
                    est = env.est
                    rows["obs"].append(obs.copy())
                    rows["true"].append(true_observation(env, obs))
                    rows["mode"].append(mode)
                    rows["time"].append(env.world.time - env.t0)
                    rows["valid"].append(bool(est["valid"]))
                    rows["aligned"].append(bool(est["valid"] and np.hypot(est["position"][0], est["position"][1]) < .2))
                    rows["clearance"].append(float(env.rel["clearance"]))
                    rows["vrel"].append([float(env.rel["v_normal"]), float(env.rel["v_planar"])])
                    if seed in frames_for and env.observer.last_frame is not None:
                        small = cv2.resize(env.observer.last_frame, (464, 400), interpolation=cv2.INTER_AREA)
                        jpgs.append(np.frombuffer(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], np.uint8))
                    elif seed in frames_for:
                        jpgs.append(np.zeros(0, np.uint8))
                obs, reward, done, info = env.step(action, mode)
        except Exception as error:
            env.world = None
            print("error", seed, repr(error), flush=True)
            continue
        outcome = dict(seed=seed, level=level, strict=bool(info.get("strict", False)), outcome=info.get("outcome"),
                       td_vn=abs(info.get("td_vn", 9.)), td_vt=info.get("td_vxy", 9.), td_tilt=info.get("td_tilt", 99.),
                       time=info.get("time"), detection_rate=env.observer.detections/max(env.observer.frames, 1))
        arrays = {k: np.asarray(v, np.float32 if k not in ("mode", "valid", "aligned") else np.int8) for k, v in rows.items()}
        frames = np.empty(len(jpgs), object)
        frames[:] = jpgs
        np.savez_compressed(path, outcome=json.dumps(outcome), frames=frames, **arrays)
        print(seed, level, outcome["outcome"], outcome["strict"], round(outcome["detection_rate"], 2), flush=True)
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/validity")
    parser.add_argument("--count", type=int, default=100, help="flights per level")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--frames", type=int, default=8, help="flights per level whose fisheye frames are kept")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for level in (1, 2, 3):
        seeds = [SEED_BASE + 1000*level + i for i in range(args.count)]
        keep = set(seeds[:args.frames])
        for w in range(args.workers):
            jobs.append((seeds[w::args.workers], float(level), keep, args.out))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(job, jobs, chunksize=1)


if __name__ == "__main__":
    main()
