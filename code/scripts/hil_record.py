"""Fly listed hardware-in-the-loop flights on the Pixhawk 6C and save the full time history of each valid flight.

Same rules as hil_block.py (lock, PAUSE file, void flights flown again, no parameter written). The histories
(flight_<method>_<seed>.npz, the format of record.py) feed the process figure and the renders.

The block holds /tmp/pixhawk6c.lock (non-blocking), checks the PAUSE file first, dumps the
board parameters before and after, and writes no parameter.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build
from hauvland import scenario as S
from hauvland.env import LandingEnv, TaskConfig
from hauvland.px4_hil_pilot import dump_params
from record import fly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--methods", required=True, help="JSON list of {name, kind, path|name, kwargs, config}")
    parser.add_argument("--jobs", required=True, help="comma list of seed:level")
    parser.add_argument("--pause", default="runs/hil/PAUSE")
    parser.add_argument("--lock", default="/tmp/pixhawk6c.lock")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.pause).exists():
        print("PAUSE file present, block not flown")
        return 3
    lock = open(args.lock, "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("board lock is held by another job, block not flown")
        return 4
    methods = json.loads(args.methods)
    jobs = [(int(a), float(b)) for a, b in (item.split(":") for item in args.jobs.split(","))]
    envs, controllers = {}, {}
    pilot = None
    log = (out / f"{args.name}.jsonl").open("a")
    try:
        for m in methods:
            config = TaskConfig(gain_spread=0., **m.get("config", {}))
            env = LandingEnv(config, seed=0, pilot="hil")
            env.pilot = pilot
            envs[m["name"]] = env
            if m["kind"] == "rule":
                spec = dict(kind="rule", name=m["rule"], kwargs=m.get("kwargs", {}))
            else:
                spec = {k: v for k, v in m.items() if k not in ("name", "config")}
            controllers[m["name"]] = build(spec, config)
        order = 0
        for seed, level in jobs:
            # The order of the methods rotates from flight to flight.
            names = [m["name"] for m in methods]
            names = names[order % len(names):] + names[:order % len(names)]
            order += 1
            for name in names:
                env = envs[name]
                for attempt in range(3):
                    # A flight is void when the takeover fails, PX4 disarms, or the tick timing is poor. It is flown again.
                    env.pilot = pilot
                    t0 = time.time()
                    try:
                        scenario = S.sample(seed, level)
                        trace, info, final = fly(env, controllers[name], scenario)
                        info["wave_offs"] = int(getattr(controllers[name], "aborts", 0))
                        pilot = env.pilot
                        timing = pilot.timing()
                        info.update(method=name, wall=time.time() - t0, timing=timing, calibration=pilot.sim_calibration,
                                    takeover=pilot.takeover_check, messages=pilot.messages[-6:], attempt=attempt)
                        if timing["late_p99_ms"] > 20.:
                            info.update(void_outcome=info["outcome"], outcome="void", error="tick timing", strict=False)
                    except Exception as error:
                        pilot = env.pilot
                        info = dict(outcome="void", error=repr(error), seed=seed, level=level, method=name, strict=False,
                                    wall=time.time() - t0, attempt=attempt,
                                    messages=pilot.messages[-8:] if pilot is not None else [])
                        try:
                            env.world.close()
                        except Exception:
                            pass
                        env.world = None
                    if info["outcome"] != "void":
                        np.savez_compressed(out / f"flight_{name}_{seed}.npz", **trace, **{"final_" + k: v for k, v in final.items()},
                                            info=json.dumps(info, default=float), scenario=json.dumps(scenario.as_dict()))
                    log.write(json.dumps(info, default=float) + "\n")
                    log.flush()
                    print(name, seed, level, info["outcome"], "strict", info.get("strict"), f"wall {info['wall']:.0f} s",
                          "late p99 %.2f ms" % info["timing"]["late_p99_ms"] if "timing" in info else info.get("error"),
                          info.get("takeover", ""), flush=True)
                    if info["outcome"] != "void":
                        break
        if pilot is not None and pilot.link is not None:
            params = dump_params(pilot.link)
            (out / f"{args.name}.board_after.json").write_text(json.dumps(dict(count=len(params), params=params), indent=0))
            print("parameters after the block:", len(params))
    finally:
        if pilot is not None:
            pilot.close()
        for env in envs.values():
            env.pilot = None
            if env.world is not None:
                env.world.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
