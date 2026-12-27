"""Fly one controller on listed scenarios and save a full time history of each flight (npz).

The history holds the poses of the vehicle and the vessel, the deck estimate, the command,
the mode and the landing quantities at the decision rate. Figures and renders read these files.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import build
from hauvland import scenario as S
from hauvland.env import LandingEnv, TaskConfig


def quat(R):
    from hauvland.px4_sitl_pilot import quat_wxyz
    return quat_wxyz(R)


def setpoint(env, action, mode):
    """Velocity setpoint in the inertial frame that env.step will send for this action (same lines as env.step)."""
    cfg = env.cfg
    action = np.clip(np.asarray(action, float), -1., 1.)
    if cfg.residual:
        command = env.base_velocity() + action*np.asarray(cfg.residual_scale)
        command[:2] = np.clip(command[:2], -cfg.v_xy, cfg.v_xy)
        command[2] = float(np.clip(command[2], -cfg.v_down, cfg.v_up))
    else:
        command = np.array([action[0]*cfg.v_xy, action[1]*cfg.v_xy, action[2]*(cfg.v_up if action[2] > 0. else cfg.v_down)])
    if int(mode) == 0:
        command[2] = env.guard_velocity()
    return env.own["Rh"] @ command


def fly(env, controller, scenario):
    obs = env.reset(scenario, reseed=True)
    controller.reset()
    keys = ("t", "pu", "qu", "vu", "pd", "qd", "vd", "wd", "r", "v_rel", "tilt", "deck_tilt", "clearance", "v_normal",
            "v_planar", "est_position", "est_velocity", "est_normal", "est_valid", "action", "mode", "wind", "rotor",
            "feet", "eta", "reward", "critic", "command", "deck_lead")
    log = {k: [] for k in keys}
    done = False
    while not done:
        action, mode = controller.act(env, obs)
        world = env.world
        command = setpoint(env, action, mode)
        pu, Ru, vu, _ = world.body("uav")
        pb, Rb, vb, wb = world.body("usv")
        pd, Rd, vd, wd = world.deck()
        rel = env.rel
        row = dict(t=world.time - env.t0, pu=pu, qu=quat(Ru), vu=vu, pd=pb, qd=quat(Rb), vd=vd, wd=wd, r=rel["r"],
                   v_rel=rel["v_rel"], tilt=rel["tilt_deg"], deck_tilt=rel["deck_tilt_deg"], clearance=rel["clearance"],
                   v_normal=rel["v_normal"], v_planar=rel["v_planar"], est_position=env.est["position"],
                   est_velocity=env.est["velocity"], est_normal=env.est["normal"], est_valid=float(env.est["valid"]),
                   action=np.asarray(action, float), mode=mode, wind=getattr(world, "wind", np.zeros(3)),
                   rotor=world.rotor_speed.copy(), feet=world.contacts_now()[0].astype(float),
                   eta=world.wave_eta(pd[0], pd[1]), critic=float(getattr(controller, "probability", np.nan)),
                   command=command, deck_lead=np.full(3, np.nan) if env.deck_lead is None else np.asarray(env.deck_lead, float).copy())
        obs, reward, done, info = env.step(action, mode)
        row["reward"] = reward
        for k in keys:
            log[k].append(row[k])
    # rest phase after the motor cut is inside the last step, add the final poses
    world = env.world
    pu, Ru, vu, _ = world.body("uav")
    pb, Rb, _, _ = world.body("usv")
    final = dict(pu=pu, qu=quat(Ru), pd=pb, qd=quat(Rb))
    return {k: np.asarray(v) for k, v in log.items()}, info, final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy")
    parser.add_argument("--window", help="commit critic weights (window controller)")
    parser.add_argument("--threshold", type=float, default=.94)
    parser.add_argument("--wave-off", type=float, default=.7)
    parser.add_argument("--hold-late", action="store_true", help="no wave-off once the commit threshold is below the wave-off threshold")
    parser.add_argument("--rule")
    parser.add_argument("--random-delay", type=float, default=None, help="control: commit after a random delay up to this many seconds")
    parser.add_argument("--kwargs", default="{}")
    parser.add_argument("--config", default="{}")
    parser.add_argument("--seeds", required=True, help="comma list of seed:level")
    parser.add_argument("--pilot", default="replica")
    parser.add_argument("--vision", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = TaskConfig(**json.loads(args.config))
    spec = dict(kind="policy", path=args.policy) if args.policy else dict(kind="rule", name=args.rule, kwargs=json.loads(args.kwargs))
    if args.random_delay is not None:
        spec = dict(kind="random", max_delay=args.random_delay)
    if args.window:
        spec = dict(kind="window", path=args.window, threshold=args.threshold, abort=args.wave_off, patience=20., hold_late=args.hold_late)
    env = LandingEnv(config, seed=0, pilot=args.pilot, vision=args.vision)
    controller = build(spec, config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in args.seeds.split(","):
        seed, level = item.split(":")
        scenario = S.sample(int(seed), float(level))
        log, info, final = fly(env, controller, scenario)
        info["wave_offs"] = int(getattr(controller, "aborts", 0))
        np.savez_compressed(out / f"flight_{seed}.npz", **log, **{"final_" + k: v for k, v in final.items()},
                            info=json.dumps(info, default=float), scenario=json.dumps(scenario.as_dict()))
        print(seed, info["outcome"], "strict", info["strict"], f"t {info['time']:.1f}", "wave-offs", info["wave_offs"], flush=True)
    env.close()


if __name__ == "__main__":
    main()
