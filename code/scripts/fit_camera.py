"""Characterize the tag-pose error of the fisheye pipeline over real approach geometry.

Poses come from flights of the tracking rule. Each pose is rendered twice, once with the
estimator's own camera model and once with a camera perturbed within the image-circle fit
residual. The first pass gives the frame-to-frame noise, the second adds the calibration bias.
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


def collect(args):
    seed, level, stride, condition = args
    import cv2
    cv2.setNumThreads(1)
    from hauvland import scenario as S
    from hauvland import vision as V
    from hauvland.baselines import TrackDescend
    from hauvland.env import LandingEnv, TaskConfig
    cfg = TaskConfig()
    env = LandingEnv(cfg, seed=seed)
    pilot = TrackDescend(cfg)
    env.reset(S.sample(seed, level), reseed=True)
    rng = np.random.default_rng([seed, 99])
    nominal = V.Fisheye()
    cameras = (nominal, nominal.perturbed(rng, condition))
    renderers = [V.DeckRenderer(c, seed=seed) for c in cameras]
    estimator = V.TagPoseEstimator(nominal)
    rows, done, step = [], False, 0
    while not done:
        _, _, done, info = env.step(*pilot.act(env.est, env.own))
        step += 1
        if step % stride or env.cut:
            continue
        pu, Ru, _, _ = env.world.body("uav")
        pd, Rd, _, _ = env.world.deck()
        R, p = V.camera_pose_in_deck(pu, Ru, pd, Rd)
        truth_t = R.T @ -p                      # deck origin in the camera frame
        truth_n = R.T[:, 2]
        row = [seed, level, step, *truth_t, *truth_n]
        for renderer in renderers:
            estimator.last = None
            result = estimator.estimate(renderer.render(R, p))
            if result is None:
                row += [0.]*8
            else:
                row += [1., len(result["tags"]), *result["t"], *result["R"][:, 2]]
        rows.append(row)
    env.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20, help="per level")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="runs/camera_fit")
    parser.add_argument("--condition", default="calibrated")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(800_000 + 1000*level + k, float(level), args.stride, args.condition) for level in (1, 2, 3) for k in range(args.episodes)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [row for chunk in pool.map(collect, jobs, chunksize=1) for row in chunk]
    data = np.array(rows)
    np.save(out / "samples.npy", data)
    truth_t, truth_n = data[:, 3:6], data[:, 6:9]
    distance = np.linalg.norm(truth_t, axis=1)
    bins = [0., .3, .6, 1., 1.5, 2., 3., 4., 6.]
    report = dict(samples=len(data), bins=bins, passes={})
    for name, offset in (("exact", 9), ("perturbed", 17)):
        ok = data[:, offset] > 0
        t, n = data[:, offset+2:offset+5], data[:, offset+5:offset+8]
        est_distance = np.linalg.norm(t, axis=1)
        direction = truth_t/distance[:, None]
        cosine = np.clip(np.sum(t*direction, 1)/np.maximum(est_distance, 1e-9), -1., 1.)
        bearing = np.arccos(cosine)
        scale = est_distance/distance
        tilt = np.arccos(np.clip(np.sum(n*truth_n, 1), -1., 1.))
        table = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (distance >= lo) & (distance < hi)
            good = sel & ok
            if sel.sum() == 0:
                continue
            q = lambda v: [float(x) for x in np.percentile(v[good], [50, 90])] if good.sum() else [None, None]
            table.append(dict(range=[lo, hi], n=int(sel.sum()), detected=float(ok[sel].mean()),
                              tags=float(data[good, offset+1].mean()) if good.sum() else 0.,
                              bearing_rad=q(bearing), scale_error=q(np.abs(scale - 1.)), tilt_rad=q(tilt),
                              bearing_rms=float(np.sqrt(np.mean(bearing[good]**2))) if good.sum() else None,
                              scale_rms=float(np.sqrt(np.mean((scale[good] - 1.)**2))) if good.sum() else None,
                              tilt_rms=float(np.sqrt(np.mean(tilt[good]**2))) if good.sum() else None))
        report["passes"][name] = table
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for name, table in report["passes"].items():
        print(name)
        for row in table:
            f = lambda v: "  -  " if v is None else f"{v:.4f}"
            print(f"  {row['range'][0]:.1f}-{row['range'][1]:.1f} m n {row['n']:5d} detected {row['detected']:.2f} tags {row['tags']:.1f} "
                  f"bearing rms {f(row['bearing_rms'])} rad scale rms {f(row['scale_rms'])} tilt rms {f(row['tilt_rms'])} rad")


if __name__ == "__main__":
    main()
