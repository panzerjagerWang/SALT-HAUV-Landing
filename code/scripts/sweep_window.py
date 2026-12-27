"""Evaluate the window controller over thresholds on the tuning seeds."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate

CONFIG = '{"residual": true, "base_lead": 0.6, "residual_scale": [0.0, 0.0, 0.0]}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic", required=True)
    parser.add_argument("--variants", required=True, help="JSON list of {threshold, abort, patience}")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--levels", default="2,3")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    levels = [float(x) for x in args.levels.split(",")]
    jobs = [(950_000 + int(1000*level) + k, level) for level in levels for k in range(args.count)]
    for variant in json.loads(args.variants):
        spec = dict(kind="window", path=args.critic, **variant)
        rows = evaluate(spec, jobs, args.workers, CONFIG)
        line = dict(variant=variant, landed=sum(r["outcome"] == "landed" for r in rows)/len(rows),
                    accident=sum(r["outcome"] in ("strike", "upset", "ditch") for r in rows)/len(rows),
                    timeout=sum(r["outcome"] == "timeout" for r in rows)/len(rows),
                    time=sum(r.get("time", 40.) for r in rows)/len(rows))
        for level in levels:
            line[f"strict_{level:g}"] = sum(r["strict"] for r in rows if r["level"] == level)/args.count
        print(json.dumps(line), flush=True)
        if args.out:
            with open(args.out, "a") as handle:
                handle.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
