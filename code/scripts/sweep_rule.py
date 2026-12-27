"""Evaluate one rule over a list of parameter overrides on the tuning seeds."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule", required=True)
    parser.add_argument("--base", default="{}")
    parser.add_argument("--variants", required=True, help="JSON list of overrides")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    jobs = [(950_000 + int(1000*level) + k, level) for level in (2., 3.) for k in range(args.count)]
    base = json.loads(args.base)
    for override in json.loads(args.variants):
        kwargs = dict(base, **override)
        rows = evaluate(dict(kind="rule", name=args.rule, kwargs=kwargs), jobs, args.workers)
        s = lambda level: sum(r["strict"] for r in rows if r["level"] == level)/args.count
        line = dict(kwargs=kwargs, strict_2=s(2.), strict_3=s(3.), landed=sum(r["outcome"] == "landed" for r in rows)/len(rows),
                    time=sum(r.get("time", 40.) for r in rows)/len(rows))
        print(json.dumps(line), flush=True)
        if args.out:
            with open(args.out, "a") as handle:
                handle.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
