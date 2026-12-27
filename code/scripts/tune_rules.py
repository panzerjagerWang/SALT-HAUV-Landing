"""Coarse-to-fine tuning of the rule baselines on development seeds."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate
from hauvland.scenario import SEED_SETS

GRIDS = dict(
    track=[dict(descent=[.2, .3, .4], kp=[1.2, 2.0]), dict(align=[.15, .25], kz=[1.5, 2.5])],
    gate=[dict(descent=[.2, .3, .4], lead=[.3, .45, .6]), dict(kp=[1.5, 2.5], tilt_commit=[4., 6.]),
          dict(align=[.15, .25], tilt_abort=[8., 12.])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule", required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="runs/tune_rules")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = SEED_SETS["dev"] + 50_000         # tuning seeds, apart from the checkpoint-selection seeds
    jobs = [(base + int(1000*level) + k, level) for level in (2., 3.) for k in range(args.count)]
    best, log = {}, (out / f"{args.rule}.jsonl").open("a")
    for stage in GRIDS[args.rule]:
        keys = list(stage)
        results = []
        for values in itertools.product(*[stage[k] for k in keys]):
            kwargs = dict(best, **dict(zip(keys, values)))
            rows = evaluate(dict(kind="rule", name=args.rule, kwargs=kwargs), jobs, args.workers)
            strict = sum(r["strict"] for r in rows)/len(rows)
            landed = sum(r["outcome"] == "landed" for r in rows)/len(rows)
            bad = sum(r["outcome"] in ("strike", "upset", "ditch") for r in rows)/len(rows)
            results.append((strict, landed, kwargs))
            log.write(json.dumps(dict(kwargs=kwargs, strict=strict, landed=landed, accident=bad)) + "\n")
            log.flush()
            print(f"{kwargs} strict {strict:.3f} landed {landed:.3f} accident {bad:.3f}", flush=True)
        best = max(results, key=lambda r: (r[0], r[1]))[2]
        print("stage best:", best, flush=True)
    (out / f"{args.rule}_best.json").write_text(json.dumps(best))


if __name__ == "__main__":
    main()
