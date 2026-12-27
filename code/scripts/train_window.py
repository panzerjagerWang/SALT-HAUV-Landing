"""Fit the commit critic to touchdown outcomes of randomly timed commits."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hauvland.window import CommitCritic


def auc(score, label):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    pos = label > .5
    return float((rank[pos].sum() - pos.sum()*(pos.sum() + 1)/2)/(pos.sum()*(~pos).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    window = np.concatenate([np.load(p)["window"] for p in args.data])
    label = np.concatenate([np.load(p)["label"] for p in args.data])
    n = len(label)
    order = rng.permutation(n)
    cut = int(.85*n)
    train, val = order[:cut], order[cut:]
    x, y = torch.from_numpy(window), torch.from_numpy(label[:, 0])
    model = CommitCritic(window.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state = -1., None
    for epoch in range(args.epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(train))
        for i in range(0, len(perm), 128):
            idx = perm[i:i+128]
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = torch.sigmoid(model(x[val])).numpy()
        a = auc(score, label[val, 0])
        if a > best:
            best, best_state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(x[val])).numpy()
    yv = label[val, 0]
    report = dict(samples=n, strict_rate=float(label[:, 0].mean()), val_auc=best, deciles=[])
    edges = np.quantile(score, np.linspace(0, 1, 6))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (score >= lo) & (score <= hi)
        report["deciles"].append(dict(score=[float(lo), float(hi)], strict=float(yv[sel].mean()), n=int(sel.sum())))
    for level in (1, 2, 3):
        sel = (label[val, 5] > level - .5) & (label[val, 5] <= level + .5)
        if sel.sum() > 20:
            report[f"auc_level_{level}"] = auc(score[sel], yv[sel])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
