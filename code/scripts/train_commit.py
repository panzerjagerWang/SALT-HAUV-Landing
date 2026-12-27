"""Fit the commit critic to the outcomes of whole descents (option returns, no bootstrapping).

Every decision step of a committed descent is a sample: its observation window and whether the
descent ended in a strict touchdown. The critic therefore values both starting a descent and
continuing one. Validation is by episode and the weights with the best validation AUC are kept.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hauvland.window import CommitCritic, WINDOW


def auc(score, label):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    pos = label > .5
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float("nan")
    return float((rank[pos].sum() - pos.sum()*(pos.sum() + 1)/2)/(pos.sum()*(~pos).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--single-frame", action="store_true", help="ablation: no history, the window repeats the present frame")
    parser.add_argument("--max-episodes", type=int, default=0, help="ablation: use only the first episodes of the data")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    obs, mode, episode, info, offset = [], [], [], [], 0
    for path in args.data:
        d = np.load(path)
        obs.append(d["seq_obs"]); mode.append(d["seq_mode"]); episode.append(d["seq_episode"] + offset); info.append(d["info"])
        offset += len(d["info"])
    obs, mode, episode, info = np.concatenate(obs), np.concatenate(mode), np.concatenate(episode), np.concatenate(info)
    if args.max_episodes:
        keep = episode < args.max_episodes
        obs, mode, episode, info = obs[keep], mode[keep], episode[keep], info[:args.max_episodes]
    n = len(obs)
    start = np.concatenate([[0], np.flatnonzero(np.diff(episode)) + 1])
    first = np.zeros(n, np.int64)
    first[start] = start
    first = np.maximum.accumulate(first)
    strict = info[episode, 0]
    onset = (mode > .5) & (np.concatenate([[0], mode[:-1]]) < .5)        # the commit instant
    held = rng.random(len(info)) < .15
    dev = args.device
    t = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=dev)
    obs_t, first_t, strict_t = t(obs), t(first, torch.long), t(strict)
    offsets = torch.arange(WINDOW - 1, -1, -1, device=dev)

    def window(index):
        if args.single_frame:
            return obs_t[index][:, None].expand(-1, WINDOW, -1)
        return obs_t[torch.maximum(index[:, None] - offsets[None], first_t[index][:, None])]

    train_idx = t(np.flatnonzero((mode > .5) & ~held[episode]), torch.long)
    val_all = t(np.flatnonzero((mode > .5) & held[episode]), torch.long)
    val_onset = t(np.flatnonzero(onset & held[episode]), torch.long)
    net = CommitCritic(obs.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state, history = -1., None, []
    for epoch in range(args.epochs):
        net.train()
        perm = train_idx[torch.randperm(len(train_idx), device=dev)]
        for i in range(0, len(perm), 256):
            index = perm[i:i+256]
            loss = F.binary_cross_entropy_with_logits(net(window(index)), strict_t[index])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = torch.sigmoid(net(window(val_onset))).cpu().numpy()
        a = auc(score, strict_t[val_onset].cpu().numpy())
        history.append(a)
        if a > best:
            best, best_state = a, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        score = torch.sigmoid(net(window(val_onset))).cpu().numpy()
        score_all = torch.sigmoid(net(window(val_all))).cpu().numpy()
    label = strict_t[val_onset].cpu().numpy()
    level = info[episode[val_onset.cpu().numpy()], 3]
    report = dict(episodes=int(len(info)), commit_steps=int(len(train_idx) + len(val_all)), strict_rate=float(info[:, 0].mean()),
                  val_onsets=int(len(label)), val_auc_onset=best, val_auc_all_steps=auc(score_all, strict_t[val_all].cpu().numpy()),
                  auc_by_epoch=history, quintiles=[])
    edges = np.quantile(score, np.linspace(0, 1, 6))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (score >= lo) & (score <= hi)
        report["quintiles"].append(dict(score=[float(lo), float(hi)], strict=float(label[sel].mean()), n=int(sel.sum())))
    for lv in (1, 2, 3):
        sel = (level > lv - .5) & (level <= lv + .5)
        if sel.sum() > 30:
            report[f"auc_level_{lv}"] = auc(score[sel], label[sel])
            report[f"score_p50_p90_level_{lv}"] = [float(x) for x in np.quantile(score[sel], [.5, .9])]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "auc_by_epoch"}))


if __name__ == "__main__":
    main()
