"""Fit the wait-or-commit values to logged flights with exploratory commit times.

q_commit regresses on the outcome of the committed descent (option return, no bootstrapping).
q_wait bootstraps on the larger of the two values at the next decision (Q-learning), with a
target network. Episodes that time out while waiting end with a value of zero.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hauvland.window import WaitCommitQ, WINDOW, HORIZON_STEPS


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
    parser.add_argument("--updates", type=int, default=30000)
    parser.add_argument("--n-step", type=int, default=5, help="decisions of waiting summed in the wait target")
    parser.add_argument("--gamma", type=float, default=.998)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    obs, mode, aligned, episode, step, info = [], [], [], [], [], []
    offset = 0
    for path in args.data:
        d = np.load(path)
        obs.append(d["seq_obs"]); mode.append(d["seq_mode"]); aligned.append(d["seq_aligned"])
        episode.append(d["seq_episode"] + offset); step.append(d["seq_step"]); info.append(d["info"])
        offset += len(d["info"])
    obs, mode, aligned = np.concatenate(obs), np.concatenate(mode), np.concatenate(aligned)
    episode, step, info = np.concatenate(episode), np.concatenate(step), np.concatenate(info)
    n = len(obs)
    start = np.concatenate([[0], np.flatnonzero(np.diff(episode)) + 1])
    first = np.zeros(n, np.int64)
    first[start] = start
    first = np.maximum.accumulate(first)
    last = np.concatenate([start[1:] - 1, [n - 1]])
    end = np.zeros(n, np.int64)
    end[start] = last
    end = np.maximum.accumulate(end)
    strict = info[episode, 0]
    # For every COMMIT step: the step where its descent ends, and whether it ends in the touchdown (episode end).
    segment = np.arange(n)
    touchdown = np.zeros(n, np.float32)
    for i in range(n - 1, -1, -1):
        if mode[i] > .5:
            if i == end[i]:
                segment[i], touchdown[i] = i, 1.
            elif mode[i + 1] > .5:
                segment[i], touchdown[i] = segment[i + 1], touchdown[i + 1]
            else:
                segment[i], touchdown[i] = i + 1, 0.
    held = rng.random(len(info)) < .12                        # validation episodes
    dev = args.device
    t = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=dev)
    obs_t, first_t, end_t = t(obs), t(first, torch.long), t(end, torch.long)
    mode_t, aligned_t, strict_t, step_t = t(mode), t(aligned), t(strict), t(step)
    segment_t, touchdown_t = t(segment, torch.long), t(touchdown)
    # For every WAIT step: the first later step that is a commit, or the last step of the episode.
    wait_end = np.arange(n)
    for i in range(n - 1, -1, -1):
        if mode[i] < .5:
            wait_end[i] = i if i == end[i] else (i + 1 if mode[i + 1] > .5 else wait_end[i + 1])
    wait_end_t = t(wait_end, torch.long)
    offsets = torch.arange(WINDOW - 1, -1, -1, device=dev)

    def window(index):
        return obs_t[torch.maximum(index[:, None] - offsets[None], first_t[index][:, None])]

    train_idx = t(np.flatnonzero(~held[episode]), torch.long)
    val_idx = t(np.flatnonzero(held[episode]), torch.long)
    net = WaitCommitQ(obs.shape[1]).to(dev)
    target = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    for update in range(args.updates):
        index = train_idx[torch.randint(0, len(train_idx), (512,), device=dev)]
        q_commit, q_wait = net(window(index), step_t[index]/HORIZON_STEPS)
        committed = mode_t[index] > .5
        # COMMIT steps: the return of the option. A descent that runs to the touchdown gives its outcome.
        # A descent that was waved off gives the discounted value at the wave-off.
        stop = segment_t[index]
        with torch.no_grad():
            c, w = target(window(stop), step_t[stop]/HORIZON_STEPS)
            value_stop = torch.maximum(torch.sigmoid(c), torch.sigmoid(w))
            y_commit = torch.where(touchdown_t[index] > .5, strict_t[index],
                                   args.gamma**(step_t[stop] - step_t[index])*value_stop)
        loss_commit = (F.binary_cross_entropy_with_logits(q_commit, y_commit, reduction="none")*committed).sum() \
            / committed.sum().clamp(min=1.)
        # WAIT steps: the best of the two values one decision later, or zero when the episode ends waiting.
        # n decisions ahead, but not past the end of the waiting segment (the next commit or the episode end).
        nxt = torch.minimum(index + args.n_step, wait_end_t[index])
        with torch.no_grad():
            c, w = target(window(nxt), step_t[nxt]/HORIZON_STEPS)
            c, w = torch.sigmoid(c), torch.sigmoid(w)
            allowed = (aligned_t[nxt] > .5) | (mode_t[nxt] > .5)
            best = torch.where(allowed, torch.maximum(c, w), w)
            terminal = ((index == end_t[index]) | ((nxt == end_t[index]) & (mode_t[nxt] < .5))).float()
            y = args.gamma**(step_t[nxt] - step_t[index]).clamp(min=1.)*(1. - terminal)*best
        waiting = ~committed
        loss_wait = (F.binary_cross_entropy_with_logits(q_wait, y, reduction="none")*waiting).sum()/waiting.sum().clamp(min=1.)
        opt.zero_grad()
        (loss_commit + loss_wait).backward()
        opt.step()
        with torch.no_grad():
            for p, pt in zip(net.parameters(), target.parameters()):
                pt.lerp_(p, .02)
    net.eval()
    with torch.no_grad():
        commit_steps = val_idx[(mode_t[val_idx] > .5) & (torch.cat([torch.ones(1, device=dev), mode_t[val_idx][:-1]]) < .5)]
        score = torch.sigmoid(net(window(commit_steps), step_t[commit_steps]/HORIZON_STEPS)[0]).cpu().numpy()
        label = strict_t[commit_steps].cpu().numpy()
        level = info[episode[commit_steps.cpu().numpy()], 3]
    report = dict(episodes=int(len(info)), decisions=int(n), strict_rate=float(info[:, 0].mean()),
                  timeout_rate=float(info[:, 2].mean()), val_commits=int(len(label)), val_auc=auc(score, label))
    for lv in (1, 2, 3):
        sel = (level > lv - .5) & (level <= lv + .5)
        if sel.sum() > 30:
            report[f"auc_level_{lv}"] = auc(score[sel], label[sel])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
