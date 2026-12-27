"""A commit critic trained on touchdown outcomes, and the controller that waits for its window.

The critic reads the observation window at a decision time and returns the probability that a
commit made now ends in a strict touchdown. It is fitted to the outcomes of commits made at
random times (Monte Carlo targets, no bootstrapping). The controller holds the guard clearance
until that probability exceeds a threshold.
"""
import numpy as np
import torch
import torch.nn as nn

WINDOW = 16


class CommitCritic(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.embed = nn.Linear(obs_dim, 48)
        self.gru = nn.GRU(48, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + obs_dim, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 1))

    def forward(self, window):
        _, h = self.gru(torch.relu(self.embed(window)))
        return self.head(torch.cat([h[-1], window[:, -1]], -1)).squeeze(-1)


class WindowController:
    """Zero residual over the tracking prior, with the commit critic deciding WAIT or COMMIT.

    The vehicle waits at the guard clearance until the critic value of a commit reaches the commit
    threshold. During the descent it waves off when the value of continuing falls below the
    wave-off threshold, as long as the clearance still allows it. After `patience` seconds the
    commit threshold falls linearly, so that the time limit is not spent waiting.
    """
    free = True

    def __init__(self, critic, threshold, repeat=5, align=.2, patience=20., abort=0., floor=.12, single_frame=False,
                 dither_guard=False, waveoff_until=30., hold_late=False):
        self.critic, self.threshold, self.repeat, self.align = critic, threshold, repeat, align
        self.patience, self.abort, self.floor, self.single_frame = patience, abort, floor, single_frame
        # dither_guard lowers the wave-off threshold to the falling commit threshold (variant V1);
        # waveoff_until is the time after which the wave-off is switched off (30 s in SALT).
        self.dither_guard, self.waveoff_until = dither_guard, waveoff_until
        # hold_late allows the wave-off only while the falling
        # commit threshold is at least the wave-off threshold (until 24.1 s for 0.94 and 0.7), so a later commit is held to
        # the touchdown and the commit and wave-off cycles of the earlier rule cannot occur.
        self.hold_late = hold_late
        self.reset()

    def reset(self):
        self.history = []
        self.count, self.last, self.mode, self.decided = 0, None, 0, True
        self.probability, self.aborts = 0., 0
        self.events = []

    def act(self, env, obs):
        self.decided = self.count % self.repeat == 0
        self.count += 1
        if self.decided:
            self.history.append(obs)
            last = len(self.history) - 1
            index = [last]*WINDOW if self.single_frame else [max(last - k, 0) for k in range(WINDOW - 1, -1, -1)]
            window = torch.from_numpy(np.stack([self.history[i] for i in index]))[None]
            with torch.no_grad():
                self.probability = float(torch.sigmoid(self.critic(window))[0])
            est = env.est
            threshold = self.threshold
            if self.patience is not None:
                elapsed = self.count*.04
                threshold *= float(np.clip((36. - elapsed)/(36. - self.patience), 0., 1.))
            abort = min(self.abort, threshold) if self.dither_guard else self.abort
            if self.mode == 0:
                aligned = est["valid"] and np.hypot(est["position"][0], est["position"][1]) < self.align
                if aligned and self.probability >= threshold:
                    self.mode = 1
                    self.events.append((round(self.count*.04, 3), "commit", self.probability, float(-est["position"][2] - .14)))
            elif self.abort > 0. and est["valid"] and -est["position"][2] - .14 > self.floor \
                    and self.probability < abort and self.count*.04 < self.waveoff_until \
                    and not (self.hold_late and threshold < self.abort):
                self.mode = 0
                self.aborts += 1
                self.events.append((round(self.count*.04, 3), "wave_off", self.probability, float(-est["position"][2] - .14)))
            self.last = (np.zeros(3), self.mode)
        return self.last


HORIZON_STEPS = 200.          # decisions in the 40 s limit


class WaitCommitQ(nn.Module):
    """Two values from the observation window and the elapsed time.

    q_commit is the probability that a commit made now ends in a strict touchdown. It is fitted
    to the outcome of the whole descent (the return of the COMMIT option). q_wait is the
    discounted best such probability that waiting can still reach, fitted by bootstrapping.
    """

    def __init__(self, obs_dim, hidden=96):
        super().__init__()
        self.embed = nn.Linear(obs_dim, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(hidden + obs_dim + 1, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.commit = nn.Linear(64, 1)
        self.wait = nn.Linear(64, 1)

    def forward(self, window, elapsed):
        """window: (batch, WINDOW, obs). elapsed: (batch,) fraction of the time limit. Returns logits of both values."""
        _, h = self.gru(torch.relu(self.embed(window)))
        x = self.trunk(torch.cat([h[-1], window[:, -1], elapsed[:, None]], -1))
        return self.commit(x).squeeze(-1), self.wait(x).squeeze(-1)


def window_of(history, step):
    index = [max(step - k, 0) for k in range(WINDOW - 1, -1, -1)]
    return np.stack([history[i] for i in index])


@torch.no_grad()
def greedy_commit(net, history, step, margin=0.):
    """True when committing now is worth at least as much as waiting."""
    window = torch.from_numpy(window_of(history, step))[None]
    q_commit, q_wait = net(window, torch.tensor([step/HORIZON_STEPS], dtype=torch.float32))
    return bool(torch.sigmoid(q_commit)[0] >= torch.sigmoid(q_wait)[0] + margin)


class WaitCommitController:
    """Zero residual over the tracking prior. Commits when the commit value reaches the wait value."""
    free = True

    def __init__(self, net, repeat=5, align=.2, margin=0., abort=False, abort_margin=.05):
        self.net, self.repeat, self.align, self.margin = net, repeat, align, margin
        self.abort, self.abort_margin = abort, abort_margin
        self.reset()

    def reset(self):
        self.history = []
        self.count, self.last, self.mode, self.decided = 0, None, 0, True
        self.aborts = 0

    def act(self, env, obs):
        self.decided = self.count % self.repeat == 0
        self.count += 1
        if self.decided:
            self.history.append(obs)
            est = env.est
            step = len(self.history) - 1
            if self.mode == 0:
                aligned = est["valid"] and np.hypot(est["position"][0], est["position"][1]) < self.align
                if aligned and greedy_commit(self.net, self.history, step, self.margin):
                    self.mode = 1
            elif self.abort and est["valid"] and -est["position"][2] - .14 > .12:
                # Wave off when waiting has become worth more than continuing the descent.
                if not greedy_commit(self.net, self.history, step, -self.abort_margin):
                    self.mode = 0
                    self.aborts += 1
            self.last = (np.zeros(3), self.mode)
        return self.last
