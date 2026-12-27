"""Networks of the landing policy.

The actor reads a window of past observations through a GRU. It has a Gaussian head for the
velocity command of each mode and, in the hybrid variant, a categorical head that selects
WAIT or COMMIT. A forecast head on the same encoder predicts the deck motion ahead. The
critics are feed-forward and read the privileged state, so they are used in training only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5., 1.
WINDOW, STRIDE = 16, 1                # observations at the policy rate (5 Hz): 3.2 s of history
FORECAST_HORIZONS = (1, 3, 5)        # policy steps ahead: 0.2, 0.6 and 1.0 s
FORECAST_DIM = 8                     # deck displacement (3), deck velocity (3), deck normal (2)
WAIT, COMMIT = 0, 1


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim=3, hidden=128, modes=2, forecast=True, stay_bias=3.):
        super().__init__()
        self.obs_dim, self.act_dim, self.modes = obs_dim, act_dim, modes
        self.stay_bias = stay_bias       # prior towards keeping the present mode (the second last observation entry)
        self.embed = nn.Linear(obs_dim, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(hidden + obs_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.mean = nn.Linear(128, act_dim*modes)
        self.log_std = nn.Linear(128, act_dim*modes)
        # The policy starts as the zero command with small noise, so a residual task starts at its prior.
        with torch.no_grad():
            self.mean.weight.mul_(.01)
            self.mean.bias.zero_()
            self.log_std.weight.mul_(.01)
            self.log_std.bias.fill_(-1.5)
        self.logits = nn.Linear(128, modes) if modes > 1 else None
        self.forecast = nn.Sequential(nn.Linear(hidden + obs_dim, 128), nn.ReLU(),
                                      nn.Linear(128, FORECAST_DIM*len(FORECAST_HORIZONS))) if forecast else None

    def encode(self, window):
        """window: (batch, WINDOW, obs_dim), oldest first."""
        _, h = self.gru(torch.relu(self.embed(window)))
        return torch.cat([h[-1], window[:, -1]], -1)

    def heads(self, feature):
        x = self.trunk(feature)
        shape = (*x.shape[:-1], self.modes, self.act_dim)
        mean = self.mean(x).view(shape)
        log_std = self.log_std(x).view(shape).clamp(LOG_STD_MIN, LOG_STD_MAX)
        logits = None
        if self.logits is not None:
            previous = (feature[..., -2] > .5).long()
            logits = self.logits(x) + self.stay_bias*F.one_hot(previous, self.modes).float()
        return mean, log_std, logits

    def sample(self, window):
        """Reparameterized actions of every mode, their log-probabilities and the mode log-probabilities."""
        feature = self.encode(window)
        mean, log_std, logits = self.heads(feature)
        noise = torch.randn_like(mean)
        raw = mean + log_std.exp()*noise
        action = torch.tanh(raw)
        log_prob = (-.5*noise**2 - log_std - .5*math.log(2*math.pi)
                    - 2.*(math.log(2.) - raw - F.softplus(-2.*raw))).sum(-1)
        mode_log = F.log_softmax(logits, -1) if logits is not None else torch.zeros_like(log_prob)
        return action, log_prob, mode_log, feature

    @torch.no_grad()
    def act(self, window, deterministic=False, forced=None):
        feature = self.encode(window)
        mean, log_std, logits = self.heads(feature)
        if forced is not None:
            mode = forced
        elif logits is None:
            mode = torch.zeros(mean.shape[0], dtype=torch.long)
        elif deterministic:
            mode = logits.argmax(-1)
        else:
            mode = torch.distributions.Categorical(logits=logits).sample()
        index = mode.view(-1, 1, 1).expand(-1, 1, self.act_dim)
        mean, log_std = mean.gather(1, index).squeeze(1), log_std.gather(1, index).squeeze(1)
        raw = mean if deterministic else mean + log_std.exp()*torch.randn_like(mean)
        return torch.tanh(raw), mode


class Critic(nn.Module):
    """Twin Q networks over the privileged state. Output: one value per mode."""

    def __init__(self, priv_dim, obs_dim, act_dim=3, modes=2, hidden=256):
        super().__init__()
        def q():
            return nn.Sequential(nn.Linear(priv_dim + obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, modes))
        self.q1, self.q2 = q(), q()

    def forward(self, priv, obs, action):
        x = torch.cat([priv, obs, action], -1)
        return self.q1(x), self.q2(x)
