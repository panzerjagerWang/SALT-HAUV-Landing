"""Hybrid soft actor-critic with a window encoder, privileged critics and a forecast loss.

The discrete part selects WAIT or COMMIT and the continuous part is the velocity command of
that mode. With `modes=1` the learner is plain SAC on the velocity command.
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from .policy import Actor, Critic, WINDOW, STRIDE, FORECAST_HORIZONS, FORECAST_DIM


class Replay:
    """Episode-aware storage on the learner device. Windows are gathered at sampling time."""

    def __init__(self, capacity, obs_dim, priv_dim, act_dim, device, gamma=.995, n_step=15):
        self.gamma, self.n_step = gamma, n_step
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)
        self.capacity, self.device = int(capacity), device
        self.obs, self.priv, self.act = z(capacity, obs_dim), z(capacity, priv_dim), z(capacity, act_dim)
        self.mode = z(capacity, dtype=torch.long)
        self.rew, self.done, self.free = z(capacity), z(capacity), z(capacity)
        self.togo = z(capacity)            # discounted return to the end of the episode
        self.deck = z(capacity, 10)
        self.start = z(capacity, dtype=torch.long)
        self.end = z(capacity, dtype=torch.long)
        self.valid = z(capacity, dtype=torch.bool)
        self.pointer, self.size, self.total = 0, 0, 0

    def add_episode(self, episode):
        """episode: dict of arrays with T rows (obs, priv, act, mode, rew, deck). The last row is terminal."""
        length = len(episode["rew"])
        if length < 2 or length > self.capacity:
            return
        if self.pointer + length > self.capacity:
            self.valid[self.pointer:] = False
            self.pointer = 0
        lo, hi = self.pointer, self.pointer + length
        overlapped = self.valid[lo:hi]
        if overlapped.any():
            first = int(self.start[lo:hi][overlapped].min())
            last = int(self.end[lo:hi][overlapped].max())
            self.valid[first:last+1] = False
        t = lambda key, dtype=torch.float32: torch.as_tensor(episode[key], dtype=dtype, device=self.device)
        self.obs[lo:hi], self.priv[lo:hi], self.act[lo:hi] = t("obs"), t("priv"), t("act")
        self.mode[lo:hi] = t("mode", torch.long)
        self.rew[lo:hi] = t("rew")
        togo, running = np.zeros(length, np.float32), 0.
        for k in range(length - 1, -1, -1):
            running = float(episode["rew"][k]) + self.gamma*running
            togo[k] = running
        self.togo[lo:hi] = torch.as_tensor(togo, device=self.device)
        self.free[lo:hi] = t("free") if "free" in episode else 1.
        self.deck[lo:hi] = t("deck")
        self.done[lo:hi] = 0.
        self.done[hi-1] = 1.
        self.start[lo:hi], self.end[lo:hi] = lo, hi - 1
        self.valid[lo:hi] = True
        self.pointer = hi
        self.size = max(self.size, hi)
        self.total += length

    def window(self, index):
        offsets = torch.arange(WINDOW - 1, -1, -1, device=self.device)*STRIDE
        idx = torch.maximum(index[:, None] - offsets[None], self.start[index][:, None])
        return self.obs[idx]

    def sample(self, batch):
        index = torch.randint(0, self.size, (int(batch*1.3) + 8,), device=self.device)
        index = index[self.valid[index]][:batch]
        # n-step return: rewards of the next n decisions, then the value of the state n decisions ahead.
        # Past the end of the episode the return is the plain return to go and nothing is bootstrapped.
        ahead = index + self.n_step
        inside = ahead <= self.end[index]
        nxt = torch.minimum(ahead, self.end[index])
        rew = torch.where(inside, self.togo[index] - self.gamma**self.n_step*self.togo[nxt], self.togo[index])
        out = dict(window=self.window(index), next_window=self.window(nxt), obs=self.obs[index], priv=self.priv[index],
                   next_obs=self.obs[nxt], next_priv=self.priv[nxt], act=self.act[index], mode=self.mode[index],
                   rew=rew, done=(~inside).float(), free=self.free[index],
                   next_free=self.free[nxt], next_mode=self.mode[nxt])
        # Forecast targets in the heading frame of the sampled step.
        yaw = self.deck[index, 9]
        c, s = torch.cos(yaw), torch.sin(yaw)
        def to_heading(v):
            return torch.stack([c*v[:, 0] + s*v[:, 1], -s*v[:, 0] + c*v[:, 1], v[:, 2]], -1)
        targets, masks = [], []
        for horizon in FORECAST_HORIZONS:
            ahead = index + horizon
            ok = ahead <= self.end[index]
            ahead = torch.minimum(ahead, self.end[index])
            future = self.deck[ahead]
            targets.append(torch.cat([to_heading(future[:, 0:3] - self.deck[index, 0:3]), to_heading(future[:, 3:6]),
                                      to_heading(future[:, 6:9])[:, :2]*5.], -1))
            masks.append(ok)
        out["forecast"] = torch.stack(targets, 1)
        out["forecast_mask"] = torch.stack(masks, 1).float()
        return out


class HybridSAC:
    def __init__(self, obs_dim, priv_dim, act_dim=3, modes=2, device="cuda", gamma=.995, tau=.005,
                 actor_lr=1e-4, critic_lr=3e-4, alpha_lr=3e-4, target_entropy=None, mode_entropy=.3,
                 forecast_weight=1., asymmetric=True, init_alpha=.05, seed=0, value_bound=40.,
                 alpha_max=.2, beta_max=.05, critic_warmup=2000, anchor=1., anchor_decay=40000, n_step=15):
        torch.manual_seed(seed)
        self.device, self.gamma, self.tau, self.modes = device, gamma, tau, modes
        self.n_step = n_step
        # Returns of the task lie well inside this bound, so the bootstrapped target is clipped to it.
        self.value_bound, self.alpha_max, self.beta_max, self.critic_warmup = value_bound, alpha_max, beta_max, critic_warmup
        # Early in training the actor is held near the zero command by a quadratic term that fades out.
        self.anchor, self.anchor_decay = anchor, anchor_decay
        self.forecast_weight, self.asymmetric = forecast_weight, asymmetric
        self.actor = Actor(obs_dim, act_dim, modes=modes, forecast=forecast_weight > 0.).to(device)
        self.critic = Critic(priv_dim, obs_dim, act_dim, modes).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        fused = str(device).startswith("cuda")
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, fused=fused)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, fused=fused)
        self.log_alpha = torch.tensor(math.log(init_alpha), device=device, requires_grad=True)
        self.log_beta = torch.tensor(math.log(min(init_alpha, beta_max)), device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha, self.log_beta], lr=alpha_lr)
        self.target_entropy = -float(act_dim) if target_entropy is None else target_entropy
        self.mode_entropy = mode_entropy*math.log(2.) if modes > 1 else 0.
        self.updates = 0

    def _priv(self, priv):
        return priv if self.asymmetric else torch.zeros_like(priv)

    def _q_modes(self, critic, priv, obs, action):
        """Value of each mode with that mode's action. action: (batch, modes, act). One pass for all modes."""
        if self.modes == 1:
            q1, q2 = critic(priv, obs, action[:, 0])
            return q1, q2
        batch = action.shape[0]
        q1, q2 = critic(priv.repeat(self.modes, 1), obs.repeat(self.modes, 1),
                        action.transpose(0, 1).reshape(self.modes*batch, -1))
        index = torch.arange(self.modes, device=action.device).repeat_interleave(batch)[:, None]
        q1 = q1.gather(1, index).view(self.modes, batch).t()
        q2 = q2.gather(1, index).view(self.modes, batch).t()
        return q1, q2

    def update(self, batch):
        alpha, beta = self.log_alpha.exp().detach(), self.log_beta.exp().detach()
        priv, next_priv = self._priv(batch["priv"]), self._priv(batch["next_priv"])
        with torch.no_grad():
            next_action, next_logp, next_mode_log, _ = self.actor.sample(batch["next_window"])
            q1, q2 = self._q_modes(self.target, next_priv, batch["next_obs"], next_action)
            if self.modes > 1:
                # Where the next mode is held from an earlier choice, the value is that of the held mode.
                held = F.one_hot(batch["next_mode"].clamp(max=self.modes - 1), self.modes).float()
                free = batch["next_free"][:, None]
                prob = free*next_mode_log.exp() + (1. - free)*held
                next_mode_log = free*next_mode_log
            else:
                prob = torch.ones_like(next_logp)
            value = (prob*(torch.min(q1, q2) - alpha*next_logp - beta*next_mode_log)).sum(-1)
            target = (batch["rew"] + self.gamma**self.n_step*(1. - batch["done"])*value).clamp(-self.value_bound, self.value_bound)
        q1, q2 = self.critic(priv, batch["obs"], batch["act"])
        taken = batch["mode"][:, None].clamp(max=self.modes - 1)
        q1, q2 = q1.gather(1, taken).squeeze(1), q2.gather(1, taken).squeeze(1)
        critic_loss = F.smooth_l1_loss(q1, target) + F.smooth_l1_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.)
        self.critic_opt.step()

        if self.updates < self.critic_warmup:
            # The critics are fitted to the first experience before the actor starts to follow them.
            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                    pt.lerp_(p, self.tau)
            self.updates += 1
            return None
        action, logp, mode_log, feature = self.actor.sample(batch["window"])
        q1, q2 = self._q_modes(self.critic, priv, batch["obs"], action)
        if self.modes > 1:
            held = F.one_hot(taken.squeeze(1), self.modes).float()
            free = batch["free"][:, None]
            prob = free*mode_log.exp() + (1. - free)*held
            mode_log = free*mode_log
        else:
            prob = torch.ones_like(logp)
        actor_loss = (prob*(alpha*logp + beta*mode_log - torch.min(q1, q2))).sum(-1).mean()
        weight = self.anchor*max(0., 1. - (self.updates - self.critic_warmup)/self.anchor_decay)
        if weight > 0.:
            actor_loss = actor_loss + weight*(prob*(action**2).sum(-1)).sum(-1).mean()
        forecast_loss = torch.zeros((), device=self.device)
        if self.actor.forecast is not None:
            prediction = self.actor.forecast(feature).view(-1, len(FORECAST_HORIZONS), FORECAST_DIM)
            error = F.smooth_l1_loss(prediction, batch["forecast"], reduction="none").mean(-1)
            forecast_loss = (error*batch["forecast_mask"]).sum()/batch["forecast_mask"].sum().clamp(min=1.)
        self.actor_opt.zero_grad(set_to_none=True)
        (actor_loss + self.forecast_weight*forecast_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.)
        self.actor_opt.step()

        entropy = -(prob*logp).sum(-1).detach().mean()
        mode_entropy = -(prob*mode_log).sum(-1).detach().sum()/batch["free"].sum().clamp(min=1.) if self.modes > 1 \
            else torch.zeros((), device=self.device)
        alpha_loss = self.log_alpha*(entropy - self.target_entropy)
        if self.modes > 1:
            alpha_loss = alpha_loss + self.log_beta*(mode_entropy - self.mode_entropy)
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(1e-4), math.log(self.alpha_max))
            self.log_beta.clamp_(math.log(1e-4), math.log(self.beta_max))
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.lerp_(p, self.tau)
        self.updates += 1
        if self.updates % 50:
            return None
        return dict(critic=float(critic_loss.detach()), actor=float(actor_loss.detach()), forecast=float(forecast_loss.detach()),
                    alpha=float(alpha), beta=float(beta), entropy=float(entropy), mode_entropy=float(mode_entropy),
                    q=float(q1.detach().mean()))

    def state(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
                    log_alpha=self.log_alpha.detach().cpu(), log_beta=self.log_beta.detach().cpu(),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                    alpha_opt=self.alpha_opt.state_dict(), updates=self.updates)

    def load(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
            self.log_beta.copy_(state["log_beta"].to(self.device))
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        self.updates = state["updates"]
