"""The trained actor in NumPy, for the onboard computer.

`export` writes the weights and the settings that the onboard program needs into one npz
file. `NumpyActor` evaluates the same network without PyTorch: observation window, GRU,
trunk, the mode logits with the keep-mode prior, and the velocity command of the chosen mode.
"""
import json

import numpy as np

WINDOW, STRIDE = 16, 1


def export(actor_state, path, config, meta=None):
    """actor_state: state dict of `policy.Actor`. config: TaskConfig fields that the onboard side uses."""
    arrays = {key: np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value, np.float32)
              for key, value in actor_state.items() if not key.startswith("forecast")}
    np.savez(path, **arrays, config=json.dumps(config), meta=json.dumps(meta or {}))


def sigmoid(x):
    return 1./(1. + np.exp(-x))


class NumpyActor:
    def __init__(self, path, stay_bias=3.):
        data = np.load(path, allow_pickle=False)
        self.w = {key: data[key] for key in data.files if key not in ("config", "meta")}
        self.config = json.loads(str(data["config"]))
        self.meta = json.loads(str(data["meta"]))
        self.hidden = self.w["gru.weight_hh_l0"].shape[1]
        self.modes = self.w["mean.weight"].shape[0]//3
        self.stay_bias = stay_bias
        self.hold = 1
        self.repeat = int(self.config.get("repeat", 5))
        self.reset()

    def reset(self):
        self.history = []
        self.mode, self.age = 0, 10**6
        self.count, self.last = 0, None

    def _features(self, window):
        w = self.w
        h = np.zeros(self.hidden, np.float32)
        H = self.hidden
        for frame in window:
            x = np.maximum(w["embed.weight"] @ frame + w["embed.bias"], 0.)
            gi = w["gru.weight_ih_l0"] @ x + w["gru.bias_ih_l0"]
            gh = w["gru.weight_hh_l0"] @ h + w["gru.bias_hh_l0"]
            r = sigmoid(gi[:H] + gh[:H])
            z = sigmoid(gi[H:2*H] + gh[H:2*H])
            n = np.tanh(gi[2*H:] + r*gh[2*H:])
            h = (1. - z)*n + z*h
        feature = np.concatenate([h, window[-1]])
        x = np.maximum(w["trunk.0.weight"] @ feature + w["trunk.0.bias"], 0.)
        return np.maximum(w["trunk.2.weight"] @ x + w["trunk.2.bias"], 0.)

    def act(self, obs):
        """Deterministic action: (velocity command in [-1, 1]^3, mode). A new choice every `repeat` calls."""
        if self.count % self.repeat:
            self.count += 1
            return self.last
        self.count += 1
        self.last = self._decide(obs)
        return self.last

    def _decide(self, obs):
        self.history.append(np.asarray(obs, np.float32))
        if len(self.history) > WINDOW*STRIDE:
            self.history.pop(0)
        last = len(self.history) - 1
        window = [self.history[max(last - STRIDE*k, 0)] for k in range(WINDOW - 1, -1, -1)]
        x = self._features(window)
        w = self.w
        mean = (w["mean.weight"] @ x + w["mean.bias"]).reshape(self.modes, 3)
        if self.modes == 1:
            return np.tanh(mean[0]), 1
        if self.age >= self.hold:
            logits = w["logits.weight"] @ x + w["logits.bias"]
            logits[int(obs[-2] > .5)] += self.stay_bias
            mode = int(np.argmax(logits))
            if mode != self.mode:
                self.age = 0
            self.mode = mode
        self.age += 1
        return np.tanh(mean[self.mode]), self.mode
