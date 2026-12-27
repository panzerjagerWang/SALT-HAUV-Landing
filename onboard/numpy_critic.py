"""The commit critic in NumPy, for the onboard computer (no PyTorch needed).

critic.npz holds the parameters of `hauvland.window.CommitCritic` (tests/export_critic.py writes it and
checks this class against the PyTorch module). The network is

    x_t = relu(embed(o_t))                      29 -> 48, for the 16 frames of the observation window
    h   = GRU(x_1 .. x_16), h_0 = 0             48 -> 64, PyTorch gate order (reset, update, new)
    y   = relu(head.0([h, o_16]))               93 -> 64
    q   = sigmoid(head.3(y))                    64 -> 1

The dropout layer of the training code (head.1 and head.2 are the ReLU and the dropout) does nothing at
inference. The parameters are stored in single precision and evaluated in double precision.
"""
import json

import numpy as np

WINDOW = 16
OBS_DIM = 29


def sigmoid(x):
    return 1./(1. + np.exp(-x))


class NumpyCritic:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        w = {key: data[key].astype(np.float64) for key in data.files if key != "meta"}
        self.embed_w, self.embed_b = w["embed.weight"], w["embed.bias"]
        self.w_ih, self.w_hh = w["gru.weight_ih_l0"], w["gru.weight_hh_l0"]
        self.b_ih, self.b_hh = w["gru.bias_ih_l0"], w["gru.bias_hh_l0"]
        self.head0_w, self.head0_b = w["head.0.weight"], w["head.0.bias"]
        self.head3_w, self.head3_b = w["head.3.weight"], w["head.3.bias"]
        self.hidden = self.w_hh.shape[1]
        self.obs_dim = self.embed_w.shape[1]
        self.parameters = int(sum(v.size for v in w.values()))

    def logit(self, window):
        """window: (16, 29) array, oldest frame first. Returns the logit of the commit value."""
        window = np.asarray(window, np.float64)
        n = self.hidden
        x = np.maximum(window @ self.embed_w.T + self.embed_b, 0.)
        gi_all = x @ self.w_ih.T + self.b_ih
        h = np.zeros(n)
        for gi in gi_all:
            gh = self.w_hh @ h + self.b_hh
            r = sigmoid(gi[:n] + gh[:n])
            z = sigmoid(gi[n:2*n] + gh[n:2*n])
            new = np.tanh(gi[2*n:] + r*gh[2*n:])
            h = (1. - z)*new + z*h
        y = np.maximum(self.head0_w @ np.concatenate([h, window[-1]]) + self.head0_b, 0.)
        return float(self.head3_w[0] @ y + self.head3_b[0])

    def q(self, window):
        """Probability that a commit made now ends in a strict touchdown."""
        return float(sigmoid(self.logit(window)))
