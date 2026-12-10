"""Torch-free policy (deterministic mean + the three exploration-noise samplers). Shared by the ROS node and the Dynamixel runner."""
import math

import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        P = np.load(path)
        self.P = {k: P[k] for k in P.files}
        self.family = int(self.P["family"])                  # 0 = SAC, 1 = gSDE (Gaussian), 2 = elliptical gSDE
        self.vmax, self.dt, self.sde_n = float(self.P["vmax"]), float(self.P["dt"]), int(self.P["sde_n"])
        self.rng = np.random.default_rng(0)
        self.theta, self.age = None, 0

    def features(self, obs):
        P = self.P
        x = np.clip((obs - P["obs_mean"]) / np.sqrt(P["obs_var"] + 1e-8), -10, 10)
        h = np.tanh(x @ P["W1"] + P["b1"])
        z = np.tanh(h @ P["W2"] + P["b2"])
        return z @ P["Wm"] + P["bm"], z

    def reset_noise(self):
        self.theta, self.age = None, 0

    def _sample_theta(self):
        P = self.P
        k, d = P["sigma"].shape[1], P["sigma"].shape[0]
        N = self.rng.normal(size=(k, d))
        th = P["sigma"].T * (P["corr_chol"] @ N)                       # Theta[j,i] = sigma_ij (L N)_ji
        nu = float(P["nu"])
        if self.family == 2 and nu < 1e4:                              # Student-t scale mixture, one W per redraw
            th = th / math.sqrt(max(self.rng.gamma(nu / 2.0, 2.0 / nu), 1e-6))
        return th

    def act(self, obs, explore=True, noise_scale=1.0):
        mean, z = self.features(obs)
        if not explore:
            return np.tanh(mean), np.zeros_like(mean)
        if self.family == 0:                                           # i.i.d. noise every step
            ls = np.clip(z @ self.P["Wls"] + self.P["bls"], float(self.P["ls_min"]), float(self.P["ls_max"]))
            eps = np.exp(ls) * self.rng.normal(size=mean.shape)
        else:                                                          # gSDE: Theta redrawn every sde_n steps
            if self.theta is None or self.age >= self.sde_n:
                self.theta, self.age = self._sample_theta(), 0
            self.age += 1
            eps = self.theta @ z
        eps = noise_scale * eps
        return np.tanh(mean + eps), eps
