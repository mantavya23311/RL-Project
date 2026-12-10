"""Batched OpenMANIPULATOR-X reaching environment (numpy) used for training.

Task   : move the tool tip from the HOME pose to a random reachable 3-D target (virtual point), stop within 2 cm.
Action : a in [-1,1]^4 = joint-velocity command (scaled by VMAX rad/s). The commanded joint position is the integral
         q_cmd += a * VMAX * DT, which is exactly what the ROS node streams to /arm_controller/joint_trajectory.
Plant  : first-order servo lag (tau randomised 30-150 ms), 0/1-step command latency, gain error, encoder noise
         -> mimics the Dynamixel position loop so sim-to-real is mild.
Reward : identical for every algorithm that is compared (so only the exploration scheme differs).
"""
import numpy as np
from . import omx_kin as K


class OMXReachBatchEnv:
    OBS_DIM, ACT_DIM = K.OBS_DIM, K.ACT_DIM
    DT = 0.05                      # 20 Hz control, same as the ROS node
    MAX_STEPS = 200                # 10 s
    TOL = 0.02                     # success radius [m]

    def __init__(self, n_envs, seed=0, vmax=0.8):
        self.n, self.vmax = n_envs, float(vmax)
        self.rng = np.random.default_rng(seed)
        z = lambda *s: np.zeros(s)
        self.q, self.q_prev, self.q_cmd = z(n_envs, 4), z(n_envs, 4), z(n_envs, 4)
        self.target = z(n_envs, 3)
        self.last_act = z(n_envs, 4)
        self.steps = np.zeros(n_envs, dtype=int)
        self.prev_dist = z(n_envs)
        self.ep_ret, self.ep_cont, self.ep_cont_sq = z(n_envs), z(n_envs), z(n_envs)
        self.tau, self.latency = np.full(n_envs, 0.08), np.zeros(n_envs, dtype=int)
        self.gain = np.ones(n_envs)
        self.fixed_targets = None  # optional (M,3) array: targets are cycled instead of sampled
        self._fixed_i = 0

    # ------------------------------------------------------------------ reset
    def _reset(self, idx):
        n, rng = len(idx), self.rng
        q0 = K.HOME + rng.normal(0.0, 0.04, (n, 4))
        q0 = np.clip(q0, K.Q_LO + 0.05, K.Q_HI - 0.05)
        if self.fixed_targets is None:
            tgt = K.sample_targets(rng, n, q0)
        else:
            tgt = np.stack([self.fixed_targets[(self._fixed_i + i) % len(self.fixed_targets)] for i in range(n)])
            self._fixed_i += n
        self.q[idx], self.q_prev[idx], self.q_cmd[idx] = q0, q0, q0
        self.target[idx] = tgt
        self.last_act[idx] = 0.0
        self.steps[idx] = 0
        self.ep_ret[idx] = self.ep_cont[idx] = self.ep_cont_sq[idx] = 0.0
        self.tau[idx] = rng.uniform(0.03, 0.15, n)
        self.latency[idx] = rng.integers(0, 2, n)
        self.gain[idx] = rng.uniform(0.9, 1.05, n)
        self.prev_dist[idx] = np.linalg.norm(tgt - K.fk(q0), axis=1)

    def reset(self):
        self._reset(np.arange(self.n))
        return self._observe()

    def _observe(self):
        q_meas = self.q + self.rng.normal(0.0, 0.002, self.q.shape)
        dq = (self.q - self.q_prev) / self.DT + self.rng.normal(0.0, 0.02, self.q.shape)
        return K.make_obs(q_meas, dq, self.target, self.vmax)

    # ------------------------------------------------------------------ step
    def step(self, act):
        act = np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0)
        applied = np.where(self.latency[:, None] == 1, self.last_act, act)
        raw = self.q_cmd + applied * self.vmax * self.gain[:, None] * self.DT
        self.q_cmd = np.clip(raw, K.Q_LO, K.Q_HI)
        limit_hit = (raw != self.q_cmd).any(axis=1)
        alpha = 1.0 - np.exp(-self.DT / self.tau)
        self.q_prev = self.q.copy()
        self.q = self.q + alpha[:, None] * (self.q_cmd - self.q)
        self.steps += 1

        ee = K.fk(self.q)
        dist = np.linalg.norm(self.target - ee, axis=1)
        collided = K.min_height(self.q) < K.FLOOR_Z
        reached = (dist < self.TOL) & ~collided
        trunc = (self.steps >= self.MAX_STEPS) & ~collided & ~reached

        diff = act - self.last_act
        cont = 100.0 * np.mean(np.abs(diff) / 2.0, axis=1)            # Raffin et al. continuity cost, |da|max = 2
        cont_sq = 100.0 * np.mean((diff / 2.0) ** 2, axis=1)
        self.last_act = act.copy()
        reward = (20.0 * (self.prev_dist - dist) - 0.01 - 0.01 * np.sum(diff ** 2, axis=1)
                  - 0.02 * limit_hit + 10.0 * reached - 10.0 * collided - 2.0 * trunc)
        self.prev_dist = dist
        self.ep_ret += reward
        self.ep_cont += cont
        self.ep_cont_sq += cont_sq

        obs = self._observe()
        term = collided | reached
        done = term | trunc
        info = {"final_obs": obs.copy(), "q": self.q.copy(), "q_cmd": self.q_cmd.copy(), "ee": ee.copy(),
                "dist": dist.copy(), "success": reached, "collision": collided, "episodes": []}
        for i in np.where(done)[0]:
            info["episodes"].append({"env": int(i), "ret": float(self.ep_ret[i]), "len": int(self.steps[i]),
                                     "success": bool(reached[i]), "collision": bool(collided[i]),
                                     "cont": float(self.ep_cont[i] / self.steps[i]),
                                     "cont_sq": float(self.ep_cont_sq[i] / self.steps[i]),
                                     "final_dist": float(dist[i])})
        if done.any():
            idx = np.where(done)[0]
            self._reset(idx)
            obs[idx] = self._observe()[idx]
        return obs, reward.astype(np.float32), term, trunc, info


if __name__ == "__main__":
    e = OMXReachBatchEnv(4)
    o = e.reset()
    for _ in range(300):
        o, r, t, tr, i = e.step(np.random.uniform(-1, 1, (4, 4)))
    print("obs", o.shape, "| reward", r.round(3), "| episodes finished in last step:", len(i["episodes"]))
