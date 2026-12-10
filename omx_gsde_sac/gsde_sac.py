"""SAC with three exploration schemes (code lifted from your elliptical_gsde_sac_turtlebot3 notebook, made env-agnostic):

  family="sac"        : standard SAC. Squashed Gaussian with a state-dependent std head; fresh i.i.d. noise EVERY step.
  family="gaussian"   : gSDE (Raffin, Kober & Stulp, CoRL 2021). eps = Theta z(s), Theta ~ N(0, sigma_ij^2) redrawn every n steps.
  family="student_t"  : elliptical gSDE (your generalisation). Theta = sqrt(W) Theta_G, learnable sigma_ij, action
                        correlation R and Student-t dof nu, redrawn every n steps.
All three share the SAME critics, optimiser, replay buffer, reward and training budget; only the actor's noise differs.
"""
import copy
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2 = math.log(2.0)
JITTER = 1e-6
FAMILY_ID = {"sac": 0, "gaussian": 1, "student_t": 2}


def inv_softplus(x):
    return x + math.log(-math.expm1(-x))


def expln(raw):
    return torch.where(raw > 0, torch.log1p(raw.clamp(min=0.0)) + 1.0, torch.exp(raw.clamp(max=0.0)))


def squash_logdet(u):
    return (2.0 * (LOG2 - u - F.softplus(-2.0 * u))).sum(-1)


def whiten(u, mean, Lc):
    r = (u - mean).unsqueeze(-1)
    y = torch.linalg.solve_triangular(Lc, r, upper=False).squeeze(-1)
    return (y * y).sum(-1)


def log_det_chol(Lc):
    return 2.0 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)


def gauss_logpdf(u, mean, Lc):
    k = u.shape[-1]
    return -0.5 * (whiten(u, mean, Lc) + k * math.log(2.0 * math.pi) + log_det_chol(Lc))


def t_logpdf(u, mean, Lc, nu):
    k = u.shape[-1]
    nu = torch.as_tensor(nu, dtype=u.dtype)
    delta = whiten(u, mean, Lc)
    c = torch.lgamma(0.5 * (nu + k)) - torch.lgamma(0.5 * nu) - 0.5 * k * torch.log(nu * math.pi)
    return c - 0.5 * log_det_chol(Lc) - 0.5 * (nu + k) * torch.log1p(delta / nu)


def sample_sqrt_w(nu, n, differentiable):
    gam = torch.distributions.Gamma(0.5 * nu, 0.5 * nu)
    G = gam.rsample((n,)) if differentiable else gam.sample((n,))
    return torch.rsqrt(G.clamp(min=1e-6))


# =====================================================================================================  actors
class EllipticalGSDEActor(nn.Module):
    """Squashed gSDE policy a = tanh(mu(s) + Theta z(s)); family "gaussian" (paper) or "student_t" (elliptical)."""

    def __init__(self, obs_dim, act_dim, hidden=(128, 128), family="student_t", log_std_init=-3.0,
                 nu_init=10.0, nu_min=2.05, nu_max=200.0, learn_nu=True, learn_corr=True, learn_features=False):
        super().__init__()
        assert family in ("gaussian", "student_t")
        self.family, self.k, self.learn_features = family, act_dim, learn_features
        self.nu_min, self.nu_max = nu_min, nu_max
        h1, h2 = hidden
        self.d = h2
        self.pi_net = nn.Sequential(nn.Linear(obs_dim, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh())
        self.mu = nn.Linear(h2, act_dim)
        self.log_std = nn.Parameter(torch.full((h2, act_dim), float(log_std_init)))
        self.corr_raw = nn.Parameter(torch.zeros(act_dim, act_dim), requires_grad=learn_corr)
        self.nu_raw = nn.Parameter(torch.tensor(inv_softplus(max(nu_init - nu_min, 1e-3))),
                                   requires_grad=(learn_nu and family == "student_t"))

    def sigma(self):
        return expln(self.log_std)

    def corr_chol(self):
        A = torch.tril(self.corr_raw, -1) + torch.eye(self.k, device=self.corr_raw.device)
        return A / A.norm(dim=1, keepdim=True)

    def corr(self):
        L = self.corr_chol()
        return L @ L.t()

    def nu(self):
        if self.family == "gaussian":
            return torch.tensor(float("inf"))
        return (self.nu_min + F.softplus(self.nu_raw)).clamp(max=self.nu_max)

    def scatter(self, z):
        sig = self.sigma()
        G = torch.einsum("bi,ij,il->bjl", z * z, sig, sig)
        return G * self.corr()

    def dist_params(self, obs):
        z = self.pi_net(obs)
        mean = self.mu(z)
        zn = z if self.learn_features else z.detach()
        Sig = self.scatter(zn) + JITTER * torch.eye(self.k)
        return mean, torch.linalg.cholesky(Sig), z

    def log_pdf(self, u, mean, Lc):
        if self.family == "gaussian":
            return gauss_logpdf(u, mean, Lc)
        return t_logpdf(u, mean, Lc, self.nu())

    def action_logprob(self, obs):
        mean, Lc, _ = self.dist_params(obs)
        B = obs.shape[0]
        eps = torch.einsum("bjm,bm->bj", Lc, torch.randn(B, self.k))
        if self.family == "student_t":
            eps = eps * sample_sqrt_w(self.nu(), B, differentiable=True).unsqueeze(-1)
        u = mean + eps
        return torch.tanh(u), self.log_pdf(u, mean, Lc) - squash_logdet(u)

    @torch.no_grad()
    def sample_theta(self, n_envs, heavy=True):
        N = torch.randn(n_envs, self.k, self.d)
        LN = torch.einsum("jm,bmi->bji", self.corr_chol(), N)
        theta = self.sigma().t().unsqueeze(0) * LN
        if self.family == "student_t" and heavy:
            theta = theta * sample_sqrt_w(self.nu(), n_envs, differentiable=False).view(-1, 1, 1)
        return theta

    @torch.no_grad()
    def act(self, obs, theta=None, deterministic=False):
        z = self.pi_net(obs)
        u = self.mu(z)
        if not deterministic:
            u = u + torch.einsum("bji,bi->bj", theta, z)
        return torch.tanh(u)

    @torch.no_grad()
    def scale_stat(self, obs):
        _, Lc, _ = self.dist_params(obs)
        return Lc.pow(2).sum(-1).sqrt().mean().item()


class StandardSACActor(nn.Module):
    """Standard SAC actor: a = tanh(mu(s) + std(s) * N(0,I)), new noise at every step (no temporal correlation)."""
    family = "sac"

    def __init__(self, obs_dim, act_dim, hidden=(128, 128), log_std_min=-5.0, log_std_max=2.0, **_):
        super().__init__()
        self.k, self.lo, self.hi = act_dim, log_std_min, log_std_max
        h1, h2 = hidden
        self.d = h2
        self.pi_net = nn.Sequential(nn.Linear(obs_dim, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh())
        self.mu = nn.Linear(h2, act_dim)
        self.ls = nn.Linear(h2, act_dim)

    def nu(self):
        return torch.tensor(float("inf"))

    def corr(self):
        return torch.eye(self.k)

    def dist_params(self, obs):
        z = self.pi_net(obs)
        return self.mu(z), self.ls(z).clamp(self.lo, self.hi), z

    def action_logprob(self, obs):
        mean, log_std, _ = self.dist_params(obs)
        eps = torch.randn_like(mean)
        u = mean + log_std.exp() * eps
        logp = (-0.5 * eps ** 2 - log_std - 0.5 * math.log(2.0 * math.pi)).sum(-1) - squash_logdet(u)
        return torch.tanh(u), logp

    def sample_theta(self, n_envs, heavy=True):      # unused (placeholder so all actors share one interface)
        return torch.zeros(n_envs, 1, 1)

    @torch.no_grad()
    def act(self, obs, theta=None, deterministic=False):
        mean, log_std, _ = self.dist_params(obs)
        if deterministic:
            return torch.tanh(mean)
        return torch.tanh(mean + log_std.exp() * torch.randn_like(mean))

    @torch.no_grad()
    def scale_stat(self, obs):
        _, log_std, _ = self.dist_params(obs)
        return log_std.exp().pow(2).sum(-1).sqrt().mean().item()


def resample_theta(actor, theta, since, n, done, heavy=True):
    """Redraw the exploration matrices every n steps and at episode boundaries (per environment)."""
    since += 1
    need = (since >= n) | done
    if need.any():
        new = actor.sample_theta(len(since), heavy=heavy)
        theta = torch.where(torch.as_tensor(need).view(-1, 1, 1), new, theta)
        since[need] = 0
    return theta


# =====================================================================================================  SAC
class QNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], -1)).squeeze(-1)


class Replay:
    def __init__(self, cap, obs_dim, act_dim, seed=0):
        self.cap, self.n, self.i = cap, 0, 0
        self.o = np.zeros((cap, obs_dim), np.float32); self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, act_dim), np.float32)
        self.r = np.zeros(cap, np.float32); self.d = np.zeros(cap, np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d):
        idx = (self.i + np.arange(len(o))) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx] = o, a, r, o2, d
        self.i = (self.i + len(o)) % self.cap
        self.n = min(self.n + len(o), self.cap)

    def sample(self, B):
        j = self.rng.integers(0, self.n, B)
        return self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j]


@dataclass
class SACCfg:
    family: str = "student_t"        # "sac" | "gaussian" | "student_t"
    obs_dim: int = 15
    act_dim: int = 4
    n_envs: int = 16
    total_steps: int = 150_000
    warmup_steps: int = 5_000
    utd: float = 0.5
    batch_size: int = 256
    buffer_size: int = 300_000
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    init_alpha: float = 0.1
    target_entropy: float = -4.0     # -|A|
    sde_sample_freq: int = 8         # n: redraw Theta every n steps (0.4 s at 20 Hz)
    log_std_init: float = -3.0
    nu_init: float = 10.0
    learn_nu: bool = True
    learn_corr: bool = True
    learn_features: bool = False
    actor_hidden: tuple = (128, 128)
    critic_hidden: int = 256
    vmax: float = 0.8
    seed: int = 0


def make_actor(cfg):
    if cfg.family == "sac":
        return StandardSACActor(cfg.obs_dim, cfg.act_dim, cfg.actor_hidden)
    return EllipticalGSDEActor(cfg.obs_dim, cfg.act_dim, cfg.actor_hidden, cfg.family, cfg.log_std_init, cfg.nu_init,
                               learn_nu=cfg.learn_nu, learn_corr=cfg.learn_corr, learn_features=cfg.learn_features)


class SACAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        od, ad = cfg.obs_dim, cfg.act_dim
        self.actor = make_actor(cfg)
        self.q1, self.q2 = QNet(od, ad, cfg.critic_hidden), QNet(od, ad, cfg.critic_hidden)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.qt_params = list(self.q1_t.parameters()) + list(self.q2_t.parameters())
        for p in self.qt_params:
            p.requires_grad_(False)
        self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_q = torch.optim.Adam(self.q_params, lr=cfg.lr)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)
        self.obs_mean, self.obs_std = torch.zeros(od), torch.ones(od)

    def set_obs_norm(self, buf):
        o = buf.o[:buf.n]
        self.obs_mean = torch.as_tensor(o.mean(0))
        self.obs_std = torch.as_tensor(np.maximum(o.std(0), 0.05))

    def norm(self, o):
        return ((o - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)

    def update(self, batch):
        cfg = self.cfg
        o, a, r, o2, d = [torch.as_tensor(x) for x in batch]
        o, o2 = self.norm(o), self.norm(o2)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.action_logprob(o2)
            y = r + cfg.gamma * (1.0 - d) * (torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - alpha * logp2)
        loss_q = F.mse_loss(self.q1(o, a), y) + F.mse_loss(self.q2(o, a), y)
        self.opt_q.zero_grad(); loss_q.backward(); self.opt_q.step()
        for p in self.q_params:
            p.requires_grad_(False)
        a_pi, logp = self.actor.action_logprob(o)
        q_pi = torch.min(self.q1(o, a_pi), self.q2(o, a_pi))
        loss_pi = (alpha * logp - q_pi).mean()
        self.opt_pi.zero_grad(); loss_pi.backward(); self.opt_pi.step()
        for p in self.q_params:
            p.requires_grad_(True)
        loss_alpha = -(self.log_alpha * (logp.detach() + cfg.target_entropy)).mean()
        self.opt_alpha.zero_grad(); loss_alpha.backward(); self.opt_alpha.step()
        with torch.no_grad():
            for p, pt in zip(self.q_params, self.qt_params):
                pt.mul_(1.0 - cfg.tau).add_(p, alpha=cfg.tau)
        return {"loss_q": loss_q.item(), "loss_pi": loss_pi.item(), "entropy": float(-logp.mean().item()),
                "q": float(q_pi.mean().item()), "alpha": float(alpha.item())}

    # ---- checkpoints
    def state(self, logs=None):
        return {"format_version": 3, "cfg": self.cfg.__dict__.copy(), "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "q1_target": self.q1_t.state_dict(), "q2_target": self.q2_t.state_dict(),
                "opt_actor": self.opt_pi.state_dict(), "opt_critic": self.opt_q.state_dict(),
                "log_alpha": self.log_alpha.detach().clone(), "opt_alpha": self.opt_alpha.state_dict(),
                "obs_mean": self.obs_mean.clone(), "obs_std": self.obs_std.clone(),
                "training_logs": dict(logs or {})}

    @classmethod
    def from_state(cls, ck):
        cfg = SACCfg(**{k: (tuple(v) if k == "actor_hidden" else v) for k, v in ck["cfg"].items()})
        ag = cls(cfg)
        ag.actor.load_state_dict(ck["actor"])
        ag.q1.load_state_dict(ck["q1"]); ag.q2.load_state_dict(ck["q2"])
        ag.q1_t.load_state_dict(ck["q1_target"]); ag.q2_t.load_state_dict(ck["q2_target"])
        ag.opt_pi.load_state_dict(ck["opt_actor"]); ag.opt_q.load_state_dict(ck["opt_critic"])
        with torch.no_grad():
            ag.log_alpha.copy_(ck["log_alpha"])
        ag.opt_alpha.load_state_dict(ck["opt_alpha"])
        ag.obs_mean, ag.obs_std = ck["obs_mean"].clone(), ck["obs_std"].clone()
        return ag, defaultdict(list, ck.get("training_logs", {}))


def train_sac(cfg, env_cls, log_every_steps=10_000, tag=""):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    env = env_cls(cfg.n_envs, seed=cfg.seed, vmax=cfg.vmax)
    agent = SACAgent(cfg); actor = agent.actor
    N = cfg.n_envs
    buf = Replay(min(cfg.buffer_size, cfg.total_steps), cfg.obs_dim, cfg.act_dim, seed=cfg.seed)
    obs = env.reset()
    theta, since = actor.sample_theta(N), np.zeros(N, dtype=int)
    ep_buf, logs, t0 = deque(maxlen=100), defaultdict(list), time.time()
    gstep, credit, normed, st = 0, 0.0, False, {}
    log_every = max(1, log_every_steps // N)
    for it in range(cfg.total_steps // N):
        if gstep < cfg.warmup_steps:
            act = np.random.uniform(-1, 1, (N, cfg.act_dim)).astype(np.float32)
        else:
            act = actor.act(agent.norm(torch.as_tensor(obs)), theta).numpy()
        nobs, rew, term, trunc, info = env.step(act)
        buf.add(obs, act, rew, info["final_obs"], term.astype(np.float32))     # time-outs bootstrap
        ep_buf.extend(info["episodes"])
        obs, gstep = nobs, gstep + N
        theta = resample_theta(actor, theta, since, cfg.sde_sample_freq, term | trunc)
        if not normed and gstep >= cfg.warmup_steps:
            agent.set_obs_norm(buf); normed = True
        if normed:
            credit += N * cfg.utd
            while credit >= 1.0:
                st = agent.update(buf.sample(cfg.batch_size)); credit -= 1.0
        if (it + 1) % log_every == 0 and st:
            o = agent.norm(torch.as_tensor(buf.o[:min(buf.n, 2048)]))
            shat = actor.scale_stat(o)
            nu = float(actor.nu().item())
            rho = float(actor.corr()[0, 1].item())
            m = lambda key: float(np.mean([e[key] for e in ep_buf])) if ep_buf else float("nan")
            for key, val in [("step", gstep), ("ret", m("ret")), ("success", m("success")), ("collision", m("collision")),
                             ("cont", m("cont")), ("alpha", st["alpha"]), ("nu", nu), ("rho", rho), ("shat", shat),
                             ("entropy", st["entropy"]), ("q", st["q"])]:
                logs[key].append(val)
            print(f"[{tag}] steps {gstep:>8,} | ret {m('ret'):7.2f} | succ {m('success'):.2f} | coll {m('collision'):.2f}"
                  f" | C_train {m('cont'):5.2f} | alpha {st['alpha']:.3f} | nu {nu:6.2f} | rho {rho:+.2f}"
                  f" | shat {shat:.3f} | {gstep/(time.time()-t0):5.0f} sps", flush=True)
    return agent, logs


# =====================================================================================================  export
def export_policy_npz(agent, path):
    """Deterministic mean network + everything the ROS node needs to sample the same exploration noise."""
    a, c = agent.actor, agent.cfg
    t = lambda x: x.detach().cpu().numpy().astype(np.float64)
    P = {"family": np.array(FAMILY_ID[c.family]),
         "obs_mean": t(agent.obs_mean), "obs_var": t(agent.obs_std) ** 2 - 1e-8,   # node adds 1e-8 back
         "W1": t(a.pi_net[0].weight).T, "b1": t(a.pi_net[0].bias),
         "W2": t(a.pi_net[2].weight).T, "b2": t(a.pi_net[2].bias),
         "Wm": t(a.mu.weight).T, "bm": t(a.mu.bias),
         "vmax": np.array(c.vmax), "dt": np.array(0.05), "sde_n": np.array(c.sde_sample_freq)}
    if c.family == "sac":
        P.update(Wls=t(a.ls.weight).T, bls=t(a.ls.bias), ls_min=np.array(a.lo), ls_max=np.array(a.hi))
    else:
        P.update(sigma=t(a.sigma()), corr_chol=t(a.corr_chol()), nu=np.array(float(a.nu().item())
                 if c.family == "student_t" else 1e9))
    np.savez(path, **P)
    return path
