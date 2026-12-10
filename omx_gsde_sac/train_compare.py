"""Train SAC / gSDE-SAC / elliptical-gSDE-SAC on the OpenMANIPULATOR-X reaching task, then compare smoothness.

    python -m omx_gsde_sac.train_compare --steps 150000 --seeds 0 1 2 --out runs

Outputs in --out:
    checkpoints/<variant>_seed<k>.pt        full SAC checkpoints (re-used if present, training is skipped)
    policies/<variant>_seed<k>.npz          policy file for the ROS 2 node (policy_runner)
    sim_results_per_seed.csv, sim_summary.csv
    sim_learning_curves.png, sim_smoothness_bars.png, sim_same_target_traces.png
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from . import omx_kin as K
from .gsde_sac import SACAgent, SACCfg, export_policy_npz, resample_theta, train_sac
from .metrics import smoothness_metrics
from .omx_reach_env import OMXReachBatchEnv

VARIANTS = {
    "sac": ("Standard SAC (i.i.d. noise)", dict(family="sac")),
    "gaussian": ("gSDE (Raffin et al. 2021)", dict(family="gaussian", learn_nu=False, learn_corr=False)),
    "student_t": ("Elliptical gSDE (proposed)", dict(family="student_t", learn_nu=True, learn_corr=True)),
}
COLORS = {"sac": "tab:red", "gaussian": "tab:blue", "student_t": "tab:green"}


@torch.no_grad()
def rollout(agent, steps, seed, explore, vmax, targets=None):
    """One environment, `steps` control steps. Returns per-step arrays and the finished-episode list."""
    env = OMXReachBatchEnv(1, seed=seed, vmax=vmax)
    env.fixed_targets = targets
    obs = env.reset()
    actor, n = agent.actor, agent.cfg.sde_sample_freq
    theta, since = actor.sample_theta(1), np.zeros(1, dtype=int)
    A, QC, Q, EE, D, TG, eps_list = [], [], [], [], [], [], []
    for _ in range(steps):
        tgt = env.target[0].copy()
        a = actor.act(agent.norm(torch.as_tensor(obs)), theta, deterministic=not explore).numpy()
        obs, _, term, trunc, info = env.step(a)
        A.append(a[0]); QC.append(info["q_cmd"][0]); Q.append(info["q"][0]); EE.append(info["ee"][0]); TG.append(tgt)
        D.append(bool((term | trunc)[0]))
        eps_list += info["episodes"]
        if explore:
            theta = resample_theta(actor, theta, since, n, term | trunc)
    return {k: np.asarray(v) for k, v in dict(a=A, q_cmd=QC, q=Q, ee=EE, done=D, target=TG).items()}, eps_list


def evaluate(agent, seed, n_steps, vmax):
    out = {}
    for name, explore in (("det", False), ("explore", True)):
        tr, eps = rollout(agent, n_steps, seed + (0 if not explore else 500), explore, vmax)
        m = smoothness_metrics(tr["a"], tr["q_cmd"], tr["done"], OMXReachBatchEnv.DT, tr["q"])
        for k, v in m.items():
            out[f"{name}_{k}"] = v
        out[f"{name}_success"] = float(np.mean([e["success"] for e in eps])) if eps else np.nan
        out[f"{name}_collision"] = float(np.mean([e["collision"] for e in eps])) if eps else np.nan
        out[f"{name}_return"] = float(np.mean([e["ret"] for e in eps])) if eps else np.nan
        out[f"{name}_ep_len"] = float(np.mean([e["len"] for e in eps])) if eps else np.nan
        out[f"{name}_final_dist_cm"] = 100 * float(np.mean([e["final_dist"] for e in eps])) if eps else np.nan
    return out


def plots(df, curves, agents, out, vmax):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # learning curves
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for v, (label, _) in VARIANTS.items():
        g = curves[curves.variant == v] if "variant" in curves else curves
        if g.empty:
            continue
        for a_, col, ttl in zip(ax, ["cont", "success", "ret"], ["Training continuity cost C (lower = smoother)", "Success rate", "Episode return"]):
            s = g.groupby("step")[col].agg(["mean", "std"]).fillna(0)
            a_.plot(s.index / 1e3, s["mean"], color=COLORS[v], label=label)
            a_.fill_between(s.index / 1e3, s["mean"] - s["std"], s["mean"] + s["std"], color=COLORS[v], alpha=.15)
            a_.set_title(ttl); a_.set_xlabel("environment steps (k)"); a_.grid(alpha=.3)
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(out, "sim_learning_curves.png"), dpi=170); plt.close()
    # smoothness bars (exploration mode = what is shown on the robot)
    mets = [("explore_paper_C", "continuity cost C"), ("explore_p95_abs_delta_a", "p95 |Δa|"),
            ("explore_qcmd_acc_rms", "cmd. joint accel RMS [rad/s²]"), ("explore_qcmd_jerk_rms", "cmd. joint jerk RMS [rad/s³]")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for a_, (col, ttl) in zip(ax, mets):
        for i, v in enumerate(VARIANTS):
            g = df[df.variant == v][col]
            if g.empty:
                continue
            a_.bar(i, g.mean(), yerr=g.std() if len(g) > 1 else 0, color=COLORS[v], capsize=4)
            a_.scatter([i] * len(g), g, color="k", s=10, zorder=3)
        a_.set_xticks(range(len(VARIANTS))); a_.set_xticklabels(["SAC", "gSDE", "elliptical\ngSDE"])
        a_.set_title(ttl); a_.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "sim_smoothness_bars.png"), dpi=170); plt.close()
    # same-target traces (seed 0 agents)
    tgt = np.array([[0.20, 0.10, 0.12]])
    fig, ax = plt.subplots(2, 3, figsize=(16, 6), sharex="col")
    for v, (label, _) in VARIANTS.items():
        ag = agents.get((v, 0))
        if ag is None:
            continue
        torch.manual_seed(7)
        tr, _ = rollout(ag, 120, 4242, True, vmax, targets=tgt)
        t = np.arange(len(tr["a"])) * OMXReachBatchEnv.DT
        ax[0, 0].plot(t, tr["a"][:, 1], color=COLORS[v], label=label, lw=1.2)
        ax[1, 0].plot(t, tr["a"][:, 2], color=COLORS[v], lw=1.2)
        ax[0, 1].plot(t, tr["q_cmd"][:, 1], color=COLORS[v], lw=1.2)
        ax[1, 1].plot(t, tr["q_cmd"][:, 2], color=COLORS[v], lw=1.2)
        ax[0, 2].plot(t, np.linalg.norm(tr["ee"] - tgt, axis=1) * 100, color=COLORS[v], lw=1.2)
        ax[1, 2].plot(tr["ee"][:, 0], tr["ee"][:, 2], color=COLORS[v], lw=1.2)
    for a_, ttl in zip([ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]],
                       ["action a2 (joint 2)", "joint-2 command [rad]", "tool-target distance [cm]",
                        "action a3 (joint 3)", "joint-3 command [rad]", "tool path in x-z plane [m]"]):
        a_.set_title(ttl); a_.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8); ax[1, 0].set_xlabel("time [s]"); ax[1, 1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(os.path.join(out, "sim_same_target_traces.png"), dpi=170); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--vmax", type=float, default=0.8, help="max joint speed [rad/s] at |a|=1 (use the same on hardware)")
    ap.add_argument("--sde_n", type=int, default=8)
    ap.add_argument("--eval_steps", type=int, default=6000)
    ap.add_argument("--n_envs", type=int, default=16)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    for sub in ("checkpoints", "policies"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    rows, curve_rows, agents = [], [], {}
    for v in args.variants:
        for sd in args.seeds:
            name = f"{v}_seed{sd}"
            ck_path = os.path.join(args.out, "checkpoints", name + ".pt")
            if os.path.isfile(ck_path):
                print(f"[{name}] checkpoint found -> loading (delete it to retrain)")
                ag, lg = SACAgent.from_state(torch.load(ck_path, map_location="cpu", weights_only=False))
            else:
                cfg = SACCfg(**VARIANTS[v][1], total_steps=args.steps, sde_sample_freq=args.sde_n, seed=sd,
                             vmax=args.vmax, n_envs=args.n_envs)
                ag, lg = train_sac(cfg, OMXReachBatchEnv, tag=name)
                torch.save(ag.state(lg), ck_path)
            export_policy_npz(ag, os.path.join(args.out, "policies", name + ".npz"))
            agents[(v, sd)] = ag
            r = {"variant": v, "label": VARIANTS[v][0], "seed": sd, **evaluate(ag, 9000 + sd, args.eval_steps, args.vmax)}
            r["learned_nu"] = float(ag.actor.nu().item()); r["learned_rho"] = float(ag.actor.corr()[0, 1].item())
            rows.append(r)
            for j, s in enumerate(lg["step"]):
                curve_rows.append({"variant": v, "seed": sd, "step": s, "cont": lg["cont"][j],
                                   "success": lg["success"][j], "ret": lg["ret"][j]})
            print(f"[{name}] explore: success {r['explore_success']:.2f} | C {r['explore_paper_C']:.2f} | "
                  f"cmd jerk {r['explore_qcmd_jerk_rms']:.1f} | det success {r['det_success']:.2f}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(args.out, "sim_results_per_seed.csv"), index=False)

    df, curves = pd.DataFrame(rows), pd.DataFrame(curve_rows)
    cols = ["explore_paper_C", "explore_p95_abs_delta_a", "explore_max_abs_delta_a", "explore_qcmd_acc_rms",
            "explore_qcmd_jerk_rms", "explore_success", "explore_collision", "explore_final_dist_cm",
            "det_success", "det_paper_C", "det_qcmd_jerk_rms"]
    summ = df.groupby("variant")[cols].agg(["mean", "std"])
    summ.to_csv(os.path.join(args.out, "sim_summary.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print("\n=== simulator summary (mean over seeds) ===")
        print(df.groupby("variant")[cols].mean().T)
    plots(df, curves, agents, args.out, args.vmax)
    print(f"\nSaved results, plots and policies in {args.out}/")


if __name__ == "__main__":
    main()
