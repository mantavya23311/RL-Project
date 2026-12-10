#!/usr/bin/env python3
"""Compare run logs written by policy_runner (Gazebo or real robot). No ROS needed, runs anywhere.

    python -m omx_gsde_sac.compare_logs hw_sac.csv hw_gsde.csv hw_elliptical.csv --out hw_compare
    (each CSV has its own `label` column; use --labels to override, e.g. --labels "SAC" "gSDE" "Elliptical gSDE")
"""
import argparse
import os

import numpy as np
import pandas as pd

from .metrics import smoothness_metrics

PALETTE = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", default="compare_out")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--episode", type=int, default=0, help="episode index used for the overlay plots")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for i, p in enumerate(args.csv):
        df = pd.read_csv(p)
        name = args.labels[i] if args.labels and i < len(args.labels) else str(df["label"].iloc[0])
        runs[name] = (df, pd.read_csv(p.replace(".csv", "_episodes.csv")) if os.path.exists(p.replace(".csv", "_episodes.csv")) else None)

    rows = []
    for name, (df, ep) in runs.items():
        m = smoothness_metrics(df[[f"a{i}" for i in range(4)]].values, df[[f"qcmd{i}" for i in range(4)]].values,
                               df["done"].astype(bool).values, args.dt, df[[f"q{i}" for i in range(4)]].values)
        r = {"run": name, "episodes": int(df["episode"].nunique()), **m}
        if ep is not None:
            r.update(success_rate=float(ep["success"].mean()), mean_steps=float(ep["steps"].mean()),
                     mean_final_dist_cm=100 * float(ep["final_dist_m"].mean()))
        rows.append(r)
    res = pd.DataFrame(rows).set_index("run")
    res.to_csv(os.path.join(args.out, "smoothness_table.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(res.T)

    keys = [("paper_C", "continuity cost C"), ("p95_abs_delta_a", "p95 |Δa|"),
            ("qcmd_acc_rms", "cmd accel RMS [rad/s²]"), ("qcmd_jerk_rms", "cmd jerk RMS [rad/s³]")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a_, (k, t) in zip(ax, keys):
        a_.bar(range(len(res)), res[k], color=PALETTE[:len(res)])
        a_.set_xticks(range(len(res))); a_.set_xticklabels(res.index, rotation=12, ha="right", fontsize=8)
        a_.set_title(t + " (lower = smoother)", fontsize=9); a_.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "smoothness_bars.png"), dpi=170); plt.close()

    fig, ax = plt.subplots(2, 3, figsize=(16, 6.5))
    for c, (name, (df, _)) in zip(PALETTE, runs.items()):
        e = df[df.episode == args.episode]
        if e.empty:
            continue
        t = e["step"].values * args.dt
        for j, jn in enumerate((1, 2)):
            ax[j, 0].plot(t, e[f"a{jn}"], color=c, lw=1.1, label=name if j == 0 else None)
            ax[j, 1].plot(t, e[f"qcmd{jn}"], color=c, lw=1.1)
            ax[j, 1].plot(t, e[f"q{jn}"], color=c, lw=.8, ls="--", alpha=.6)
        ax[0, 2].plot(t, e["dist"] * 100, color=c, lw=1.2)
        ax[1, 2].plot(e["ex"], e["ez"], color=c, lw=1.2)
        ax[1, 2].plot(e["tx"].iloc[0], e["tz"].iloc[0], "k*", ms=10)
    titles = ["action a2 (joint 2)", "joint-2 command (solid) / measured (dashed) [rad]", "tool-target distance [cm]",
              "action a3 (joint 3)", "joint-3 command / measured [rad]", "tool path x-z [m]  (* = target)"]
    for a_, t in zip(ax.ravel(), titles):
        a_.set_title(t, fontsize=9); a_.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8); ax[1, 0].set_xlabel("time [s]"); ax[1, 1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, f"episode{args.episode}_overlay.png"), dpi=170); plt.close()
    print(f"\nSaved to {args.out}/ : smoothness_table.csv, smoothness_bars.png, episode{args.episode}_overlay.png")


if __name__ == "__main__":
    main()
