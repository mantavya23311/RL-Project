"""Per-target and sim-vs-hardware charts.  usage: python make_report_charts.py <omx_gsde_sac folder>"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
root = sys.argv[1]; out = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root); sys.dont_write_bytecode = True
from omx_gsde_sac.metrics import smoothness_metrics
V = [("sac", "Standard SAC", "tab:red"), ("gaussian", "gSDE", "tab:blue"), ("student_t", "Elliptical gSDE", "tab:green")]
M = [("paper_C", "continuity cost C"), ("p95_abs_delta_a", "95th-percentile action jump"),
     ("qcmd_jerk_rms", "COMMANDED joint jerk [rad/s³]"), ("qmeas_acc_rms", "MEASURED joint accel [rad/s²]")]
rows = []
for v, label, _ in V:
    d = pd.read_csv(f"{out}/combined/{v}.csv")
    for ep, g in d.groupby("episode"):
        rows.append({"policy": v, "target": ep % 5 + 1, "run": ep // 5 + 1, **smoothness_metrics(g[[f"a{i}" for i in range(4)]].values,
            g[[f"qcmd{i}" for i in range(4)]].values, g["done"].astype(bool).values, 0.05, g[[f"q{i}" for i in range(4)]].values)})
r = pd.DataFrame(rows); r.to_csv(f"{out}/per_target_metrics.csv", index=False)
fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
for a, (k, title) in zip(ax, M):
    w = r.pivot_table(index="target", columns="policy", values=k)[[v for v, _, _ in V]]
    for _, row in w.iterrows():
        a.plot(range(3), row.values, color="0.75", lw=.8, zorder=1)
    for i, (v, label, c) in enumerate(V):
        a.bar(i, w[v].mean(), yerr=w[v].std(), color=c, alpha=.45, capsize=5)
        a.scatter([i] * len(w), w[v], color=c, s=28, zorder=3)
    a.set_xticks(range(3)); a.set_xticklabels(["SAC", "gSDE", "Elliptical\ngSDE"]); a.set_title(title, fontsize=10); a.set_ylim(bottom=0)
fig.suptitle("Real OpenMANIPULATOR-X: 5 targets x 2 runs per policy (bar = mean ± std, dot = one target, both runs averaged, lower = smoother)")
plt.tight_layout(); plt.savefig(f"{out}/hw_per_target.png", dpi=170); plt.close()
sim = pd.read_csv(f"{root}/runs/sim_results_per_seed.csv").set_index("variant")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (sk, hk, title) in zip(ax, [("explore_paper_C", "paper_C", "continuity cost C"),
                                   ("explore_qcmd_jerk_rms", "qcmd_jerk_rms", "commanded joint jerk [rad/s³]")]):
    x = np.arange(3)
    a.bar(x - .2, [sim.loc[v, sk] for v, _, _ in V], .4, label="simulator (random targets)", color="0.65")
    a.bar(x + .2, [r[r.policy == v][hk].mean() for v, _, _ in V], .4, label="real arm (5 fixed targets)", color="0.25")
    a.set_xticks(x); a.set_xticklabels(["SAC", "gSDE", "Elliptical gSDE"]); a.set_title(title); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{out}/sim_vs_hardware.png", dpi=170)
print(r.groupby("policy")[[k for k, _ in M]].agg(["mean", "std"]).round(2).T.to_string())
