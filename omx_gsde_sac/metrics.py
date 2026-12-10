"""Smoothness metrics shared by the simulator evaluation and the real-robot / Gazebo log comparison (numpy only)."""
import numpy as np


def _valid(done, order):
    """Validity of the `order`-th finite difference: no episode boundary inside the window."""
    done = np.asarray(done, dtype=bool)
    T = len(done)
    if T <= order:
        return np.zeros(0, dtype=bool)
    c = np.concatenate([[0], np.cumsum(done)])
    # window t..t+order-1 of 'done' flags must contain no True (done[t] means a reset follows step t)
    return (c[order: T] - c[0: T - order]) == 0


def _diff(x, order, done):
    x = np.asarray(x, dtype=np.float64)
    d = np.diff(x, n=order, axis=0)
    v = _valid(done, order)
    return d[v] if len(v) else d[:0]


def smoothness_metrics(actions, q_cmd, done, dt, q_meas=None):
    """actions (T,4) in [-1,1]; q_cmd (T,4) commanded joint positions [rad]; done (T,) True on the last step of an episode.

    paper_C  : Raffin et al. continuity cost 100 * mean(|a_{t+1}-a_t| / 2)  (lower = smoother)
    qcmd_*   : RMS joint velocity / acceleration / jerk of the *commanded* trajectory (what the servos receive)
    """
    da = _diff(actions, 1, done)
    d2 = _diff(actions, 2, done)
    out = {
        "paper_C": float(100.0 * np.mean(np.abs(da) / 2.0)) if da.size else np.nan,
        "rms_delta_a": float(np.sqrt(np.mean(da ** 2))) if da.size else np.nan,
        "p95_abs_delta_a": float(np.quantile(np.abs(da), 0.95)) if da.size else np.nan,
        "max_abs_delta_a": float(np.max(np.abs(da))) if da.size else np.nan,
        "act_jerk_rms": float(np.sqrt(np.mean(d2 ** 2))) if d2.size else np.nan,
    }
    for name, order in (("vel", 1), ("acc", 2), ("jerk", 3)):
        d = _diff(q_cmd, order, done) / dt ** order
        out[f"qcmd_{name}_rms"] = float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan
    if q_meas is not None:
        d = _diff(q_meas, 2, done) / dt ** 2
        out["qmeas_acc_rms"] = float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan
    return out
