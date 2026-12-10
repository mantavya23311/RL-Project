"""OpenMANIPULATOR-X analytic kinematics + observation builder (numpy only).

Shared by the training simulator and the ROS 2 node so that the policy sees *identical* inputs in both.
Frame: base frame at the joint-1 axis (the frame in which the assignment's reference poses are given):
    q = [0,0,0,0]        -> p = [0.2740, 0, 0.1875]
    q = [0,-1.0,0.7,0.3] -> p = [0.1497, 0, 0.1855]      (both reproduced by fk(); see self_check())
Planar chain after joint 1 (pitch joints 2,3,4 about +y): link vectors (x forward, z up)
    joint2 -> joint3 : (0.024, 0.128)    joint3 -> joint4 : (0.124, 0)    joint4 -> end effector : (0.126, 0)
"""
import numpy as np

Z0 = 0.0595                       # height of joint 2 above the base frame
S1 = (0.024, 0.128)               # joint2 -> joint3 (x, z) in the link-2 frame
L2, L3 = 0.124, 0.126
# Conservative joint limits (rad) used for training AND enforced by the ROS node (tighter than the servo limits).
Q_LO = np.array([-1.6, -1.4, -1.3, -1.6])
Q_HI = np.array([1.6, 1.4, 1.2, 1.8])
HOME = np.array([0.0, -1.0, 0.7, 0.3])
# Heights: z = 0 is the joint-1 origin. In the ROBOTIS URDF that is 1.7 cm above the bottom of the base (table ~ -0.017).
# MEASURE YOUR TABLE with `run_policy_hardware.py check` (rest the fingertips on it and read "lowest").
TABLE_Z = 0.0                     # conservative default
CLEARANCE = 0.03                  # keep every checked point this far above the table
FLOOR_Z = TABLE_Z + CLEARANCE
TIP = 0.025                       # fingers reach about this far beyond the tool point
# Fixed targets (base frame, m) for the robot runs: all >= 12 cm high, the same for every policy and episode count.
DEFAULT_TARGETS = np.array([[0.140, -0.083, 0.256], [0.144, 0.109, 0.137], [0.124, 0.142, 0.135],
                            [0.220, -0.080, 0.180], [0.200, 0.050, 0.130],
                            [0.280, 0.088, 0.139], [0.220, 0.221, 0.182], [0.238, 0.063, 0.223],
                            [0.107, 0.145, 0.245], [0.114, -0.146, 0.193]])
N_JOINTS = 4
OBS_DIM = 15
ACT_DIM = 4


def fk_points(q):
    """q (...,4) -> (elbow, wrist, ee), each (...,3), in the base frame."""
    q = np.asarray(q, dtype=np.float64)
    q1, q2, q3, q4 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a2, a3 = q2, q2 + q3
    a4 = a3 + q4
    r1 = S1[0] * np.cos(a2) + S1[1] * np.sin(a2)
    h1 = -S1[0] * np.sin(a2) + S1[1] * np.cos(a2)
    r_el, z_el = r1, Z0 + h1
    r_w, z_w = r_el + L2 * np.cos(a3), z_el - L2 * np.sin(a3)
    r_e, z_e = r_w + L3 * np.cos(a4), z_w - L3 * np.sin(a4)
    c, s = np.cos(q1), np.sin(q1)
    pt = lambda r, z: np.stack([r * c, r * s, z], axis=-1)
    return pt(r_el, z_el), pt(r_w, z_w), pt(r_e, z_e)


def fk(q):
    return fk_points(q)[2]


def min_height(q):
    """Lowest of elbow, wrist, tool point and fingertip."""
    q = np.asarray(q, dtype=np.float64)
    el, wr, ee = fk_points(q)
    tip_z = ee[..., 2] - TIP * np.sin(q[..., 1] + q[..., 2] + q[..., 3])
    return np.minimum(np.minimum(el[..., 2], wr[..., 2]), np.minimum(ee[..., 2], tip_z))


def make_obs(q, dq, target, vmax):
    """Observation (...,15): normalised q (4), dq/vmax (4), (target-ee)/0.3 (3), ee/0.3 (3), |target-ee|/0.5 (1)."""
    q, dq, target = np.asarray(q, float), np.asarray(dq, float), np.asarray(target, float)
    ee = fk(q)
    delta = target - ee
    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
    qn = (q - 0.5 * (Q_LO + Q_HI)) / (0.5 * (Q_HI - Q_LO))
    return np.concatenate([qn, dq / vmax, delta / 0.3, ee / 0.3, dist / 0.5], axis=-1).astype(np.float32)


def sample_targets(rng, n, q_start=None):
    """Reachable targets: forward kinematics of random joint configurations inside a comfortable sub-box,
    kept above the table, away from the base and >= 6 cm from the start tool position."""
    lo = np.array([-1.0, -1.0, -0.6, -0.8])
    hi = np.array([1.0, 0.6, 1.0, 1.2])
    q_start = np.tile(HOME, (n, 1)) if q_start is None else q_start
    ee0 = fk(q_start)
    out = np.zeros((n, 3))
    todo = np.arange(n)
    for _ in range(200):
        qg = rng.uniform(lo, hi, (len(todo), 4))
        p = fk(qg)
        ok = (p[:, 2] > FLOOR_Z + 0.07) & (np.hypot(p[:, 0], p[:, 1]) > 0.12) & (min_height(qg) > FLOOR_Z + 0.02) \
            & (np.linalg.norm(p - ee0[todo], axis=1) > 0.06)
        out[todo[ok]] = p[ok]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    if len(todo):                                   # extremely unlikely; fall back to a fixed point
        out[todo] = np.array([0.20, 0.0, 0.12])
    return out


def self_check():
    p0, p1 = fk(np.zeros(4)), fk(HOME)
    assert np.allclose(p0, [0.2740, 0, 0.1875], atol=1e-3), p0
    assert np.allclose(p1, [0.1497, 0, 0.1855], atol=1e-3), p1
    return p0, p1


if __name__ == "__main__":
    print("FK(init) =", self_check()[0].round(4), "| FK(home) =", self_check()[1].round(4), "-> OK")
