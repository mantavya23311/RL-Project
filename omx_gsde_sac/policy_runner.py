#!/usr/bin/env python3
"""ROS 2 node: run a trained SAC / gSDE / elliptical-gSDE reaching policy on OpenMANIPULATOR-X (Gazebo or hardware).

For each episode the arm goes HOME, then the policy drives the tool tip toward a virtual 3-D target with its
EXPLORATION NOISE SWITCHED ON (explore:=true, default), which is what makes the smooth-vs-jerky difference visible:
  * standard SAC     -> a new random action every 50 ms        -> chattering joints
  * gSDE / elliptical-> noise matrix held for sde_n steps (0.4 s) -> smooth, coherent exploratory motion
Run the three policies with the SAME target_seed and compare the CSV logs with `compare_logs`.

Subscribes : /joint_states (sensor_msgs/JointState)
Publishes  : /arm_controller/joint_trajectory (trajectory_msgs/JointTrajectory, one streamed point per step)
             /omx_gsde/target (visualization_msgs/Marker, the virtual target, optional)
Safety     : joint-limit clamp (omx_kin.Q_LO/Q_HI), floor check on elbow/wrist/tool, stale-joint-state hold,
             speed_scale, per-step max joint increment, Ctrl-C holds the current pose.
"""
import csv
import math
import os
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

from . import omx_kin as K


from .numpy_policy import NumpyPolicy  # noqa: E402


class PolicyRunner(Node):
    def __init__(self):
        super().__init__("omx_policy_runner")
        D = {"policy_npz": "policy.npz", "label": "run", "explore": True, "noise_scale": 1.0,
             "n_episodes": 5, "target_seed": 123, "speed_scale": 1.0, "rate_hz": 20.0,
             "episode_seconds": 10.0, "home_seconds": 5.0, "tol": 0.02, "csv_path": "run_log.csv",
             "joint_names": ["joint1", "joint2", "joint3", "joint4"],
             "joint_state_topic": "/joint_states", "command_topic": "/arm_controller/joint_trajectory",
             "stale_seconds": 0.3, "max_step_rad": 0.06, "publish_marker": True, "marker_frame": "link1",
             "targets": [0.0], "table_z": K.TABLE_Z}
        for k, v in D.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        self.policy = NumpyPolicy(g("policy_npz"))
        self.label, self.explore, self.noise_scale = str(g("label")), bool(g("explore")), float(g("noise_scale"))
        self.joints = list(g("joint_names"))
        self.hz, self.tol = float(g("rate_hz")), float(g("tol"))
        self.dt = 1.0 / self.hz
        if abs(self.dt - self.policy.dt) > 1e-6:
            self.get_logger().warn(f"rate_hz={self.hz} differs from the training rate {1/self.policy.dt:.1f} Hz")
        self.speed_scale = float(g("speed_scale"))
        self.vmax = self.policy.vmax * self.speed_scale
        self.ep_steps = int(float(g("episode_seconds")) * self.hz)
        self.home_s, self.stale_s, self.max_step = float(g("home_seconds")), float(g("stale_seconds")), float(g("max_step_rad"))
        n_ep = int(g("n_episodes"))
        flat = list(g("targets"))
        if len(flat) >= 3 and len(flat) % 3 == 0:                      # explicit targets [x,y,z,x,y,z,...] (base frame, m)
            self.targets = np.array(flat, float).reshape(-1, 3)
        else:
            self.targets = K.DEFAULT_TARGETS
        self.n_ep = min(n_ep, len(self.targets))
        self.floor = float(g("table_z")) + K.CLEARANCE
        self.q = None
        self.q_prev, self.t_prev, self.dq = None, None, np.zeros(4)
        self.js_time = None
        self.create_subscription(JointState, g("joint_state_topic"), self.on_js, 10)
        self.pub = self.create_publisher(JointTrajectory, g("command_topic"), 10)
        self.marker_pub = self.create_publisher(Marker, "/omx_gsde/target", 1) if g("publish_marker") else None
        self.marker_frame = str(g("marker_frame"))

        path = os.path.expanduser(str(g("csv_path")))
        self.step_f = open(path, "w", newline="")
        self.w = csv.writer(self.step_f)
        self.w.writerow(["label", "episode", "step", "t", "tx", "ty", "tz", "ex", "ey", "ez", "dist"]
                        + [f"a{i}" for i in range(4)] + [f"qcmd{i}" for i in range(4)] + [f"q{i}" for i in range(4)] + ["done"])
        self.ep_f = open(path.replace(".csv", "_episodes.csv"), "w", newline="")
        self.ew = csv.writer(self.ep_f)
        self.ew.writerow(["label", "episode", "success", "steps", "seconds", "final_dist_m", "end_reason"])

        self.phase, self.ep, self.step, self.t_phase = "WAIT", 0, 0, time.time()
        self.q_cmd, self.home_from = None, None
        self.create_timer(self.dt, self.tick)
        self.get_logger().info(f"[{self.label}] family={self.policy.family} (0=SAC,1=gSDE,2=elliptical) vmax={self.vmax:.2f} rad/s, "
                               f"{self.n_ep} episodes, explore={self.explore}, noise_scale={self.noise_scale}")

    # ------------------------------------------------------------------ io
    def on_js(self, msg):
        m = dict(zip(msg.name, msg.position))
        if not all(j in m for j in self.joints):
            return
        q = np.array([m[j] for j in self.joints])
        now = time.time()
        if self.q is not None and self.t_prev is not None and now - self.t_prev > 1e-3:
            self.dq = 0.7 * self.dq + 0.3 * (q - self.q) / (now - self.t_prev)     # lightly filtered finite difference
        self.q, self.t_prev, self.js_time = q, now, now

    def send(self, q, seconds):
        m = JointTrajectory()
        m.joint_names = self.joints
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q]
        s = max(seconds, 1e-3)
        p.time_from_start = Duration(sec=int(s), nanosec=int((s % 1) * 1e9))
        m.points = [p]
        self.pub.publish(m)

    def show_target(self, tgt):
        if self.marker_pub is None:
            return
        mk = Marker()
        mk.header.frame_id, mk.header.stamp = self.marker_frame, self.get_clock().now().to_msg()
        mk.ns, mk.id, mk.type, mk.action = "omx_gsde", 0, Marker.SPHERE, Marker.ADD
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = map(float, tgt)
        mk.pose.orientation.w = 1.0
        mk.scale.x = mk.scale.y = mk.scale.z = 2 * self.tol
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.2, 0.2, 0.8
        self.marker_pub.publish(mk)

    # ------------------------------------------------------------------ state machine
    def tick(self):
        if self.q is None:
            return
        if self.js_time is not None and time.time() - self.js_time > self.stale_s:
            self.get_logger().warn("stale /joint_states: holding", throttle_duration_sec=2.0)
            return
        now = time.time()
        if self.phase == "WAIT":
            self.phase, self.t_phase, self.home_from = "HOME", now, self.q.copy()
            self.get_logger().info("moving to HOME")
        if self.phase == "HOME":
            # smooth (cosine) interpolation from the current pose to HOME, streamed as small steps
            s = min((now - self.t_phase) / self.home_s, 1.0)
            ease = 0.5 - 0.5 * math.cos(math.pi * s)
            self.send(self.home_from + ease * (K.HOME - self.home_from), self.dt * 2)
            if s >= 1.0 and now - self.t_phase > self.home_s + 1.0 and np.abs(self.q - K.HOME).max() < 0.06:
                if self.ep >= self.n_ep:
                    self.phase = "DONE"
                    return
                self.tgt = self.targets[self.ep]
                self.q_cmd, self.step, self.t_phase = self.q.copy(), 0, now
                self.policy.reset_noise()
                self.phase = "RUN"
                self.get_logger().info(f"episode {self.ep + 1}/{self.n_ep}: target {np.round(self.tgt, 3).tolist()}")
            return
        if self.phase == "RUN":
            self.show_target(self.tgt)
            ee = K.fk(self.q)
            dist = float(np.linalg.norm(self.tgt - ee))
            reason = None
            if dist < self.tol:
                reason = "reached"
            elif self.step >= self.ep_steps:
                reason = "timeout"
            elif K.min_height(self.q) < self.floor - 0.01:
                reason = "floor_guard"
            obs = K.make_obs(self.q, self.dq, self.tgt, self.policy.vmax)      # normalise with the TRAINING vmax
            a, _ = self.policy.act(obs, self.explore, self.noise_scale)
            a = np.clip(a, -1.0, 1.0)
            if reason is None:
                step_q = np.clip(a * self.vmax * self.dt, -self.max_step, self.max_step)
                q_new = np.clip(self.q_cmd + step_q, K.Q_LO, K.Q_HI)
                h = K.min_height(q_new)                  # checked before sending
                if h >= self.floor or h >= K.min_height(self.q_cmd):
                    self.q_cmd = q_new
                self.send(self.q_cmd, self.dt * 2)
            self.w.writerow([self.label, self.ep, self.step, f"{now - self.t_phase:.3f}", *self.tgt.round(5), *ee.round(5),
                             f"{dist:.5f}", *np.round(a, 5), *np.round(self.q_cmd, 5), *np.round(self.q, 5), int(reason is not None)])
            self.step += 1
            if reason is not None:
                self.ew.writerow([self.label, self.ep, int(reason == "reached"), self.step, f"{now - self.t_phase:.2f}",
                                  f"{dist:.4f}", reason])
                self.step_f.flush(); self.ep_f.flush()
                self.get_logger().info(f"  -> {reason} after {self.step} steps, final distance {100 * dist:.1f} cm")
                self.ep += 1
                self.phase, self.t_phase, self.home_from = "HOME", now, self.q.copy()
            return
        if self.phase == "DONE":
            self.get_logger().info(f"finished; logs: {self.step_f.name}")
            self.step_f.close(); self.ep_f.close()
            self.phase = "CLOSED"
            raise SystemExit

    def hold(self):
        if self.q is not None:
            try:
                self.send(self.q, 0.5)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = PolicyRunner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.hold()
        try:
            node.step_f.flush(); node.ep_f.flush()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
