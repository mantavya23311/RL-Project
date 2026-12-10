"""
Run a trained SAC / gSDE / elliptical-gSDE reaching policy on the real OpenMANIPULATOR-X over the DYNAMIXEL bus
(same U2D2 + dynamixel_sdk setup as your Assignment 3 run_hardware.py; no ROS needed).

The servos stay in the built-in POSITION Control Mode (never Current mode). The policy outputs joint velocities,
integrated into a position command that is streamed at 20 Hz. Exploration noise is ON by default, which is what
shows the difference between standard SAC (new noise every 50 ms) and gSDE (noise held for 8 steps).

    python run_policy_hardware.py check   --port COM3                       read only, torque off
    python run_policy_hardware.py run     --port COM3 --policy ..\\runs\\policies\\sac_seed0.npz --label sac
    python run_policy_hardware.py restore --port COM3
    add --mock to any command to test on the PC without the robot.

Keys (keep the terminal focused):  SPACE / e / Esc / Ctrl+C = torque OFF at once (THE ARM WILL FALL)
                                   h = soft stop: keep torque, hold the pose, go HOME and finish
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dxl_bus as dxl                                    # noqa: E402
from omx_gsde_sac import omx_kin as K                    # noqa: E402
from omx_gsde_sac.numpy_policy import NumpyPolicy       # noqa: E402

DT = 0.05                      # 20 Hz, the rate the policies were trained at
MAX_STEP_RAD = 0.06            # hard cap on the commanded joint increment per step
TRACK_FAULT = 0.35             # |q_cmd - q| above this (arm blocked / servo error) -> soft stop
SPEED_FAULT = 2.2              # measured joint speed [rad/s] above this -> soft stop
MAX_COMM_FAILURES = 5
START_MARGIN = 0.35            # rad past Q_LO/Q_HI still accepted as a starting (rest) pose
ESTOP_KEYS = (" ", "e", "\x1b", "\x03")


class EmergencyStop(Exception):
    pass


class SoftStop(Exception):
    pass


# ------------------------------------------------------------------------------------------------ serial recovery
RECOVER_SECONDS = 8.0
COMM = {"retries": 0}


def retry(bus, kb, fn):
    """Run a bus operation, riding out bursts of bad packets. The servos keep their last goal meanwhile (torque ON)."""
    t0 = last_reopen = time.perf_counter()
    while True:
        try:
            return fn()
        except (EmergencyStop, SoftStop, KeyboardInterrupt):
            raise
        except Exception as e:                                   # BusError, or serial errors from the SDK
            COMM["retries"] += 1
            now = time.perf_counter()
            if now - t0 > RECOVER_SECONDS:
                raise dxl.BusError(f"no communication for {RECOVER_SECONDS:.0f} s: {e}")
            print(f"  serial problem ({e}); retrying, arm is holding")
            check_keys_estop_only(kb)
            time.sleep(0.1)
            if now - last_reopen > 1.0:
                last_reopen = now
                try:
                    bus.reopen()
                except Exception as e2:
                    print("  reopen failed:", e2)


def diagnostics(bus):
    """Supply voltage, temperature and hardware-error flag of every joint servo."""
    for i in dxl.IDS:
        try:
            err, v, temp = bus.read(i, dxl.ADDR_HW_ERROR, 1), bus.read(i, 144, 2) / 10.0, bus.read(i, 146, 1)
            print(f"  ID {i}: {v:.1f} V, {temp} C, hardware error {err}")
        except Exception as e:
            print(f"  ID {i}: no answer ({e})")


# ------------------------------------------------------------------------------------------------ keyboard
class Keyboard:
    def __enter__(self):
        self.windows = sys.platform.startswith("win")
        self.old = None
        if self.windows:
            import msvcrt
            self.msvcrt = msvcrt
        elif sys.stdin.isatty():
            import termios, tty
            self.termios = termios
            self.old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            self.termios.tcsetattr(sys.stdin, self.termios.TCSADRAIN, self.old)

    def get(self):
        if self.windows:
            return self.msvcrt.getwch().lower() if self.msvcrt.kbhit() else None
        if self.old is None:
            return None
        import select
        return sys.stdin.read(1).lower() if select.select([sys.stdin], [], [], 0)[0] else None


def check_keys(kb):
    key = kb.get()
    if key in ESTOP_KEYS:
        raise EmergencyStop("emergency-stop key")
    if key == "h":
        raise SoftStop("h key")


def confirm(kb, args, message):
    print(f"\n>>> {message}\n    [Enter] continue   [Space] abort")
    if args.yes:
        return
    while kb.get() is not None:
        pass
    while True:
        key = kb.get()
        if key in ESTOP_KEYS:
            raise EmergencyStop("abort")
        if key in ("\r", "\n"):
            return
        time.sleep(0.02)


def wait_until(t):
    r = t - time.perf_counter()
    if r > 0.002:
        time.sleep(r - 0.0015)
    while time.perf_counter() < t:
        pass


# ------------------------------------------------------------------------------------------------ mock robot
class MockBus:
    """PC-only stand-in: first-order position servo (tau 0.08 s) advanced by wall-clock time."""

    def __init__(self):
        self.q, self.goal, self.qd = K.HOME.copy() + 0.02, K.HOME.copy() + 0.02, np.zeros(4)
        self.t = time.perf_counter()
        self.regs = {}

    def _advance(self):
        now = time.perf_counter()
        dt = min(now - self.t, 0.2)
        a = 1.0 - math.exp(-dt / 0.08)
        new = self.q + a * (self.goal - self.q)
        self.qd = (new - self.q) / max(dt, 1e-6)
        self.q, self.t = new, now

    def read(self, i, addr, n):
        return {dxl.ADDR_MODEL_NUMBER: 1020}.get(addr, self.regs.get((i, addr), 0))

    def write(self, i, addr, value, n):
        self.regs[(i, addr)] = int(value)
        if addr == dxl.ADDR_GOAL_POSITION:
            self.goal[dxl.IDS.index(i)] = (int(value) - 2048) * dxl.POSITION_UNIT

    def write_goal_positions(self, q):
        self.goal = np.round(np.asarray(q) / dxl.POSITION_UNIT) * dxl.POSITION_UNIT

    def read_state(self):
        self._advance()
        return self.q.copy(), self.qd.copy(), np.zeros(4)

    def torque_off_all(self):
        pass

    def reopen(self):
        pass

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------ robot set-up
def check_actuators(bus):
    for i in dxl.IDS:
        model = bus.read(i, dxl.ADDR_MODEL_NUMBER, 2)
        if model != 1020:
            raise dxl.BusError(f"ID {i}: model {model}, expected XM430-W350 (1020)")
        if bus.read(i, dxl.ADDR_DRIVE_MODE, 1) & 0x01:
            raise dxl.BusError(f"ID {i}: Drive Mode is REVERSE. Call the TA.")
        err = bus.read(i, dxl.ADDR_HW_ERROR, 1)
        if err:
            raise dxl.BusError(f"ID {i}: hardware error status {err}. Power cycle / call the TA.")


def set_position_mode(bus):
    """Torque off, watchdog off, Current Limit = Table 1 values, Operating Mode = Position (same as A3 set_mode)."""
    bus.torque_off_all()
    for j, i in enumerate(dxl.IDS):
        bus.write(i, dxl.ADDR_BUS_WATCHDOG, 0, 1)
        bus.write(i, dxl.ADDR_CURRENT_LIMIT, dxl.CURRENT_LIMIT_COUNTS[j], 2)
        bus.write(i, dxl.ADDR_OPERATING_MODE, dxl.MODE_POSITION, 1)


def set_profile(bus, slow):
    """slow=True: gentle profile for the HOME moves. slow=False: loose cap used while streaming policy commands."""
    for i in dxl.IDS:
        tb = bus.read(i, dxl.ADDR_DRIVE_MODE, 1) & 0x04            # time-based profile (values in ms)
        if slow:
            bus.write(i, dxl.ADDR_PROFILE_ACCEL, 1000 if tb else 5, 4)
            bus.write(i, dxl.ADDR_PROFILE_VELOCITY, 3000 if tb else 20, 4)
        else:
            bus.write(i, dxl.ADDR_PROFILE_ACCEL, 0, 4)              # no acceleration limit: the arm follows the command
            bus.write(i, dxl.ADDR_PROFILE_VELOCITY, 100 if tb else 60, 4)    # ~1.4 rad/s cap, above 0.8 rad/s vmax


def enable_torque(bus):
    q, _, _ = bus.read_state()
    for j, i in enumerate(dxl.IDS):
        bus.write(i, dxl.ADDR_GOAL_POSITION, dxl.rad_to_pulse(q[j]), 4)
        bus.write(i, dxl.ADDR_TORQUE_ENABLE, 1, 1)
        bus.write(i, dxl.ADDR_GOAL_POSITION, dxl.rad_to_pulse(q[j]), 4)


def go_to(bus, kb, args, target, timeout=12.0):
    """Slow built-in-profile move to `target`; waits until the arm has stopped. Raises if it does not get there."""
    if np.any(target < K.Q_LO + 0.02) or np.any(target > K.Q_HI - 0.02):
        raise ValueError(f"target {target} outside the joint limits")
    retry(bus, kb, lambda: set_profile(bus, slow=True))
    for j, i in enumerate(dxl.IDS):
        retry(bus, kb, lambda: bus.write(i, dxl.ADDR_GOAL_POSITION, dxl.rad_to_pulse(target[j]), 4))
    t0, still = time.perf_counter(), None
    while time.perf_counter() - t0 < timeout:
        check_keys_estop_only(kb)
        q, qd, _ = retry(bus, kb, bus.read_state)
        if np.all(np.abs(qd) < 0.03) and time.perf_counter() - t0 > 0.5:
            still = still or time.perf_counter()
            if time.perf_counter() - still > 0.4:
                break
        else:
            still = None
        time.sleep(0.02)
    q, _, _ = retry(bus, kb, bus.read_state)
    if np.max(np.abs(q - target)) > 0.08:
        raise dxl.BusError(f"move failed: target {np.round(target, 3)}, got {np.round(q, 3)}")


def check_keys_estop_only(kb):
    key = kb.get()
    if key in ESTOP_KEYS:
        raise EmergencyStop("emergency-stop key")


def restore(bus, original_limits):
    bus.torque_off_all()
    for j, i in enumerate(dxl.IDS):
        try:
            bus.write(i, dxl.ADDR_BUS_WATCHDOG, 0, 1)
            bus.write(i, dxl.ADDR_OPERATING_MODE, dxl.MODE_POSITION, 1)
            if original_limits is not None:
                bus.write(i, dxl.ADDR_CURRENT_LIMIT, original_limits[j], 2)
        except dxl.BusError as e:
            print("WARNING:", e)
    print("Torque OFF, Position mode set" + (", Current Limits restored." if original_limits is not None else "."))


# ------------------------------------------------------------------------------------------------ read-only check
def cmd_check(bus, kb, args):
    if any(bus.read(i, dxl.ADDR_TORQUE_ENABLE, 1) for i in dxl.IDS):
        confirm(kb, args, "Torque is ON. SUPPORT THE ARM; it will be switched off.")
        bus.torque_off_all()
    confirm(kb, args, "Torque is OFF. Move the arm by hand to the HOME pose [0,-1.0,0.7,0.3] rad (and to the Init pose "
                      "q=0). For 20 s I print q and the tool position; compare with the A3 reference poses.")
    t0, nxt = time.perf_counter(), 0.0
    while time.perf_counter() - t0 < 20.0:
        check_keys_estop_only(kb)
        try:
            q, _, _ = bus.read_state()
        except dxl.BusError as e:                      # torque is off: report and keep reading
            print("read failed:", e)
            time.sleep(0.1)
            continue
        if time.perf_counter() - t0 >= nxt:
            nxt += 0.5
            ee = K.fk(q)
            print("q=" + " ".join(f"{v:+.3f}" for v in q) + "  tool=" + " ".join(f"{v:+.3f}" for v in ee)
                  + f"  lowest={float(K.min_height(q)):+.3f}"
                  + ("   <-- outside training joint limits!" if np.any(q < K.Q_LO) or np.any(q > K.Q_HI) else ""))
        time.sleep(0.02)
    print("Expected: Init q=0 -> tool [0.274 0 0.1875]; HOME -> [0.1497 0 0.1855]. If not, stop and fix signs/offsets.")


# ------------------------------------------------------------------------------------------------ policy run
class Logger:
    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["label", "episode", "step", "t", "tx", "ty", "tz", "ex", "ey", "ez", "dist"]
                        + [f"a{i}" for i in range(4)] + [f"qcmd{i}" for i in range(4)] + [f"q{i}" for i in range(4)] + ["done"])
        self.ef = open(str(path).replace(".csv", "_episodes.csv"), "w", newline="")
        self.ew = csv.writer(self.ef)
        self.ew.writerow(["label", "episode", "success", "steps", "seconds", "final_dist_m", "end_reason"])

    def close(self):
        self.f.close(); self.ef.close()


def run_episode(bus, kb, args, pol, tgt, ep, log):
    """Returns the end reason. Raises EmergencyStop / SoftStop / BusError."""
    q, qd, _ = retry(bus, kb, bus.read_state)
    q_cmd = q.copy()
    retry(bus, kb, lambda: set_profile(bus, slow=False))
    pol.reset_noise()
    vmax = pol.vmax * args.speed_scale
    n_steps = int(args.episode_seconds / DT)
    reason, step = None, 0
    floor, held = args.table_z + K.CLEARANCE, 0
    hit = False                                           # was the target reached at any time?
    t0 = time.perf_counter()
    tick = t0
    dq = qd.copy()
    while reason is None:
        wait_until(tick)
        now = time.perf_counter()
        tick = max(tick + DT, now)
        check_keys(kb)
        q, qd, _ = retry(bus, kb, bus.read_state)
        ee = K.fk(q)
        dist = float(np.linalg.norm(tgt - ee))
        hit = hit or dist < 0.02
        if hit and not args.full_length:
            reason = "reached"
        elif step >= n_steps:
            reason = "full_length" if hit else "timeout"
        elif K.min_height(q) < floor - 0.01:
            reason = "floor_guard"
        elif np.any(q < K.Q_LO - 0.03) or np.any(q > K.Q_HI + 0.03):
            reason = "joint_limit_guard"
        elif np.max(np.abs(q_cmd - q)) > TRACK_FAULT:
            raise SoftStop(f"tracking error {np.max(np.abs(q_cmd - q)):.2f} rad (arm blocked?)")
        elif np.max(np.abs(qd)) > SPEED_FAULT:
            raise SoftStop(f"joint speed {np.max(np.abs(qd)):.2f} rad/s")
        dq = 0.7 * dq + 0.3 * qd                              # light filtering of the quantised Present Velocity
        obs = K.make_obs(q, dq, tgt, pol.vmax)                # normalise with the TRAINING vmax
        a, _ = pol.act(obs, explore=not args.no_explore, noise_scale=args.noise_scale)
        a = np.clip(a, -1.0, 1.0)
        if reason is None:
            q_new = np.clip(q_cmd + np.clip(a * vmax * DT, -MAX_STEP_RAD, MAX_STEP_RAD), K.Q_LO, K.Q_HI)
            # checked BEFORE sending: never command a pose below the floor (moving back up is always allowed)
            h = K.min_height(q_new)
            if h < floor and h < K.min_height(q_cmd):
                held += 1
            else:
                q_cmd = q_new
            retry(bus, kb, lambda: bus.write_goal_positions(q_cmd))
        log.w.writerow([args.label, ep, step, f"{now - t0:.3f}", *tgt.round(5), *ee.round(5), f"{dist:.5f}",
                        *np.round(a, 5), *np.round(q_cmd, 5), *np.round(q, 5), int(reason is not None)])
        step += 1
        if step % 20 == 0:
            print(f"  t={now - t0:4.1f}s dist={100 * dist:5.1f} cm  q={np.round(q, 2).tolist()}")
    log.ew.writerow([args.label, ep, int(hit), step, f"{time.perf_counter() - t0:.2f}", f"{dist:.4f}", reason])
    log.f.flush(); log.ef.flush()
    print(f"  -> {reason} after {step} steps, final distance {100 * dist:.1f} cm"
          + (f"  (floor guard held {held} commands)" if held else ""))
    return reason


def cmd_run(bus, kb, args):
    pol = NumpyPolicy(args.policy)
    seed = args.noise_seed if args.noise_seed is not None else int(time.time())
    pol.rng = np.random.default_rng(seed)                # new exploration noise on every run
    print(f"noise seed {seed} (pass --noise-seed {seed} to repeat this noise)")
    names = {0: "standard SAC", 1: "gSDE", 2: "elliptical gSDE"}
    print(f"policy {args.policy}: {names[pol.family]}, vmax {pol.vmax:.2f} rad/s x speed_scale {args.speed_scale}, "
          f"explore={not args.no_explore}, noise_scale={args.noise_scale}")
    if args.targets:
        targets = np.array(args.targets, float).reshape(-1, 3)[:args.episodes]
    else:
        targets = K.DEFAULT_TARGETS[:args.episodes]
    if args.target_seed is not None:
        print("note: --target-seed is ignored now; targets are the fixed list (or --targets)")
    floor = args.table_z + K.CLEARANCE
    if np.any(targets[:, 2] < floor + 0.05):
        raise SystemExit(f"every target must be at least {floor + 0.05:.3f} m high (floor {floor:.3f} m)")
    print(f"table z={args.table_z:+.3f} m, floor guard z={floor:+.3f} m")
    print("targets (base frame, m):")
    for i, t in enumerate(targets):
        print(f"  {i + 1}: {np.round(t, 3).tolist()}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 1
    while (out / f"{args.label}_run{n}.csv").exists():
        n += 1
    log = Logger(out / f"{args.label}_run{n}.csv")
    original_limits = None
    touched = False
    try:
        confirm(kb, args, "Workspace clear? Arm at/near HOME? E-stop (Space) ready. SUPPORT THE ARM: torque goes off, then "
                          "the mode changes to Position Control and torque comes on.")
        original_limits = [bus.read(i, dxl.ADDR_CURRENT_LIMIT, 2) for i in dxl.IDS]
        touched = True
        q0, _, _ = bus.read_state()
        # A resting arm may sit a little past the training limits; the slow HOME move below brings it inside.
        if np.any(q0 < K.Q_LO - START_MARGIN) or np.any(q0 > K.Q_HI + START_MARGIN):
            raise dxl.BusError(f"start pose {np.round(q0, 3)} is far outside the joint limits {K.Q_LO}..{K.Q_HI}: "
                               "move the arm by hand close to HOME and retry")
        set_position_mode(bus)
        set_profile(bus, slow=True)
        enable_torque(bus)
        print("moving slowly to HOME ...")
        go_to(bus, kb, args, K.HOME)
        for ep, tgt in enumerate(targets):
            print(f"\nepisode {ep + 1}/{len(targets)}  target {np.round(tgt, 3).tolist()}")
            run_episode(bus, kb, args, pol, tgt, ep, log)
            print("returning HOME ...")
            go_to(bus, kb, args, K.HOME)
            time.sleep(0.5)
        print(f"\nAll episodes done. Log: {log.f.name}")
        confirm(kb, args, "SUPPORT THE ARM: torque will go off (the arm is at HOME).")
    except SoftStop as e:
        print(f"\n!!! SOFT STOP ({e}): holding, then HOME")
        try:
            q, _, _ = bus.read_state()
            bus.write_goal_positions(q)
            go_to(bus, kb, args, K.HOME)
        except Exception as e2:
            print("could not return HOME:", e2)
        confirm(kb, args, "SUPPORT THE ARM: torque will go off.")
    except (EmergencyStop, KeyboardInterrupt):
        raise
    except Exception as e:                                       # keep torque ON until the arm is supported
        print(f"\n!!! ERROR: {e}\n    Torque stays ON and the arm holds its last goal. Servo status:")
        diagnostics(bus)
        confirm(kb, args, "SUPPORT THE ARM with your hand FIRST, then press Enter: torque will go off.")
    finally:
        log.close()
        if COMM["retries"]:
            print(f"serial retries during this run: {COMM['retries']}")
        if touched:
            restore(bus, original_limits)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["check", "run", "restore"])
    p.add_argument("--port", help="e.g. COM3")
    p.add_argument("--policy", help="policy .npz written by train_compare (runs/policies/<variant>_seed0.npz)")
    p.add_argument("--label", default="run")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--targets", type=float, nargs="+", help="x y z [x y z ...] in m (default: fixed list in omx_kin.py)")
    p.add_argument("--target-seed", type=int, help=argparse.SUPPRESS)
    p.add_argument("--table-z", type=float, default=K.TABLE_Z, help="measured table height in the base frame [m]")
    p.add_argument("--episode-seconds", type=float, default=10.0)
    p.add_argument("--full-length", action="store_true", help="do not stop at the target; run every episode for --episode-seconds")
    p.add_argument("--speed-scale", type=float, default=1.0, help="0.4 for the first safety pass, 1.0 for the comparison")
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--noise-seed", type=int, help="exploration noise seed (default: different every run)")
    p.add_argument("--no-explore", action="store_true", help="deterministic policy (task sanity check)")
    p.add_argument("--out", default="logs_hw")
    p.add_argument("--mock", action="store_true", help="no hardware (PC test only)")
    p.add_argument("--yes", action="store_true", help="skip prompts (only with --mock)")
    a = p.parse_args()
    if not a.mock and not a.port:
        p.error("--port is required (or use --mock)")
    if a.yes and not a.mock:
        p.error("--yes is only allowed with --mock")
    if a.cmd == "run" and not a.policy:
        p.error("--policy is required for `run`")
    if not 0 < a.speed_scale <= 1.0:
        p.error("--speed-scale must be in (0, 1]")
    if a.targets and len(a.targets) % 3:
        p.error("--targets needs x y z triples")
    if not a.targets and a.episodes > len(K.DEFAULT_TARGETS):
        p.error(f"at most {len(K.DEFAULT_TARGETS)} episodes without --targets")
    if not -0.03 <= a.table_z <= 0.08:
        p.error("--table-z should be between -0.03 and 0.08")
    return a


def main():
    args = parse_args()
    bus = MockBus() if args.mock else dxl.DxlBus(args.port)
    if args.mock:
        print("*** MOCK MODE - no hardware. Never submit mock logs as hardware results. ***")
    try:
        with Keyboard() as kb:
            check_actuators(bus)
            if args.cmd == "restore":
                confirm(kb, args, "SUPPORT THE ARM: torque will go off.")
                restore(bus, None)
            elif args.cmd == "check":
                cmd_check(bus, kb, args)
            else:
                cmd_run(bus, kb, args)
    except (EmergencyStop, KeyboardInterrupt) as e:
        bus.torque_off_all()
        print(f"\n!!! EMERGENCY STOP - torque OFF ({e})")
    except Exception:
        bus.torque_off_all()
        print("\n!!! ERROR - torque OFF")
        raise
    finally:
        bus.close()


if __name__ == "__main__":
    main()
