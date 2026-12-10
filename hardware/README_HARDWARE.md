# Running the SAC vs gSDE vs elliptical-gSDE comparison on the real OpenMANIPULATOR-X

Same setup as your Assignment 3 `run_hardware.py`: Windows PC + U2D2 + `dynamixel_sdk`, XM430 IDs 11-14, **no ROS**.
`dxl_bus.py` is your A3 file plus one method (`write_goal_positions`). The servos stay in the built-in **Position**
mode (never Current mode): the policy outputs joint velocities that are integrated into a position command, streamed at 20 Hz.

| File | Purpose |
|---|---|
| `run_policy_hardware.py` | `check` (read only), `run` (policy episodes + CSV log), `restore` |
| `dxl_bus.py` | DYNAMIXEL bus (A3 file + goal-position sync write) |
| `../runs/policies/{sac,gaussian,student_t}_seed0.npz` | the three trained policies |
| `../omx_gsde_sac/compare_logs.py` | smoothness table + plots from the logs |

## 0. On the lab laptop (PowerShell, in this `hardware` folder)
```powershell
pip install numpy dynamixel-sdk pandas matplotlib
python run_policy_hardware.py run --mock --yes --policy ..\runs\policies\sac_seed0.npz --label sac --episodes 2 --out ..\mock_logs
```
Mock logs are only a PC test: **never present them as hardware results.**

## 1. At the robot
1. U2D2 + 12 V connected, Latency Timer = 1 ms, DYNAMIXEL Wizard closed (as in A3).
2. Clear the workspace in front of the arm. Someone watches the arm; your hand on the keyboard.
3. Keys: **Space / e / Esc / Ctrl+C = torque off at once (the arm falls)**. **h = soft stop**: torque stays on, the arm holds, goes HOME, finishes.

## 2. Test order
**a) Read only, check the frame (torque off).** Move the arm by hand to Init and to HOME and compare with the printed tool position
(Init -> [0.274 0 0.1875], HOME -> [0.1497 0 0.1855]). If it does not match, STOP: the joint signs/offsets differ from training.
```powershell
python run_policy_hardware.py check --port COM3
```
**b) First pass, slowed, one episode, deterministic policy (checks the whole chain).**
```powershell
python run_policy_hardware.py run --port COM3 --policy ..\runs\policies\gaussian_seed0.npz --label test --episodes 1 --speed-scale 0.4 --no-explore --out ..\logs_hw
```
**c) The comparison. Identical for the three policies (same fixed targets, same speed).**
```powershell
python run_policy_hardware.py run --port COM3 --policy ..\runs\policies\sac_seed0.npz       --label sac       --episodes 5 --out ..\logs_hw
python run_policy_hardware.py run --port COM3 --policy ..\runs\policies\gaussian_seed0.npz  --label gaussian  --episodes 5 --out ..\logs_hw
python run_policy_hardware.py run --port COM3 --policy ..\runs\policies\student_t_seed0.npz --label student_t --episodes 5 --out ..\logs_hw
```
Each run: confirm -> support the arm -> torque on in Position mode -> slow move to HOME -> for each target: policy episode with
exploration noise ON (max 10 s, ends at 2 cm) -> back HOME. Targets are printed first; they are virtual points (nothing to touch).

**d) Plots / table**
```powershell
cd ..
python -m omx_gsde_sac.compare_logs logs_hw\sac_run1.csv logs_hw\gaussian_run1.csv logs_hw\student_t_run1.csv --labels "Standard SAC" "gSDE" "Elliptical gSDE" --out hw_compare
```
Gives `hw_compare\smoothness_table.csv`, `smoothness_bars.png` and `episode0_overlay.png` (actions, joint commands vs measured, distance, tool path).

**If a run is killed or the mode is left odd:** `python run_policy_hardware.py restore --port COM3` (torque off, Position mode).

## Safety built in
* Position mode only; Current Limits set to the A3 Table 1 values and restored at the end (as in A3).
* Joint limits `omx_kin.Q_LO/Q_HI` clamp every command (tighter than the servo limits; the policy was trained with them);
  start pose outside them is refused. Floor guard on elbow/wrist/tool and fingertip: commands below table + 3 cm are not sent (`--table-z`, default 0).
* Per-step command increment capped at 0.06 rad; the gripper (ID 15) is never touched.
* Soft stop (hold, go HOME) on: tracking error > 0.35 rad (arm blocked), joint speed > 2.2 rad/s, or the `h` key.
  Bus read failures: last command re-sent; 5 in a row -> torque off.
* The Bus Watchdog is not used in Position mode: if USB/power drops, the servos keep the last goal. Be ready on the 12 V switch.
* **Check `Q_LO/Q_HI/FLOOR_Z` in `omx_gsde_sac/omx_kin.py` against YOUR table height and arm limits.** If you change them, retrain.

## What this does and does not show
* Shows the smoothness of the **exploratory** command sequence and of the measured joint motion under the real servo loop.
* Standard SAC receives fresh noise every 50 ms; gSDE/elliptical hold a noise matrix for 8 steps (0.4 s). Elliptical vs plain gSDE
  was close in simulation with one seed; do not claim a difference from one hardware run of 5 episodes.
* Tool position in the logs is the analytic FK of the measured joints, not an independent measurement.
* Not tested here: real actuators and the DYNAMIXEL SDK calls (only the mock). Review the code and show your TA before enabling torque.
