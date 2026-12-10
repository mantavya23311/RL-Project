# OpenMANIPULATOR-X: standard SAC vs gSDE vs elliptical gSDE (smooth exploration)

Same workflow as your `openmanipulator_ik_ros2` package (ROS 2 Jazzy, `joint1..joint4`, `/arm_controller`),
but for learning-based reaching with three exploration schemes that differ **only** in their noise:

| key | policy | noise during rollouts |
|---|---|---|
| `sac` | standard SAC (squashed Gaussian, state-dependent std) | new i.i.d. noise **every 50 ms step** |
| `gaussian` | gSDE, Raffin, Kober & Stulp CoRL 2021 | `eps = Theta z(s)`, `Theta ~ N(0, sigma_ij^2)` held for 8 steps (0.4 s) |
| `student_t` | your elliptical gSDE | `Theta = sqrt(W) Theta_G`, learned `sigma_ij`, action correlation `R`, Student-t dof `nu` |

Everything else (critics, reward, replay, budget, seeds) is identical. The code is lifted from your
`elliptical_gsde_sac_turtlebot3_*` notebooks (`gsde_sac.py`), generalised to 4 joints.

## What is simulated, and what is real

1. **Training simulator** (`omx_reach_env.py`, numpy, fast): analytic OpenMANIPULATOR-X forward kinematics
   (`omx_kin.py`, reproduces your assignment poses: `q=0 -> [0.2740, 0, 0.1875]`, home `q=[0,-1,0.7,0.3] -> [0.1497, 0, 0.1855]`),
   servo lag, latency, gain error and encoder noise. Task: reach a random virtual 3-D target within 2 cm from HOME.
   Action = joint velocity, streamed as a position command at 20 Hz.
2. **Gazebo** (`open_manipulator_x_gazebo.launch.py`) and 3. **real arm**: `policy_runner` runs the trained policy
   (numpy only, no torch) with exploration noise ON and logs everything to CSV. `compare_logs` then plots the
   three runs on the same targets.

## 1. Train (any machine with PyTorch, CPU is fine; Windows ok)

```bash
cd omx_gsde_sac
python -m omx_gsde_sac.train_compare --steps 150000 --seeds 0 1 2 --out runs
```
About 20 min per variant and seed on a laptop CPU (~130 env steps/s). Checkpoints are re-used if present.
Outputs: `runs/policies/<variant>_seed<k>.npz` (policy files for the robot), `runs/sim_summary.csv`,
`runs/sim_smoothness_bars.png`, `runs/sim_learning_curves.png`, `runs/sim_same_target_traces.png`.

## 2. Build on the Ubuntu 24.04 / ROS 2 Jazzy machine (same workspace as assignment 3)

```bash
cp -r omx_gsde_sac ~/ros2_ws/src/
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select omx_gsde_sac && source install/setup.bash
pip install numpy pandas matplotlib   # if missing (compare_logs only)
```
Copy `runs/policies/*_seed0.npz` to the same machine.

## 3. Check the names on YOUR installation first (same discovery as your IK package)

```bash
ros2 control list_controllers          # arm_controller must be 'active'
ros2 topic list | grep joint_trajectory   # expect /arm_controller/joint_trajectory
ros2 topic echo /joint_states --once    # joint1..joint4 (+ gripper)
```
If the topic differs, pass `-p command_topic:=...`. `policy_runner` needs a `JointTrajectoryController` that accepts
streamed single-point `JointTrajectory` messages (that is what `arm_controller` is in the ROBOTIS Jazzy stack).

## 4. Gazebo run (do this BEFORE the hardware)

Terminal A: `ros2 launch open_manipulator_bringup open_manipulator_x_gazebo.launch.py`

Terminal B, one policy at a time, **same fixed targets**:
```bash
for v in sac gaussian student_t; do
  ros2 run omx_gsde_sac policy_runner --ros-args \
    -p policy_npz:=$HOME/${v}_seed0.npz -p label:=$v -p n_episodes:=5 \
    -p csv_path:=$HOME/gz_$v.csv -p use_sim_time:=true
done
ros2 run omx_gsde_sac compare_logs $HOME/gz_sac.csv $HOME/gz_gaussian.csv $HOME/gz_student_t.csv \
    --labels "Standard SAC" "gSDE" "Elliptical gSDE" --out $HOME/gz_compare
```
(`ros2 run ... compare_logs` also works as `python3 -m omx_gsde_sac.compare_logs`.)
In RViz/Gazebo add a Marker display on `/omx_gsde/target` to see the virtual target (`-p marker_frame:=` must be a TF frame, default `link1`).

## 5. Real hardware

Bring up your hardware stack from assignment 3 (the ROBOTIS `open_manipulator_bringup` launch for the real arm), then:

1. Clear the workspace, keep an e-stop / power switch in reach, and have someone watching.
2. **First pass with the arm slowed**: `-p speed_scale:=0.4 -p n_episodes:=1`. Watch the HOME motion, then one episode.
   (`speed_scale` also scales the exploration speed, so this pass is only a safety check, not the comparison.)
3. Comparison run, identical for the three policies:
```bash
for v in sac gaussian student_t; do
  ros2 run omx_gsde_sac policy_runner --ros-args \
    -p policy_npz:=$HOME/${v}_seed0.npz -p label:=$v -p n_episodes:=5 \
    -p speed_scale:=1.0 -p csv_path:=$HOME/hw_$v.csv
done
ros2 run omx_gsde_sac compare_logs $HOME/hw_sac.csv $HOME/hw_gaussian.csv $HOME/hw_student_t.csv \
    --labels "Standard SAC" "gSDE" "Elliptical gSDE" --out $HOME/hw_compare
```
Built-in safety: joint limits clamped to `omx_kin.Q_LO/Q_HI` (tighter than the servo limits), floor guard on
elbow/wrist/tool (commands below table + 3 cm are not sent; set `-p table_z:=`), per-step max increment 0.06 rad,
hold on stale `/joint_states`, Ctrl-C re-commands the current pose. **Edit `Q_LO/Q_HI/FLOOR_Z` to your actual setup and retrain
if you change the limits** (they are part of the training environment).
`-p explore:=false` runs the deterministic policy (useful as a task-success sanity check).

## What the plots show

`compare_logs` prints/plots, per policy, over the same targets: continuity cost `C = 100 E|a_{t+1}-a_t|/2`,
95th-percentile action jump, RMS commanded joint acceleration and jerk, success rate and final distance.
The overlay plot gives joint-2/3 actions and commands, distance-to-target and tool path for one episode.
Expect SAC to chatter (white noise at 20 Hz) and gSDE/elliptical gSDE to produce slow coherent wiggles.

## Honest caveats (put these in the report)

* "Smooth exploration" here means smoother *exploratory* action sequences. Whether the elliptical (Student-t) variant is
  smoother than plain gSDE is an **empirical** question: a heavier tail does not by itself guarantee fewer large jumps.
  Report mean ± std over several seeds (`--seeds 0 1 2`) and say so if the two gSDE variants are close.
* The training simulator is kinematic with a first-order servo model; the real Dynamixel loop, the JointTrajectoryController
  and the gripper/payload add dynamics it does not model. The measured-joint plots (dashed) show how much of the command
  smoothness survives the real servos.
* The target is virtual (no vision, no grasp). The measured tool position is computed with the same analytic FK
  from `/joint_states`, not an independent external measurement. Cross-check against `tf2_echo` once.
