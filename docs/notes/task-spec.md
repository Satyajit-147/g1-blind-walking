# Spec: our G1 walking task (`humanoid_task/g1_walk.py`)

Written 22 Dec 2026. Built on mjlab's stock rough G1 task (`Mjlab-Velocity-Rough-Unitree-G1`,
mjlab commit `447b0edb`). Everything not listed here is the stock setting, described in
`docs/notes/g1_velocity_config.md`.

## Registered tasks

| Task | Randomization | Actor input |
|---|---|---|
| `Humanoid-G1-Walk` | full | current frame, 96 numbers |
| `Humanoid-G1-Walk-Hist` | full | last 5 frames (100 ms), 480 numbers |
| `Humanoid-G1-Walk-NoDR` | none (ablation) | current frame, 96 numbers |

Checks: `humanoid_task/checks/check_walk_task.py` (builds all three and checks every item
below; 50 checks pass) and `humanoid_task/checks/check_curriculum_rule.py` (the promotion rule
on four hand-made cases).

## 1. Observations

**Actor (goes on the robot).** Only what a real G1 measures. Stock noise (uniform, added each
step) is kept. New: each sensor term is delayed by 0 or 1 policy steps (0 to 20 ms), drawn
per robot.

| Term | Size | Source on the real G1 | Noise | Delay |
|---|---|---|---|---|
| `base_ang_vel` | 3 | IMU gyro | ±0.2 rad/s | 0 to 20 ms |
| `projected_gravity` | 3 | IMU orientation | ±0.05 | 0 to 20 ms |
| `joint_pos` (minus default pose, with encoder bias) | 29 | joint encoders | ±0.01 rad | 0 to 20 ms |
| `joint_vel` | 29 | joint encoders | ±1.5 rad/s | 0 to 20 ms |
| `actions` (last action) | 29 | policy memory | none | none |
| `command` (vx, vy, yaw rate) | 3 | joystick | none | none |

Removed from the stock actor: `base_lin_vel` (no sensor measures it) and `height_scan` (needs a
depth camera or lidar; our policy is blind).

**Critic (training only).** Stock critic, unchanged: everything above without noise or delay,
plus true base linear velocity, the terrain height scan, foot heights, foot air time and foot
contact. This is the asymmetric actor-critic idea (Pinto 2017): the critic only judges, so it
may know more.

## 2. Actions

Unchanged: 29 joint position targets, `target = default_pose + 0.25 * effort_limit / Kp * a`,
tracked by PD control. Policy at 50 Hz, physics at 200 Hz (4 physics steps per action).

New: **action delay**. Each actuator receives its target 0 to 4 physics steps late (0 to 20 ms),
a new lag drawn every 1 s per robot. Models the time between the policy output and the motor
driver.

## 3. Terrain and curriculum

One column per terrain type, 10 difficulty rows (8 m x 8 m patches). Robots start in rows 0 to 5.

| Type | Share of robots | Hardest row | Stock rough task |
|---|---|---|---|
| flat | 10% | flat | 20% |
| random_rough | 15% | bumps 1 to 6 cm | 10%, 2 to 10 cm |
| wave | 10% | 15 cm waves | 10%, 20 cm |
| slope_up (pyramid) | 15% | 0.6 rise/run, about 31 deg | 10%, 1.0 (45 deg) |
| slope_down (inverted pyramid) | 15% | about 31 deg | 10%, 45 deg |
| stairs_up | 17.5% | 15 cm steps, 30 cm deep | 20%, 10 cm |
| stairs_down | 17.5% | 15 cm steps | 20%, 10 cm |

Why: the brief asks for flat, rough, slopes and stairs. Ordinary stairs are about 15 cm, so the
stock 10 cm limit is too low; 45 degree slopes are beyond what we need to report and were the
baseline's weakest terrain.

**Promotion rule (changed).** Stock rule (Rudin 2021 style): after an episode, move up if the
robot walked more than 80% of the commanded distance, capped at 4 m; move down if it walked
less than half. With the cap, a robot that walks 4 m and then falls is promoted. Our blind runs
climbed the levels faster than the baseline while falling more often (seed 42 and 43, 21 Dec),
which fits this. New rule: same, but a robot that fell is never promoted.

## 4. Commands

Unchanged: vx, vy and yaw rate, resampled every 3 to 8 s; 10% of robots told to stand still;
30% get a heading target instead of a yaw rate.

Changed speed curriculum. Stock goes to 3 m/s (running) at iteration 10000. We stop at a fast
walk:

| From iteration | vx (m/s) | yaw rate (rad/s) |
|---|---|---|
| 0 | -1.0 to 1.0 | -0.5 to 0.5 |
| 4000 | -1.0 to 1.5 | -1.0 to 1.0 |

## 5. Randomization (Tobin 2017)

| What | Range | Drawn | Stock |
|---|---|---|---|
| Foot friction | 0.2 to 1.25 | once per robot | 0.3 to 1.2 |
| Every link mass | x 0.9 to 1.1 | once per robot | none |
| Torso payload | -1 to +3 kg | once per robot | none |
| Torso centre of mass | ±2.5 cm (x, y), ±3 cm (z) | once per robot | same |
| PD gains Kp and Kd | x 0.85 to 1.15, each joint | once per robot | none |
| Encoder bias | ±0.015 rad per joint | once per robot | same |
| Pushes | base velocity set to ±0.5 m/s (x, y), ±0.4 (z), ±0.5 to 0.8 rad/s | every 1 to 3 s | same |
| Sensor noise | table in section 1 | every step | same |
| Sensor delay | 0 to 20 ms | per robot | none |
| Action delay | 0 to 20 ms | every 1 s | none |

Friction is widened so that a 0.25 floor is inside the training range (Tobin's argument: the
real world should look like one more sample). The deployment simulator must stay inside these
ranges for the main result and go outside them for stress tests.

`Humanoid-G1-Walk-NoDR` removes all of it: fixed friction 0.6, nominal masses and gains, no
encoder bias, no pushes, no noise, no delay. Same terrain and rewards.

## 6. Rewards

Stock terms and weights, with one change: `track_angular_velocity` tracks the yaw rate only,
exp(-e_yaw² / 0.5) (section 9). Per-step reward = sum of weight x term x dt. The last
three columns are the measured per-episode values (episode sum divided by 20 s, mean of the
last 200 iterations), so they show which terms actually drive learning.

| Term | Formula | Weight | Rough baseline | Rough blind s43 | Flat blind s43 |
|---|---|---|---|---|---|
| `track_linear_velocity` | exp(-(e_xy² + v_z²) / 0.25) | +2 | 0.612 | 0.476 | 1.366 |
| `track_angular_velocity` | exp(-(e_yaw² + w_x² + w_y²) / 0.5) | +2 | 0.090 | 0.066 | 0.610 |
| `upright` | exp(-tilt² / 0.2), torso | +1 | 0.588 | 0.428 | 0.968 |
| `pose` | closeness to default pose, looser when walking | +1 | 0.277 | 0.216 | 0.613 |
| `action_rate_l2` | sum (a_t - a_{t-1})² | -0.1 | -0.961 | -0.716 | -1.073 |
| `foot_clearance` | swing foot below 10 cm, times foot speed | -2 | -0.090 | -0.072 | -0.133 |
| `foot_swing_height` | swing peak height vs 10 cm | -0.25 | -0.024 | -0.021 | -0.028 |
| `angular_momentum` | whole-body angular momentum² | -0.02 | -0.037 | -0.029 | -0.034 |
| `body_ang_vel` | torso roll and pitch rate² | -0.05 | -0.037 | -0.028 | -0.027 |
| `foot_slip` | stance foot speed² | -0.1 | -0.014 | -0.011 | -0.025 |
| `dof_pos_limits` | joints past 90% of range | -1 | -0.014 | -0.006 | -0.005 |
| `self_collisions` | limb contacts | -1 | -0.009 | -0.006 | -0.007 |
| `soft_landing` | foot impact force | -1e-5 | -0.000 | -0.000 | -0.001 |
| `air_time` | | 0 | off | off | off |

What the table says:
- The action smoothness penalty is the largest penalty everywhere, about as large as the whole
  linear tracking reward on rough ground.
- On rough ground the yaw tracking reward is almost zero (0.09 of a possible 2) while linear
  tracking keeps a third of its value. See section 9.

## 7. Terminations

Unchanged: fall (torso tilted more than 70 degrees), 20 s time-out, leaving the terrain grid
(counted as a time-out).

## 8. PPO

Unchanged stock RSL-RL settings (`docs/notes/g1_velocity_config.md`, section 2). 2048 robots
per run on a T4 (4096 ran out of memory on rough terrain on 20 Dec).

## 9. Yaw tracking on rough ground (changed reward)

The stock rough baseline tracks yaw rate poorly (error 0.45 rad/s, flat 0.10). The stock yaw
term is exp(-(e_yaw² + w_x² + w_y²) / 0.5): pelvis roll and pitch rate count as yaw error.
`eval/eval_mjlab.py` now also measures the pelvis roll and pitch rate (RMS). Clean eval, 21
robots each, 22 Dec:

| Baseline | yaw error² | roll/pitch rate² | yaw term per step |
|---|---|---|---|
| flat (model 11005) | 0.009 | 0.030 | 0.93 |
| rough (model 8545) | 0.22 | 0.32 | 0.34 |

On rough ground the roll and pitch part is larger than the yaw error, and it was larger still
in training (pushes, harder terrain): the logged term was 0.09 of 2. So the term mostly pays
for a steady pelvis and the gradient towards turning is small. legged_gym (Rudin 2021) tracks
yaw only and penalizes roll and pitch separately; our task already has that separate penalty
(`body_ang_vel` on the torso, -0.05) plus `upright`. Change: the yaw term tracks yaw rate only
(`track_yaw_rate` in `g1_walk.py`), same weight and width.

Not proven yet: this is a measured mechanism, not a before-and-after result. Tonight's runs use
the new term; compare their yaw error on rough terrain with the blind runs (same eval).

## 10. What the deployment simulator must copy exactly

The deployment simulator shares no training code, so these must be reproduced by hand and
checked against the training environment:
- Actor input order and sizes (section 1 table), `joint_pos` relative to the default
  (knees-bent) pose, joint order as in the robot model.
- For `-Hist`: each term keeps its own 5-frame history, oldest first, and terms are
  concatenated in table order (mjlab flattens history per term).
- Action: `target = default_pose + action_scale * a`, action scale per joint from
  `G1_ACTION_SCALE`; PD gains from the actuator config; policy at 50 Hz.
- The ONNX file contains the observation normalizer, so raw observations go in.
