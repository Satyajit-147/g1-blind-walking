# Training log: every run, what it tested, what happened

Twelve training runs on Kaggle, 20 to 27 Dec 2026, six sessions of two runs each (one run per
T4 of a T4 x2 session, 8 h wall-clock limit). About 48 session-hours in total. All numbers below
come from each run's `run_info.json` and TensorBoard log in `runs/` (git-ignored), and from the
evaluation JSON files in `runs/eval/`.

Overview figure: `eval/plots/training_overview.png` (foot lift, episode length and terrain
level for every walking run on one iteration axis).

![Training overview](../../eval/plots/training_overview.png)

## Setup common to all runs

| Item | Value |
|---|---|
| Simulator | mjlab (MuJoCo Warp), commit `447b0edb`, MuJoCo 4.0.1 |
| Robot | Unitree G1, 29 actuated joints, 33.3 kg |
| Control | joint position targets, PD at 200 Hz physics (5 ms), policy at 50 Hz |
| Algorithm | PPO (RSL-RL): 24 steps per env per iteration, 5 epochs, 4 mini-batches, lr 1e-3 with adaptive KL (target 0.01), clip 0.2, gamma 0.99, GAE lambda 0.95, entropy 0.01 |
| Networks | actor and critic MLPs 512-256-128, ELU, observation normalization; Gaussian actions, initial std 1.0 |
| Envs | 4096 (flat stock tasks) or 2048 (everything with terrain; 4096 ran out of GPU memory) |
| Hardware | Kaggle T4 x2, about 2.4 to 3.3 s per iteration |
| Seed | 42 unless noted |

Our task (`humanoid_task/g1_walk.py`) differs from mjlab's stock rough G1 task in:
- **Actor observations** (blind, real sensors only): IMU angular velocity, projected gravity,
  joint positions and velocities, last action, velocity command (96 numbers). The critic also
  gets base linear velocity and a height map (asymmetric actor-critic).
- **Terrain**: flat, random rough, wave, slopes up and down (up to 0.6 rise over run), stairs
  up and down (up to 15 cm), 10 difficulty levels.
- **Curriculum rule**: a robot that fell is never promoted.
- **Yaw reward**: tracks yaw rate only (stock also counts pelvis roll and pitch rate).
- **Randomization**: foot friction 0.2 to 1.25, link masses ±10%, torso payload -1 to +3 kg, PD
  gains ±15%, sensor delay 0 to 20 ms, action delay 0 to 20 ms, observation noise, encoder bias,
  pushes up to 0.5 m/s every 1 to 3 s.
- **Commands**: forward speed up to 1.5 m/s, yaw rate up to 1 rad/s (stock goes to 3 m/s).

## All runs

| # | Date | Run | Task | Start | Iterations | Result |
|---|---|---|---|---|---|---|
| 1 | 20 Dec | `flat_baseline` | stock flat | scratch | 11,006 | Walks. 100% survival, speed error 0.15 m/s |
| 2 | 20 Dec | `rough_baseline` | stock rough | scratch | 8,546 | Walks. 89% survival, yaw error 0.45 rad/s |
| 3 | 21 Dec | `flat_blind` | stock flat, blind actor | scratch | 5,842 (4 h) | Walks, close to the baseline |
| 4 | 21 Dec | `rough_blind` | stock rough, blind actor | scratch | 4,759 (4 h) | Walks, 75% survival |
| 5 | 21 Dec | `flat_blind_s43` | stock flat, blind, seed 43 | scratch | 11,681 | Walks |
| 6 | 21 Dec | `rough_blind_s43` | stock rough, blind, seed 43 | scratch | 9,960 | Walks. 84% survival. **Source of both warm starts** |
| 7 | 22 Dec | `walk` | ours, randomized | scratch | 8,840 | **Stood still** (foot lift 1.3 cm) |
| 8 | 22 Dec | `walk_hist` | ours, randomized, 5-frame history | scratch | 8,593 | **Stood still** |
| 9 | 24 Dec | `walk_nodr` | ours, no randomization | scratch | 9,097 | **Stood still** (foot lift 0.3 cm) |
| 10 | 24 Dec | `walk_warm` | ours, randomized | run 6 | 9,004 more (18,963) | **Walks. Final policy** |
| 11 | 26 Dec | `walk_nodr_stockyaw` | ours, no randomization, stock yaw term | scratch | 8,920 | **Stood still** (foot lift 0.1 cm) |
| 12 | 26 Dec | `walk_nodr_warm` | ours, no randomization | run 6 | 9,281 more (19,240) | Walks. **Ablation arm** |

## How the project got here

### 1. Baselines (20 to 21 Dec)

mjlab's stock G1 tasks trained as expected: flat walked within 600 iterations, rough climbed
the terrain curriculum after about 3,000. Their actors see the true base velocity (and on rough
ground a height map), which a real G1 cannot measure. Removing them (the "blind" runs) cost
little: blind rough seed 43 survived 84% (baseline 89%) with the same speed error. Two seeds
gave similar curves.

### 2. Our task from scratch stood still (22 to 27 Dec)

Four from-scratch runs of our task (runs 7, 8, 9, 11) all converged to standing: episodes last
nearly 20 s, feet lift 0.1 to 1.3 cm, terrain level stays at 0, speed error close to that of a
robot that never moves (0.69 m/s for our commands). Each run tested one explanation:

| Explanation | Test | Outcome |
|---|---|---|
| Full randomization from iteration 0 makes walking too hard (like Hwangbo's argument for a cost curriculum) | run 9: no randomization at all | Still stood. **Ruled out** |
| The yaw-only reward pays a standing robot about 1.3 of 2 per second alive (stock term: about 0.2), a large alive bonus | run 11: no randomization, stock yaw term | Still stood. **Ruled out** |
| History in the actor would help | run 8 | No difference |

Not yet tested: the terrain mix and the no-fall curriculum rule. The stock runs also stood for
about 2,500 iterations, and they started lifting their feet at the same time as their terrain
level started rising (overview figure). Our runs never left level 0. The stock rule promotes a
robot that walked far even if it fell; ours does not. That is the leading suspect, not a result.

### 3. Warm start (24 Dec onwards)

Starting our task from a policy that already walks (blind rough seed 43, run 6) worked: run 10
kept walking under full randomization, reached terrain level 3.5 and cut the yaw error from
0.43 to 0.23 rad/s (mjlab, nominal). This is a two-stage curriculum: learn to walk on the stock
task, then add our terrain, rewards and randomization.

Per-terrain progress across both phases: `eval/plots/terrain_phases.png` (README, "Training
phases and terrains"). Under randomization, phase 2 never got past about 1 cm steps on climbing
stairs, which matches the final policy's 10% on stairs up in the deployment simulator.

Label correction (28 Dec): robots start at the centre of a patch, and a pyramid has its platform
on top, so a pyramid is descended and an inverted pyramid is climbed. Our task had named them the
other way round (`slope_up` was the descent). Runs 7 to 12 log the swapped names; per-terrain
numbers from mjlab before 28 Dec (for example "stairs down level 7: 0%") are therefore the
opposite direction. Pooled slope and stair numbers are unaffected, and the deployment simulator's
courses were always labelled correctly.

### 4. Ablation (26 to 27 Dec)

To compare with and without randomization fairly, both arms start from the same checkpoint
(run 6, iteration 9959) and train about 9,000 more iterations (8 h) with the same task, rewards
and seed. Only randomization differs: run 10 (with) and run 12 (without). Results: README and
`runs/eval/ablation/results.md`.

## Evaluation protocol

- **Commands**: forward and lateral speed uniform in [-1, 1] m/s, yaw rate in [-0.5, 0.5] rad/s,
  resampled every 3 to 8 s, 10% stand-still commands. 20 s episodes.
- **Survival**: no fall (torso tilt over 70 deg) in 20 s.
- **Tracking error**: mean |v_cmd - v| (body frame, m/s) and |w_cmd - w_z| (rad/s) over the time
  alive.
- **Training simulator** (`eval/eval_mjlab.py`): our terrain grid, 7 terrain types x levels 1,
  4, 7 x 3 robots = 63 robots. Nominal (no randomization, noise, pushes) and with training
  randomization, noise, delay and pushes.
- **Deployment simulator** (`deploy_sim/`): plain MuJoCo on the CPU, ONNX policy, PD torques at
  500 Hz (training used MuJoCo position actuators at 200 Hz), our own courses. Clean, and
  "deploy": training-level noise, sensor and action delay 0 to 20 ms, encoder bias 0.015 rad,
  foot friction 0.4. 30 episodes per course and condition.
- **Push test** (`deploy_sim/push_test.py`): flat, walking at up to 1 m/s, one push at t = 3 s
  in a random horizontal direction, pass if no fall by t = 6 s, 20 trials per strength.
- **Observation check** (`eval/check_deploy_match.py`): the deployment simulator builds the same
  observation as training to 3e-7 for every term; ONNX matches PyTorch to 1.4e-6.

## Practical lessons

- A T4 fits about 9,000 iterations of our task in 8 h with 2048 envs. Two runs in one T4 x2
  session slow each other by about 2%.
- Training videos cost 1 to 1.5 h of an 8 h run when recorded every 1,000 iterations; every
  5,000 is enough.
- Kaggle notebooks must be under 1 MB, so the warm-start checkpoint travels as a private
  dataset (`kaggle/push_kernel.sh` creates and attaches it).
- Kaggle accounts need phone verification for GPUs; new accounts cannot run notebooks at all.
- Judge a run by behaviour, not reward: the from-scratch runs had the highest rewards of all
  (about 47 vs 7) because standing still for 20 s collects every per-step bonus.
