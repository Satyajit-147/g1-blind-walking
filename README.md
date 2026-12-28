# Blind humanoid walking: Unitree G1 velocity tracking with sim-to-sim transfer

A walking policy for the Unitree G1 humanoid that follows speed and turn commands using only
the sensors the real robot has (IMU and joint encoders). It is trained with PPO in mjlab (MuJoCo
Warp) and tested unchanged in a separate deployment simulator with sensor noise, control delay
and different friction. A controlled ablation measures what domain randomization buys.

Both simulators use MuJoCo physics: MuJoCo Warp on the GPU for training, the MuJoCo C engine on
the CPU for deployment. The transfer test therefore covers a different simulator implementation,
timestep, solver, motor model, terrain code and noise and delay pipeline, but not a different
contact model (see Limitations).

![The final policy in the deployment simulator](docs/media/g1_walk_demo.gif)

*The final policy (`policies/g1_walk_final.onnx`) in the deployment simulator, under sensor
noise, 0 to 20 ms delays and foot friction 0.4: flat ground with pushes, 4 cm rough ground,
15 deg slopes up and down, 10 cm stairs down. The bottom bar shows the command sent to the policy
and the robot's measured velocity (0.5 s average). Each clip is one run; success rates over 30
runs are in the table below.*

**Full video (89 s, five courses):**
[g1_walk_deploy_sim.mp4](https://github.com/Satyajit-147/g1-blind-walking/releases/download/v1.0/g1_walk_deploy_sim.mp4).
Made with `deploy_sim/record.py`.

## Results at a glance

Deployment simulator, deploy conditions, 30 episodes of 20 s per course, random speed and turn
commands (95% interval in brackets):

| Course | Survival | Speed error (m/s) | Yaw rate error (rad/s) |
|---|---|---|---|
| Flat | 100% (89 to 100) | 0.26 | 0.25 |
| Rough, 2 and 4 cm | 100% (94 to 100) | 0.27 | 0.27 |
| Slopes 10 deg, up and down | 100% (94 to 100) | 0.31 | 0.28 |
| Slope 15 deg up | 87% (70 to 95) | 0.39 | 0.32 |
| Slope 15 deg down | 60% (42 to 75) | 0.40 | 0.36 |
| Stairs 10 cm up / down | 10% / 60% | 0.31 / 0.34 | 0.36 / 0.39 |

- **Push recovery**: survives a 1.5 m/s push in a random direction while walking (50 N s on the
  33 kg robot) in 95% of 20 trials, under the same noise and delay.
- **Transfer gap**: from the training simulator to the deployment simulator, speed error goes
  from 0.22 to 0.26 m/s on flat ground and yaw error from 0.20 to 0.25 rad/s.
- **Goal of 90% survival on flat, rough and slopes**: met on flat, rough and 10 deg slopes; not met
  on 15 deg slopes.

## Ablation: what domain randomization buys

Two policies start from the same walking checkpoint and train for the same time (about 9,000
PPO iterations, 8 h on a T4). The only difference: one trains with randomized friction, masses,
PD gains, sensor and action delay, noise and pushes; the other trains in a perfect world.

![Ablation results](eval/plots/results_ablation.png)

| | Without randomization | With randomization |
|---|---|---|
| Deployment sim, clean: speed / yaw error | **0.15** m/s / **0.11** rad/s | 0.27 / 0.20 |
| Deployment sim, noise + delay: speed / yaw error | 0.31 / 0.49 | **0.26 / 0.25** |
| Deployment sim, noise + delay: survival on slopes | 62% | **87%** |
| Training sim with randomization and pushes: survival | 17% | **78%** |
| Stairs, clean conditions | **93 to 100%** | 3 to 23% |

- The policy trained without randomization is the more precise one in a perfect world, but it
  is brittle. Add the noise and delays a real robot has and its yaw error grows 4.5 times.
- The randomized policy barely notices the change: its errors move by a few hundredths. This
  matches Tobin et al. (2017): if training covers enough variation, a new world looks like one
  more sample.
- Randomization had a cost. Training under pushes and delays is harder, so the randomized policy
  climbed less of the terrain curriculum (level 3.5 vs 5.6 of 9) and never learned stairs well.
- One seed per arm, so these are single samples; a second seed per arm would show how much of
  each gap is seed noise.

## Method

**Observations (actor)**: IMU angular velocity, gravity direction in the pelvis frame, joint
positions and velocities (29 each), last action, velocity command: 96 numbers, all measurable
on a real G1. No base linear velocity, no height map.

**Critic**: the same plus the true base velocity and a terrain height map (asymmetric
actor-critic: the critic is only used in training).

**Actions**: 29 joint position targets at 50 Hz, tracked by PD control within the motors'
torque limits.

**Training**: PPO (RSL-RL), 2048 parallel robots, MLP 512-256-128.
- **Terrain**: flat, random rough, waves, slopes up and down, stairs up and down, with a
  difficulty curriculum (Rudin et al. 2021).
- **Randomization**:

  | Quantity | Range |
  |---|---|
  | Foot friction | 0.2 to 1.25 |
  | Link masses | ±10% |
  | Torso payload | -1 to +3 kg |
  | PD gains | ±15% |
  | Sensor delay | 0 to 20 ms |
  | Action delay | 0 to 20 ms |
  | Observation noise and encoder bias | yes |
  | Pushes | up to 0.5 m/s every 1 to 3 s |

**Two-stage curriculum**:
1. Learn to walk on mjlab's stock rough-terrain task with the blind actor (10,000 iterations).
2. Continue on our task with full randomization (9,000 iterations).

Starting our task from scratch did not work (see Findings).

**Deployment simulator** (`deploy_sim/`): plain MuJoCo on the CPU, written separately from the
training code. It shares only the robot model and the exported ONNX policy.
- It reads the sensors (gyro, orientation, encoders), adds noise, bias and delay, runs the
  policy, and applies PD torques at 500 Hz. Training used MuJoCo position actuators at 200 Hz.
- It runs on its own test courses.
- What differs from training, and what does not:

  | | Training (mjlab) | Deployment simulator |
  |---|---|---|
  | Physics | MuJoCo Warp, GPU | MuJoCo C engine, CPU |
  | Timestep, solver iterations | 5 ms, 10 | 2 ms, 100 |
  | Motors | MuJoCo position actuators | explicit PD torques, clipped at torque limits |
  | Terrain, noise, delay | mjlab's code | our own code |
  | Policy runtime | PyTorch | ONNX Runtime |
  | Contact model, robot model | MuJoCo soft contacts, G1 model | same |
- Before any transfer result, `eval/check_deploy_match.py` confirms it builds the same 96-number
  observation as training to 3e-7, and that ONNX matches PyTorch to 1.4e-6 (Humanoid-Gym's
  sim-to-sim check).

## Training phases and terrains

The robots train on a grid of 8 m x 8 m patches: 7 terrain types, 10 difficulty levels each.
Every robot starts in the centre of a patch. A robot that walks far enough without falling moves
to a harder patch of the same type; one that covers less than half the commanded distance moves
to an easier one.

![Training terrain grid](docs/media/training_terrain_grid.png)

The final policy was trained in two phases (4,096 robots per GPU is too many on terrain, so
2,048):

| Phase | Iterations | Task | Terrain | Randomization | Purpose |
|---|---|---|---|---|---|
| 1 | 0 to 9,959 (8 h) | mjlab's stock rough G1 task with our blind actor | stock grid: stairs to 10 cm, slopes to 45 deg, bumps to 10 cm, waves to 20 cm | stock: friction, centre of mass, encoder bias, pushes | learn to walk |
| 2 | 9,959 to 18,963 (8 h) | our task | our grid (above): stairs to 15 cm, slopes to 31 deg | full (see Method) | robustness, our terrain, turning |

The figure shows how hard the terrain was where the robots trained. Each line is the mean over
all robots on that terrain type, converted from curriculum level to physical units.

![Terrain difficulty during training](eval/plots/terrain_phases.png)

Approximate mean training difficulty at the end of each phase, compared with the deployment test
on that terrain (deploy conditions, 30 episodes):

| Terrain | End of phase 1 | End of phase 2, final policy | Phase 2 without randomization | Deployment test, final policy |
|---|---|---|---|---|
| Stairs, descending | 4.9 cm steps | 4.7 cm | 7.5 cm | 10 cm down: 60% |
| Stairs, climbing | 5.3 cm | **0.9 cm** | 7.8 cm | 10 cm up: 10% |
| Slope, descending | 27 deg | 18 deg | 22 deg | 15 deg down: 60% |
| Slope, climbing | 21 deg | 13 deg | 24 deg | 15 deg up: 87% |
| Random rough | 6.6 cm bumps | 3.1 cm | 4.3 cm | 4 cm: 100% |
| Waves | 14 cm | 8.4 cm | 9.9 cm | (not tested) |

What it shows:
- **Phase 1** stood on flat ground for about 2,500 iterations. Then walking and terrain
  progress started together.
- **At the start of phase 2** every terrain dropped back. Robots restart at random levels on a
  new grid, and the added delays, noise and pushes made everything harder at first.
- **Under randomization the final policy never learned to climb stairs**: it stayed below 1 cm
  steps for 9,000 iterations. That matches its 10% on stairs up in the deployment simulator.
- **The arm without randomization reached harder terrain everywhere.** Randomization costs
  terrain progress, and that cost shows up on stairs and steep slopes.

The per-terrain levels come from the training logs (`eval/plot_terrain_phases.py`). One fix
along the way: our task's logs named the pyramid terrains "up" when the robot actually goes
down, and the reverse. The names are corrected in `humanoid_task/g1_walk.py`; the figure and
table use what the robot actually does.

## Findings along the way

- **From scratch, our task learns to stand still.** Four runs converged to standing: feet lift
  0.1 to 1.3 cm, episodes last the full 20 s, no terrain progress.
  - These runs had the highest training rewards of all, because a robot that stands collects
    every per-step bonus.
  - Two explanations were tested one variable at a time and ruled out: randomization from the
    first iteration, and our yaw tracking reward.
  - The leading untested suspect is our curriculum rule. It never promotes a robot that fell,
    and early on every robot that walks also falls.
  - The warm start avoids the problem. Details: `docs/notes/training-log.md`.
- **Judge policies by behaviour, not reward.** Foot lift and speed error against a "never moves"
  baseline (0.69 m/s for our commands) exposed the standing policies.
- **Ten test episodes are too few for a 90% claim.** 10 of 10 only supports "at least 72%". All
  deployment results use 30 episodes per course.

## Training log

All twelve training runs, what each tested and what happened: `docs/notes/training-log.md`.

![Training overview](eval/plots/training_overview.png)

## Limitations

- Simulation only, and both simulators use MuJoCo's contact model. The deployment simulator
  tests a second implementation, a different motor model, noise, delay and friction, not a
  different physics engine. A transfer to another engine (as Humanoid-Gym does from Isaac Gym to
  MuJoCo), and then to the real G1's actuators, are the next steps.
- One seed per ablation arm.
- Steep downhill slopes (15 deg) and stairs are not solved.

## Reproduce

The final policy is included: `policies/g1_walk_final.onnx` (0.9 MB). It is the exact file all
deployment results above were measured with. The joint order, PD gains, default pose, action
scale and observation layout are stored in the file's metadata, and `deploy_sim/policy.py` reads
them from there. Input: 96 numbers (`obs`). Output: 29 actions (`actions`); joint target =
default pose + action scale x action.

Laptop (CPU only; evaluation, deployment simulator, plots):

```bash
uv sync
.venv/bin/python humanoid_task/export_robot.py           # robot model and meshes for deploy_sim
.venv/bin/python deploy_sim/run.py policies/g1_walk_final.onnx --episodes 30
.venv/bin/python deploy_sim/push_test.py policies/g1_walk_final.onnx
MUJOCO_GL=egl .venv/bin/python deploy_sim/record.py policies/g1_walk_final.onnx --course flat --out run.mp4
.venv/bin/python eval/eval_mjlab.py Humanoid-G1-Walk <model.pt> --levels 1 4 7 --reps 3
```

Training runs on a Kaggle T4 x2 (two runs per session, 8 h each). Notebooks are generated by
`kaggle/build_notebooks.py`; `kaggle/push_kernel.sh` uploads one, with a warm-start checkpoint as
a private dataset. Training needs Linux, an NVIDIA GPU and mjlab at commit `447b0edb`.

## Layout

| Folder | Contents |
|---|---|
| `humanoid_task/` | Our mjlab tasks: blind actor, terrain mix and curriculum, randomization |
| `kaggle/` | Training notebooks and the script that pushes them |
| `deploy_sim/` | Deployment simulator, test courses, push test, video recorder |
| `policies/` | The final policy (ONNX) |
| `eval/` | Training-simulator evaluation, observation match check, tables and plots |
| `docs/notes/` | Task specification, mjlab G1 config walkthrough, training log |
| `docs/media/` | Images used in this README |
| `runs/` | Checkpoints, logs, videos (not in git) |

## References

The papers this project is built on:

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347),
  2017. The training algorithm.
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage
  Estimation](https://arxiv.org/abs/1506.02438), 2015. The advantage estimate inside PPO.
- Rudin et al., [Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement
  Learning](https://arxiv.org/abs/2109.11978), CoRL 2021. Thousands of parallel robots and the
  terrain curriculum.
- Tobin et al., [Domain Randomization for Transferring Deep Neural Networks from Simulation to
  the Real World](https://arxiv.org/abs/1703.06907), IROS 2017. The idea tested by the ablation.
- Pinto et al., [Asymmetric Actor Critic for Image-Based Robot
  Learning](https://arxiv.org/abs/1710.06542), 2017. A critic with privileged inputs, an actor
  with real sensors only.
- Gu et al., [Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real
  Transfer](https://arxiv.org/abs/2404.05695), 2024. Testing a policy in a second simulator
  before hardware.

Software: [mjlab](https://github.com/mujocolab/mjlab) ([paper](https://arxiv.org/abs/2601.22074)),
MuJoCo Warp, [RSL-RL](https://github.com/leggedrobotics/rsl_rl). The Unitree G1 model and stock
velocity task come from mjlab.
