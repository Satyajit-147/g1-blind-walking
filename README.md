# Blind humanoid walking: Unitree G1 velocity tracking with sim-to-sim transfer

A walking policy for the Unitree G1 humanoid that follows speed and turn commands using only
the sensors the real robot has (IMU and joint encoders). It is trained with PPO in mjlab (MuJoCo
Warp) and tested unchanged in two separate deployment simulators with sensor noise, control
delay and different friction: one on MuJoCo's CPU engine, one on PyBullet, a different physics
engine with its own contact model. A controlled ablation measures what domain randomization buys.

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

## Second physics engine: PyBullet

Both earlier simulators use MuJoCo's contact model, and foot-ground contact is where simulators
disagree most. So the same ONNX file also runs in PyBullet (`bullet_sim/`), on the same courses,
with the same seeds, commands, noise, delays and pushes. Only the physics engine changes.

**The same robot in both engines.** `bullet_sim/urdf.py` writes the G1 as a URDF from the same
model file. `bullet_sim/check_model.py` checks the result in 20 random poses: every link's
position matches MuJoCo to 7e-8 m and its orientation to 4e-7 rad; total mass (33.34 kg), centre
of mass and inertias match. Two things differ, by necessity:
- PyBullet has no rotor inertia ("armature") setting. It is added to each moving link's inertia:
  in full about the joint axis and half about the other two axes, the smallest addition that
  keeps the link a valid rigid body.
- The stairs are built from boxes (same step height, tread and layout) because a height field
  fine enough for the risers needs about 3 GB in PyBullet.

PyBullet's own solver and contact settings are left at their defaults: nothing was tuned to make
the policy work.

![The same ONNX file in MuJoCo (left) and PyBullet (right): same commands, a push every 3 s](docs/media/mujoco_vs_pybullet.gif)

Left: MuJoCo deployment simulator. Right: PyBullet. Same policy file, same command sequence,
a push every 3 s, deploy conditions. Neither robot falls in the 17 s clip.

![Same policy, two physics engines](eval/plots/results_engines.png)

Deploy conditions (training-level noise, 0 to 20 ms sensor and action delay, foot friction 0.4),
30 episodes per course:

| Course | Final policy, MuJoCo | Final policy, PyBullet | Without randomization, MuJoCo | Without randomization, PyBullet |
|---|---|---|---|---|
| Flat | 100% / 0.26 / 0.25 | 100% / 0.26 / 0.24 | 90% / 0.31 / 0.49 | 100% / 0.29 / 0.37 |
| Rough 2 and 4 cm | 100% / 0.27 / 0.27 | 100% / 0.26 / 0.26 | 98% / 0.31 / 0.54 | 100% / 0.29 / 0.38 |
| Slopes 10 deg | 100% / 0.31 / 0.28 | 100% / 0.29 / 0.26 | 75% / 0.36 / 0.58 | 97% / 0.31 / 0.38 |
| Slope 15 deg up | 87% / 0.39 / 0.32 | 97% / 0.35 / 0.29 | 53% / 0.39 / 0.63 | 77% / 0.37 / 0.43 |
| Slope 15 deg down | 60% / 0.40 / 0.36 | 97% / 0.33 / 0.29 | 47% / 0.52 / 0.70 | 63% / 0.44 / 0.44 |
| Stairs 10 cm up | 10% | 17% | 20% | 63% |
| Stairs 10 cm down | 60% | 53% | 43% | 80% |
| Largest push survived 90% of the time | 1.5 m/s | 1.5 m/s | 1.5 m/s | 2.0 m/s |

Survival / speed error (m/s) / yaw rate error (rad/s). Full tables with 95% intervals:
`eval/results_table.py`.

What it shows:
- **The final policy transfers to a different physics engine.** On flat ground, rough ground
  and 10 deg slopes it survives every episode in both engines, and its tracking errors agree to
  a few hundredths.
- **PyBullet was the easier test.** Almost every number is as good or better there, most of all
  on steep slopes (15 deg down: 97% vs 60%). The MuJoCo deployment simulator remains the harder,
  more conservative check.
- **The tracking result of the ablation holds in both engines.** Without randomization, the yaw
  error under noise and delay is 3.3 times its clean value in PyBullet (0.11 to 0.37 rad/s) and
  4.5 times in MuJoCo; with randomization, about 1.2 times in both.
- **The survival result is mixed.** In PyBullet the policy trained without randomization survives
  stairs and large pushes better, while the randomized one is clearly better on steep slopes. On
  this evidence, randomization made tracking robust to noise and delay; it did not make the
  policy better at everything. (One seed per arm.)

## Method

### The whole pipeline

```mermaid
flowchart TB
    subgraph TRAIN["Training on a Kaggle T4 GPU: mjlab, MuJoCo Warp"]
        direction LR
        P1["Phase 1: mjlab stock rough task<br/>blind actor, stock randomization<br/>iterations 0 to 9,959"]
        P2["Phase 2: our task<br/>7 terrains + curriculum, full randomization<br/>iterations 9,959 to 18,963"]
        P1 -->|"warm start,<br/>same network"| P2
    end
    subgraph EXPORT["Export"]
        direction LR
        CKPT["checkpoint<br/>model_18962.pt"] --> ONNX["policies/g1_walk_final.onnx<br/>+ joint order, gains,<br/>default pose in metadata"]
    end
    subgraph TEST["Testing on a laptop CPU"]
        direction LR
        EVAL1["mjlab evaluation<br/>eval/eval_mjlab.py"] ~~~ CHECK
        CHECK["observation match check<br/>eval/check_deploy_match.py"] --> DEPLOY["deployment simulator<br/>deploy_sim/, MuJoCo C engine"]
        CHECK --> BULLET["second engine<br/>bullet_sim/, PyBullet"]
        DEPLOY --> TESTS["test courses, push test,<br/>videos, results tables"]
        BULLET --> TESTS
    end
    TRAIN --> EXPORT
    EXPORT --> TEST
```

The deployment simulator imports nothing from the training code. It gets everything it needs
(joint order, PD gains, default pose, action scale, observation layout) from the ONNX file's
metadata and the exported robot model.

### Training: PPO with an asymmetric actor-critic

```mermaid
flowchart TB
    subgraph COLLECT["1. Collect experience: 24 steps x 2,048 robots"]
        direction LR
        ENV["simulated G1 robots<br/>terrain grid + curriculum<br/>randomized friction, mass,<br/>gains, delay, pushes"]
        ACTOR["actor (the policy)<br/>MLP 512-256-128"]
        CRITIC["critic (value)<br/>MLP 512-256-128"]
        ENV -->|"real-sensor observation, 96 numbers<br/>with noise and 0-20 ms delay"| ACTOR
        ACTOR -->|"29 joint targets<br/>+ exploration noise"| ENV
        ENV -->|"privileged observation: clean sensors,<br/>true velocity, height map, foot contacts"| CRITIC
    end
    subgraph LEARN["2. Learn, then repeat from 1 with the new weights"]
        direction LR
        BUF["rewards (14 terms),<br/>values, actions"] --> GAE["GAE advantages<br/>gamma 0.99, lambda 0.95"]
        GAE --> PPO["PPO update<br/>clip 0.2, 5 epochs, 4 mini-batches,<br/>adaptive learning rate (KL 0.01)"]
    end
    COLLECT --> LEARN
```

Only the actor runs on the robot, so only its inputs must be measurable on a real G1. The critic
can use simulator-only information (Pinto et al. 2017): it makes the value estimates, and so the
advantages, less noisy.

**Actor observation** (96 numbers, all from the G1's IMU and joint encoders):

| Term | Size | Training noise (uniform) | Notes |
|---|---|---|---|
| Pelvis angular velocity (IMU gyro) | 3 | ±0.2 rad/s | 0 to 20 ms delay |
| Gravity direction in the pelvis frame | 3 | ±0.05 | from the IMU orientation estimate; 0 to 20 ms delay |
| Joint positions, relative to the default pose | 29 | ±0.01 rad, plus a fixed encoder bias per joint | 0 to 20 ms delay |
| Joint velocities | 29 | ±1.5 rad/s | 0 to 20 ms delay |
| Previous action | 29 | none | |
| Velocity command (forward, sideways, yaw rate) | 3 | none | |

**Critic observation**: the same terms without noise or delay, plus the true base linear
velocity, a terrain height scan around the robot, foot heights, foot contact states, contact
forces and air times.

**Action**: 29 numbers a, one per joint, at 50 Hz. Joint target q* = q_default + s * a, where
s = 0.25 x torque limit / stiffness for each joint (0.07 to 0.55 rad per unit). The motors track
q* with PD control, tau = kp (q* - q) - kd q_dot. The gains come from a 10 Hz natural frequency
and a damping ratio of 2 on each joint's reflected rotor inertia (for example, knee kp 99 N m/rad,
kd 6.3 N m s/rad). Torques are clipped to the motor limits (5 N m at the wrists up to 139 N m at the hip roll and knee joints).

**Reward** (per step, summed with these weights; mjlab's stock G1 terms except the yaw term):

| Term | Weight | What it rewards or penalizes |
|---|---|---|
| Linear velocity tracking | +2.0 | exp(-error² / 0.25): body-frame speed matches the command |
| Yaw rate tracking | +2.0 | exp(-error² / 0.5): turn rate matches the command (yaw only) |
| Upright | +1.0 | torso close to vertical |
| Pose | +1.0 | joints near the default pose, looser when walking fast |
| Action rate | -0.1 | change of action between steps (smoothness) |
| Foot clearance | -2.0 | swing foot below 10 cm while moving |
| Foot swing height | -0.25 | swing peak height away from 10 cm |
| Foot slip | -0.1 | stance foot sliding |
| Joint limits | -1.0 | joints past 90% of their range |
| Self collisions | -1.0 | limbs touching each other |
| Body angular velocity, angular momentum | -0.05, -0.02 | pelvis wobble, whole-body spin |
| Soft landing | -1e-5 | foot impact force |

An episode lasts 20 s and ends early if the torso tilts more than 70 deg (a fall).

**Commands**: forward and sideways speed in [-1, 1] m/s and yaw rate in [-0.5, 0.5] rad/s,
resampled every 3 to 8 s, 10% "stand still" (this is also the evaluation range). Phase 2 trained
with a wider range from its first iteration: [-1, 1.5] m/s forward and [-1, 1] rad/s yaw.

**Randomization** (phase 2):

| Quantity | Range | When drawn |
|---|---|---|
| Foot friction | 0.2 to 1.25 | per robot, at start |
| Link masses | ±10% | per robot, at start |
| Torso payload | -1 to +3 kg | per robot, at start |
| Centre of mass offset | stock mjlab range | per robot, at start |
| PD gains (kp, kd) | ±15% | per robot, at start |
| Sensor delay | 0 or 20 ms (0 or 1 policy step) | redrawn every step, per robot |
| Action delay | 0 to 20 ms | new value every 1 s |
| Observation noise | table above | every step |
| Encoder bias | up to ±0.015 rad per joint (stock mjlab) | per robot, at start |
| Pushes | base velocity change up to 0.5 m/s per axis | every 1 to 3 s |

**Two-stage curriculum.** Phase 1 teaches walking on an easier task; phase 2 adds our terrain,
reward and randomization. Starting phase 2 from scratch converged to standing still in four
separate runs (see Findings). Both phases also use a terrain curriculum (see Training phases).

### Deployment: the control loop on the robot

```mermaid
flowchart TB
    ROBOT["G1 robot on the test course"]
    CMD["velocity command<br/>(joystick)"]
    OBS["observation, 96 numbers"]
    POL["ONNX policy<br/>onboard computer, every 20 ms (50 Hz)"]
    TGT["joint targets<br/>q* = default + scale x action"]
    DLY["0-20 ms action delay"]
    PDL["PD torque law, motor drivers, every 2 ms (500 Hz)<br/>tau = kp (q* - q) - kd q_dot, clipped at torque limits"]
    ROBOT -->|"IMU gyro, orientation, joint encoders<br/>+ noise, encoder bias, 0-20 ms delay"| OBS
    CMD --> OBS
    OBS --> POL
    POL -->|"29 actions"| TGT
    TGT --> DLY
    DLY --> PDL
    PDL -->|"joint torques"| ROBOT
```

`deploy_sim/sim.py` runs exactly this loop on the CPU, the way the G1's onboard computer and
motor drivers would: the policy at 50 Hz, the PD law at 500 Hz.

What differs from training, and what does not:

| | Training (mjlab) | Deployment simulator |
|---|---|---|
| Physics | MuJoCo Warp, GPU | MuJoCo C engine, CPU |
| Timestep, solver iterations | 5 ms, 10 | 2 ms, 100 |
| Motors | MuJoCo position actuators | explicit PD torques, clipped at torque limits |
| Terrain, noise, delay | mjlab's code | our own code |
| Policy runtime | PyTorch | ONNX Runtime |
| Contact model, robot model | MuJoCo soft contacts, G1 model | same |

Before any transfer result, `eval/check_deploy_match.py` puts deploy_sim's robot into 150
recorded training states and compares observations term by term. They match to 3e-7, and the
ONNX policy matches PyTorch to 1.4e-6 (Humanoid-Gym's sim-to-sim check). Any gap measured later
therefore comes from physics, noise and delay, not from wiring mistakes.

**Evaluation protocol** (both simulators): 20 s episodes with random commands (as above,
without the widening), survival = no fall, tracking error = mean |command - measured velocity|
over the time alive. Deployment conditions: training-level noise, 0 to 20 ms sensor and action
delay, encoder bias 0.015 rad, foot friction 0.4. 30 episodes per course and condition.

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

- Simulation only. The policy runs in two engines besides training (MuJoCo's CPU engine and
  PyBullet), but neither models the real G1's actuators (lag, friction, saturation beyond a
  torque clip). That, and then hardware, are the next steps.
- In PyBullet, rotor inertia is approximated and the solver uses default settings.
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

Second engine (PyBullet; builds from source, a few minutes):

```bash
uv sync --extra bullet
.venv/bin/python bullet_sim/check_model.py                # same robot in both engines?
.venv/bin/python deploy_sim/run.py policies/g1_walk_final.onnx --engine bullet --episodes 30
.venv/bin/python deploy_sim/push_test.py policies/g1_walk_final.onnx --engine bullet
.venv/bin/python bullet_sim/record.py policies/g1_walk_final.onnx --course flat --out run.mp4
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
| `bullet_sim/` | The same deployment loop on PyBullet, URDF writer, model check |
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
