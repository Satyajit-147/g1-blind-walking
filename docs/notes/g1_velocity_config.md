# mjlab G1 velocity task: every part of the config, mapped to the theory

Files (mjlab commit `447b0edb`, inside `.venv/lib/python3.12/site-packages/`):

| File | Holds |
|---|---|
| `mjlab/tasks/velocity/velocity_env_cfg.py` | the MDP for any robot: observations, actions, commands, randomization, rewards, terminations, curriculum |
| `mjlab/tasks/velocity/config/g1/env_cfgs.py` | G1 changes: collision settings, reward weights and posture targets, play mode, flat variant |
| `mjlab/tasks/velocity/config/g1/rl_cfg.py` | PPO hyperparameters and network sizes |
| `mjlab/asset_zoo/robots/unitree_g1/g1_constants.py` | motors: PD gains, torque limits, action scale |
| `rsl_rl/algorithms/ppo.py` | the PPO and GAE code that uses those numbers |

## 1. The MDP

| MDP part | Where | Value |
|---|---|---|
| Time step | `sim.mujoco.timestep`, `decimation` | physics 0.005 s, policy every 4 physics steps, so 0.02 s (50 Hz) |
| Horizon | `episode_length_s` | 20 s = 1000 steps; reaching it is a **time-out**, not a terminal state |
| Discount | `rl_cfg.py: gamma` | 0.99, effective horizon 1 / (1 - 0.99) = 100 steps = 2 s |
| Terminal states | `terminations` | `fell_over`: torso tilted more than 70 degrees. `out_of_terrain_bounds` (rough): counted as a time-out |

### Observations (state the policy sees)

Actor (the policy, `observations["actor"]`), with the uniform noise added during training:

| Term | Meaning | Noise | Real G1 has it? |
|---|---|---|---|
| `base_lin_vel` | pelvis linear velocity from the simulator | +-0.5 m/s | **No.** A real IMU measures acceleration, not velocity |
| `base_ang_vel` | IMU gyro | +-0.2 rad/s | yes |
| `projected_gravity` | gravity direction in the pelvis frame (from IMU orientation) | +-0.05 | yes |
| `joint_pos` | joint angles minus default pose, with a fixed per-robot encoder bias | +-0.01 rad | yes |
| `joint_vel` | joint velocities | +-1.5 rad/s | yes |
| `actions` | last action | none | yes |
| `command` | (v_x, v_y, w_z) target | none | yes |
| `height_scan` (rough only) | 17 x 11 grid of terrain heights around the robot, 0.1 m apart | +-0.1 | **No** for our blind rule |

Critic (`observations["critic"]`): the same terms without noise and without encoder bias, plus
foot heights, foot air time, foot contacts and contact forces. These are **privileged**: only
the simulator knows them. That is the asymmetric actor-critic idea (Pinto 2017, Tuesday's
reading): the critic is only used during training, so it may cheat; the actor must not.

**Consequence for our project:** both stock baselines break our hardware rules. Flat gives the
actor true linear velocity; rough also gives it a height map. Wednesday's `humanoid_task/`
removes both from the actor (they can stay in the critic).

### Actions

`JointPositionActionCfg`, `use_default_offset=True`: action a (one number per joint, 29 joints)
becomes a PD target

    q_target = q_default + scale * a
    torque   = Kp * (q_target - q) - Kd * qdot      (clipped to the torque limit)

Gains come from the motor model in `g1_constants.py`: each joint is treated as a mass-spring
system with natural frequency 10 Hz and damping ratio 2, so Kp = I * w^2 and Kd = 2 * zeta * I * w
with I the motor's reflected inertia:

| Motor | Joints | Kp (N m/rad) | Kd | Torque limit (N m) |
|---|---|---|---|---|
| 7520-22 | hip roll, knee | 99.1 | 6.31 | 139 |
| 7520-14 | hip pitch, hip yaw, waist yaw | 40.2 | 2.56 | 88 |
| 5020 | shoulders, elbows, wrist roll, ankles (x2), waist roll/pitch (x2) | 14.3 (28.6) | 0.91 (1.82) | 25 (50) |
| 4010 | wrist pitch, wrist yaw | 16.8 | 1.07 | 5 |

`scale = 0.25 * torque_limit / Kp` per joint (0.35 rad for knees, 0.55 for hip pitch). So
a = 1 asks for an offset that needs a quarter of the motor's torque limit to hold.

The policy outputs the mean of a Gaussian; during training the action is sampled with the
learned std (`Policy/mean_std`), at deployment we use the mean only.

### Commands

`UniformVelocityCommandCfg`: every 3 to 8 s a new (v_x, v_y, w_z) is drawn uniformly from the
ranges. 10% of robots get "stand still", 20% "forward only", 30% "heading" (w_z is computed to
turn toward a random heading). The command curriculum (`curriculum["command_vel"]`) widens the
ranges at fixed iterations: forward speed from [-1, 1] to [-1.5, 2] at iteration 5000 and to
[-2, 3] at iteration 10000.

### Randomization (domain randomization, Tobin 2017, Tuesday's reading)

| Term | When | Range |
|---|---|---|
| `foot_friction` | once per robot at startup | 0.3 to 1.2 |
| `encoder_bias` | startup | +-0.015 rad per joint |
| `base_com` | startup | torso center of mass shifted +-2.5 cm (x, y), +-3 cm (z) |
| `push_robot` | every 1 to 3 s | base velocity kicked by up to 0.5 m/s, 0.52 rad/s roll and pitch |
| observation noise | every step | table above |

Missing compared with our hardware rules: **link masses, PD gains, action delay**. Added on
Wednesday.

### Rewards

Each term is a function r_i(s, a) times a weight; the per-step reward is the sum times dt.

| Term | Formula (idea) | Weight |
|---|---|---|
| `track_linear_velocity` | exp(-(e_xy^2 + v_z^2) / 0.25) | +2 |
| `track_angular_velocity` | exp(-e_yaw^2 / 0.5) | +2 |
| `upright` | exp(-tilt^2 / 0.2) of the torso | +1 |
| `pose` | closeness to the default pose, with tighter targets when standing and looser when running (`std_standing` etc. in `env_cfgs.py`) | +1 |
| `body_ang_vel`, `angular_momentum` | penalize torso spinning | -0.05, -0.02 |
| `dof_pos_limits` | penalize joints near their limits | -1 |
| `action_rate_l2` | (a_t - a_{t-1})^2, against jitter | -0.1 |
| `foot_clearance`, `foot_swing_height` | swing foot should lift about 10 cm | -2, -0.25 |
| `foot_slip` | stance foot sliding | -0.1 |
| `soft_landing` | foot impact force | -1e-5 |
| `self_collisions` | limbs hitting each other | -1 |

The exp(-error^2 / std^2) shape gives a bounded reward in [0, 1] that is largest at perfect
tracking, so the positive terms cannot grow without limit and the penalties stay comparable.

### Curricula

- **Terrain** (rough only, Rudin 2021, Tuesday's reading): 7 terrain types x 10 difficulty
  levels. After an episode, a robot that walked more than 80% of the commanded distance (capped
  at 4 m, half a terrain patch) moves one level up; one that walked less than 50% moves down. A
  robot that fell still owes the distance for the time it had left, so falling usually means
  moving down. Our plot `Mean terrain level` shows it.
- **Command speed**: the stages above.

## 2. PPO (`rl_cfg.py` and `rsl_rl/algorithms/ppo.py`)

| Setting | Value | Theory |
|---|---|---|
| `num_steps_per_env` | 24 | rollout length T per iteration; batch = T x envs |
| `num_learning_epochs`, `num_mini_batches` | 5, 4 | 20 gradient steps per batch (sample reuse, PPO paper section 5) |
| `clip_param` | 0.2 | epsilon in L_CLIP |
| `gamma`, `lam` | 0.99, 0.95 | GAE |
| `learning_rate`, `schedule`, `desired_kl` | 1e-3, adaptive, 0.01 | see below |
| `entropy_coef` | 0.01 | bonus c2 * H[pi] keeps exploring |
| `value_loss_coef`, `use_clipped_value_loss` | 1.0, True | value loss c1 * L_VF, clipped like the policy |
| `max_grad_norm` | 1.0 | global gradient clipping |
| actor, critic | MLP 512-256-128, ELU, separate networks | no shared trunk |
| `obs_normalization` | True | running mean and std of each observation |
| `init_std`, `std_type` | 1.0, scalar | one learned std per action dimension, state independent |

### GAE, `compute_returns` (ppo.py lines 166 to 191)

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
    R_t     = A_t + V(s_t)        (target for the value function)

```python
for step in reversed(range(st.num_transitions_per_env)):
    next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
    next_is_not_terminal = 1.0 - st.dones[step].float()
    delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
    advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
    st.returns[step] = advantage + st.values[step]
st.advantages = st.returns - st.values
st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)
```

Three details from "37 implementation details" visible here:

1. **Bootstrap at the end of the rollout.** Each rollout is only 24 steps of a 1000-step
   episode. `last_values = critic(obs)` stands in for everything after step 24.
2. **Time-outs are not deaths** (ppo.py line 154): when an episode hits 20 s, the reward of the
   last step gets `+ gamma * V(s)`, so the critic does not learn that reaching 20 s is bad.
   Without this, the value of every state would drop near the time limit for no physical reason.
3. **Advantage normalization** over the whole batch (`normalize_advantage_per_mini_batch=False`).

### The update, `update` (ppo.py lines 193 onward)

    r_t(theta) = exp(log pi_theta(a_t|s_t) - log pi_old(a_t|s_t))
    L = -min(r_t A_t, clip(r_t, 0.8, 1.2) A_t)  +  1.0 * L_VF  -  0.01 * H

```python
ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))
surrogate = -batch.advantages.squeeze(-1) * ratio
surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()   # max of negatives = min of positives
```

**Adaptive learning rate** (not in the PPO paper; from RSL-RL, similar in spirit to PPO's
adaptive KL penalty variant): after each minibatch, KL(pi_old || pi_new) is measured.

    KL > 2 * 0.01   ->  lr = lr / 1.5     (step was too big)
    KL < 0.01 / 2   ->  lr = lr * 1.5     (step was too timid)

So the learning rate in our plot is not a schedule we chose; it is how big a step the policy
can take while staying about 0.01 nats of KL away from the old one. This is the same goal as
the clip (stay near the data-collecting policy), enforced a second way.

## 3. What this means for our own task (Wednesday)

| Keep | Change |
|---|---|
| PPO settings, network sizes, GAE | actor loses `base_lin_vel` and `height_scan` (critic keeps them) |
| reward terms (adjust weights only if the gait is bad) | add mass, PD gain and action delay randomization |
| terrain curriculum | terrain mix: flat, rough, slopes, stairs; command speed capped at what we test (curriculum to 3 m/s is beyond our goals) |
