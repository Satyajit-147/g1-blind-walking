"""Our G1 walking task: blind actor, terrain mix with curriculum, full randomization,
yaw-only yaw tracking reward.

Built on mjlab's stock rough G1 task. Design and reasons: docs/notes/task-spec.md.

Registered tasks:
  Humanoid-G1-Walk        full randomization, actor sees the current frame only
  Humanoid-G1-Walk-Hist   same, actor sees the last ACTOR_HISTORY frames
  Humanoid-G1-Walk-NoDR   ablation: no randomization, no noise, no delay, no pushes
  Humanoid-G1-Walk-NoDR-StockYaw  NoDR with mjlab's original yaw term (yaw, roll and pitch
                          rate), to test whether the yaw-only term caused standing (day 05)
"""

from dataclasses import replace

import torch

import mjlab.tasks  # noqa: F401  (registers the stock tasks we build on)
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import (
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
  register_mjlab_task,
)
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  wave_terrain,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

dr = envs_mdp.dr

STOCK_TASK = "Mjlab-Velocity-Rough-Unitree-G1"

# Actor inputs a real G1 cannot measure (project hardware rules).
BLIND_ACTOR_REMOVES = ("base_lin_vel", "height_scan")
# Sensor terms that get a random delay (the pipeline from sensor to policy).
SENSOR_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")

# Physics runs at 200 Hz (5 ms) and the policy at 50 Hz (20 ms).
ACTION_DELAY_MAX_PHYSICS_STEPS = 4  # 0 to 20 ms between policy output and motor
ACTION_DELAY_RESAMPLE_PHYSICS_STEPS = 200  # new lag every 1 s
OBS_DELAY_MAX_POLICY_STEPS = 1  # 0 to 20 ms between sensor reading and policy input
ACTOR_HISTORY = 5  # frames (100 ms) for the -Hist variant

FOOT_FRICTION = (0.2, 1.25)  # stock 0.3 to 1.2; widened so 0.25 floors are inside
LINK_MASS_SCALE = (0.9, 1.1)  # every link
TORSO_PAYLOAD_KG = (-1.0, 3.0)  # added to the torso
KP_SCALE = (0.85, 1.15)
KD_SCALE = (0.85, 1.15)

# Forward speed and yaw rate ranges by PPO iteration (24 env steps each).
# Stock goes to 3 m/s running at iteration 10000; we stop at a fast walk.
VELOCITY_STAGES = [
  {"step": 0, "lin_vel_x": (-1.0, 1.0), "ang_vel_z": (-0.5, 0.5)},
  {"step": 4000 * 24, "lin_vel_x": (-1.0, 1.5), "ang_vel_z": (-1.0, 1.0)},
]


def walk_terrain() -> TerrainGeneratorCfg:
  """Flat, rough, slopes and stairs. One column per type, 10 difficulty rows."""
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=7,
    curriculum=True,
    sub_terrains={
      "flat": flat(proportion=0.1),
      "random_rough": random_rough(proportion=0.15, noise_range=(0.01, 0.06)),
      "wave": wave_terrain(proportion=0.1, amplitude_range=(0.0, 0.15)),
      # Robots start at the centre of a patch. A pyramid has its flat platform on top, so
      # leaving it means going down; an inverted pyramid starts in a pit, so leaving it
      # means climbing. (Runs before 28 Dec logged these four with up and down swapped;
      # the column order, and so every trained policy, is unchanged.)
      # Slope is rise over run: 0.6 is about 31 degrees at the hardest row.
      "slope_down": hf_pyramid_slope(proportion=0.15, slope_range=(0.0, 0.6)),
      "slope_up": hf_pyramid_slope_inv(proportion=0.15, slope_range=(0.0, 0.6)),
      # Stock tops out at 0.10 m steps; ordinary stairs are about 0.15 m.
      "stairs_down": pyramid_stairs(proportion=0.175, step_height_range=(0.0, 0.15)),
      "stairs_up": pyramid_stairs_inv(
        proportion=0.175, step_height_range=(0.0, 0.15)
      ),
    },
    add_lights=True,
  )


def terrain_levels_no_fall(
  env,
  env_ids: torch.Tensor,
  command_name: str,
  promotion_fraction: float = 0.8,
  min_commanded_distance: float = 1.0,
) -> dict[str, torch.Tensor]:
  """Rudin-style terrain curriculum that does not promote robots that fell.

  Same rule as mjlab's terrain_levels_vel (walk more than 80% of the commanded
  distance, capped at half a patch, to move up; less than half to move down),
  plus: a robot that fell this episode never moves up. The stock rule only looks
  at distance, so a robot that walks 4 m and falls is promoted.
  """
  asset = env.scene["robot"]
  terrain = env.scene.terrain
  generator = terrain.cfg.terrain_generator
  command_term = env.command_manager.get_term(command_name)

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - command_term.episode_start_pos_w[env_ids],
    dim=1,
  )
  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded = torch.norm(
    command_term.commanded_displacement_w[env_ids], dim=1
  ) + torch.norm(command_term.command[env_ids, :2], dim=1) * time_left.clamp(min=0.0)
  fell = env.termination_manager.get_term("fell_over")[env_ids]

  move_up = distance > torch.clamp(commanded * promotion_fraction, max=generator.size[0] / 2)
  move_up &= commanded >= min_commanded_distance
  move_up &= ~fell
  move_down = (distance < commanded * 0.5) & ~move_up

  # First reset happens before any step: distance is meaningless.
  if env.common_step_counter == 0:
    move_up[:] = False
    move_down[:] = False

  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  result = {"mean": levels.mean(), "max": levels.max()}
  for i, name in enumerate(generator.sub_terrains):
    mask = terrain.terrain_types == i
    if mask.any():
      result[name] = levels[mask].mean()
  return result


def track_yaw_rate(env, std: float, command_name: str) -> torch.Tensor:
  """exp(-(w_cmd_z - w_z)^2 / std^2): yaw rate tracking only.

  mjlab's track_angular_velocity also counts pelvis roll and pitch rate as error. On
  rough ground that part was larger than the yaw error itself (22 Dec measurement), so
  the yaw signal was drowned out. Roll and pitch are still penalized by body_ang_vel.
  """
  w_z = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  w_cmd = env.command_manager.get_command(command_name)[:, 2]
  return torch.exp(-torch.square(w_cmd - w_z) / std**2)


def _set_actor_obs(cfg, randomize: bool, history: int) -> None:
  actor = cfg.observations["actor"]
  for name in BLIND_ACTOR_REMOVES:
    actor.terms.pop(name, None)
  # The stock critic dict was built from the same term objects, and mjlab writes the
  # group's history_length into each term, so the actor gets its own copies.
  for name, term in actor.terms.items():
    lag = OBS_DELAY_MAX_POLICY_STEPS if randomize and name in SENSOR_TERMS else 0
    actor.terms[name] = replace(term, delay_min_lag=0, delay_max_lag=lag)
  actor.enable_corruption = randomize
  if history:
    actor.history_length = history


def _set_action_delay(cfg) -> None:
  robot = cfg.scene.entities["robot"]
  actuators = tuple(
    replace(
      a,
      delay_min_lag=0,
      delay_max_lag=ACTION_DELAY_MAX_PHYSICS_STEPS,
      delay_update_period=ACTION_DELAY_RESAMPLE_PHYSICS_STEPS,
    )
    for a in robot.articulation.actuators
  )
  robot.articulation = replace(robot.articulation, actuators=actuators)


def _set_randomization(cfg) -> None:
  ev = cfg.events
  ev["foot_friction"].params["ranges"] = FOOT_FRICTION
  ev["link_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
      "operation": "scale",
      "ranges": LINK_MASS_SCALE,
    },
  )
  ev["torso_payload"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "operation": "add",
      "ranges": TORSO_PAYLOAD_KG,
    },
  )
  ev["pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "operation": "scale",
      "kp_range": KP_SCALE,
      "kd_range": KD_SCALE,
    },
  )
  _set_action_delay(cfg)


def _remove_randomization(cfg) -> None:
  for name in ("foot_friction", "encoder_bias", "base_com", "push_robot"):
    cfg.events.pop(name, None)


def make_walk_cfg(
  play: bool = False, randomize: bool = True, history: int = 0, yaw_only: bool = True
):
  cfg = load_env_cfg(STOCK_TASK, play=play)

  terrain = walk_terrain()
  if play:
    # Same as the stock play config: random patches, no curriculum.
    terrain = replace(terrain, curriculum=False, num_rows=5, num_cols=5, border_width=10.0)
  cfg.scene.terrain.terrain_generator = terrain

  _set_actor_obs(cfg, randomize=randomize and not play, history=history)
  if randomize:
    _set_randomization(cfg)
  else:
    _remove_randomization(cfg)

  if yaw_only:
    cfg.rewards["track_angular_velocity"] = replace(
      cfg.rewards["track_angular_velocity"], func=track_yaw_rate
    )

  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=terrain_levels_no_fall, params={"command_name": "twist"}
    )
    cfg.curriculum["command_vel"].params["velocity_stages"] = VELOCITY_STAGES
  return cfg


for task_id, kwargs in [
  ("Humanoid-G1-Walk", dict(randomize=True, history=0)),
  ("Humanoid-G1-Walk-Hist", dict(randomize=True, history=ACTOR_HISTORY)),
  ("Humanoid-G1-Walk-NoDR", dict(randomize=False, history=0)),
  ("Humanoid-G1-Walk-NoDR-StockYaw", dict(randomize=False, history=0, yaw_only=False)),
]:
  register_mjlab_task(
    task_id=task_id,
    env_cfg=make_walk_cfg(play=False, **kwargs),
    play_env_cfg=make_walk_cfg(play=True, **kwargs),
    rl_cfg=load_rl_cfg(STOCK_TASK),
    runner_cls=load_runner_cls(STOCK_TASK),
  )
