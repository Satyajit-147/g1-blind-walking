"""Sanity checks for humanoid_task/g1_walk.py on CPU.

Builds each registered variant with a few robots and checks what the policy
sees, what is randomized, the delays and the terrain grid.

Usage: .venv/bin/python humanoid_task/checks/check_walk_task.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

import humanoid_task  # noqa: F401
from humanoid_task import g1_walk
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

N = 16
failures = []


def check(ok, msg):
  print(("PASS " if ok else "FAIL ") + msg)
  if not ok:
    failures.append(msg)


def spread(x):
  return f"{x.min().item():.3f} to {x.max().item():.3f}"


for task in ("Humanoid-G1-Walk", "Humanoid-G1-Walk-Hist", "Humanoid-G1-Walk-NoDR"):
  print(f"\n== {task}")
  cfg = load_env_cfg(task)
  cfg.scene.num_envs = N
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  obs = env.reset()[0] if isinstance(env.reset(), tuple) else env.reset()
  for _ in range(10):
    obs = env.step(torch.zeros(N, env.action_manager.total_action_dim))[0]
  actor, critic = obs["actor"], obs["critic"]
  randomize = not task.endswith("NoDR")
  hist = g1_walk.ACTOR_HISTORY if task.endswith("Hist") else 1

  # Observations.
  names = list(cfg.observations["actor"].terms)
  check(not set(names) & set(g1_walk.BLIND_ACTOR_REMOVES), f"actor terms {names}")
  check(actor.shape[1] == 96 * hist, f"actor input size {actor.shape[1]} (96 x {hist})")
  check("base_lin_vel" in cfg.observations["critic"].terms, "critic keeps true base velocity")
  check(critic.shape[1] == 298, f"critic input size {critic.shape[1]} (298, no history)")
  check(cfg.observations["actor"].enable_corruption == randomize,
        f"actor sensor noise on: {cfg.observations['actor'].enable_corruption}")
  lags = {n: cfg.observations["actor"].terms[n].delay_max_lag for n in g1_walk.SENSOR_TERMS}
  crit_lags = {n: cfg.observations["critic"].terms[n].delay_max_lag for n in g1_walk.SENSOR_TERMS}
  want = g1_walk.OBS_DELAY_MAX_POLICY_STEPS if randomize else 0
  check(all(v == want for v in lags.values()), f"actor sensor delay max lag {lags}")
  check(all(v == 0 for v in crit_lags.values()), "critic sensor terms undelayed")

  # Randomized physics, one value per robot.
  m = env.sim.model
  robot = env.scene["robot"]
  torso = robot.find_bodies("torso_link")[0][0]
  torso_mass = m.body_mass[:, robot.indexing.body_ids[torso]]
  kp = m.actuator_gainprm[:, robot.indexing.ctrl_ids[0], 0]
  foot = robot.find_geoms("left_foot1_collision")[0][0]
  fric = m.geom_friction[:, robot.indexing.geom_ids[foot], 0]
  print(f"     torso mass kg {spread(torso_mass)} | kp joint 0 {spread(kp)} | foot friction {spread(fric)}")
  varied = lambda x: (x.max() - x.min()).item() > 1e-6
  check(varied(torso_mass) == randomize, "torso mass differs between robots" if randomize else "torso mass identical")
  check(varied(kp) == randomize, "kp differs between robots" if randomize else "kp identical")
  check(varied(fric) == randomize, "foot friction differs between robots" if randomize else "foot friction identical")
  if randomize:
    check(fric.min() >= g1_walk.FOOT_FRICTION[0] - 1e-6 and fric.max() <= g1_walk.FOOT_FRICTION[1] + 1e-6,
          f"friction inside {g1_walk.FOOT_FRICTION}")

  # Action delay.
  lags = {a.delay_max_lag for a in cfg.scene.entities["robot"].articulation.actuators}
  want = {g1_walk.ACTION_DELAY_MAX_PHYSICS_STEPS} if randomize else {0}
  check(lags == want, f"action delay max lag (physics steps) {lags}")
  check(("push_robot" in cfg.events) == randomize, f"pushes on: {'push_robot' in cfg.events}")

  # Terrain grid and curriculum.
  t = env.scene.terrain
  subs = list(cfg.scene.terrain.terrain_generator.sub_terrains)
  check(tuple(t.terrain_origins.shape[:2]) == (10, 7), f"terrain grid rows x cols {tuple(t.terrain_origins.shape[:2])}: {subs}")
  check(cfg.curriculum["terrain_levels"].func is g1_walk.terrain_levels_no_fall, "fall-aware terrain curriculum")
  yaw = cfg.rewards["track_angular_velocity"]
  check(yaw.func is g1_walk.track_yaw_rate and yaw.weight == 2.0, "yaw-only tracking reward, weight 2")
  r = env.reward_manager.compute(dt=env.step_dt)
  check(bool(torch.isfinite(r).all()), "rewards finite")
  env.close()

# The original stock config must be untouched (we replace, never mutate).
stock = load_env_cfg(g1_walk.STOCK_TASK)
check(stock.scene.entities["robot"].articulation.actuators[0].delay_max_lag == 0, "stock actuators still undelayed")
check(stock.observations["actor"].terms["joint_pos"].delay_max_lag == 0, "stock observations still undelayed")

print(f"\n{len(failures)} failures")
sys.exit(1 if failures else 0)
