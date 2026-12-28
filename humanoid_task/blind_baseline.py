"""Blind versions of mjlab's stock G1 velocity tasks.

Exactly one change from the stock tasks: the actor (policy) no longer observes
  - base_lin_vel  the true pelvis velocity, which a real G1 cannot measure
  - height_scan   the terrain height map (rough task only)
The critic still gets both (asymmetric actor-critic). Rewards, randomization,
curricula and PPO settings are untouched, so a run of these tasks against the
stock baselines measures the cost of going blind and nothing else.

Registered task ids:
  Humanoid-Blind-Flat-G1
  Humanoid-Blind-Rough-G1
"""

import mjlab.tasks  # noqa: F401  (registers the stock tasks we start from)
from mjlab.tasks.registry import (
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
  register_mjlab_task,
)

BLIND_ACTOR_REMOVES = ("base_lin_vel", "height_scan")


def make_blind(env_cfg):
  actor_terms = env_cfg.observations["actor"].terms
  for name in BLIND_ACTOR_REMOVES:
    actor_terms.pop(name, None)
  return env_cfg


for stock, blind in [
  ("Mjlab-Velocity-Flat-Unitree-G1", "Humanoid-Blind-Flat-G1"),
  ("Mjlab-Velocity-Rough-Unitree-G1", "Humanoid-Blind-Rough-G1"),
]:
  register_mjlab_task(
    task_id=blind,
    env_cfg=make_blind(load_env_cfg(stock)),
    play_env_cfg=make_blind(load_env_cfg(stock, play=True)),
    rl_cfg=load_rl_cfg(stock),
    runner_cls=load_runner_cls(stock),
  )
