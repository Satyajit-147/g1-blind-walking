"""Unit check of terrain_levels_no_fall with a fake environment (no simulation).

Four robots, each commanded 1 m/s for a full 20 s episode (20 m, so the
promotion bar is the 4 m cap):
  0: walked 6 m, did not fall  -> up
  1: walked 6 m, fell          -> down (under half of 20 m; the stock rule
                                  promotes it because 6 m clears the 4 m cap)
  2: walked 2 m, fell          -> down (2 m < half of 20 m)
  3: walked 6 m, did not fall, but this is the very first reset -> stays

Usage: .venv/bin/python humanoid_task/checks/check_curriculum_rule.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from humanoid_task.g1_walk import terrain_levels_no_fall


def run(first_reset: bool):
  calls = {}
  levels = torch.full((4,), 3)
  terrain = NS(
    cfg=NS(terrain_generator=NS(size=(8.0, 8.0), sub_terrains={"flat": None})),
    terrain_levels=levels,
    terrain_types=torch.zeros(4, dtype=torch.long),
    update_env_origins=lambda ids, up, down: calls.update(up=up.clone(), down=down.clone()),
  )
  walked = torch.tensor([6.0, 6.0, 2.0, 6.0])
  env = NS(
    scene={"robot": NS(data=NS(root_link_pos_w=torch.stack([walked, torch.zeros(4), torch.zeros(4)], 1)))},
    command_manager=NS(get_term=lambda name: NS(
      episode_start_pos_w=torch.zeros(4, 2),
      commanded_displacement_w=torch.tensor([[20.0, 0.0]] * 4),
      command=torch.zeros(4, 3),
    )),
    termination_manager=NS(get_term=lambda name: torch.tensor([False, True, True, False])),
    max_episode_length_s=20.0,
    episode_length_buf=torch.full((4,), 1000),
    step_dt=0.02,
    common_step_counter=0 if first_reset else 5000,
  )
  # env.scene is indexed (scene["robot"]) and has a .terrain attribute.
  entities = env.scene
  env.scene = type("Scene", (), {"__getitem__": lambda self, k: entities[k], "terrain": terrain})()
  terrain_levels_no_fall(env, torch.arange(4), "twist")
  return calls["up"].tolist(), calls["down"].tolist()


up, down = run(first_reset=False)
print("up  ", up, "\ndown", down)
ok = up == [True, False, False, True] and down == [False, True, True, False]
up0, down0 = run(first_reset=True)
ok &= not any(up0) and not any(down0)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
