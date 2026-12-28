"""Evaluate a trained checkpoint in mjlab (the training simulator) on the CPU.

Every env runs exactly one 20 s episode (1000 policy steps at 50 Hz). We record:
  - survival: the episode reached 20 s without the `fell_over` termination
    (torso tilted more than 70 degrees)
  - velocity tracking error, averaged over the steps the robot was alive:
      e_xy  = || v_cmd_xy - v_xy ||  (m/s, body frame)
      e_yaw = | w_cmd_z - w_z |      (rad/s)
      rp_rate = sqrt(mean(w_x^2 + w_y^2))  pelvis roll and pitch rate (rad/s, RMS)
    This is the true error per step, unlike the training metric
    `Metrics/twist/error_vel_xy`, which is a sum scaled by the command period.

Commands are the task's base ranges with the training curriculum removed:
forward and lateral speed in [-1, 1] m/s, yaw rate in [-0.5, 0.5] rad/s,
resampled every 3 to 8 s, 10% of envs told to stand still.

Conditions:
  clean  no pushes, no observation noise (the policy's best case)
  noisy  pushes every 1 to 3 s and observation noise, as in training

Tasks with a terrain grid (stock rough, Humanoid-G1-Walk): each env starts on a chosen terrain type and difficulty level
(curriculum grid: 7 types x 10 levels of 8 m x 8 m patches). Robots that walk
fast leave their starting patch, so per-terrain numbers describe the starting
terrain, not a pure single-terrain course.

Usage:
  python eval/eval_mjlab.py Mjlab-Velocity-Flat-Unitree-G1 <model.pt> --num-envs 64
  python eval/eval_mjlab.py Mjlab-Velocity-Rough-Unitree-G1 <model.pt> --levels 1 4 7 --reps 4
  python eval/eval_mjlab.py Humanoid-G1-Walk <model.pt> --levels 1 4 7 --reps 4
  add --video-steps 500 to record env 0 (needs MUJOCO_GL=egl)
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import humanoid_task  # noqa: F401,E402  (registers our tasks, e.g. Humanoid-Blind-Flat-G1)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.wrappers import VideoRecorder

EPISODE_S = 20.0


def make_env_cfg(task: str, condition: str, num_envs: int):
  cfg = load_env_cfg(task, play=False)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = EPISODE_S
  cfg.curriculum = {}  # fixed command ranges and fixed terrain levels
  if condition == "clean":
    cfg.events.pop("push_robot", None)
    cfg.observations["actor"].enable_corruption = False
  return cfg


def place_on_terrain(env: ManagerBasedRlEnv, types: torch.Tensor, levels: torch.Tensor):
  """Put env i on terrain column types[i], difficulty row levels[i]."""
  terrain = env.scene.terrain
  terrain.terrain_types[:] = types
  terrain.terrain_levels[:] = levels
  terrain.env_origins[:] = terrain.terrain_origins[levels, types]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("task")
  p.add_argument("checkpoint", type=Path)
  p.add_argument("--condition", choices=["clean", "noisy"], default="clean")
  p.add_argument("--num-envs", type=int, default=64, help="flat task only")
  p.add_argument("--levels", type=int, nargs="+", default=[1, 4, 7], help="rough task only")
  p.add_argument("--reps", type=int, default=4, help="envs per (type, level), rough only")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--video-steps", type=int, default=0)
  p.add_argument("--out", type=Path, default=Path("runs/eval"))
  args = p.parse_args()
  torch.manual_seed(args.seed)
  device = "cpu"

  rough = load_env_cfg(args.task).scene.terrain.terrain_generator is not None
  if rough:
    sub_terrains = list(load_env_cfg(args.task).scene.terrain.terrain_generator.sub_terrains)
    grid = [(t, l) for t in range(len(sub_terrains)) for l in args.levels for _ in range(args.reps)]
    num_envs = len(grid)
  else:
    num_envs = args.num_envs

  cfg = make_env_cfg(args.task, args.condition, num_envs)
  cfg.seed = args.seed
  env = ManagerBasedRlEnv(cfg=cfg, device=device,
                          render_mode="rgb_array" if args.video_steps else None)
  tag = f"{args.checkpoint.parent.name}_{args.checkpoint.stem}_{args.condition}"
  if args.video_steps:
    env = VideoRecorder(env, video_folder=args.out / "videos", step_trigger=lambda s: s == 0,
                        video_length=args.video_steps, name_prefix=tag, disable_logger=True)
  agent_cfg = load_rl_cfg(args.task)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  base = venv.unwrapped
  if rough:
    types = torch.tensor([g[0] for g in grid])
    levels = torch.tensor([g[1] for g in grid])
    place_on_terrain(base, types, levels)

  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  obs, _ = venv.reset()
  robot = base.scene["robot"]
  steps = int(EPISODE_S / base.step_dt)
  alive = torch.ones(num_envs, dtype=torch.bool)
  fell = torch.zeros(num_envs, dtype=torch.bool)
  fall_step = torch.full((num_envs,), steps)
  err_xy = torch.zeros(num_envs)
  err_yaw = torch.zeros(num_envs)
  rp_sq = torch.zeros(num_envs)
  n_alive_steps = torch.zeros(num_envs)

  t0 = time.time()
  with torch.inference_mode():
    for k in range(steps):
      cmd = base.command_manager.get_command("twist").clone()  # what the policy sees now
      obs, _, dones, extras = venv.step(policy(obs))
      done = dones.bool().cpu()
      # Velocity after the step, for envs that did not just end (those were reset).
      v = robot.data.root_link_lin_vel_b[:, :2].cpu()
      w_all = robot.data.root_link_ang_vel_b.cpu()
      w = w_all[:, 2]
      ok = alive & ~done
      err_xy += torch.where(ok, torch.linalg.norm(cmd[:, :2].cpu() - v, dim=1), 0.0)
      err_yaw += torch.where(ok, (cmd[:, 2].cpu() - w).abs(), 0.0)
      rp_sq += torch.where(ok, w_all[:, 0] ** 2 + w_all[:, 1] ** 2, 0.0)
      n_alive_steps += ok.float()
      new_end = alive & done
      time_out = extras["time_outs"].bool().cpu()
      fell |= new_end & ~time_out
      fall_step = torch.where(new_end & ~time_out, torch.tensor(k), fall_step)
      alive &= ~done
      if (k + 1) % 250 == 0:
        print(f"  step {k + 1}/{steps}, {time.time() - t0:.0f} s, fallen so far {int(fell.sum())}")
  wall = time.time() - t0
  if args.video_steps:
    env.close()

  e_xy = err_xy / n_alive_steps.clamp(min=1)
  e_yaw = err_yaw / n_alive_steps.clamp(min=1)
  rp_mean_sq = rp_sq / n_alive_steps.clamp(min=1)

  def summarize(mask: torch.Tensor) -> dict:
    return {
      "envs": int(mask.sum()),
      "survival": float((~fell[mask]).float().mean()),
      "err_xy_mps": float(e_xy[mask].mean()),
      "err_yaw_radps": float(e_yaw[mask].mean()),
      "roll_pitch_rate_radps": float(rp_mean_sq[mask].mean().sqrt()),
      "mean_fall_time_s": float(fall_step[mask & fell].float().mean() * base.step_dt)
      if bool((mask & fell).any()) else None,
    }

  result = {
    "task": args.task,
    "checkpoint": str(args.checkpoint),
    "condition": args.condition,
    "seed": args.seed,
    "episode_s": EPISODE_S,
    "wall_time_s": round(wall, 1),
    "overall": summarize(torch.ones(num_envs, dtype=torch.bool)),
  }
  print(f"\n{tag}: {num_envs} envs, {wall:.0f} s on CPU")
  print(f"{'group':28s}{'envs':>6s}{'survive':>9s}{'e_xy m/s':>10s}{'e_yaw rad/s':>13s}"
        f"{'roll/pitch rad/s':>18s}")

  def show(name, s):
    print(f"{name:28s}{s['envs']:6d}{100 * s['survival']:8.0f}%"
          f"{s['err_xy_mps']:10.3f}{s['err_yaw_radps']:13.3f}{s['roll_pitch_rate_radps']:18.3f}")

  show("all", result["overall"])
  if rough:
    result["by_terrain"] = {}
    for ti, name in enumerate(sub_terrains):
      for lv in args.levels:
        s = summarize((types == ti) & (levels == lv))
        result["by_terrain"][f"{name}/level{lv}"] = s
        show(f"{name} L{lv}", s)

  args.out.mkdir(parents=True, exist_ok=True)
  path = args.out / f"{tag}.json"
  path.write_text(json.dumps(result, indent=2))
  print(f"wrote {path}")


if __name__ == "__main__":
  main()
