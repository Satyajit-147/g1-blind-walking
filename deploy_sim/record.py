"""Record a video of a policy in the deployment simulator.

Scripted commands so the video shows each skill: walk forward, turn while walking, side-step,
walk backward, stand. Optional pushes. The camera follows the pelvis.

Usage:
  MUJOCO_GL=egl python deploy_sim/record.py <policy.onnx> --course flat --condition deploy \
      --push-every 3 --out runs/videos/flat_deploy.mp4
"""

import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_sim.run import COURSES, CONDITIONS  # noqa: E402
from deploy_sim.sim import DeployCfg, DeploySim  # noqa: E402

# (start time s, command [vx m/s, vy m/s, yaw rate rad/s], caption)
SCRIPT = [
  (0.0, [0.0, 0.0, 0.0]),
  (1.0, [0.8, 0.0, 0.0]),
  (5.0, [0.6, 0.0, 0.5]),
  (9.0, [0.0, 0.5, 0.0]),
  (12.0, [-0.5, 0.0, 0.0]),
  (15.0, [0.0, 0.0, 0.0]),
]
WIDTH, HEIGHT = 960, 540


def command_at(t: float) -> np.ndarray:
  cmd = SCRIPT[0][1]
  for start, c in SCRIPT:
    if t >= start:
      cmd = c
  return np.array(cmd)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--course", default="flat", choices=list(COURSES))
  p.add_argument("--condition", default="deploy", choices=list(CONDITIONS))
  p.add_argument("--seconds", type=float, default=17.0)
  p.add_argument("--push-every", type=float, default=0.0, help="push interval in s, 0 = none")
  p.add_argument("--push-speed", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args()

  extra = {}
  if args.push_every > 0:
    extra = dict(push_interval_s=(args.push_every, args.push_every), push_speed=args.push_speed)
  cfg = DeployCfg(terrain=COURSES[args.course], seed=args.seed,
                  **CONDITIONS[args.condition], **extra)
  sim = DeploySim(args.policy, cfg)
  sim.model.vis.global_.offwidth = WIDTH
  sim.model.vis.global_.offheight = HEIGHT
  renderer = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance, cam.elevation, cam.azimuth = 3.0, -15.0, 120.0

  sim.reset(yaw=0.0)
  fps = int(round(1 / cfg.policy_dt))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fell_at = None
  with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=7) as video:
    for k in range(int(args.seconds / cfg.policy_dt)):
      sim.step(command_at(k * cfg.policy_dt))
      cam.lookat[:] = sim.data.xpos[sim.pelvis]
      renderer.update_scene(sim.data, cam)
      video.append_data(renderer.render())
      if fell_at is None and sim.fallen():
        fell_at = k * cfg.policy_dt
  status = "no fall" if fell_at is None else f"fell at {fell_at:.1f} s"
  print(f"wrote {args.out} ({args.course}, {args.condition}, {status})")


if __name__ == "__main__":
  main()
