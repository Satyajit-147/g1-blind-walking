"""Record a video of a policy in the deployment simulator.

Scripted commands so the video shows each skill: walk forward, turn while walking, side-step,
walk backward, stand. Optional pushes. The camera follows the pelvis.

Each frame carries a readout: the command sent to the policy and the robot's measured velocity
(true body-frame velocity, averaged over the last 0.5 s, the way the tracking error is scored),
plus a marker when a push hits. The policy itself never sees the measured velocity.

Usage:
  MUJOCO_GL=egl python deploy_sim/record.py <policy.onnx> --course flat --condition deploy \
      --push-every 3 --out runs/videos/flat_deploy.mp4
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_sim.run import COURSES, CONDITIONS  # noqa: E402
from deploy_sim.sim import DeployCfg, DeploySim  # noqa: E402

# (start time s, command [vx m/s, vy m/s, yaw rate rad/s])
SCRIPT = [
  (0.0, [0.0, 0.0, 0.0]),
  (1.0, [0.8, 0.0, 0.0]),
  (5.0, [0.6, 0.0, 0.5]),
  (9.0, [0.0, 0.5, 0.0]),
  (12.0, [-0.5, 0.0, 0.0]),
  (15.0, [0.0, 0.0, 0.0]),
]
WIDTH, HEIGHT = 960, 540
AVG_S = 0.5  # measured velocity shown as a moving average over this window
PUSH_FLASH_S = 0.8
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def command_at(t: float) -> np.ndarray:
  cmd = SCRIPT[0][1]
  for start, c in SCRIPT:
    if t >= start:
      cmd = c
  return np.array(cmd)


def describe(cmd: np.ndarray) -> str:
  vx, vy, wz = cmd
  if not cmd.any():
    return "stand"
  parts = []
  if vx:
    parts.append("forward" if vx > 0 else "backward")
  if vy:
    parts.append("sideways")
  if wz:
    parts.append("turning")
  return " + ".join(parts)


class Hud:
  def __init__(self, title: str):
    self.title = title
    try:
      self.font = ImageFont.truetype(FONT, 20)
      self.big = ImageFont.truetype(FONT, 30)
    except OSError:
      self.font = self.big = ImageFont.load_default()

  def draw(self, frame: np.ndarray, t: float, cmd: np.ndarray, meas: np.ndarray,
           push: str | None, fell: bool) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, WIDTH, 34], fill=(0, 0, 0, 140))
    d.text((12, 6), self.title, font=self.font, fill="white")
    d.text((WIDTH - 110, 6), f"t {t:5.1f} s", font=self.font, fill="white")
    d.rectangle([0, HEIGHT - 92, 640, HEIGHT], fill=(0, 0, 0, 140))
    lines = [
      f"task      {describe(cmd)}",
      f"command   vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f} m/s  yaw {cmd[2]:+.2f} rad/s",
      f"measured  vx {meas[0]:+.2f}  vy {meas[1]:+.2f} m/s  yaw {meas[2]:+.2f} rad/s",
    ]
    for i, line in enumerate(lines):
      d.text((12, HEIGHT - 86 + 28 * i), line, font=self.font, fill="white")
    if push:
      d.text((WIDTH // 2 - 120, 60), push, font=self.big, fill=(255, 210, 60))
    if fell:
      d.text((WIDTH // 2 - 50, 100), "FELL", font=self.big, fill=(255, 90, 90))
    return np.asarray(img)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--course", default="flat", choices=list(COURSES))
  p.add_argument("--condition", default="deploy", choices=list(CONDITIONS))
  p.add_argument("--seconds", type=float, default=17.0)
  p.add_argument("--push-every", type=float, default=0.0, help="push interval in s, 0 = none")
  p.add_argument("--push-speed", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--title", default="", help="text for the top bar")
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
  hud = Hud(args.title or f"{cfg.terrain.label()}, {args.condition} conditions")

  sim.reset(yaw=0.0)
  fps = int(round(1 / cfg.policy_dt))
  window: deque = deque(maxlen=max(int(AVG_S / cfg.policy_dt), 1))
  push_text, push_until = None, -1.0
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fell_at = None
  with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=7) as video:
    for k in range(int(args.seconds / cfg.policy_dt)):
      t = k * cfg.policy_dt
      cmd = command_at(t)
      v_before = sim.data.qvel[sim.root_v : sim.root_v + 2].copy()
      next_push = sim.next_push
      sim.step(cmd)
      if sim.next_push != next_push:  # a push landed during this step
        dv = np.linalg.norm(sim.data.qvel[sim.root_v : sim.root_v + 2] - v_before)
        push_text, push_until = f"PUSH (about {dv:.1f} m/s)", t + PUSH_FLASH_S
      v, w = sim.base_velocity()
      window.append([v[0], v[1], w])
      if fell_at is None and sim.fallen():
        fell_at = t
      cam.lookat[:] = sim.data.xpos[sim.pelvis]
      renderer.update_scene(sim.data, cam)
      frame = hud.draw(renderer.render(), t, cmd, np.mean(window, axis=0),
                       push_text if t < push_until else None, fell_at is not None)
      video.append_data(frame)
  status = "no fall" if fell_at is None else f"fell at {fell_at:.1f} s"
  print(f"wrote {args.out} ({args.course}, {args.condition}, {status})")


if __name__ == "__main__":
  main()
