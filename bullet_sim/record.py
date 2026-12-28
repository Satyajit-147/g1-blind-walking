"""Record a video of a policy in the PyBullet simulator, with the same commands and readout as
deploy_sim/record.py (so the two engines can be shown side by side).

PyBullet renders on the CPU (TinyRenderer), about 1 to 3 s per frame on a laptop, so frames are
drawn at 25 fps and 640 x 360 and scaled up for the readout.

Usage:
  python bullet_sim/record.py <policy.onnx> --course flat --push-every 3 --out run.mp4
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import pybullet as pb
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bullet_sim.sim import BulletSim  # noqa: E402
from deploy_sim.record import AVG_S, HEIGHT, PUSH_FLASH_S, WIDTH, Hud, command_at  # noqa: E402
from deploy_sim.run import CONDITIONS, COURSES  # noqa: E402
from deploy_sim.sim import DeployCfg  # noqa: E402

RENDER_EVERY = 2  # policy steps per frame: 25 fps
RENDER_W, RENDER_H = 640, 360


def main():
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--course", default="flat", choices=list(COURSES))
  p.add_argument("--condition", default="deploy", choices=list(CONDITIONS))
  p.add_argument("--seconds", type=float, default=17.0)
  p.add_argument("--push-every", type=float, default=0.0)
  p.add_argument("--push-speed", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--title", default="")
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args()

  extra = {}
  if args.push_every > 0:
    extra = dict(push_interval_s=(args.push_every, args.push_every), push_speed=args.push_speed)
  cfg = DeployCfg(terrain=COURSES[args.course], seed=args.seed,
                  **CONDITIONS[args.condition], **extra)
  sim = BulletSim(args.policy, cfg)
  bc = sim.bc
  proj = bc.computeProjectionMatrixFOV(fov=45, aspect=RENDER_W / RENDER_H, nearVal=0.05,
                                       farVal=60)
  hud = Hud(args.title or f"PyBullet: {cfg.terrain.label()}, {args.condition} conditions")

  sim.reset(yaw=0.0)
  fps = int(round(1 / (cfg.policy_dt * RENDER_EVERY)))
  window: deque = deque(maxlen=max(int(AVG_S / cfg.policy_dt), 1))
  push_text, push_until, fell_at = None, -1.0, None
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=7) as video:
    for k in range(int(args.seconds / cfg.policy_dt)):
      t = k * cfg.policy_dt
      cmd = command_at(t)
      v_before = np.array(bc.getBaseVelocity(sim.robot)[0][:2])
      next_push = sim.next_push
      sim.step(cmd)
      if sim.next_push != next_push:
        dv = np.linalg.norm(np.array(bc.getBaseVelocity(sim.robot)[0][:2]) - v_before)
        push_text, push_until = f"PUSH (about {dv:.1f} m/s)", t + PUSH_FLASH_S
      v, w = sim.base_velocity()
      window.append([v[0], v[1], w])
      if fell_at is None and sim.fallen():
        fell_at = t
      if k % RENDER_EVERY:
        continue
      # Same camera placement as deploy_sim/record.py: 3 m away, 15 deg down, azimuth 120.
      view = bc.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=sim.pelvis_position().tolist(), distance=3.0, yaw=120 + 90,
        pitch=-15, roll=0, upAxisIndex=2)
      img = bc.getCameraImage(RENDER_W, RENDER_H, view, proj, renderer=pb.ER_TINY_RENDERER,
                              shadow=0, lightDirection=[0.4, 0.6, 1.0])
      rgb = np.reshape(np.asarray(img[2], dtype=np.uint8), (RENDER_H, RENDER_W, 4))[:, :, :3]
      frame = np.asarray(Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.BILINEAR))
      video.append_data(hud.draw(frame, t, cmd, np.mean(window, axis=0),
                                 push_text if t < push_until else None, fell_at is not None))
  status = "no fall" if fell_at is None else f"fell at {fell_at:.1f} s"
  print(f"wrote {args.out} ({args.course}, {args.condition}, {status})")


if __name__ == "__main__":
  main()
