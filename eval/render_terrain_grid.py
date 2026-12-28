"""Render our training terrain grid (docs/media/training_terrain_grid.png).

Builds the grid with mjlab's own terrain generator from humanoid_task/g1_walk.py, renders it
with MuJoCo offscreen, and labels the rows. Rows are terrain types, columns difficulty levels.

Usage:
  MUJOCO_GL=egl python eval/render_terrain_grid.py
"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from humanoid_task.g1_walk import walk_terrain  # noqa: E402
from mjlab.terrains.terrain_generator import TerrainGenerator  # noqa: E402

W, H = 1800, 1000
CROP = (slice(215, 915), slice(200, 1610))  # rows, cols of the rendered image
# Row label and its vertical position in the cropped image, from the far row to the near one.
ROWS = [
  (50, "Stairs, inverted pyramid:\nclimb out, steps up to 15 cm"),
  (125, "Stairs, pyramid:\ndescend, steps up to 15 cm"),
  (205, "Slope, inverted pyramid:\nclimb out, up to 31 deg"),
  (290, "Slope, pyramid:\ndescend, up to 31 deg"),
  (380, "Waves, up to 15 cm"),
  (485, "Random rough, 1 to 6 cm"),
  (605, "Flat"),
]
SURFACE, TEXT, TEXT_MUTED = "#fcfcfb", "#0b0b0b", "#52514e"


def render():
  gen = TerrainGenerator(replace(walk_terrain(), border_width=1.0))
  spec = mujoco.MjSpec()
  gen.compile(spec)
  spec.worldbody.add_light(pos=[0, 0, 30], dir=[0.2, 0.4, -1],
                           type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  m = spec.compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  m.vis.global_.offwidth, m.vis.global_.offheight = W, H
  r = mujoco.Renderer(m, H, W)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0, 0, 0]
  cam.distance, cam.elevation, cam.azimuth = 88, -55, 90
  r.update_scene(d, cam)
  return r.render()[CROP]


def main():
  img = render()
  fig, ax = plt.subplots(figsize=(13, 7), facecolor=SURFACE)
  ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0))
  ax.set_xlim(-330, img.shape[1])
  ax.set_ylim(770, 0)
  ax.axis("off")
  for y, text in ROWS:
    ax.text(-20, y, text, ha="right", va="center", fontsize=9.5, color=TEXT)
  ax.annotate("", xy=(1330, 720), xytext=(120, 720),
              arrowprops=dict(arrowstyle="->", color=TEXT_MUTED))
  ax.text(725, 735, "difficulty level 0 to 9 (the curriculum moves a robot right when it walks "
          "far enough)", ha="center", va="top", fontsize=9.5, color=TEXT_MUTED)
  ax.set_title("Training terrain grid (8 m x 8 m patches); robots start at the centre of a patch",
               loc="left", fontsize=11, color=TEXT)
  fig.tight_layout()
  out = Path("docs/media/training_terrain_grid.png")
  fig.savefig(out, dpi=110, facecolor=SURFACE)
  print("wrote", out)


if __name__ == "__main__":
  main()
