"""One figure for the whole training story: every walking run on a shared iteration axis.

The warm-started runs continue from blind seed 43 at iteration 9959, so they are drawn after
it. Foot lift (mean swing-foot peak height) separates walking from standing: robots that stand
shuffle with about 0.1 to 0.5 cm, walking robots lift 2.5 to 3.5 cm.

Usage:
  python eval/plot_overview.py
"""

from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

R = Path("runs")
# label, run dir, colour, line style. Categorical slots of the reference palette.
RUNS = [
  ("stock task, blind, seed 43", R / "kaggle_g1_blind_s43/2026-12-21_10-42-34_rough_blind_s43",
   "#52514e", "-"),
  ("our task, from scratch, randomized", R / "kaggle_g1_walk/2026-12-22_11-37-53_walk",
   "#9a3ec9", "--"),
  ("our task, from scratch, no DR", R / "kaggle_g1_walk2/2026-12-24_13-25-28_walk_nodr",
   "#eda100", "--"),
  ("our task, from scratch, no DR, stock yaw term",
   R / "kaggle_g1_walk3/2026-12-26_19-54-04_walk_nodr_stockyaw", "#1baf7a", "--"),
  ("our task, warm start, randomized (final policy)",
   R / "kaggle_g1_walk2/2026-12-24_13-25-29_walk_warm", "#2a78d6", "-"),
  ("our task, warm start, no DR (ablation)",
   R / "kaggle_g1_walk3/2026-12-26_19-54-04_walk_nodr_warm", "#eb6834", "-"),
]
PANELS = [
  ("Metrics/peak_height_mean", "Swing foot lift (cm)", 100.0),
  ("Train/mean_episode_length", "Mean episode length (s, max 20)", 0.02),
  ("Curriculum/terrain_levels/mean", "Mean terrain level (of 9)", 1.0),
]
SURFACE, TEXT, TEXT_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SMOOTH = 100


@cache
def events(run: Path) -> EventAccumulator:
  ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
  ea.Reload()
  return ea


def series(run: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
  ev = events(run).Scalars(tag)
  x = np.array([e.step for e in ev], dtype=float)
  y = np.array([e.value for e in ev])
  if len(y) > SMOOTH:
    c = np.cumsum(np.insert(y, 0, 0.0))
    y = np.concatenate([c[1:SMOOTH] / np.arange(1, SMOOTH), (c[SMOOTH:] - c[:-SMOOTH]) / SMOOTH])
  return x, y


def main():
  fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=SURFACE)
  for ax, (tag, title, scale) in zip(axes, PANELS):
    ax.set_facecolor(SURFACE)
    for label, run, color, ls in RUNS:
      x, y = series(run, tag)
      ax.plot(x, y * scale, color=color, ls=ls, lw=2, label=label)
    ax.axvline(9959, color=TEXT_MUTED, lw=1, ls=":")
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("PPO iteration (warm starts continue from seed 43 at 9959)",
                  color=TEXT_MUTED, fontsize=9)
    ax.grid(color=GRID, lw=0.8)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
      ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
  handles, names = axes[0].get_legend_handles_labels()
  fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=9,
             bbox_to_anchor=(0.5, 1.0))
  fig.tight_layout(rect=(0, 0, 1, 0.86))
  out = Path("eval/plots/training_overview.png")
  fig.savefig(out, dpi=130, facecolor=SURFACE)
  print("wrote", out)


if __name__ == "__main__":
  main()
