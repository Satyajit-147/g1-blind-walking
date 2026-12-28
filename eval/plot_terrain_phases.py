"""Training phases per terrain: how hard the terrain was where the robots trained, over time.

The terrain curriculum logs the mean difficulty level (0 to 9) of the robots on each terrain
type. This converts each level to physical units (step height, slope angle, bump height) with
the generator's ranges, value = low + (high - low) x level / 9, and draws both phases of the
final policy on one iteration axis:
  phase 1 (0 to 9959)      mjlab's stock rough task, blind actor (blind seed 43)
  phase 2 (9959 onwards)   our task, full randomization (final policy); dashed: the
                           ablation arm without randomization, from the same checkpoint

Robots start at the centre of a patch: a pyramid is descended, an inverted pyramid is climbed.
Before 28 Dec our task logged those as up and down the wrong way round; TAGS below maps the
logged names to what the robot actually does.

Usage:
  python eval/plot_terrain_phases.py
"""

from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

R = Path("runs")
PHASE1 = R / "kaggle_g1_blind_s43/2026-12-21_10-42-34_rough_blind_s43"
PHASE2 = R / "kaggle_g1_walk2/2026-12-24_13-25-29_walk_warm"
PHASE2_NODR = R / "kaggle_g1_walk3/2026-12-26_19-54-04_walk_nodr_warm"
SPLIT = 9959

# Panel: (stock tag, stock range), (our logged tag, our range), unit, converter.
deg = lambda rise: np.degrees(np.arctan(rise))  # noqa: E731
cm = lambda m: 100 * m  # noqa: E731
PANELS = [
  ("Stairs, descending: step height (cm)", ("pyramid_stairs", (0.0, 0.10)),
   ("stairs_up", (0.0, 0.15)), cm),
  ("Stairs, climbing: step height (cm)", ("pyramid_stairs_inv", (0.0, 0.10)),
   ("stairs_down", (0.0, 0.15)), cm),
  ("Slope, descending (deg)", ("hf_pyramid_slope", (0.0, 1.0)), ("slope_up", (0.0, 0.6)), deg),
  ("Slope, climbing (deg)", ("hf_pyramid_slope_inv", (0.0, 1.0)),
   ("slope_down", (0.0, 0.6)), deg),
  ("Random rough: bump height (cm)", ("random_rough", (0.02, 0.10)),
   ("random_rough", (0.01, 0.06)), cm),
  ("Waves: amplitude (cm)", ("wave_terrain", (0.0, 0.20)), ("wave", (0.0, 0.15)), cm),
]
PHASE1_COLOR, PHASE2_COLOR = "#52514e", "#2a78d6"
SURFACE, TEXT, TEXT_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SMOOTH = 100


@cache
def events(run: Path) -> EventAccumulator:
  ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
  ea.Reload()
  return ea


def level(run: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
  ev = events(run).Scalars(f"Curriculum/terrain_levels/{name}")
  x = np.array([e.step for e in ev], dtype=float)
  y = np.array([e.value for e in ev])
  if len(y) > SMOOTH:
    c = np.cumsum(np.insert(y, 0, 0.0))
    y = np.concatenate([c[1:SMOOTH] / np.arange(1, SMOOTH), (c[SMOOTH:] - c[:-SMOOTH]) / SMOOTH])
  return x, y


def physical(lvl: np.ndarray, rng: tuple[float, float], conv) -> np.ndarray:
  lo, hi = rng
  return conv(lo + (hi - lo) * lvl / 9.0)


def main():
  fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), facecolor=SURFACE)
  for ax, (title, (tag1, r1), (tag2, r2), conv) in zip(axes.flat, PANELS):
    ax.set_facecolor(SURFACE)
    x, y = level(PHASE1, tag1)
    ax.plot(x, physical(y, r1, conv), color=PHASE1_COLOR, lw=2,
            label="phase 1: stock task, blind (learn to walk)")
    x, y = level(PHASE2, tag2)
    ax.plot(x, physical(y, r2, conv), color=PHASE2_COLOR, lw=2,
            label="phase 2: our task, randomized (final policy)")
    x, y = level(PHASE2_NODR, tag2)
    ax.plot(x, physical(y, r2, conv), color=PHASE2_COLOR, lw=1.5, ls="--",
            label="phase 2 without randomization (ablation)")
    ax.axhline(conv(r2[1]), color=TEXT_MUTED, lw=1, ls=":")
    ax.axvline(SPLIT, color=TEXT_MUTED, lw=1, ls=":")
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_ylim(bottom=0)
    ax.grid(color=GRID, lw=0.8)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
      ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
  for ax in axes[1]:
    ax.set_xlabel("PPO iteration", color=TEXT_MUTED, fontsize=9)
  handles, names = axes[0, 0].get_legend_handles_labels()
  fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=3,
             frameon=False, fontsize=9.5)
  fig.suptitle("Terrain difficulty where the robots trained (mean over robots on each terrain; "
               "dotted line: hardest level of our grid)", x=0.01, ha="left", fontsize=11,
               color=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.9))
  out = Path("eval/plots/terrain_phases.png")
  fig.savefig(out, dpi=120, facecolor=SURFACE)
  print("wrote", out)
  for _, (tag1, r1), (tag2, r2), conv in PANELS:
    y1 = physical(level(PHASE1, tag1)[1][-200:].mean(), r1, conv)
    y2 = physical(level(PHASE2, tag2)[1][-200:].mean(), r2, conv)
    y3 = physical(level(PHASE2_NODR, tag2)[1][-200:].mean(), r2, conv)
    print(f"{tag2:14s} end of phase 1 {y1:5.1f}   phase 2 {y2:5.1f}   phase 2 no DR {y3:5.1f}")


if __name__ == "__main__":
  main()
