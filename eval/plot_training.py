"""Plot learning curves from mjlab training runs (TensorBoard event files).

Reads the `events.out.tfevents.*` file in each run folder and draws one small
panel per quantity, all runs overlaid, x axis = PPO iteration. Also prints a
summary table of final values (mean of the last 200 iterations).

Usage:
  python eval/plot_training.py <run_dir> [<run_dir> ...] --labels flat rough \
      --out eval/plots/day02_baselines.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Categorical slots 1 and 2 of the reference palette (blue, orange), light mode.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"

STEP_DT = 0.02  # one policy step = 4 physics steps of 0.005 s (50 Hz)
SMOOTH = 50  # iterations in the rolling mean
TAIL = 200  # iterations averaged for the summary table


def load(run_dir: Path) -> dict[str, np.ndarray]:
  ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
  ea.Reload()
  return {t: np.array([s.value for s in ea.Scalars(t)]) for t in ea.Tags()["scalars"]}


def derived(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  """Quantities that are easier to read than the raw logged ones."""
  out = dict(s)
  # Episode length is logged in policy steps; 1000 steps = 20 s.
  out["episode_length_s"] = s["Train/mean_episode_length"] * STEP_DT
  # Termination terms are counts of envs that ended for that reason per step.
  # Share of finished episodes that ended in a fall (vs reaching the 20 s limit).
  falls = s["Episode_Termination/fell_over"]
  ends = falls + s["Episode_Termination/time_out"]
  out["fall_share"] = 100 * np.divide(falls, ends, out=np.zeros_like(falls), where=ends > 0)
  return out


def smooth(y: np.ndarray, n: int = SMOOTH) -> np.ndarray:
  if len(y) < n:
    return y
  c = np.cumsum(np.insert(y, 0, 0.0))
  head = c[1:n] / np.arange(1, n)
  return np.concatenate([head, (c[n:] - c[:-n]) / n])


PANELS = [
  ("Train/mean_reward", "Mean episode reward", None),
  ("episode_length_s", "Mean episode length (s, max 20)", None),
  ("fall_share", "Episode ends that are falls (%)", None),
  ("Curriculum/command_vel/lin_vel_x_max", "Max forward speed command (m/s)", None),
  ("Episode_Reward/track_linear_velocity", "Linear velocity tracking reward", None),
  ("Episode_Reward/track_angular_velocity", "Yaw rate tracking reward", None),
  ("Policy/mean_std", "Action noise std (policy)", None),
  ("Loss/learning_rate", "Learning rate (adaptive KL)", "log"),
  ("Loss/value", "Value function loss", "log"),
  ("Curriculum/terrain_levels/mean", "Mean terrain level (rough only)", None),
]


def style(ax):
  ax.set_facecolor(SURFACE)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
  ax.tick_params(colors=TEXT_MUTED, labelsize=8)
  ax.grid(True, color=GRID, linewidth=0.6)
  ax.set_axisbelow(True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("runs", nargs="+", type=Path)
  p.add_argument("--labels", nargs="+")
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args()
  labels = args.labels or [r.name for r in args.runs]
  data = [derived(load(r)) for r in args.runs]

  ncol = 2
  nrow = (len(PANELS) + 1) // ncol
  fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.6 * nrow), sharex=True)
  fig.patch.set_facecolor(SURFACE)
  for ax, (key, title, yscale) in zip(axes.flat, PANELS):
    style(ax)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    for d, label, color in zip(data, labels, COLORS):
      if key not in d:
        continue
      y = d[key]
      x = np.arange(len(y))
      ax.plot(x, y, color=color, linewidth=0.6, alpha=0.18)
      ax.plot(x, smooth(y), color=color, linewidth=2, label=label)
    if yscale:
      ax.set_yscale(yscale)
  for ax in axes[-1]:
    ax.set_xlabel("PPO iteration", color=TEXT_MUTED, fontsize=9)
  handles, names = axes.flat[0].get_legend_handles_labels()
  fig.legend(handles, names, loc="upper right", frameon=False, fontsize=10, ncol=len(names))
  fig.suptitle("Training curves (thin: per iteration, thick: 50-iteration mean)",
               x=0.01, ha="left", fontsize=11, color=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.97))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out, dpi=130)
  print(f"wrote {args.out}")

  print(f"\nFinal values (mean of last {TAIL} iterations):")
  print(f"{'quantity':42s}" + "".join(f"{l:>12s}" for l in labels))
  for key, title, _ in PANELS:
    row = [f"{d[key][-TAIL:].mean():12.4g}" if key in d else f"{'n/a':>12s}" for d in data]
    print(f"{title:42s}" + "".join(row))


if __name__ == "__main__":
  main()
