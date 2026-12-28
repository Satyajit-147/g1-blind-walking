"""Results tables and the ablation figure from the evaluation JSON files.

Inputs (written by eval/eval_mjlab.py, deploy_sim/run.py and deploy_sim/push_test.py):
  runs/eval/ablation/nominal/   mjlab, no randomization, pushes or noise
  runs/eval/ablation/train_dr/  mjlab, training randomization, pushes, noise and delay
  runs/eval/ablation/deploy/    deploy_sim courses, clean and deploy conditions
  runs/eval/ablation/push/      deploy_sim push test
  runs/eval/ablation/bullet/    the same courses on PyBullet (bullet_sim), a different engine
  runs/eval/ablation/push_bullet/  the push test on PyBullet

Terrain groups. mjlab: our terrain grid at levels 1, 4 and 7 of 9 (difficulty = level / 9;
slope rise over run 0.6 x difficulty, so level 4 is about 15 deg; stair height 0.15 m x
difficulty). deploy_sim: our own courses (rough 2 and 4 cm, slopes 10 and 15 deg, stairs
10 cm). The courses differ, so compare the two simulators per group, not per row.

Prints Markdown tables and writes eval/plots/results_ablation.png and, when the PyBullet results
exist, eval/plots/results_engines.png.

Usage:
  python eval/results_table.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/eval/ablation")
POLICIES = {  # label: file name stem prefix
  "with DR": "2026-12-24_13-25-29_walk_warm",
  "without DR": "2026-12-26_19-54-04_walk_nodr_warm",
  "seed 43 start": "2026-12-21_10-42-34_rough_blind_s43",
}
GROUPS = ["flat", "rough", "slopes", "stairs"]
MJLAB_GROUP = {"flat": "flat", "random_rough": "rough", "wave": "rough", "slope_up": "slopes",
               "slope_down": "slopes", "stairs_up": "stairs", "stairs_down": "stairs"}
DEPLOY_GROUP = {"flat": "flat", "rough2": "rough", "rough4": "rough", "slope10up": "slopes",
                "slope10down": "slopes", "slope15up": "slopes", "slope15down": "slopes",
                "stairs10up": "stairs", "stairs10down": "stairs"}

COLORS = {"with DR": "#2a78d6", "without DR": "#eb6834"}
ENGINE_COLORS = {"MuJoCo": "#52514e", "PyBullet": "#1baf7a"}
# The final policy was copied to policies/ before the PyBullet runs, so its file stem differs.
BULLET_STEMS = {"with DR": "g1_walk_final", "without DR": "2026-12-26_19-54-04_walk_nodr_warm"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"


def find(folder: str, prefix: str) -> Path | None:
  hits = sorted((ROOT / folder).glob(prefix + "*.json"))
  return hits[0] if hits else None


def mjlab_groups(path: Path) -> dict[str, dict]:
  """Pool the per (terrain, level) results into terrain groups, weighted by robots."""
  by = json.loads(path.read_text())["by_terrain"]
  out = {}
  for g in GROUPS:
    rows = [v for k, v in by.items() if MJLAB_GROUP[k.split("/")[0]] == g]
    n = np.array([r["envs"] for r in rows], dtype=float)
    out[g] = {"n": int(n.sum()),
              "survive": float(np.dot(n, [r["survival"] for r in rows]) / n.sum()),
              "e_xy": float(np.dot(n, [r["err_xy_mps"] for r in rows]) / n.sum()),
              "e_yaw": float(np.dot(n, [r["err_yaw_radps"] for r in rows]) / n.sum())}
  return out


def deploy_rows(path: Path, condition: str) -> tuple[dict[str, dict], dict[str, dict]]:
  """Per course and per group: survival rate and tracking error over episodes."""
  eps = [e for e in json.loads(path.read_text())["episodes"] if e["condition"] == condition]

  def summarize(sel):
    return {"n": len(sel), "survive": float(np.mean([e["survived"] for e in sel])),
            "e_xy": float(np.mean([e["e_xy"] for e in sel])),
            "e_yaw": float(np.mean([e["e_yaw"] for e in sel]))}

  courses = {c: summarize([e for e in eps if e["course"] == c]) for c in DEPLOY_GROUP}
  groups = {g: summarize([e for e in eps if DEPLOY_GROUP[e["course"]] == g]) for g in GROUPS}
  return courses, groups


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
  """95% Wilson interval for a survival rate k/n (good at rates near 100%)."""
  p = k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return max(c - h, 0.0), min(c + h, 1.0)


def cell(r: dict, interval: bool = False) -> str:
  s = f"{100 * r['survive']:.0f}%"
  if interval:
    lo, hi = wilson(r["survive"] * r["n"], r["n"])
    s += f" ({100 * lo:.0f}-{100 * hi:.0f})"
  return s + f" / {r['e_xy']:.2f} / {r['e_yaw']:.2f}"


def main():
  table = {}  # (policy, column) -> groups
  for label, prefix in POLICIES.items():
    for folder in ("nominal", "train_dr"):
      p = find(folder, prefix)
      if p:
        table[label, f"mjlab {folder}"] = mjlab_groups(p)
    p = find("deploy", prefix)
    if p:
      for cond in ("clean", "deploy"):
        table[label, f"deploy_sim {cond}"] = deploy_rows(p, cond)[1]

  columns = ["mjlab nominal", "mjlab train_dr", "deploy_sim clean", "deploy_sim deploy"]
  print("## Survival / speed error (m/s) / yaw error (rad/s), by terrain group\n")
  for label in POLICIES:
    cols = [c for c in columns if (label, c) in table]
    print(f"### {label}\n")
    print("| Terrain | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for g in GROUPS:
      print(f"| {g} | " + " | ".join(cell(table[label, c][g], c.startswith("deploy"))
                                     for c in cols) + " |")
    print()

  print("## deploy_sim, per course: survival (95% interval) / speed error / yaw error\n")
  print("| Course | with DR, clean | with DR, deploy | without DR, clean | without DR, deploy |")
  print("|---|---|---|---|---|")
  per = {lab: {c: deploy_rows(find("deploy", POLICIES[lab]), c)[0] for c in ("clean", "deploy")}
         for lab in ("with DR", "without DR")}
  for course in DEPLOY_GROUP:
    print(f"| {course} | " + " | ".join(cell(per[lab][c][course], True) for lab in per
                                        for c in ("clean", "deploy")) + " |")
  print(f"\n{per['with DR']['deploy']['flat']['n']} episodes per course and condition.\n")

  print("## Push test (deploy_sim, flat, one push at t = 3 s, pass = no fall by 6 s, 20 trials)\n")
  print("| Policy | Condition | " + " | ".join(f"{v} m/s" for v in (0.5, 1.0, 1.5, 2.0))
        + " | Largest dv with 90% survival |")
  print("|---|---|" + "---|" * 5)
  for lab in ("with DR", "without DR"):
    d = json.loads(find("push", POLICIES[lab]).read_text())
    for cond in ("clean", "deploy"):
      rates = [np.mean([t["survived"] for t in d["trials"]
                        if t["condition"] == cond and t["speed"] == v]) for v in (0.5, 1.0, 1.5, 2.0)]
      s = d["summary"][cond]
      print(f"| {lab} | {cond} | " + " | ".join(f"{100 * r:.0f}%" for r in rates)
            + f" | {s['max_dv_90pct']:.1f} m/s ({s['impulse_Ns']:.0f} N s) |")
  print(f"\nRobot mass {d['mass_kg']:.1f} kg.")

  # Figure: survival per terrain group, both arms, in the four test settings.
  fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, facecolor=SURFACE)
  x = np.arange(len(GROUPS))
  w = 0.36
  titles = {"mjlab nominal": "Training sim, nominal",
            "mjlab train_dr": "Training sim, randomized + pushes",
            "deploy_sim clean": "Deployment sim, clean",
            "deploy_sim deploy": "Deployment sim, noise + delay"}
  for ax, col in zip(axes, columns):
    ax.set_facecolor(SURFACE)
    for i, lab in enumerate(("with DR", "without DR")):
      vals = [100 * table[lab, col][g]["survive"] for g in GROUPS]
      ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=COLORS[lab], label=lab)
    ax.axhline(90, color=TEXT_MUTED, lw=1, ls="--")
    ax.set_xticks(x, GROUPS, color=TEXT_MUTED, fontsize=9)
    ax.set_title(titles[col], loc="left", fontsize=10, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
      ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
  axes[0].set_ylabel("Episodes survived (%)", color=TEXT_MUTED, fontsize=9)
  axes[0].set_ylim(0, 105)
  handles, names = axes[0].get_legend_handles_labels()
  fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.93), frameon=False,
             fontsize=10, ncol=2)
  fig.suptitle("Ablation: training with vs without domain randomization (both from the same "
               "walking policy, about 9,000 iterations). Dashed line: 90% goal", x=0.01, ha="left", fontsize=11,
               color=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.84))
  out = Path("eval/plots/results_ablation.png")
  fig.savefig(out, dpi=130, facecolor=SURFACE)
  print("\nwrote", out)
  engines(per)


def engines(mujoco_per: dict) -> None:
  """MuJoCo deployment simulator vs PyBullet: same courses, seeds, noise and delay."""
  paths = {lab: ROOT / "bullet" / f"{stem}_bullet.json" for lab, stem in BULLET_STEMS.items()}
  if not all(p.exists() for p in paths.values()):
    return
  bullet = {lab: {c: deploy_rows(p, c) for c in ("clean", "deploy")} for lab, p in paths.items()}
  print("\n## Second physics engine: MuJoCo deployment simulator vs PyBullet, per course\n")
  print("Survival (95% interval) / speed error / yaw error. Same robot, courses, seeds, noise and "
        "delay; only the engine differs.\n")
  for cond in ("clean", "deploy"):
    print(f"### {cond} conditions\n")
    print("| Course | with DR, MuJoCo | with DR, PyBullet | without DR, MuJoCo | without DR, PyBullet |")
    print("|---|---|---|---|---|")
    for course in DEPLOY_GROUP:
      cells = []
      for lab in ("with DR", "without DR"):
        cells += [cell(mujoco_per[lab][cond][course], True), cell(bullet[lab][cond][0][course], True)]
      print(f"| {course} | " + " | ".join(cells) + " |")
    print()
  for lab in ("with DR", "without DR"):
    pp = ROOT / "push_bullet" / f"{BULLET_STEMS[lab]}_bullet.json"
    if pp.exists():
      s = json.loads(pp.read_text())["summary"]
      print(f"Push test on PyBullet, {lab}: largest push survived 90% of the time: clean "
            f"{s['clean']['max_dv_90pct']:.1f} m/s, deploy {s['deploy']['max_dv_90pct']:.1f} m/s")

  courses = list(DEPLOY_GROUP)
  fig, axes = plt.subplots(1, 2, figsize=(14, 3.9), sharey=True, facecolor=SURFACE)
  x = np.arange(len(courses))
  w = 0.38
  for ax, lab in zip(axes, ("with DR", "without DR")):
    ax.set_facecolor(SURFACE)
    series = {"MuJoCo": mujoco_per[lab]["deploy"], "PyBullet": bullet[lab]["deploy"][0]}
    for i, (eng, rows) in enumerate(series.items()):
      ax.bar(x + (i - 0.5) * (w + 0.02), [100 * rows[c]["survive"] for c in courses], w,
             color=ENGINE_COLORS[eng], label=eng)
    ax.axhline(90, color=TEXT_MUTED, lw=1, ls="--")
    ax.set_xticks(x, courses, color=TEXT_MUTED, fontsize=8.5, rotation=30, ha="right")
    ax.set_title(f"Trained {lab}", loc="left", fontsize=10, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
      ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
  axes[0].set_ylabel("Episodes survived (%)", color=TEXT_MUTED, fontsize=9)
  axes[0].set_ylim(0, 105)
  handles, names = axes[0].get_legend_handles_labels()
  fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.92), frameon=False,
             fontsize=10, ncol=2)
  fig.suptitle("Same policy, two physics engines: deploy conditions (noise, 0-20 ms delays, "
               "friction 0.4), 30 episodes per course. Dashed line: 90%", x=0.01, ha="left",
               fontsize=11, color=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.84))
  out = Path("eval/plots/results_engines.png")
  fig.savefig(out, dpi=130, facecolor=SURFACE)
  print("\nwrote", out)


if __name__ == "__main__":
  main()
