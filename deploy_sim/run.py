"""Run a policy on deploy_sim test courses and report survival and tracking error.

Same command protocol and metrics as eval/eval_mjlab.py, so the two simulators compare
directly: 20 s episodes; forward and lateral speed in [-1, 1] m/s, yaw rate in
[-0.5, 0.5] rad/s, resampled every 3 to 8 s, 10% of commands are "stand still".
  survive   no fall (torso tilt over 70 deg) in 20 s
  e_xy      mean |v_cmd_xy - v_xy| over the steps alive (m/s, body frame)
  e_yaw     mean |w_cmd_z - w_z| (rad/s)
  rp_rate   RMS pelvis roll and pitch rate (rad/s)

Conditions:
  clean     no noise, no delay, no pushes, foot friction 0.6 (the training nominal)
  deploy    training-level noise, sensor delay 0 to 20 ms, action delay 0 to 20 ms,
            encoder bias 0.015 rad, foot friction 0.4 (inside training's 0.2 to 1.25)

Engines: "mujoco" (deploy_sim, the default) or "bullet" (bullet_sim: the same loop, robot and
courses on PyBullet's physics engine).

Usage:
  python deploy_sim/run.py <policy.onnx> --courses flat rough4 slope15up --episodes 8
  python deploy_sim/run.py <policy.onnx> --engine bullet
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_sim.sim import DeployCfg, DeploySim  # noqa: E402
from deploy_sim.terrain import TerrainCfg  # noqa: E402

EPISODE_S = 20.0
COURSES = {
  "flat": TerrainCfg("flat"),
  "rough2": TerrainCfg("rough", height=0.02),
  "rough4": TerrainCfg("rough", height=0.04),
  "slope10up": TerrainCfg("slope", "up", slope_deg=10),
  "slope10down": TerrainCfg("slope", "down", slope_deg=10),
  "slope15up": TerrainCfg("slope", "up", slope_deg=15),
  "slope15down": TerrainCfg("slope", "down", slope_deg=15),
  "stairs10up": TerrainCfg("stairs", "up", height=0.10),
  "stairs10down": TerrainCfg("stairs", "down", height=0.10),
}
CONDITIONS = {
  "clean": dict(),
  "deploy": dict(noise_scale=1.0, sensor_delay_ms=(0.0, 20.0), action_delay_ms=(0.0, 20.0),
                 encoder_bias_rad=0.015, foot_friction=0.4),
}


def sample_command(rng: np.random.Generator) -> np.ndarray:
  if rng.random() < 0.1:
    return np.zeros(3)
  return np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.5, 0.5)])


def make_sim(engine: str, policy: Path, cfg: DeployCfg):
  if engine == "bullet":
    from bullet_sim.sim import BulletSim  # optional dependency (pybullet)

    return BulletSim(policy, cfg)
  return DeploySim(policy, cfg)


def run_episode(job) -> dict:
  policy, course, condition, seed, engine = job
  cfg = DeployCfg(terrain=COURSES[course], seed=seed, **CONDITIONS[condition])
  cfg.terrain.seed = seed
  sim = make_sim(engine, Path(policy), cfg)
  rng = np.random.default_rng(seed + 1000)
  sim.reset()
  steps = int(EPISODE_S / cfg.policy_dt)
  cmd, next_cmd = sample_command(rng), rng.uniform(3, 8)
  e_xy = e_yaw = rp = 0.0
  alive = 0
  fell = False
  for k in range(steps):
    t = k * cfg.policy_dt
    if t >= next_cmd:
      cmd, next_cmd = sample_command(rng), t + rng.uniform(3, 8)
    sim.step(cmd)
    if sim.fallen():
      fell = True
      break
    v, w = sim.base_velocity()
    e_xy += float(np.linalg.norm(cmd[:2] - v[:2]))
    e_yaw += abs(cmd[2] - w)
    rp += sim.roll_pitch_rate()
    alive += 1
  n = max(alive, 1)
  return {"course": course, "condition": condition, "seed": seed, "engine": engine,
          "survived": not fell,
          "time_s": alive * cfg.policy_dt, "e_xy": e_xy / n, "e_yaw": e_yaw / n,
          "rp_rate": float(np.sqrt(rp / n))}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--courses", nargs="+", default=list(COURSES))
  p.add_argument("--conditions", nargs="+", default=["clean", "deploy"])
  p.add_argument("--episodes", type=int, default=8)
  p.add_argument("--engine", choices=["mujoco", "bullet"], default="mujoco")
  p.add_argument("--workers", type=int, default=2)  # about 630 MB each
  p.add_argument("--out", type=Path, default=Path("runs/eval/deploy"))
  args = p.parse_args()

  jobs = [(str(args.policy), c, cond, s, args.engine) for cond in args.conditions
          for c in args.courses for s in range(args.episodes)]
  t0 = time.time()
  with Pool(args.workers) as pool:
    results = pool.map(run_episode, jobs)
  print(f"{args.policy.name} ({args.engine}): {len(jobs)} episodes in {time.time() - t0:.0f} s")
  print(f"{'course':14s}{'condition':10s}{'n':>4s}{'survive':>9s}{'e_xy m/s':>10s}"
        f"{'e_yaw rad/s':>13s}{'rp rad/s':>10s}")
  for cond in args.conditions:
    for c in args.courses:
      r = [x for x in results if x["course"] == c and x["condition"] == cond]
      print(f"{c:14s}{cond:10s}{len(r):4d}{100 * np.mean([x['survived'] for x in r]):8.0f}%"
            f"{np.mean([x['e_xy'] for x in r]):10.3f}{np.mean([x['e_yaw'] for x in r]):13.3f}"
            f"{np.mean([x['rp_rate'] for x in r]):10.3f}")
  args.out.mkdir(parents=True, exist_ok=True)
  out = args.out / (f"{args.policy.stem}.json" if args.engine == "mujoco"
                    else f"{args.policy.stem}_{args.engine}.json")
  out.write_text(json.dumps({"policy": str(args.policy), "engine": args.engine,
                             "episodes": results}, indent=1))
  print("wrote", out)


if __name__ == "__main__":
  main()
