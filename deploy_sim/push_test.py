"""Push recovery test in the deployment simulator.

Protocol (one push per trial, the usual way locomotion papers report it):
  1. flat ground, the robot walks for 3 s with a random command (forward speed in
     [0, 1] m/s, lateral speed and yaw rate 0; 1 trial in 5 stands still)
  2. at t = 3 s its base velocity is changed by dv in a random horizontal direction
  3. it passes if it has not fallen (torso tilt over 70 deg) at t = 6 s

Push strength is reported as dv (m/s) and as an impulse, robot mass x dv (N s).
Training pushed with dv up to 0.5 m/s per axis (up to 0.71 m/s diagonal) every 1 to 3 s.
The reported strength is the largest dv that at least 90% of trials survive.

Usage:
  python deploy_sim/push_test.py <policy.onnx> --speeds 0.5 1.0 1.5 2.0 --trials 20
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_sim.run import CONDITIONS, make_sim  # noqa: E402
from deploy_sim.sim import DeployCfg, DeploySim  # noqa: E402
from deploy_sim.terrain import TerrainCfg  # noqa: E402

PUSH_AT_S = 3.0
END_S = 6.0
PASS_RATE = 0.9


def run_trial(job) -> dict:
  policy, speed, condition, seed, engine = job
  cfg = DeployCfg(terrain=TerrainCfg("flat"), seed=seed, **CONDITIONS[condition])
  sim = make_sim(engine, Path(policy), cfg)
  rng = np.random.default_rng(seed + 2000)
  sim.reset()
  vx = 0.0 if rng.random() < 0.2 else rng.uniform(0.0, 1.0)
  cmd = np.array([vx, 0.0, 0.0])
  angle = rng.uniform(-np.pi, np.pi)
  pushed = False
  fell_at = None
  for k in range(int(END_S / cfg.policy_dt)):
    t = k * cfg.policy_dt
    if not pushed and t >= PUSH_AT_S:
      sim.push(speed * np.array([np.cos(angle), np.sin(angle)]))
      pushed = True
    sim.step(cmd)
    if sim.fallen():
      fell_at = t
      break
  return {"speed": speed, "condition": condition, "seed": seed, "vx_cmd": vx,
          "push_angle": angle, "survived": fell_at is None, "fell_at_s": fell_at}


def robot_mass(policy: str) -> float:
  sim = DeploySim(Path(policy), DeployCfg())
  return float(sim.model.body_subtreemass[sim.pelvis])  # same model file in both engines


def main():
  p = argparse.ArgumentParser()
  p.add_argument("policy", type=Path)
  p.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
  p.add_argument("--conditions", nargs="+", default=["clean", "deploy"])
  p.add_argument("--trials", type=int, default=20)
  p.add_argument("--engine", choices=["mujoco", "bullet"], default="mujoco")
  p.add_argument("--workers", type=int, default=2)  # about 630 MB each
  p.add_argument("--out", type=Path, default=Path("runs/eval/push"))
  args = p.parse_args()

  mass = robot_mass(str(args.policy))
  jobs = [(str(args.policy), v, c, s, args.engine) for c in args.conditions
          for v in args.speeds for s in range(args.trials)]
  t0 = time.time()
  with Pool(args.workers) as pool:
    results = pool.map(run_trial, jobs)
  print(f"{args.policy.name}: {len(jobs)} trials in {time.time() - t0:.0f} s, "
        f"robot mass {mass:.1f} kg")
  print(f"{'condition':10s}{'dv m/s':>8s}{'impulse N s':>13s}{'survive':>9s}")
  summary = {}
  for c in args.conditions:
    best = 0.0
    for v in args.speeds:
      rate = np.mean([r["survived"] for r in results if r["speed"] == v and r["condition"] == c])
      print(f"{c:10s}{v:8.2f}{mass * v:13.0f}{100 * rate:8.0f}%")
      if rate >= PASS_RATE:
        best = max(best, v)
    summary[c] = {"max_dv_90pct": best, "impulse_Ns": mass * best}
    print(f"{c}: largest push survived by {100 * PASS_RATE:.0f}%: dv {best:.2f} m/s "
          f"({mass * best:.0f} N s)")
  args.out.mkdir(parents=True, exist_ok=True)
  out = args.out / (f"{args.policy.stem}.json" if args.engine == "mujoco"
                    else f"{args.policy.stem}_{args.engine}.json")
  out.write_text(json.dumps({"policy": str(args.policy), "mass_kg": mass, "summary": summary,
                             "trials": results}, indent=1))
  print("wrote", out)


if __name__ == "__main__":
  main()
