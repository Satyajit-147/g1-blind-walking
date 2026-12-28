"""Check that deploy_sim feeds the policy exactly what training fed it (sim-to-sim step 0).

Humanoid-Gym's lesson: before trusting a transfer result, make sure the second simulator
builds the same observation vector, in the same order and units, as the first. A silent
mismatch (joint order, a frame, a sign, the history layout) makes a good policy look bad.

Method: run the policy in mjlab (flat ground, no noise, no delay, no encoder bias) and record,
at every policy step, the full MuJoCo state, the actor observation and the action. Then put
deploy_sim's robot in each recorded state and build its observation from its own sensors.
The two vectors should agree to float precision. Also checks that the ONNX file gives the
same action as the PyTorch checkpoint for the same input.

Usage:
  python eval/check_deploy_match.py Humanoid-G1-Walk <run dir> --checkpoint model_8839.pt
"""

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import humanoid_task  # noqa: F401,E402
from deploy_sim.sim import DeployCfg, DeploySim  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

STEPS = 150  # 3 s
OBS_TOL = 1e-4
ACTION_TOL = 1e-4


def clean_flat_cfg(task: str):
  cfg = load_env_cfg(task, play=False)
  cfg.scene.num_envs = 1
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum = {}
  for name in ("push_robot", "encoder_bias", "base_com", "foot_friction", "link_mass",
               "torso_payload", "pd_gains"):
    cfg.events.pop(name, None)
  actor = cfg.observations["actor"]
  actor.enable_corruption = False
  for name, term in actor.terms.items():
    actor.terms[name] = replace(term, delay_min_lag=0, delay_max_lag=0)
  return cfg


def main():
  p = argparse.ArgumentParser()
  p.add_argument("task")
  p.add_argument("run_dir", type=Path)
  p.add_argument("--checkpoint", required=True)
  args = p.parse_args()
  onnx_path = next(args.run_dir.glob("*.onnx"))

  # 1. Roll out in mjlab and record.
  env = ManagerBasedRlEnv(cfg=clean_flat_cfg(args.task), device="cpu")
  agent_cfg = load_rl_cfg(args.task)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device="cpu")
  runner.load(str(args.run_dir / args.checkpoint), load_cfg={"actor": True}, strict=True,
              map_location="cpu")
  policy = runner.get_inference_policy(device="cpu")

  mj_model = env.sim.mj_model
  names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(mj_model.njnt)]
  records = []
  obs, _ = venv.reset()
  prev_action = np.zeros(env.action_manager.action.shape[1])
  with torch.inference_mode():
    for _ in range(STEPS):
      qpos = env.sim.data.qpos[0].cpu().numpy().copy()
      qvel = env.sim.data.qvel[0].cpu().numpy().copy()
      actor_obs = obs["actor"][0].cpu().numpy().copy()
      command = env.command_manager.get_command("twist")[0].cpu().numpy().copy()
      action = policy(obs)
      records.append((qpos, qvel, actor_obs, command, prev_action, action[0].numpy().copy()))
      prev_action = action[0].numpy().copy()
      obs, _, dones, _ = venv.step(action)
      if dones.any():
        break
  print(f"recorded {len(records)} policy steps in mjlab")

  # 2. Rebuild each observation in deploy_sim from the same state.
  sim = DeploySim(onnx_path, DeployCfg())
  sim.reset(yaw=0.0)
  m, d = sim.model, sim.data
  qmap = []  # (mjlab qpos slice, deploy qpos slice, mjlab dof slice, deploy dof slice)
  for j, name in enumerate(names):
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert k >= 0, f"joint {name} missing in deploy_sim"
    nq = {0: 7, 1: 4}.get(int(mj_model.jnt_type[j]), 1)
    nv = {0: 6, 1: 3}.get(int(mj_model.jnt_type[j]), 1)
    qmap.append((mj_model.jnt_qposadr[j], m.jnt_qposadr[k], nq, mj_model.jnt_dofadr[j], m.jnt_dofadr[k], nv))

  layout = []  # (term name, start, end) in the observation vector
  i = 0
  for name, h in zip(sim.policy.cfg.obs_names, sim.policy.cfg.obs_history):
    n = sim.policy._term_size(name) * max(h, 1)
    layout.append((name, i, i + n))
    i += n

  worst = {name: 0.0 for name, _, _ in layout}
  worst_action = 0.0
  for qpos, qvel, actor_obs, command, prev_action, action in records:
    for a, b, nq, da, db, nv in qmap:
      d.qpos[b : b + nq] = qpos[a : a + nq]
      d.qvel[db : db + nv] = qvel[da : da + nv]
    mujoco.mj_forward(m, d)
    sim.last_action = prev_action
    ours = sim.policy.build_obs(sim.observe(command))
    for name, s, e in layout:
      worst[name] = max(worst[name], float(np.abs(ours[s:e] - actor_obs[s:e]).max()))
    worst_action = max(worst_action, float(np.abs(sim.policy.act(actor_obs) - action).max()))

  print(f"\nmax |deploy_sim - mjlab| over {len(records)} steps ({onnx_path.name}):")
  ok = True
  for name, value in worst.items():
    flag = "ok" if value < OBS_TOL else "MISMATCH"
    ok &= value < OBS_TOL
    print(f"  {name:20s} {value:.2e}  {flag}")
  flag = "ok" if worst_action < ACTION_TOL else "MISMATCH"
  ok &= worst_action < ACTION_TOL
  print(f"  {'ONNX vs PyTorch act':20s} {worst_action:.2e}  {flag}")
  print("PASS" if ok else "FAIL")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
