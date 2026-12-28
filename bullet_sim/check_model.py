"""Check that PyBullet loads the same robot as MuJoCo (model conversion, step 0).

For 20 random joint configurations within the limits, puts both engines' robots in the same
pose (base at the origin) and compares every link's world position and orientation, the total
mass and the whole-robot centre of mass. Also checks every rotation written to the URDF survives
the round trip through roll-pitch-yaw angles.

Usage:
  python bullet_sim/check_model.py
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pybullet as pb
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bullet_sim.urdf import URDF_PATH, build, link_inertia, robot_spec  # noqa: E402

POS_TOL = 1e-6  # m
ANGLE_TOL = 1e-6  # rad


def set_base_link_pose(robot: int, pos, quat_xyzw) -> None:
  """Place the base by its URDF link frame (PyBullet's base pose is its centre of mass frame)."""
  info = pb.getDynamicsInfo(robot, -1)
  com_pos, com_quat = pb.multiplyTransforms(pos, quat_xyzw, info[3], info[4])
  pb.resetBasePositionAndOrientation(robot, com_pos, com_quat)


def main():
  build()
  spec = robot_spec()
  for a in list(spec.actuators):
    spec.delete(a)
  for k in list(spec.keys):
    spec.delete(k)
  m = spec.compile()
  d = mujoco.MjData(m)

  # Round trip of every quaternion the URDF writer converts.
  worst_rt = 0.0
  for q in np.concatenate([m.body_quat[2:], m.geom_quat]):
    r = Rotation.from_quat(np.roll(q, -1))
    back = Rotation.from_euler("xyz", r.as_euler("xyz"))
    worst_rt = max(worst_rt, (r.inv() * back).magnitude())

  pb.connect(pb.DIRECT)
  # Floating base (a fixed base reports zero mass); no gravity, no stepping, so it stays put.
  robot = pb.loadURDF(str(URDF_PATH), useFixedBase=False,
                      flags=pb.URDF_USE_INERTIA_FROM_FILE)
  joints = {pb.getJointInfo(robot, i)[1].decode(): i for i in range(pb.getNumJoints(robot))}
  links = {pb.getJointInfo(robot, i)[12].decode(): i for i in range(pb.getNumJoints(robot))}

  # Rotational inertia: MuJoCo's principal moments (plus armature) vs what PyBullet loaded.
  worst_inertia = 0.0
  for lname, i in list(links.items()) + [("pelvis", -1)]:
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, lname)
    want = np.sort(np.linalg.eigvalsh(link_inertia(m, b)))
    got = np.sort(pb.getDynamicsInfo(robot, i)[2])
    worst_inertia = max(worst_inertia, float(np.abs(want - got).max() / want.max()))

  mass_mj = float(m.body_subtreemass[1])
  mass_pb = sum(pb.getDynamicsInfo(robot, i)[0] for i in range(-1, pb.getNumJoints(robot)))

  rng = np.random.default_rng(0)
  worst_pos = worst_ang = worst_com = 0.0
  for _ in range(20):
    mujoco.mj_resetData(m, d)
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]  # base at the origin, identity orientation
    set_base_link_pose(robot, [0, 0, 0], [0, 0, 0, 1])
    for name, i in joints.items():
      j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
      q = rng.uniform(*m.jnt_range[j])
      d.qpos[m.jnt_qposadr[j]] = q
      pb.resetJointState(robot, i, q)
    mujoco.mj_forward(m, d)
    com_pb = np.zeros(3)
    for name, i in links.items():
      b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
      st = pb.getLinkState(robot, i, computeForwardKinematics=True)
      worst_pos = max(worst_pos, float(np.abs(np.array(st[4]) - d.xpos[b]).max()))
      r_pb = Rotation.from_quat(st[5])
      r_mj = Rotation.from_quat(np.roll(d.xquat[b], -1))
      worst_ang = max(worst_ang, (r_pb.inv() * r_mj).magnitude())
      com_pb += pb.getDynamicsInfo(robot, i)[0] * np.array(st[0])  # st[0]: link centre of mass
    base_com = pb.getBasePositionAndOrientation(robot)[0]
    com_pb += pb.getDynamicsInfo(robot, -1)[0] * np.array(base_com)
    worst_com = max(worst_com, float(np.abs(com_pb / mass_pb - d.subtree_com[1]).max()))

  print(f"links compared       {len(links)} (+ base)")
  print(f"total mass           MuJoCo {mass_mj:.4f} kg, PyBullet {mass_pb:.4f} kg")
  print(f"link position        max difference {worst_pos:.2e} m")
  print(f"link orientation     max difference {worst_ang:.2e} rad")
  print(f"centre of mass       max difference {worst_com:.2e} m")
  print(f"rpy round trip       max error {worst_rt:.2e} rad")
  print(f"principal inertia    max relative difference {worst_inertia:.2e}")
  ok = (abs(mass_mj - mass_pb) < 1e-6 and worst_pos < POS_TOL and worst_ang < ANGLE_TOL
        and worst_com < POS_TOL and worst_rt < ANGLE_TOL and worst_inertia < 1e-6)
  print("PASS" if ok else "FAIL")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
