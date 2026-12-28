"""Write the G1 as a URDF for PyBullet, from the same robot model the other simulators use.

Source: deploy_sim/assets/g1/robot.xml (written by humanoid_task/export_robot.py). MuJoCo is
used only to read that file; every number in the URDF comes from it:
  - links: mass, centre of mass, inertia tensor
  - joints: parent-to-child transform, axis, limits
  - collision shapes: the same spheres and capsules (the feet are 7 small capsules each)
  - visual meshes: the same meshes, written as OBJ files

One thing has no URDF equivalent: MuJoCo's joint armature, the reflected rotor inertia of each
motor (0.004 to 0.025 kg m^2). It is added to the moving link's inertia (see link_inertia):
in full about the joint axis, which matches its effect on that joint, and half about the other
two axes, which it does not have on a real robot. A deliberate, documented approximation.

Usage:
  python bullet_sim/urdf.py            # writes bullet_sim/assets/g1.urdf and meshes
"""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy_sim.sim import ROBOT_XML  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "assets"
URDF_PATH = OUT_DIR / "g1.urdf"


def robot_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
  spec.meshdir = str(ROBOT_XML.parent / "assets")
  return spec


def effort_limits(spec: mujoco.MjSpec) -> dict[str, float]:
  return {a.target: float(a.forcerange[1]) for a in spec.actuators}


def _rpy(quat_wxyz: np.ndarray) -> str:
  w, x, y, z = quat_wxyz
  r, p, yaw = Rotation.from_quat([x, y, z, w]).as_euler("xyz")  # URDF: fixed-axis roll, pitch, yaw
  return f"{r:.9g} {p:.9g} {yaw:.9g}"


def _xyz(v: np.ndarray) -> str:
  return " ".join(f"{c:.9g}" for c in v)


def _write_obj(m: mujoco.MjModel, mesh_id: int, path: Path) -> None:
  v0, nv = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
  f0, nf = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
  verts = m.mesh_vert[v0 : v0 + nv]
  faces = m.mesh_face[f0 : f0 + nf] + 1  # OBJ is 1-based
  with open(path, "w") as f:
    f.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in verts)
    f.writelines(f"f {a} {b} {c}\n" for a, b, c in faces)


def collision_excludes() -> list[tuple[str, str]]:
  """Body pairs the model file says must not collide with each other (MuJoCo <exclude>)."""
  return [(e.bodyname1, e.bodyname2) for e in robot_spec().excludes]


def link_inertia(m: mujoco.MjModel, b: int) -> np.ndarray:
  """Body b's inertia tensor about its centre of mass, in the body frame, plus armature.

  The armature a of the joint that moves the body is added as a n n^T about the joint axis n,
  plus a/2 about the two perpendicular axes. A rigid body's principal moments must satisfy
  the triangle inequality (I1 <= I2 + I3), and on light links such as the wrists the armature
  is many times the link's own inertia, so adding it about one axis only gives a body PyBullet
  rejects. a/2 sideways is the smallest isotropic addition that keeps the body valid (it is
  also how a thin spinning disk's inertia splits)."""
  R = Rotation.from_quat(np.roll(m.body_iquat[b], -1)).as_matrix()
  inertia = R @ np.diag(m.body_inertia[b]) @ R.T
  if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_HINGE:
    j = m.body_jntadr[b]
    n = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
    a = m.dof_armature[m.jnt_dofadr[j]]
    inertia = inertia + 0.5 * a * np.eye(3) + 0.5 * a * np.outer(n, n)
  return inertia


def build() -> Path:
  spec = robot_spec()
  limits = effort_limits(spec)
  for a in list(spec.actuators):
    spec.delete(a)
  for k in list(spec.keys):
    spec.delete(k)
  m = spec.compile()
  OUT_DIR.mkdir(exist_ok=True)
  (OUT_DIR / "meshes").mkdir(exist_ok=True)

  name = lambda obj, i: mujoco.mj_id2name(m, obj, i)  # noqa: E731
  lines = ['<?xml version="1.0"?>', '<robot name="g1">']
  written_meshes = set()
  for b in range(1, m.nbody):
    body = name(mujoco.mjtObj.mjOBJ_BODY, b)
    inertia = link_inertia(m, b)
    # PyBullet reads only ixx, iyy, izz, so write principal moments and the principal frame.
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
      axes[:, 0] = -axes[:, 0]
    principal = Rotation.from_matrix(axes).as_quat()  # x, y, z, w
    lines.append(f'  <link name="{escape(body)}">')
    lines.append("    <inertial>")
    lines.append(f'      <origin xyz="{_xyz(m.body_ipos[b])}" rpy="{_rpy(np.roll(principal, 1))}"/>')
    lines.append(f'      <mass value="{m.body_mass[b]:.9g}"/>')
    lines.append(
      f'      <inertia ixx="{moments[0]:.9g}" ixy="0" ixz="0" iyy="{moments[1]:.9g}" iyz="0" '
      f'izz="{moments[2]:.9g}"/>'
    )
    lines.append("    </inertial>")
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
      origin = f'<origin xyz="{_xyz(m.geom_pos[g])}" rpy="{_rpy(m.geom_quat[g])}"/>'
      gtype, size = m.geom_type[g], m.geom_size[g]
      if m.geom_contype[g] or m.geom_conaffinity[g]:
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
          shape = f'<sphere radius="{size[0]:.9g}"/>'
        elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
          shape = f'<capsule radius="{size[0]:.9g}" length="{2 * size[1]:.9g}"/>'
        else:
          raise ValueError(f"collision geom type {gtype} not handled")
        lines.append(f"    <collision>{origin}<geometry>{shape}</geometry></collision>")
      elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = m.geom_dataid[g]
        mesh_file = OUT_DIR / "meshes" / f"{name(mujoco.mjtObj.mjOBJ_MESH, mesh_id)}.obj"
        if mesh_id not in written_meshes:
          _write_obj(m, mesh_id, mesh_file)
          written_meshes.add(mesh_id)
        rgba = m.geom_rgba[g] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]]
        lines.append(
          f"    <visual>{origin}<geometry><mesh filename=\"meshes/{mesh_file.name}\"/>"
          f'</geometry><material name="m{g}"><color rgba="{_xyz(rgba)}"/></material></visual>'
        )
    lines.append("  </link>")
    if b == 1:
      continue  # the pelvis is the floating base
    j = m.body_jntadr[b]
    assert m.body_jntnum[b] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, body
    assert np.allclose(m.jnt_pos[j], 0.0), "joint not at the body origin"
    joint = name(mujoco.mjtObj.mjOBJ_JOINT, j)
    lo, hi = m.jnt_range[j]
    lines.append(f'  <joint name="{escape(joint)}" type="revolute">')
    lines.append(f'    <parent link="{escape(name(mujoco.mjtObj.mjOBJ_BODY, m.body_parentid[b]))}"/>')
    lines.append(f'    <child link="{escape(body)}"/>')
    lines.append(f'    <origin xyz="{_xyz(m.body_pos[b])}" rpy="{_rpy(m.body_quat[b])}"/>')
    lines.append(f'    <axis xyz="{_xyz(m.jnt_axis[j])}"/>')
    lines.append(f'    <limit lower="{lo:.9g}" upper="{hi:.9g}" effort="{limits[joint]:.9g}" velocity="100"/>')
    lines.append("  </joint>")
  lines.append("</robot>")
  URDF_PATH.write_text("\n".join(lines) + "\n")
  return URDF_PATH


if __name__ == "__main__":
  print("wrote", build())
