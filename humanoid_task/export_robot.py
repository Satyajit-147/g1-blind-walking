"""Write the G1 robot model exactly as training compiles it, for the deployment simulator.

The deployment simulator (deploy_sim/) shares no training code except the robot model.
mjlab builds that model from Unitree's g1.xml plus motor properties (reflected rotor
inertia as joint armature, PD position actuators with torque limits) and collision
settings. This script writes that compiled robot, with nominal values (no
randomization), to deploy_sim/assets/g1/robot.xml plus its mesh files.

Run once after changing the robot config or the mjlab pin:
  python humanoid_task/export_robot.py
"""

import sys
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from humanoid_task.g1_walk import make_walk_cfg  # noqa: E402
from mjlab.entity import Entity  # noqa: E402
from mjlab.utils.spec import export_spec  # noqa: E402

OUT = REPO / "deploy_sim" / "assets" / "g1"


def main():
  cfg = make_walk_cfg(play=True, randomize=False)
  robot = Entity(cfg.scene.entities["robot"])
  spec = robot.spec.copy()
  # Mesh files compile straight from disk in mjlab; export_spec needs their bytes.
  for mesh in robot.spec.meshes:
    path = Path(robot.spec.modelfiledir) / mesh.compiler.meshdir / mesh.file
    if mesh.file and path.is_file():
      spec.assets[mesh.file] = path.read_bytes()
  export_spec(spec, OUT)
  (OUT / "scene.xml").rename(OUT / "robot.xml")

  # Sanity check: the written file compiles and has the actuators and armature.
  m = mujoco.MjModel.from_xml_path(str(OUT / "robot.xml"))
  print(f"wrote {OUT / 'robot.xml'}: {m.njnt} joints, {m.nu} actuators, "
        f"{m.nmesh} meshes, total armature {m.dof_armature.sum():.3f}")


if __name__ == "__main__":
  main()
