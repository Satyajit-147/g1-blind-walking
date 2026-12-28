"""PyBullet version of the deployment simulator: same robot, same loop, different physics engine.

Everything above the physics is deploy_sim's own code, reused unchanged: the ONNX policy and its
metadata, observation building, noise, encoder bias, sensor delay, action delay, push timing,
the PD law and the test course shapes. Only the engine changes:
  - PyBullet (Bullet's rigid-body solver with its own contact model) instead of MuJoCo
  - the robot comes from bullet_sim/assets/g1.urdf, written from the same model file
    (bullet_sim/urdf.py; bullet_sim/check_model.py confirms kinematics, masses and inertias)
  - PyBullet's default solver and contact settings, 2 ms steps, explicit PD torques

So a gap between deploy_sim and this simulator measures the physics engine, mainly how feet
contact the ground, and nothing else.

Friction: PyBullet multiplies the two surfaces' coefficients, so the ground is 1.0 and the feet
carry the test value (MuJoCo, where the feet have priority, uses the foot value directly).
"""

from collections import deque
from pathlib import Path

import numpy as np
import pybullet as pb
from pybullet_utils.bullet_client import BulletClient

from bullet_sim.urdf import URDF_PATH, collision_excludes
from deploy_sim.policy import OnnxPolicy
from deploy_sim.sim import FALL_TILT_DEG, SPAWN_HEIGHT_M, DeployCfg, DeploySim
from deploy_sim.terrain import RAMP_M, SIZE_M, START_FLAT_M, TREAD_M, _heights

FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


def _rot(quat_xyzw) -> np.ndarray:
  return np.array(pb.getMatrixFromQuaternion(quat_xyzw)).reshape(3, 3)


class BulletSim(DeploySim):
  """Same interface as DeploySim. Reuses its observe, step, delay and push logic."""

  def __init__(self, policy_path: Path, cfg: DeployCfg):
    self.cfg = cfg
    self.policy = OnnxPolicy(policy_path)
    self.rng = np.random.default_rng(cfg.seed)
    pc = self.policy.cfg
    self.n_sub = int(round(cfg.policy_dt / cfg.physics_dt))

    self.bc = bc = BulletClient(connection_mode=pb.DIRECT)
    bc.setTimeStep(cfg.physics_dt)
    bc.setGravity(0, 0, -9.81)
    self.ground_z = self._add_terrain()

    self.robot = bc.loadURDF(
      str(URDF_PATH), basePosition=[0, 0, 1], useFixedBase=False,
      flags=pb.URDF_USE_INERTIA_FROM_FILE | pb.URDF_USE_SELF_COLLISION
      | pb.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
    )
    joints = {bc.getJointInfo(self.robot, i)[1].decode(): i
              for i in range(bc.getNumJoints(self.robot))}
    links = {bc.getJointInfo(self.robot, i)[12].decode(): i
             for i in range(bc.getNumJoints(self.robot))}
    self.jidx = [joints[n] for n in pc.joint_names]  # policy joint order
    self.effort = np.array([bc.getJointInfo(self.robot, i)[10] for i in self.jidx])
    # Joints are driven by our PD torques only: switch off PyBullet's default motors.
    bc.setJointMotorControlArray(self.robot, self.jidx, pb.VELOCITY_CONTROL,
                                 forces=[0.0] * len(self.jidx))
    for i in range(-1, bc.getNumJoints(self.robot)):
      bc.changeDynamics(self.robot, i, lateralFriction=1.0, linearDamping=0.0,
                        angularDamping=0.0)
    for name in FOOT_LINKS:
      bc.changeDynamics(self.robot, links[name], lateralFriction=cfg.foot_friction)
    # Same self-collision exclusions as the model file (parent-child pairs are excluded by the
    # load flag, as MuJoCo does by default).
    links["pelvis"] = -1
    for a, b in collision_excludes():
      bc.setCollisionFilterPair(self.robot, self.robot, links[a], links[b], 0)
    info = bc.getDynamicsInfo(self.robot, -1)
    self.com_in_link = (info[3], info[4])  # base centre of mass frame in the pelvis frame
    self.mass = sum(bc.getDynamicsInfo(self.robot, i)[0]
                    for i in range(-1, bc.getNumJoints(self.robot)))

  def _box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
    bc = self.bc
    half = [(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]
    body = bc.createMultiBody(0, bc.createCollisionShape(pb.GEOM_BOX, halfExtents=half),
                              basePosition=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    bc.changeDynamics(body, -1, lateralFriction=1.0)

  def _add_stairs(self) -> float:
    """deploy_sim's stair pyramid, built from boxes (a heightfield fine enough for the risers
    needs about 3 GB in PyBullet). Same step height, tread, flat start and ramp length; ring k
    (k = 0 at the start) is at height k*h going up, or (n - k)*h going down."""
    t, h = self.cfg.terrain, self.cfg.terrain.height
    n = int(np.floor(RAMP_M / TREAD_M))  # steps
    edge = SIZE_M / 2
    plane = self.bc.createMultiBody(0, self.bc.createCollisionShape(pb.GEOM_PLANE))
    self.bc.changeDynamics(plane, -1, lateralFriction=1.0)
    if t.direction == "up":
      for k in range(1, n + 1):  # a square frame from ring k outward, one step thick
        a, z0, z1 = START_FLAT_M + k * TREAD_M, (k - 1) * h, k * h
        self._box(-edge, edge, a, edge, z0, z1)
        self._box(-edge, edge, -edge, -a, z0, z1)
        self._box(a, edge, -a, a, z0, z1)
        self._box(-edge, -a, -a, a, z0, z1)
      return 0.0
    for j in range(1, n + 1):  # solid squares, each layer one step smaller than the one below
      a = START_FLAT_M + (n + 1 - j) * TREAD_M
      self._box(-a, a, -a, a, (j - 1) * h, j * h)
    return n * h

  def _add_terrain(self) -> float:
    bc, t = self.bc, self.cfg.terrain
    if t.kind == "stairs":
      return self._add_stairs()
    if t.kind == "flat":
      shape = bc.createCollisionShape(pb.GEOM_PLANE)
      body = bc.createMultiBody(0, shape)
      bc.changeDynamics(body, -1, lateralFriction=1.0)
      return 0.0
    z, res = _heights(t)
    n = z.shape[0]
    shape = bc.createCollisionShape(
      pb.GEOM_HEIGHTFIELD, meshScale=[res, res, 1.0], heightfieldData=z.ravel().tolist(),
      numHeightfieldRows=n, numHeightfieldColumns=n,
    )
    # PyBullet centres a heightfield vertically on its body: (min + max) / 2 sits at the origin.
    body = bc.createMultiBody(0, shape, basePosition=[0, 0, (z.min() + z.max()) / 2])
    bc.changeDynamics(body, -1, lateralFriction=1.0)
    floor = bc.createMultiBody(0, bc.createCollisionShape(pb.GEOM_PLANE),
                               basePosition=[0, 0, -0.01])
    bc.changeDynamics(floor, -1, lateralFriction=1.0)
    c = n // 2
    return float(z[c, c])

  # Pelvis pose and velocity (PyBullet reports the base by its centre of mass).

  def _pelvis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pelvis frame position, rotation matrix, linear velocity of its origin, angular velocity
    (world frame)."""
    bc = self.bc
    com_pos, com_quat = bc.getBasePositionAndOrientation(self.robot)
    inv_pos, inv_quat = bc.invertTransform(*self.com_in_link)
    pos, quat = bc.multiplyTransforms(com_pos, com_quat, inv_pos, inv_quat)
    v_com, w = (np.array(x) for x in bc.getBaseVelocity(self.robot))
    pos = np.array(pos)
    v = v_com + np.cross(w, pos - np.array(com_pos))
    return pos, _rot(quat), v, w

  def _joints(self) -> tuple[np.ndarray, np.ndarray]:
    st = self.bc.getJointStates(self.robot, self.jidx)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])

  def _sensors(self) -> dict[str, np.ndarray]:
    _, R, _, w = self._pelvis()
    q, qd = self._joints()
    return {
      "base_ang_vel": R.T @ w,  # the IMU sits on the pelvis with the pelvis's orientation
      "projected_gravity": R.T @ np.array([0.0, 0.0, -1.0]),
      "joint_pos": q - self.policy.cfg.default_joint_pos,
      "joint_vel": qd,
    }

  def base_velocity(self) -> tuple[np.ndarray, float]:
    _, R, v, w = self._pelvis()
    return R.T @ v, float((R.T @ w)[2])

  def roll_pitch_rate(self) -> float:
    _, R, _, w = self._pelvis()
    return float(np.sum((R.T @ w)[:2] ** 2))

  def fallen(self) -> bool:
    _, R, _, _ = self._pelvis()
    return (R.T @ np.array([0, 0, -1.0]))[2] > -np.cos(np.radians(FALL_TILT_DEG))

  def pelvis_position(self) -> np.ndarray:
    return self._pelvis()[0]

  def push(self, dv_xy: np.ndarray) -> None:
    v, w = self.bc.getBaseVelocity(self.robot)
    self.bc.resetBaseVelocity(self.robot, [v[0] + dv_xy[0], v[1] + dv_xy[1], v[2]], w)

  # Episode.

  def reset(self, yaw: float | None = None) -> None:
    bc, pc = self.bc, self.policy.cfg
    yaw = self.rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    quat = pb.getQuaternionFromEuler([0, 0, yaw])
    com_pos, com_quat = bc.multiplyTransforms(
      [0, 0, self.ground_z + SPAWN_HEIGHT_M], quat, *self.com_in_link)
    bc.resetBasePositionAndOrientation(self.robot, com_pos, com_quat)
    bc.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])
    for i, q in zip(self.jidx, pc.default_joint_pos):
      bc.resetJointState(self.robot, i, q, 0.0)

    self.policy.reset()
    self.last_action = np.zeros(len(pc.joint_names))
    self.target = pc.default_joint_pos.copy()
    self.bias = self.rng.uniform(-1, 1, len(pc.joint_names)) * self.cfg.encoder_bias_rad
    self.t = 0.0
    k = int(round(self.cfg.sensor_delay_ms[1] / (1000 * self.cfg.policy_dt)))
    self.sensor_fifo: deque = deque(maxlen=k + 1)
    lag_max = int(round(self.cfg.action_delay_ms[1] / (1000 * self.cfg.physics_dt)))
    self.target_fifo: deque = deque([self.target] * (lag_max + 1), maxlen=lag_max + 1)
    self._new_action_lag()
    self.next_push = self._draw_push_time()

  def step_physics(self, target: np.ndarray) -> None:
    pc = self.policy.cfg
    for _ in range(self.n_sub):
      if self.t >= self.next_lag_change:
        self._new_action_lag()
      if self.t >= self.next_push:
        self.push(self.rng.uniform(-self.cfg.push_speed, self.cfg.push_speed, 2))
        self.next_push = self._draw_push_time()
      self.target_fifo.append(target)
      q_star = self.target_fifo[len(self.target_fifo) - 1 - self.action_lag]
      q, qd = self._joints()
      tau = np.clip(pc.kp * (q_star - q) - pc.kd * qd, -self.effort, self.effort)
      self.bc.setJointMotorControlArray(self.robot, self.jidx, pb.TORQUE_CONTROL,
                                        forces=tau.tolist())
      self.bc.stepSimulation()
      self.t += self.cfg.physics_dt
