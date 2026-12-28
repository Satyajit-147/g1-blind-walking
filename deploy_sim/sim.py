"""Deployment simulator: plain MuJoCo on the CPU, one robot, driven like the real G1.

Shares nothing with training except the robot model (assets/g1/robot.xml, written by
humanoid_task/export_robot.py) and the policy file. Per policy step (50 Hz):

  1. read the sensors a real G1 has: IMU gyro, IMU orientation (as projected gravity),
     joint encoders (position and velocity)
  2. optionally delay them (sensor pipeline) and add uniform noise
  3. run the ONNX policy -> 29 joint position targets
  4. send the targets through an optional command delay to a PD law that runs every
     physics step, like the motor drivers do:  tau = kp (q* - q) - kd q_dot, clipped
     to each motor's torque limit

Deliberate differences from training (the point of a second simulator):
  - MuJoCo's C engine instead of MuJoCo Warp, with its default solver settings
  - explicit PD torques at 500 Hz instead of MuJoCo position actuators at 200 Hz
  - terrain built by our own code (terrain.py)
  - delay, noise and friction set per test, not drawn from the training ranges
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from deploy_sim.policy import OnnxPolicy
from deploy_sim.terrain import TerrainCfg, add_terrain

ROBOT_XML = Path(__file__).resolve().parent / "assets" / "g1" / "robot.xml"

# Uniform noise half-widths that the training actor saw (noise_scale = 1).
NOISE = {"base_ang_vel": 0.2, "projected_gravity": 0.05, "joint_pos": 0.01, "joint_vel": 1.5}
FALL_TILT_DEG = 70.0  # same fall rule as training: torso tilted more than 70 deg
SPAWN_HEIGHT_M = 0.78  # pelvis above ground at the start


@dataclass
class DeployCfg:
  terrain: TerrainCfg = field(default_factory=TerrainCfg)
  physics_dt: float = 0.002
  policy_dt: float = 0.02
  foot_friction: float = 0.6
  noise_scale: float = 0.0  # 1 = training noise levels
  sensor_delay_ms: tuple[float, float] = (0.0, 0.0)  # drawn every policy step
  action_delay_ms: tuple[float, float] = (0.0, 0.0)  # drawn every second
  encoder_bias_rad: float = 0.0  # max abs, drawn per joint per episode
  push_interval_s: tuple[float, float] | None = None
  push_speed: float = 0.5  # random pushes: base velocity change, uniform per axis
  seed: int = 0


class DeploySim:
  def __init__(self, policy_path: Path, cfg: DeployCfg):
    self.cfg = cfg
    self.policy = OnnxPolicy(policy_path)
    self.rng = np.random.default_rng(cfg.seed)
    pc = self.policy.cfg
    self.n_sub = int(round(cfg.policy_dt / cfg.physics_dt))
    assert abs(self.n_sub * cfg.physics_dt - cfg.policy_dt) < 1e-9

    robot = mujoco.MjSpec.from_file(str(ROBOT_XML))
    robot.meshdir = str(ROBOT_XML.parent / "assets")
    effort = {a.target: a.forcerange[1] for a in robot.actuators}
    for a in list(robot.actuators):
      robot.delete(a)
    for k in list(robot.keys):
      robot.delete(k)
    for g in robot.geoms:
      if "foot" in g.name and g.name.endswith("_collision"):
        g.friction[0] = cfg.foot_friction

    world = mujoco.MjSpec()
    world.option.timestep = cfg.physics_dt
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    self.ground_z = add_terrain(world, cfg.terrain)
    world.attach(robot, prefix="robot/", frame=world.worldbody.add_frame())
    for name in pc.joint_names:
      lim = effort[name]
      world.add_actuator(
        name=name, target=f"robot/{name}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrllimited=True, ctrlrange=[-lim, lim],
      )
    self.model = world.compile()
    self.data = mujoco.MjData(self.model)
    m = self.model

    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in pc.joint_names]
    self.qadr = m.jnt_qposadr[jids]
    self.vadr = m.jnt_dofadr[jids]
    self.effort = np.array([effort[n] for n in pc.joint_names])
    self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
    gyro = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
    self.gyro_adr = m.sensor_adr[gyro]
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot/floating_base_joint")
    self.root_q = m.jnt_qposadr[root]
    self.root_v = m.jnt_dofadr[root]

  # Sensors and state.

  def _sensors(self) -> dict[str, np.ndarray]:
    d = self.data
    R = d.xmat[self.pelvis].reshape(3, 3)
    return {
      "base_ang_vel": d.sensordata[self.gyro_adr : self.gyro_adr + 3].copy(),
      "projected_gravity": R.T @ np.array([0.0, 0.0, -1.0]),
      "joint_pos": d.qpos[self.qadr] - self.policy.cfg.default_joint_pos,
      "joint_vel": d.qvel[self.vadr].copy(),
    }

  def base_velocity(self) -> tuple[np.ndarray, float]:
    """True body-frame linear velocity and yaw rate (for scoring, not for the policy)."""
    d = self.data
    R = d.xmat[self.pelvis].reshape(3, 3)
    v_b = R.T @ d.qvel[self.root_v : self.root_v + 3]
    w_b = d.qvel[self.root_v + 3 : self.root_v + 6]  # free joint: already body frame
    return v_b, float(w_b[2])

  def roll_pitch_rate(self) -> float:
    w = self.data.qvel[self.root_v + 3 : self.root_v + 5]
    return float(np.sum(w**2))

  def fallen(self) -> bool:
    g_z = (self.data.xmat[self.pelvis].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]
    return g_z > -np.cos(np.radians(FALL_TILT_DEG))

  # Episode.

  def reset(self, yaw: float | None = None) -> None:
    m, d, pc = self.model, self.data, self.policy.cfg
    mujoco.mj_resetData(m, d)
    yaw = self.rng.uniform(-np.pi, np.pi) if yaw is None else yaw
    d.qpos[self.root_q : self.root_q + 3] = [0.0, 0.0, self.ground_z + SPAWN_HEIGHT_M]
    d.qpos[self.root_q + 3 : self.root_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[self.qadr] = pc.default_joint_pos
    mujoco.mj_forward(m, d)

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

  def _new_action_lag(self) -> None:
    lo, hi = self.cfg.action_delay_ms
    ms = self.rng.uniform(lo, hi)
    self.action_lag = int(round(ms / (1000 * self.cfg.physics_dt)))
    self.next_lag_change = self.t + 1.0

  def _draw_push_time(self) -> float:
    if self.cfg.push_interval_s is None:
      return np.inf
    return self.t + self.rng.uniform(*self.cfg.push_interval_s)

  def push(self, dv_xy: np.ndarray) -> None:
    """Change the base's horizontal velocity by dv_xy (m/s, world frame)."""
    self.data.qvel[self.root_v : self.root_v + 2] += dv_xy

  def observe(self, command: np.ndarray) -> dict[str, np.ndarray]:
    """Observation terms as the policy sees them: delayed, noisy sensors."""
    self.sensor_fifo.append(self._sensors())
    lo, hi = self.cfg.sensor_delay_ms
    k = int(round(self.rng.uniform(lo, hi) / (1000 * self.cfg.policy_dt)))
    frame = self.sensor_fifo[max(len(self.sensor_fifo) - 1 - k, 0)]
    terms = {}
    for name, x in frame.items():
      noise = self.cfg.noise_scale * NOISE[name]
      terms[name] = x + self.rng.uniform(-noise, noise, x.shape) if noise > 0 else x.copy()
    terms["joint_pos"] = terms["joint_pos"] + self.bias
    terms["actions"] = self.last_action.copy()
    terms["command"] = np.asarray(command, dtype=np.float64)
    return terms

  def step(self, command: np.ndarray) -> None:
    """One policy step (20 ms): observe, act, then run the PD loop for n_sub physics steps."""
    obs = self.policy.build_obs(self.observe(command))
    action = self.policy.act(obs)
    self.last_action = action
    self.target = self.policy.joint_targets(action)
    self.step_physics(self.target)

  def step_physics(self, target: np.ndarray) -> None:
    m, d, pc = self.model, self.data, self.policy.cfg
    for _ in range(self.n_sub):
      if self.t >= self.next_lag_change:
        self._new_action_lag()
      if self.t >= self.next_push:
        self.push(self.rng.uniform(-self.cfg.push_speed, self.cfg.push_speed, 2))
        self.next_push = self._draw_push_time()
      self.target_fifo.append(target)
      q_star = self.target_fifo[len(self.target_fifo) - 1 - self.action_lag]
      q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
      d.ctrl[:] = np.clip(pc.kp * (q_star - q) - pc.kd * qd, -self.effort, self.effort)
      mujoco.mj_step(m, d)
      self.t += self.cfg.physics_dt
