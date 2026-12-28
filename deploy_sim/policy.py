"""Run an exported walking policy (ONNX) the way the robot would.

The ONNX file carries its own deployment config as metadata, written at export time:
joint order, default pose, PD gains, action scale, and the actor's observation terms
with their history lengths. Nothing here imports training code.

Observation layout (one policy step):
  for each term, in the order of `observation_names`:
    history_length > 0:  the last H frames of that term, oldest first
    history_length == 0: the current frame only
The ONNX graph includes the observation normalizer, so raw values go in.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TERM_SIZES = {"base_ang_vel": 3, "projected_gravity": 3, "command": 3}  # rest: per joint


def _floats(s: str) -> np.ndarray:
  return np.array([float(x) for x in s.split(",")], dtype=np.float64)


@dataclass
class PolicyConfig:
  joint_names: list[str]
  default_joint_pos: np.ndarray
  kp: np.ndarray
  kd: np.ndarray
  action_scale: np.ndarray
  obs_names: list[str]
  obs_history: list[int]
  obs_size: int

  @classmethod
  def from_onnx(cls, path: Path) -> "PolicyConfig":
    meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
    model = onnx.load(str(path))
    obs_size = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    return cls(
      joint_names=meta["joint_names"].split(","),
      default_joint_pos=_floats(meta["default_joint_pos"]),
      kp=_floats(meta["joint_stiffness"]),
      kd=_floats(meta["joint_damping"]),
      action_scale=_floats(meta["action_scale"]),
      obs_names=meta["observation_names"].split(","),
      obs_history=[int(float(x)) for x in meta["observation_terms_history_length"].split(",")],
      obs_size=obs_size,
    )


class OnnxPolicy:
  def __init__(self, path: Path):
    self.cfg = PolicyConfig.from_onnx(path)
    self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    self.input_name = self.session.get_inputs()[0].name
    self.num_joints = len(self.cfg.joint_names)
    self._history: dict[str, list[np.ndarray]] = {}
    expected = sum(
      self._term_size(n) * max(h, 1) for n, h in zip(self.cfg.obs_names, self.cfg.obs_history)
    )
    assert expected == self.cfg.obs_size, f"obs layout {expected} != ONNX input {self.cfg.obs_size}"

  def _term_size(self, name: str) -> int:
    return TERM_SIZES.get(name, self.num_joints)

  def reset(self) -> None:
    self._history = {}

  def build_obs(self, terms: dict[str, np.ndarray]) -> np.ndarray:
    """Stack the current frame of each term into the policy input, keeping history."""
    parts = []
    for name, h in zip(self.cfg.obs_names, self.cfg.obs_history):
      x = np.asarray(terms[name], dtype=np.float32)
      assert x.shape == (self._term_size(name),), f"{name}: shape {x.shape}"
      if h == 0:
        parts.append(x)
        continue
      buf = self._history.get(name)
      if buf is None:
        buf = [x] * h  # first frame after reset fills the whole history
      else:
        buf = buf[1:] + [x]
      self._history[name] = buf
      parts.extend(buf)
    return np.concatenate(parts)

  def act(self, obs: np.ndarray) -> np.ndarray:
    out = self.session.run(None, {self.input_name: obs[None].astype(np.float32)})[0]
    return out[0].astype(np.float64)

  def joint_targets(self, action: np.ndarray) -> np.ndarray:
    return self.cfg.default_joint_pos + self.cfg.action_scale * action
