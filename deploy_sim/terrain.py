"""Test terrains for the deployment simulator, written independently of mjlab's generator.

Every course is centred on the robot's start and looks the same in every direction, so
random speed and turn commands always meet the terrain:
  flat     a plane
  rough    random bumps, uniform in [0, height], on a 10 cm grid
  slope    a square pyramid; "up" starts in a pit and climbs outward,
           "down" starts on the summit and descends outward
  stairs   the same pyramid made of steps (tread 30 cm)
d is the distance from the centre along the larger of x and y (square rings).
"""

from dataclasses import dataclass

import mujoco
import numpy as np

SIZE_M = 30.0  # square course side
START_FLAT_M = 1.0  # flat area around the start (half width)
RAMP_M = 8.0  # horizontal length of the slope or stair section
TREAD_M = 0.30


@dataclass
class TerrainCfg:
  kind: str = "flat"  # flat | rough | slope | stairs
  direction: str = "up"  # slope and stairs: up | down
  height: float = 0.0  # rough: max bump (m); stairs: step height (m)
  slope_deg: float = 0.0  # slope only
  seed: int = 0

  def label(self) -> str:
    if self.kind == "flat":
      return "flat"
    if self.kind == "rough":
      return f"rough {self.height * 100:.0f} cm"
    if self.kind == "slope":
      return f"slope {self.direction} {self.slope_deg:.0f} deg"
    return f"stairs {self.direction} {self.height * 100:.0f} cm"


def _heights(cfg: TerrainCfg) -> tuple[np.ndarray, float]:
  """Height grid (rows = y, cols = x) and the cell size in metres."""
  res = 0.025 if cfg.kind == "stairs" else 0.1
  n = int(round(SIZE_M / res)) + 1
  xs = np.linspace(-SIZE_M / 2, SIZE_M / 2, n)
  if cfg.kind == "rough":
    rng = np.random.default_rng(cfg.seed)
    z = rng.uniform(0.0, cfg.height, size=(n, n))
    z[np.ix_(np.abs(xs) < 0.5, np.abs(xs) < 0.5)] = 0.0  # level start square
    return z, res
  d = np.maximum(np.abs(xs)[None, :], np.abs(xs)[:, None])
  run = np.clip(d - START_FLAT_M, 0.0, RAMP_M)
  if cfg.kind == "slope":
    z = np.tan(np.radians(cfg.slope_deg)) * run
  elif cfg.kind == "stairs":
    z = cfg.height * np.floor(run / TREAD_M)
  else:
    raise ValueError(cfg.kind)
  if cfg.direction == "down":
    z = z.max() - z
  return z, res


def _add_visuals(spec: mujoco.MjSpec) -> None:
  """Checker ground (0.5 m squares) and a sky, so videos show motion. No effect on physics."""
  spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                   builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.6, 0.75, 0.9],
                   rgb2=[0.95, 0.95, 0.95], width=256, height=256)
  spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                   builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.55, 0.57, 0.6],
                   rgb2=[0.42, 0.44, 0.47], width=256, height=256)
  mat = spec.add_material(name="grid", texuniform=True, texrepeat=[2, 2], reflectance=0.05)
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"


def add_terrain(spec: mujoco.MjSpec, cfg: TerrainCfg) -> float:
  """Add the course to the world. Returns the ground height at the start."""
  body = spec.worldbody
  _add_visuals(spec)
  if cfg.kind == "flat":
    body.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[SIZE_M, SIZE_M, 0.1],
                  material="grid")
    return 0.0
  z, _ = _heights(cfg)
  zmax = max(float(z.max()), 1e-3)
  n = z.shape[0]
  hf = spec.add_hfield(
    name="terrain", size=[SIZE_M / 2, SIZE_M / 2, zmax, 0.5], nrow=n, ncol=n
  )
  hf.userdata = (z / zmax).astype(np.float32).ravel().tolist()
  body.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain",
                material="grid")
  # A plane under the course so a robot that walks off the edge lands somewhere.
  body.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[60, 60, 0.1], pos=[0, 0, -0.01],
                material="grid")
  c = n // 2
  return float(z[c, c])
