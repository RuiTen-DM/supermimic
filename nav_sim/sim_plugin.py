"""Simulation-thread Studio plugin: Unitree Go2 real-time perceptive navigation & avoidance.

Builds a multi-zone 14m x 10m inspection facility in Python (MjSpec):
  - Zone 1 (x in [-1.8, +1.0]): Start/charging plaza;
  - Zone 2 (x in [+1.2, +4.3]): Coral cylindrical pillar forest & amber chicane blocks;
  - Zone 3 (x in [+4.5, +9.9]): Continuous ascending staircase -> elevated mezzanine platform
    (with obstacle pillars on the stairs/platform!) -> descending staircase + side bypass lanes;
  - Zone 4 (x in [+10.0, +11.8]): Far inspection dock & patrol loop waypoints.

Runs our trained Jetson-Orin-Nano-targeted ONNX policies (`Small 0.84M`, `Medium 3.50M`,
`Large 10.68M`) at 50 Hz (`dt = 0.005s`, `decimation = 4`) using CPU `onnxruntime` (< 0.6 ms/step)
with real-time 3-channel 6cm head-camera spatial perception (`[elev_rel, obs_prob, vis_mask]`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import warnings

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
import onnxruntime as ort
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter

WORKSPACE_DIR = Path(os.path.abspath(__file__)).parent
REPO_ROOT = WORKSPACE_DIR.parent
GO2_XML_PATH = REPO_ROOT / "src" / "supermimic" / "quad" / "assets" / "go2" / "go2.xml"
CKPT_ROOT = REPO_ROOT / "remote_logs" / "checkpoints" / "SuperMimic-Quad-Avoid-Go2"
SCENE_XML = str(WORKSPACE_DIR / "scene.xml")

ARENA_X_MIN, ARENA_X_MAX = -2.2, 12.2
ARENA_Y_MIN, ARENA_Y_MAX = -5.0, 5.0
MAP_RES = 0.04

# Autonomous multi-waypoint inspection patrol circuit: (name, x, y)
PATROL_WAYPOINTS: tuple[tuple[str, float, float], ...] = (
  ("1. Pillar Hall", 2.8, 0.4),
  ("2. Stair Mezzanine", 7.2, -0.3),
  ("3. Far Dock", 10.8, 0.0),
  ("4. North Bypass", 6.8, 3.4),
  ("5. Home Pad", 0.0, 0.0),
)


def _discover_onnx_checkpoints() -> dict[str, Path]:
  """Locate trained Small / Medium / Large ONNX checkpoints under remote_logs/checkpoints."""
  found: dict[str, Path] = {}
  if not CKPT_ROOT.exists():
    return found
  for d in sorted(CKPT_ROOT.iterdir()):
    meta_p = d / "deploy_meta.json"
    onnx_p = d / "policy_quad_deploy.onnx"
    if meta_p.exists() and onnx_p.exists():
      meta = json.loads(meta_p.read_text(encoding="utf-8"))
      sz = str(meta.get("model_size", "medium")).lower()
      found[sz] = d
  return found


def _make_grid_xy_offsets(
  size_xy: tuple[float, float], res: float, offset_xy: tuple[float, float]
) -> tuple[np.ndarray, tuple[int, int]]:
  sx, sy = size_xy
  xs = np.arange(-sx / 2.0, sx / 2.0 + res * 0.5, res, dtype=np.float32)
  ys = np.arange(-sy / 2.0, sy / 2.0 + res * 0.5, res, dtype=np.float32)
  gx, gy = np.meshgrid(xs, ys, indexing="xy")
  xy = np.stack([gx.ravel() + offset_xy[0], gy.ravel() + offset_xy[1]], axis=-1)
  return xy, (int(gx.shape[0]), int(gx.shape[1]))


class _LocalRayOcclusionLUT:
  """NumPy O(1) gather indices matching CameraRayOcclusionLUT from training."""

  def __init__(
    self,
    xy_offsets: np.ndarray,
    grid_shape: tuple[int, int],
    cam_lever: tuple[float, float, float] = (0.288, 0.010, 0.077),
    horiz_fov_deg: float = 104.0,
    num_samples: int = 6,
  ) -> None:
    h_y, w_x = grid_shape
    k_pts = h_y * w_x
    xs_2d = xy_offsets[:, 0].reshape(h_y, w_x)
    ys_2d = xy_offsets[:, 1].reshape(h_y, w_x)
    x0, y0 = float(xs_2d[0, 0]), float(ys_2d[0, 0])
    dx = float(xs_2d[0, 1] - xs_2d[0, 0]) if w_x > 1 else 0.06
    dy = float(ys_2d[1, 0] - ys_2d[0, 0]) if h_y > 1 else 0.06

    cx, cy, cz = cam_lever
    self.cam_z_rel = float(cz)
    rel_x = xy_offsets[:, 0] - cx
    rel_y = xy_offsets[:, 1] - cy
    self.dist_cam = np.maximum(np.hypot(rel_x, rel_y), 0.04).astype(np.float32)

    half_fov = math.radians(0.5 * horiz_fov_deg)
    bearing = np.arctan2(np.abs(rel_y), np.maximum(rel_x, 0.03))
    self.fov_mask = ((rel_x > -0.14) & (bearing <= half_fov)).astype(np.float32)

    fracs = np.linspace(0.20, 0.88, num_samples, dtype=np.float32)
    rx = cx + rel_x[:, None] * fracs[None, :]
    ry = cy + rel_y[:, None] * fracs[None, :]
    ix = np.rint((rx - x0) / max(dx, 1e-5)).astype(np.int64)
    iy = np.rint((ry - y0) / max(dy, 1e-5)).astype(np.int64)
    in_b = (ix >= 0) & (ix < w_x) & (iy >= 0) & (iy < h_y)
    flat = np.clip(iy, 0, h_y - 1) * w_x + np.clip(ix, 0, w_x - 1)
    self_idx = np.arange(k_pts, dtype=np.int64)[:, None]
    self.ray_prev_idx = flat
    self.has_prev_mask = in_b & (flat != self_idx) & (self.dist_cam[flat] < self.dist_cam[:, None] - 0.02)


class _OnnxPolicyBundle:
  """Loaded ONNX Runtime session + metadata for one model size."""

  def __init__(self, ckpt_dir: Path) -> None:
    self.ckpt_dir = ckpt_dir
    self.meta = json.loads((ckpt_dir / "deploy_meta.json").read_text(encoding="utf-8"))
    self.model_size = str(self.meta.get("model_size", "medium"))
    self.params_m = float(self.meta.get("actor_parameters_millions", 0.0))
    self.label = f"{self.model_size} ({self.params_m:.2f}M)"
    self.gru_hidden_dim = int(self.meta["gru_hidden_dim"])
    self.joint_names: list[str] = list(self.meta["joint_names"])
    self.default_joint_pos = np.asarray(self.meta["default_joint_pos"], dtype=np.float32)
    self.action_scale = np.asarray(self.meta["action_scale"], dtype=np.float32)
    self.action_offset = np.asarray(self.meta["action_offset"], dtype=np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    self.sess = ort.InferenceSession(
      str(ckpt_dir / "policy_quad_deploy.onnx"),
      sess_options=sess_opts,
      providers=["CPUExecutionProvider"],
    )


class SimPlugin(plugin.SimPlugin):
  """Builds the Unitree Go2 navigation facility and runs 50 Hz ONNX perceptive control."""

  # Scene parameters
  seed: int = 7
  step_height: float = 0.10
  num_pillars: int = 14
  num_blocks: int = 6

  # Navigation state
  model_key: str = "medium"
  control_mode: str = "waypoint"
  goal_x: float = 10.6
  goal_y: float = 0.0
  cruise_speed: float = 0.85
  wasd_fwd: float = 0.0
  wasd_turn: float = 0.0
  wasd_heading: float = 0.0
  estop: bool = False
  noisy_camera: bool = False
  patrol_idx: int = 0

  spec: mujoco.MjSpec | None = None
  reset_on_post_model: bool = True
  pending_respawn: tuple[float, float, float] | None = None

  # Runtime buffers initialized on PostModelEvent
  policies: dict[str, _OnnxPolicyBundle] | None = None
  active_policy: _OnnxPolicyBundle | None = None
  h_state: np.ndarray | None = None
  last_raw_action: np.ndarray | None = None
  current_ctrl: np.ndarray | None = None
  substep_counter: int = 0
  in_internal_forward: bool = False
  bound_model: mujoco.MjModel | None = None
  last_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
  fall_steps: int = 0
  placed_at_zero: bool = False
  last_infer_ms: float = 0.0

  # Indexed model handles
  base_body_id: int = 1
  free_qpos_adr: int = 0
  free_dof_adr: int = 0
  goal_mocap_id: int = -1
  gyro_adr: int = 0
  qpos_adrs: np.ndarray | None = None
  dof_adrs: np.ndarray | None = None
  act_ids: np.ndarray | None = None

  # Rasterized static arena maps
  hmap: np.ndarray | None = None
  obs_map: np.ndarray | None = None
  esdf_map: np.ndarray | None = None
  cam_offsets: np.ndarray | None = None
  cam_shape: tuple[int, int] = (20, 24)
  ray_lut: _LocalRayOcclusionLUT | None = None
  pillars_xyr: tuple[tuple[float, float, float], ...] = ()
  blocks_xy_lw_yaw: tuple[tuple[float, float, float, float, float], ...] = ()
  stairs_bounds: tuple[float, float, float, float, float] = (4.5, 6.3, 8.1, 9.9, 2.0)

  # Cached latest camera maps for HUD streaming
  latest_cam_elev: tuple[float, ...] = ()
  latest_cam_obs: tuple[float, ...] = ()
  latest_cam_vis: tuple[float, ...] = ()
  latest_cam_pts_w: tuple[float, ...] = ()

  def _ensure_policies_loaded(self) -> None:
    if self.policies is None:
      ckpts = _discover_onnx_checkpoints()
      self.policies = {k: _OnnxPolicyBundle(p) for k, p in ckpts.items()}
    if not self.policies:
      raise FileNotFoundError(f"No exported ONNX policies found under {CKPT_ROOT}")
    key = self.model_key if self.model_key in self.policies else next(iter(self.policies))
    if self.active_policy is None or self.active_policy.model_size != key:
      self.active_policy = self.policies[key]
      self.model_key = key
      self.h_state = np.zeros((1, self.active_policy.gru_hidden_dim), dtype=np.float32)

  def _configure_go2_spec(self, go2: mujoco.MjSpec) -> None:
    """Apply exact training PD actuators, armatures, and foot contact properties to Go2."""
    foot_names = {"FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision"}
    for g in go2.geoms:
      if "collision" in g.name:
        g.group = 3
        g.contype = 1
        g.conaffinity = 1
        g.solref = [0.01, 1.0]
        if g.name in foot_names:
          g.condim = 6
          g.priority = 1
          g.friction = [1.0, 0.005, 0.0005]
        else:
          g.condim = 1
          g.priority = 0

    for jnt in go2.joints:
      if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
        continue
      is_calf = "calf" in jnt.name
      kp = 40.0 if is_calf else 20.0
      kd = 2.0 if is_calf else 1.0
      effort = 45.0 if is_calf else 23.5
      jnt.armature = 0.02 if is_calf else 0.01

      act = go2.add_actuator(name=jnt.name, target=jnt.name)
      act.trntype = mujoco.mjtTrn.mjTRN_JOINT
      act.dyntype = mujoco.mjtDyn.mjDYN_NONE
      act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
      act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
      act.gainprm[0] = kp
      act.biasprm[1] = -kp
      act.biasprm[2] = -kd
      act.inheritrange = 0.0
      act.ctrllimited = False
      act.forcelimited = True
      act.forcerange = [-effort, effort]

  def build_spec(self) -> mujoco.MjSpec:
    """Build the 14m x 10m multi-zone navigation facility + Unitree Go2."""
    self._ensure_policies_loaded()
    rng = np.random.default_rng(self.seed)

    spec = mujoco.MjSpec()
    spec.modelname = "unitree_go2_perceptive_navigation"
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 20
    spec.option.ls_iterations = 30

    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]
    spec.visual.rgba.haze = [0.10, 0.16, 0.24, 1.0]
    spec.visual.global_.azimuth = 145
    spec.visual.global_.elevation = -24

    spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.18, 0.30, 0.46],
      rgb2=[0.04, 0.07, 0.12],
      width=512,
      height=3072,
    )
    spec.add_texture(
      name="floor_grid",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.24, 0.28, 0.34],
      rgb2=[0.20, 0.24, 0.30],
      markrgb=[0.36, 0.42, 0.50],
      width=256,
      height=256,
    )
    floor_mat = spec.add_material(
      name="floor_mat", texrepeat=[2, 2], texuniform=True, reflectance=0.08
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"

    world = spec.worldbody
    world.add_light(
      pos=[4.0, -3.0, 6.0],
      dir=[-0.2, 0.3, -1.0],
      diffuse=[0.75, 0.75, 0.72],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
      pos=[6.0, 4.0, 5.0],
      dir=[0.0, -0.3, -1.0],
      diffuse=[0.35, 0.40, 0.48],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )

    # Declare moving robot hub body FIRST for optimal sparse Cholesky ordering
    go2_spec = mujoco.MjSpec.from_file(str(GO2_XML_PATH))
    self._configure_go2_spec(go2_spec)
    mount_frame = world.add_frame(pos=[0.0, 0.0, 0.0])
    spec.attach(go2_spec, prefix="go2/", frame=mount_frame)

    # Static terrain & obstacles go into geom group 0 (contype=1, conaffinity=1)
    world.add_geom(
      name="arena_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0.0, 0.0, 0.05],
      material="floor_mat",
      group=0,
      contype=1,
      conaffinity=1,
      friction=[1.0, 0.005, 0.0005],
    )

    # Start pad visual decal (group 1, non-colliding)
    world.add_geom(
      name="start_pad_decal",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=[0.55, 0.003],
      pos=[0.0, 0.0, 0.002],
      rgba=[0.18, 0.65, 0.48, 0.55],
      group=1,
      contype=0,
      conaffinity=0,
      mass=0.0,
    )

    # Low perimeter curb walls around the 14m x 10m arena
    wall_rgba = [0.34, 0.38, 0.44, 1.0]
    cx_arena = 0.5 * (ARENA_X_MIN + ARENA_X_MAX)
    lx_half = 0.5 * (ARENA_X_MAX - ARENA_X_MIN)
    ly_half = 0.5 * (ARENA_Y_MAX - ARENA_Y_MIN)
    for w_idx, (wpos, wsize) in enumerate(
      (
        ([cx_arena, ARENA_Y_MAX, 0.35], [lx_half, 0.12, 0.35]),
        ([cx_arena, ARENA_Y_MIN, 0.35], [lx_half, 0.12, 0.35]),
        ([ARENA_X_MIN, 0.0, 0.35], [0.12, ly_half, 0.35]),
        ([ARENA_X_MAX, 0.0, 0.35], [0.12, ly_half, 0.35]),
      )
    ):
      world.add_geom(
        name=f"arena_wall_{w_idx}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=wsize,
        pos=wpos,
        rgba=wall_rgba,
        group=0,
        contype=1,
        conaffinity=1,
      )

    # Zone 3: Ascending stairs -> Mezzanine platform -> Descending stairs
    n_steps = 6
    step_run = 0.33
    step_h = float(np.clip(self.step_height, 0.04, 0.16))
    stair_half_y = 2.05
    x_up_start = 4.50
    x_plat_start = x_up_start + n_steps * step_run
    plat_len = 1.80
    x_plat_end = x_plat_start + plat_len
    x_dn_end = x_plat_end + n_steps * step_run
    top_z = n_steps * step_h
    self.stairs_bounds = (x_up_start, x_plat_start, x_plat_end, x_dn_end, stair_half_y)

    z_bury = 0.50  # Extend stair boxes 0.5m underground so foot spheres never catch a z=0 bottom face!
    for k in range(n_steps):
      h_k = (k + 1) * step_h
      half_z = 0.5 * (h_k + z_bury)
      center_z = 0.5 * (h_k - z_bury)
      t = k / max(1, n_steps - 1)
      rgba_step = [0.18 + 0.10 * t, 0.44 + 0.16 * t, 0.88 + 0.08 * t, 1.0]
      # Ascending step k
      world.add_geom(
        name=f"stair_up_{k}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * step_run, stair_half_y, half_z],
        pos=[x_up_start + (k + 0.5) * step_run, 0.0, center_z],
        rgba=rgba_step,
        group=0,
        contype=1,
        conaffinity=1,
      )
      # Descending step k
      world.add_geom(
        name=f"stair_dn_{k}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * step_run, stair_half_y, half_z],
        pos=[x_dn_end - (k + 0.5) * step_run, 0.0, center_z],
        rgba=rgba_step,
        group=0,
        contype=1,
        conaffinity=1,
      )

    # Elevated mezzanine platform
    world.add_geom(
      name="stair_mezzanine",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.5 * plat_len, stair_half_y, 0.5 * (top_z + z_bury)],
      pos=[0.5 * (x_plat_start + x_plat_end), 0.0, 0.5 * (top_z - z_bury)],
      rgba=[0.28, 0.62, 0.96, 1.0],
      group=0,
      contype=1,
      conaffinity=1,
    )

    # Side retaining guard walls along the elevated platform so stairs have crisp sides
    for side_idx, sy in enumerate((-stair_half_y - 0.10, stair_half_y + 0.10)):
      world.add_geom(
        name=f"stair_sidewall_{side_idx}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * plat_len + 0.35, 0.10, 0.5 * (top_z + 0.48)],
        pos=[0.5 * (x_plat_start + x_plat_end), sy, 0.5 * (top_z + 0.48)],
        rgba=[0.30, 0.36, 0.45, 1.0],
        group=0,
        contype=1,
        conaffinity=1,
      )

    # Place pillars across Zone 2 (pillar hall), on the staircase/platform, and side lanes
    pillars_list: list[tuple[float, float, float]] = []
    coral = [0.92, 0.36, 0.24, 1.0]

    # 2 signature pillars directly on the staircase / mezzanine platform
    if self.num_pillars >= 2:
      stair_pillars = [
        (x_up_start + 3.5 * step_run, 0.42, 4 * step_h, 0.15),
        (0.5 * (x_plat_start + x_plat_end) + 0.25, -0.48, top_z, 0.16),
      ]
      for idx, (px, py, bz, prad) in enumerate(stair_pillars):
        world.add_geom(
          name=f"stair_pillar_{idx}",
          type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          size=[prad, 0.38],
          pos=[px, py, bz + 0.38 - 0.3 * prad],
          rgba=coral,
          group=0,
          contype=1,
          conaffinity=1,
        )
        pillars_list.append((px, py, prad))

    # Remaining pillars in Zone 2 (x in [1.3, 4.1]) & outer corridors
    rem_pillars = max(0, self.num_pillars - len(pillars_list))
    for _ in range(rem_pillars * 40):
      if len(pillars_list) >= self.num_pillars:
        break
      if rng.uniform() < 0.72:
        px = float(rng.uniform(1.35, 4.10))
        py = float(rng.uniform(-3.80, 3.80))
      else:
        px = float(rng.uniform(4.80, 10.20))
        py = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.65, 4.15))
      if math.hypot(px, py) < 1.25:
        continue
      # Keep patrol docking points clear
      if any(math.hypot(px - wx, py - wy) < 0.75 for _, wx, wy in PATROL_WAYPOINTS):
        continue
      if all(math.hypot(px - qx, py - qy) >= 1.02 for qx, qy, _ in pillars_list):
        prad = float(rng.uniform(0.14, 0.21))
        p_idx = len(pillars_list)
        world.add_geom(
          name=f"pillar_{p_idx}",
          type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          size=[prad, 0.39],
          pos=[px, py, 0.39 - 0.3 * prad],
          rgba=coral,
          group=0,
          contype=1,
          conaffinity=1,
        )
        pillars_list.append((px, py, prad))

    # Amber chicane blocks in outer lanes & far plaza approach
    blocks_list: list[tuple[float, float, float, float, float]] = []
    amber = [0.88, 0.58, 0.18, 1.0]
    for _ in range(self.num_blocks * 40):
      if len(blocks_list) >= self.num_blocks:
        break
      bx = float(rng.uniform(1.6, 10.3))
      by = float(rng.uniform(-4.1, 4.1))
      # Do not overlap the staircase footprint
      if (x_up_start - 0.55 <= bx <= x_dn_end + 0.55) and (abs(by) <= stair_half_y + 0.55):
        continue
      if math.hypot(bx, by) < 1.35:
        continue
      if any(math.hypot(bx - wx, by - wy) < 0.85 for _, wx, wy in PATROL_WAYPOINTS):
        continue
      if any(math.hypot(bx - px, by - py) < 1.05 for px, py, _ in pillars_list):
        continue
      if any(math.hypot(bx - qx, by - qy) < 1.25 for qx, qy, _, _, _ in blocks_list):
        continue
      bl = float(rng.uniform(0.45, 0.82))
      bw = float(rng.uniform(0.22, 0.34))
      byaw = float(rng.uniform(-math.pi, math.pi))
      b_idx = len(blocks_list)
      world.add_geom(
        name=f"chicane_block_{b_idx}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * bl, 0.5 * bw, 0.34],
        pos=[bx, by, 0.34],
        quat=[math.cos(0.5 * byaw), 0.0, 0.0, math.sin(0.5 * byaw)],
        rgba=amber,
        group=0,
        contype=1,
        conaffinity=1,
      )
      blocks_list.append((bx, by, bl, bw, byaw))

    self.pillars_xyr = tuple(pillars_list)
    self.blocks_xy_lw_yaw = tuple(blocks_list)

    # Visual-only 3D Target Beacon Mocap Body (gold ring + vertical beacon sphere)
    goal_body = world.add_body(name="nav_goal_marker", pos=[self.goal_x, self.goal_y, 0.0], mocap=True)
    goal_body.add_geom(
      name="goal_pad_ring",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=[0.32, 0.008],
      pos=[0.0, 0.0, 0.01],
      rgba=[1.0, 0.80, 0.10, 0.55],
      group=1,
      contype=0,
      conaffinity=0,
      mass=0.0,
    )
    goal_body.add_geom(
      name="goal_beacon_orb",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[0.10],
      pos=[0.0, 0.0, 0.45],
      rgba=[1.0, 0.84, 0.12, 0.92],
      group=1,
      contype=0,
      conaffinity=0,
      mass=0.0,
    )
    goal_body.add_geom(
      name="goal_beacon_stem",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=[0.018, 0.22],
      pos=[0.0, 0.0, 0.23],
      rgba=[1.0, 0.84, 0.12, 0.70],
      group=1,
      contype=0,
      conaffinity=0,
      mass=0.0,
    )

    return spec

  def _rasterize_arena_maps(self, model: mujoco.MjModel) -> None:
    """Rasterize group-0 arena heightmap, non-climbable obstacle map, and 2D ESDF."""
    self.in_internal_forward = True
    try:
      ray_data = mujoco.MjData(model)
      mujoco.mj_forward(model, ray_data)
    finally:
      self.in_internal_forward = False

    xs = np.arange(ARENA_X_MIN, ARENA_X_MAX + 0.5 * MAP_RES, MAP_RES, dtype=np.float64)
    ys = np.arange(ARENA_Y_MIN, ARENA_Y_MAX + 0.5 * MAP_RES, MAP_RES, dtype=np.float64)
    w_x, h_y = len(xs), len(ys)
    heights = np.zeros((h_y, w_x), dtype=np.float32)

    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    pnt = np.array([0.0, 0.0, 10.0], dtype=np.float64)
    vec_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gid_out = np.zeros(1, dtype=np.int32)
    for iy in range(h_y):
      pnt[1] = ys[iy]
      for ix in range(w_x):
        pnt[0] = xs[ix]
        d = mujoco.mj_ray(model, ray_data, pnt, vec_down, geomgroup, 1, -1, gid_out)
        heights[iy, ix] = float(10.0 - d) if d >= 0.0 else 0.0

    r_wall = max(1, int(round(0.08 / MAP_RES)))
    r_solid = max(2, int(round(0.48 / MAP_RES)))
    z_min_near = -maximum_filter(-heights, size=2 * r_wall + 1, mode="nearest")
    z_min_wide = -maximum_filter(-heights, size=2 * r_solid + 1, mode="nearest")
    max_climb = 0.17
    obs_mask = ((heights - z_min_near) > (max_climb + 0.06)) | (
      (heights - z_min_wide) > (2.0 * max_climb + 0.09)
    )
    obs_smooth = uniform_filter(obs_mask.astype(np.float32), size=3, mode="nearest")

    if obs_mask.any():
      d_out = (distance_transform_edt(~obs_mask) * MAP_RES).astype(np.float32)
      d_in = (distance_transform_edt(obs_mask) * MAP_RES).astype(np.float32)
      esdf = np.clip(d_out - np.maximum(0.0, d_in - 0.5 * MAP_RES), -2.0, 5.0)
    else:
      esdf = np.full_like(heights, 5.0)

    self.hmap = heights
    self.obs_map = obs_smooth
    self.esdf_map = esdf

  def _sample_map_bilinear(self, grid_2d: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear lookup on [H_y, W_x] arena grid at world xy (..., 2)."""
    h_y, w_x = grid_2d.shape
    fx = np.clip((xy[..., 0] - ARENA_X_MIN) / MAP_RES, 0.0, w_x - 1.001)
    fy = np.clip((xy[..., 1] - ARENA_Y_MIN) / MAP_RES, 0.0, h_y - 1.001)
    ix0 = fx.astype(np.int32)
    iy0 = fy.astype(np.int32)
    ix1 = np.minimum(ix0 + 1, w_x - 1)
    iy1 = np.minimum(iy0 + 1, h_y - 1)
    wx = fx - ix0
    wy = fy - iy0
    v00 = grid_2d[iy0, ix0]
    v01 = grid_2d[iy0, ix1]
    v10 = grid_2d[iy1, ix0]
    v11 = grid_2d[iy1, ix1]
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)

  def _query_head_camera_3ch(
    self, root_pos: np.ndarray, yaw: float
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3-channel [3, 20, 24] spatial perception tensor + 3D world hit points."""
    assert self.hmap is not None and self.obs_map is not None
    assert self.cam_offsets is not None and self.ray_lut is not None
    lut = self.ray_lut
    c, s = math.cos(yaw), math.sin(yaw)
    lx = self.cam_offsets[:, 0]
    ly = self.cam_offsets[:, 1]
    wx = root_pos[0] + c * lx - s * ly
    wy = root_pos[1] + s * lx + c * ly
    pts_w = np.stack([wx, wy], axis=-1)

    hit_z = self._sample_map_bilinear(self.hmap, pts_w)
    obs_p = self._sample_map_bilinear(self.obs_map, pts_w)
    dz = hit_z - float(root_pos[2])

    slope = (dz - lut.cam_z_rel) / lut.dist_cam
    gathered = slope[lut.ray_prev_idx]
    prev_slopes = np.where(lut.has_prev_mask, gathered, -1e4)
    max_prev = prev_slopes.max(axis=-1)
    logit = np.clip((slope - (max_prev - 0.04)) / 0.025, -30.0, 30.0)
    los_vis = (1.0 / (1.0 + np.exp(-logit))) * lut.fov_mask
    hard_vis = (los_vis > 0.45).astype(np.float32)

    vis_dz = los_vis * dz + (1.0 - los_vis) * (-0.31)
    vis_obs = np.clip(los_vis * obs_p, 0.0, 1.0)

    if self.noisy_camera:
      rng = np.random.default_rng()
      vis_dz = vis_dz + rng.uniform(-0.02, 0.02, size=vis_dz.shape).astype(np.float32) * hard_vis
      vis_obs = np.clip(
        vis_obs + rng.uniform(-0.03, 0.03, size=vis_obs.shape).astype(np.float32) * hard_vis,
        0.0,
        1.0,
      )

    elev_norm = np.clip(vis_dz / 1.5, -1.0, 1.0).astype(np.float32)
    cam_flat = np.stack([elev_norm, vis_obs.astype(np.float32), hard_vis], axis=0).reshape(1, -1)
    pts_3d = np.stack([wx, wy, hit_z], axis=-1).astype(np.float32)
    return cam_flat, elev_norm, vis_obs.astype(np.float32), hard_vis, pts_3d

  def _place_robot_cleanly(
    self, model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, yaw_deg: float
  ) -> None:
    assert self.active_policy is not None and self.qpos_adrs is not None and self.act_ids is not None
    mujoco.mj_resetData(model, data)
    surf_z = float(self._sample_map_bilinear(self.hmap, np.array([x, y]))) if self.hmap is not None else 0.0
    yaw = math.radians(yaw_deg)
    qp = self.free_qpos_adr
    data.qpos[qp : qp + 3] = [x, y, surf_z + 0.33]
    data.qpos[qp + 3 : qp + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    data.qpos[self.qpos_adrs] = self.active_policy.default_joint_pos
    data.qvel[:] = 0.0
    self.current_ctrl = self.active_policy.default_joint_pos.copy()
    data.ctrl[self.act_ids] = self.current_ctrl
    self.last_raw_action = np.zeros(12, dtype=np.float32)
    self.h_state = np.zeros((1, self.active_policy.gru_hidden_dim), dtype=np.float32)
    self.substep_counter = 0
    self.fall_steps = 0
    self.wasd_heading = yaw
    self.in_internal_forward = True
    try:
      mujoco.mj_forward(model, data)
    finally:
      self.in_internal_forward = False

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    mujoco.set_mjcb_control(None)
    self.bound_model = None
    self.spec = self.build_spec()
    self.handle.set_model(self.spec, watch=[str(GO2_XML_PATH)])
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model, data = event.model, event.data
    self._ensure_policies_loaded()
    assert self.active_policy is not None

    self.base_body_id = model.body("go2/base_link").id
    free_jid = model.joint("go2/floating_base_joint").id
    self.free_qpos_adr = int(model.jnt_qposadr[free_jid])
    self.free_dof_adr = int(model.jnt_dofadr[free_jid])
    goal_bid = model.body("nav_goal_marker").id
    self.goal_mocap_id = int(model.body_mocapid[goal_bid])
    self.gyro_adr = int(model.sensor("go2/imu_ang_vel").adr[0])

    q_adrs, d_adrs, a_ids = [], [], []
    for jn in self.active_policy.joint_names:
      pjn = f"go2/{jn}"
      jid = model.joint(pjn).id
      q_adrs.append(int(model.jnt_qposadr[jid]))
      d_adrs.append(int(model.jnt_dofadr[jid]))
      a_ids.append(int(model.actuator(pjn).id))
    self.qpos_adrs = np.asarray(q_adrs, dtype=np.int64)
    self.dof_adrs = np.asarray(d_adrs, dtype=np.int64)
    self.act_ids = np.asarray(a_ids, dtype=np.int64)

    self.cam_offsets, self.cam_shape = _make_grid_xy_offsets((1.38, 1.14), 0.06, (0.84, 0.0))
    self.ray_lut = _LocalRayOcclusionLUT(self.cam_offsets, self.cam_shape, (0.288, 0.010, 0.077))
    self._rasterize_arena_maps(model)
    self.placed_at_zero = False

    self.bound_model = model
    if self.reset_on_post_model:
      self.reset_on_post_model = False
      self._place_robot_cleanly(model, data, 0.0, 0.0, 0.0)
      self.placed_at_zero = True
    else:
      self.current_ctrl = self.active_policy.default_joint_pos.copy()
      self.last_raw_action = np.zeros(12, dtype=np.float32)
      self.h_state = np.zeros((1, self.active_policy.gru_hidden_dim), dtype=np.float32)
      self.substep_counter = 0
    mujoco.set_mjcb_control(self._control_callback)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      mujoco.set_mjcb_control(None)
      self._ensure_policies_loaded()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfigSnapshot) -> None:
    if (
      snapshot.seed != self.seed
      or abs(snapshot.step_height - self.step_height) > 1e-4
      or snapshot.num_pillars != self.num_pillars
      or snapshot.num_blocks != self.num_blocks
    ):
      mujoco.set_mjcb_control(None)
      self.bound_model = None
      self.seed = snapshot.seed
      self.step_height = snapshot.step_height
      self.num_pillars = snapshot.num_pillars
      self.num_blocks = snapshot.num_blocks
      self.reset_on_post_model = True
      self.handle.reload()

  @messages.handler
  def on_nav_control(self, snapshot: user_messages.NavControlSnapshot) -> None:
    self.control_mode = snapshot.control_mode
    self.cruise_speed = float(np.clip(snapshot.cruise_speed, 0.0, 1.25))
    self.estop = snapshot.estop
    self.noisy_camera = snapshot.noisy_camera
    self.wasd_fwd = snapshot.wasd_fwd
    self.wasd_turn = snapshot.wasd_turn
    if snapshot.control_mode == "waypoint":
      self.goal_x = float(np.clip(snapshot.goal_x, ARENA_X_MIN + 0.4, ARENA_X_MAX - 0.4))
      self.goal_y = float(np.clip(snapshot.goal_y, ARENA_Y_MIN + 0.4, ARENA_Y_MAX - 0.4))
    if self.policies is not None and snapshot.model_key not in self.policies:
      for k, p in _discover_onnx_checkpoints().items():
        if k not in self.policies:
          self.policies[k] = _OnnxPolicyBundle(p)
    if self.policies and snapshot.model_key in self.policies and snapshot.model_key != self.model_key:
      self.model_key = snapshot.model_key
      self.active_policy = self.policies[self.model_key]
      self.h_state = np.zeros((1, self.active_policy.gru_hidden_dim), dtype=np.float32)

  @messages.handler
  def on_respawn(self, event: user_messages.RespawnEvent) -> None:
    self.pending_respawn = (event.x, event.y, event.yaw_deg)

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, "w", encoding="utf-8") as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  def _control_callback(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Exact 50.000 Hz policy callback invoked inside every C++ mj_step (every 4 x 0.005s substeps)."""
    if (
      self.in_internal_forward
      or model is not self.bound_model
      or self.active_policy is None
      or self.qpos_adrs is None
      or self.act_ids is None
    ):
      return
    try:
      self._step_policy_50hz(data)
    except Exception:
      return

  def _step_policy_50hz(self, data: mujoco.MjData) -> None:
    assert self.active_policy is not None and self.qpos_adrs is not None and self.act_ids is not None

    if self.substep_counter % 4 == 0:
      root_pos = data.xpos[self.base_body_id]
      rot_mat = data.xmat[self.base_body_id].reshape(3, 3)
      yaw = math.atan2(float(rot_mat[1, 0]), float(rot_mat[0, 0]))

      proj_grav = (-rot_mat[2, :]).astype(np.float32)
      ang_vel_b = data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)
      qj_rel = (data.qpos[self.qpos_adrs] - self.active_policy.default_joint_pos).astype(np.float32)
      vj = data.qvel[self.dof_adrs].astype(np.float32)
      assert self.last_raw_action is not None and self.h_state is not None
      proprio = np.concatenate(
        [proj_grav, ang_vel_b, qj_rel, vj, self.last_raw_action], axis=0
      ).reshape(1, 42)

      c_y, s_y = math.cos(yaw), math.sin(yaw)
      if self.control_mode == "wasd":
        # Direct target-free WASD walking: (wasd_fwd, wasd_turn) = desired world-XY unit vector
        dir_wx, dir_wy = self.wasd_fwd, self.wasd_turn
        mag = math.hypot(dir_wx, dir_wy)
        if self.estop or mag <= 0.05 or self.cruise_speed <= 0.03:
          cmd = np.zeros((1, 3), dtype=np.float32)
        else:
          ux_w, uy_w = dir_wx / mag, dir_wy / mag
          ux_b = c_y * ux_w + s_y * uy_w
          uy_b = -s_y * ux_w + c_y * uy_w
          cmd = np.array([[ux_b, uy_b, self.cruise_speed]], dtype=np.float32)
      else:
        dx_w = self.goal_x - float(root_pos[0])
        dy_w = self.goal_y - float(root_pos[1])
        dist_g = math.hypot(dx_w, dy_w) + 1e-6
        dx_b = c_y * dx_w + s_y * dy_w
        dy_b = -s_y * dx_w + c_y * dy_w
        arr_scale = min(max(dist_g / 0.40, 0.0), 1.0)
        eff_speed = (
          0.0
          if (self.estop or self.cruise_speed <= 0.03)
          else (self.cruise_speed * arr_scale)
        )
        if eff_speed <= 0.02:
          cmd = np.zeros((1, 3), dtype=np.float32)
        else:
          cmd = np.array(
            [[arr_scale * dx_b / dist_g, arr_scale * dy_b / dist_g, eff_speed]], dtype=np.float32
          )
      self.last_cmd = (float(cmd[0, 0]), float(cmd[0, 1]), float(cmd[0, 2]))

      cam_flat, elev_n, obs_n, vis_n, pts_3d = self._query_head_camera_3ch(root_pos, yaw)
      self.latest_cam_elev = tuple(float(v) for v in elev_n)
      self.latest_cam_obs = tuple(float(v) for v in obs_n)
      self.latest_cam_vis = tuple(float(v) for v in vis_n)
      pts_sub = pts_3d.reshape(20, 24, 3)[::2, ::2].reshape(-1)
      self.latest_cam_pts_w = tuple(float(v) for v in pts_sub)

      t0 = time.perf_counter()
      ort_act, ort_h = self.active_policy.sess.run(
        ["actions", "h_out"],
        {
          "proprio": proprio,
          "cmd": cmd,
          "cam_scan": cam_flat,
          "h_in": self.h_state,
        },
      )
      self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
      self.last_raw_action = ort_act[0].astype(np.float32).copy()
      self.h_state = ort_h.astype(np.float32).copy()
      self.current_ctrl = (
        self.last_raw_action * self.active_policy.action_scale + self.active_policy.action_offset
      )

    if self.current_ctrl is not None:
      data.ctrl[self.act_ids] = self.current_ctrl
    self.substep_counter += 1

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    model, data = event.model, event.data
    if self.active_policy is None:
      self._ensure_policies_loaded()
    if self.active_policy is None or self.qpos_adrs is None or self.act_ids is None:
      return
    self.bound_model = model
    mujoco.set_mjcb_control(self._control_callback)

    if self.pending_respawn is not None:
      rx, ry, ryaw = self.pending_respawn
      self.pending_respawn = None
      self._place_robot_cleanly(model, data, rx, ry, ryaw)
      self.placed_at_zero = data.time < 1e-6

    # Always initialize crouched stance on frame 0 or after Studio built-in Reset button
    if data.time < 1e-6:
      if not self.placed_at_zero:
        self._place_robot_cleanly(model, data, 0.0, 0.0, 0.0)
        self.placed_at_zero = True
    else:
      self.placed_at_zero = False

    root_pos = data.xpos[self.base_body_id].copy()
    rot_mat = data.xmat[self.base_body_id].reshape(3, 3).copy()
    yaw = math.atan2(float(rot_mat[1, 0]), float(rot_mat[0, 0]))
    # Auto-righting recovery if external wrench or extreme cliff tips Go2 past 75 deg for > 0.8s
    if float(rot_mat[2, 2]) < 0.25:
      self.fall_steps += 1
      if self.fall_steps >= 40:
        rx = float(np.clip(root_pos[0], ARENA_X_MIN + 0.5, ARENA_X_MAX - 0.5))
        ry = float(np.clip(root_pos[1], ARENA_Y_MIN + 0.5, ARENA_Y_MAX - 0.5))
        self._place_robot_cleanly(model, data, rx, ry, math.degrees(yaw))
        root_pos = data.xpos[self.base_body_id].copy()
        rot_mat = data.xmat[self.base_body_id].reshape(3, 3).copy()
    else:
      self.fall_steps = 0

    # Update active target waypoint according to navigation mode (once per viewer sync ~0.02s)
    if self.control_mode == "patrol":
      _, wx, wy = PATROL_WAYPOINTS[self.patrol_idx % len(PATROL_WAYPOINTS)]
      self.goal_x, self.goal_y = wx, wy
      if math.hypot(wx - float(root_pos[0]), wy - float(root_pos[1])) < 0.48:
        self.patrol_idx = (self.patrol_idx + 1) % len(PATROL_WAYPOINTS)
        _, self.goal_x, self.goal_y = PATROL_WAYPOINTS[self.patrol_idx]

    if self.goal_mocap_id >= 0:
      if self.control_mode == "wasd":
        # Hide the 3D gold waypoint beacon completely during direct WASD driving
        data.mocap_pos[self.goal_mocap_id] = [0.0, 0.0, -5.0]
      else:
        goal_surf_z = (
          float(self._sample_map_bilinear(self.hmap, np.array([self.goal_x, self.goal_y])))
          if self.hmap is not None
          else 0.0
        )
        data.mocap_pos[self.goal_mocap_id] = [self.goal_x, self.goal_y, goal_surf_z]

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    model, data = event.model, event.data
    if self.active_policy is None:
      return
    del model
    root_pos = data.xpos[self.base_body_id]
    rot_mat = data.xmat[self.base_body_id].reshape(3, 3)
    yaw = math.atan2(float(rot_mat[1, 0]), float(rot_mat[0, 0]))
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    dist_g = math.hypot(self.goal_x - float(root_pos[0]), self.goal_y - float(root_pos[1]))
    goal_surf_z = (
      float(self._sample_map_bilinear(self.hmap, np.array([self.goal_x, self.goal_y])))
      if self.hmap is not None
      else 0.0
    )
    vel_w = data.qvel[self.free_dof_adr : self.free_dof_adr + 3]
    vel_b = rot_mat.T @ vel_w
    min_esdf = 5.0
    if self.esdf_map is not None:
      spheres_xyr = ((0.29, 0.0, 0.14), (0.0, 0.0, 0.16), (-0.24, 0.0, 0.14))
      s_pts = np.array(
        [[root_pos[0] + c_y * ox - s_y * oy, root_pos[1] + s_y * ox + c_y * oy] for ox, oy, _ in spheres_xyr]
      )
      s_d = self._sample_map_bilinear(self.esdf_map, s_pts) - np.array([0.14, 0.16, 0.14])
      min_esdf = float(s_d.min())

    wp_name = (
      PATROL_WAYPOINTS[self.patrol_idx % len(PATROL_WAYPOINTS)][0]
      if self.control_mode == "patrol"
      else ""
    )
    self.handle.send_to_viewer(
      user_messages.NavTelemetrySnapshot(
        sim_time=float(data.time),
        robot_x=float(root_pos[0]),
        robot_y=float(root_pos[1]),
        robot_z=float(root_pos[2]),
        robot_yaw=yaw,
        goal_x=self.goal_x,
        goal_y=self.goal_y,
        goal_z=goal_surf_z,
        goal_dist=float(dist_g),
        cmd_ux_b=self.last_cmd[0],
        cmd_uy_b=self.last_cmd[1],
        cmd_speed=self.last_cmd[2],
        vel_x_b=float(vel_b[0]),
        vel_y_b=float(vel_b[1]),
        speed_xy=float(math.hypot(vel_w[0], vel_w[1])),
        min_esdf_clear=min_esdf,
        onnx_infer_ms=self.last_infer_ms,
        active_model_label=self.active_policy.label,
        patrol_wp_idx=self.patrol_idx,
        patrol_wp_name=wp_name,
        step_height=self.step_height,
        pillars_xyr=self.pillars_xyr,
        blocks_xy_lw_yaw=self.blocks_xy_lw_yaw,
        stairs_bounds=self.stairs_bounds,
        cam_elev_flat=self.latest_cam_elev,
        cam_obs_flat=self.latest_cam_obs,
        cam_vis_flat=self.latest_cam_vis,
        cam_pts_w_flat=self.latest_cam_pts_w,
      )
    )
