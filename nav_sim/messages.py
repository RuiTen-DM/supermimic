"""Shared Studio messages for interactive Unitree Go2 perceptive navigation & obstacle avoidance."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfigSnapshot(messages.Snapshot):
  """UI -> sim: parametric navigation arena configuration (hot-rebuilds MjSpec)."""

  seed: int = 7
  step_height: float = 0.12
  num_pillars: int = 14
  num_blocks: int = 6


@dataclasses.dataclass(frozen=True)
class NavControlSnapshot(messages.Snapshot):
  """UI -> sim: real-time navigation command, active ONNX model size, and sensor settings."""

  model_key: str = "medium"  # "small" | "medium" | "large"
  control_mode: str = "waypoint"  # "waypoint" | "wasd" | "patrol"
  goal_x: float = 8.8
  goal_y: float = 0.0
  cruise_speed: float = 0.85
  wasd_fwd: float = 0.0  # -1.0 .. +1.0
  wasd_turn: float = 0.0  # -1.0 (right) .. +1.0 (left)
  estop: bool = False
  noisy_camera: bool = False


@dataclasses.dataclass(frozen=True)
class RespawnEvent(messages.Event):
  """UI -> sim: teleport & reset Go2 cleanly at (x, y, yaw_deg) on the local surface."""

  x: float = 0.0
  y: float = 0.0
  yaw_deg: float = 0.0


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: bake current procedural MjSpec arena + Go2 into scene.xml."""


@dataclasses.dataclass(frozen=True)
class NavTelemetrySnapshot(messages.Snapshot):
  """sim -> UI: latest-wins 50 Hz navigation telemetry, map obstacles, and 3-channel camera HUD."""

  sim_time: float = 0.0
  robot_x: float = 0.0
  robot_y: float = 0.0
  robot_z: float = 0.32
  robot_yaw: float = 0.0
  goal_x: float = 8.8
  goal_y: float = 0.0
  goal_z: float = 0.0
  goal_dist: float = 8.8
  cmd_ux_b: float = 1.0
  cmd_uy_b: float = 0.0
  cmd_speed: float = 0.85
  vel_x_b: float = 0.0
  vel_y_b: float = 0.0
  speed_xy: float = 0.0
  min_esdf_clear: float = 5.0
  onnx_infer_ms: float = 0.0
  active_model_label: str = "medium (3.50M)"
  patrol_wp_idx: int = 0
  patrol_wp_name: str = ""
  step_height: float = 0.12
  pillars_xyr: tuple[tuple[float, float, float], ...] = ()
  blocks_xy_lw_yaw: tuple[tuple[float, float, float, float, float], ...] = ()
  stairs_bounds: tuple[float, float, float, float, float] = (4.5, 6.3, 8.1, 9.9, 2.0)
  cam_elev_flat: tuple[float, ...] = ()
  cam_obs_flat: tuple[float, ...] = ()
  cam_vis_flat: tuple[float, ...] = ()
  cam_pts_w_flat: tuple[float, ...] = ()
