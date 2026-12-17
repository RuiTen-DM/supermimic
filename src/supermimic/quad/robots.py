"""Unitree quadruped robot specifications (Go2, Go1, B2) for SuperMimic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots import GO1_ACTION_SCALE, get_go1_robot_cfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

QuadRobotName = Literal["go2", "go1", "b2"]

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
GO2_XML = _ASSETS_DIR / "go2" / "go2.xml"
B2_XML = _ASSETS_DIR / "b2" / "b2.xml"


@dataclass(frozen=True)
class QuadRobotSpec:
  """Unified metadata for a 12-DoF Unitree quadruped embodiment."""

  name: QuadRobotName
  base_body_name: str
  nominal_base_height: float
  min_base_height: float
  foot_radius: float
  target_swing_clearance_flat: float
  target_swing_clearance_stairs: float
  max_stair_step_height: float
  action_scale: float | dict[str, float]
  # Calibrated front head-camera mounting lever arm [x, y, z] in base frame (meters)
  head_cam_lever_m: tuple[float, float, float]
  # Legacy 1D forward camera ground elevation patch (yaw-aligned): (size_x, size_y), offset_x, res
  cam_grid_size: tuple[float, float]
  cam_grid_offset: tuple[float, float]
  cam_grid_resolution: float
  # High-resolution 3-channel 2.5D spatial perception grid [elev_rel, obs_prob, vis_mask]
  spatial_cam_grid_size: tuple[float, float] = (1.38, 1.14)  # 24 x 20 @ 6 cm
  spatial_cam_grid_offset: tuple[float, float] = (0.84, 0.0)
  spatial_cam_grid_resolution: float = 0.06
  # Privileged surrounding terrain + ESDF grid for World Model & Critic
  wm_grid_size: tuple[float, float] = (1.6, 1.0)
  wm_grid_resolution: float = 0.1
  spatial_wm_grid_size: tuple[float, float] = (1.52, 1.20)  # 20 x 16 @ 8 cm
  spatial_wm_grid_resolution: float = 0.08
  # Body collision bounding spheres in body XY plane: ((x_b, y_b, radius), ...)
  body_collision_spheres_xyr: tuple[tuple[float, float, float], ...] = (
    (0.29, 0.0, 0.14),
    (0.00, 0.0, 0.16),
    (-0.24, 0.0, 0.14),
  )
  foot_site_names: tuple[str, str, str, str] = ("FL", "FR", "RL", "RR")
  calf_body_names: tuple[str, str, str, str] = (
    "FL_calf",
    "FR_calf",
    "RL_calf",
    "RR_calf",
  )


_FOOT_REGEX = "^[FR][LR]_foot_collision$"
_COLLISION_REGEX = r".*_collision\d*"

_QUAD_FULL_COLLISION = CollisionCfg(
  geom_names_expr=(_COLLISION_REGEX,),
  contype=1,
  conaffinity=1,
  solref=(0.01, 1.0),
  condim={_FOOT_REGEX: 6, _COLLISION_REGEX: 1},
  priority={_FOOT_REGEX: 1, ".*": 0},
  friction={_FOOT_REGEX: (1.0, 5e-3, 5e-4)},
)


def get_go2_robot_cfg() -> EntityCfg:
  """Unitree Go2 configuration matching real-robot PD gains (Kp=20/40, Kd=1/2)."""
  hip_act = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=20.0,
    damping=1.0,
    effort_limit=23.5,
    armature=0.01,
  )
  calf_act = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=40.0,
    damping=2.0,
    effort_limit=45.0,
    armature=0.02,
  )
  init_state = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.32),
    joint_pos={
      ".*thigh_joint": 0.9,
      ".*calf_joint": -1.8,
      ".*R_hip_joint": -0.1,
      ".*L_hip_joint": 0.1,
    },
    joint_vel={".*": 0.0},
  )
  return EntityCfg(
    init_state=init_state,
    collisions=(_QUAD_FULL_COLLISION,),
    spec_fn=lambda: mujoco.MjSpec.from_file(str(GO2_XML)),
    articulation=EntityArticulationInfoCfg(
      actuators=(hip_act, calf_act),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def get_b2_robot_cfg() -> EntityCfg:
  """Unitree B2 (~60 kg heavy quadruped) configuration matching real PD gains (Kp=160, Kd=5)."""
  hip_act = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=160.0,
    damping=5.0,
    effort_limit=200.0,
    armature=0.1,
  )
  calf_act = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=160.0,
    damping=5.0,
    effort_limit=300.0,
    armature=0.1,
  )
  init_state = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.48),
    joint_pos={
      ".*thigh_joint": 0.8,
      ".*calf_joint": -1.6,
      ".*R_hip_joint": -0.08,
      ".*L_hip_joint": 0.08,
    },
    joint_vel={".*": 0.0},
  )
  return EntityCfg(
    init_state=init_state,
    collisions=(_QUAD_FULL_COLLISION,),
    spec_fn=lambda: mujoco.MjSpec.from_file(str(B2_XML)),
    articulation=EntityArticulationInfoCfg(
      actuators=(hip_act, calf_act),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


QUAD_SPECS: dict[QuadRobotName, QuadRobotSpec] = {
  "go2": QuadRobotSpec(
    name="go2",
    base_body_name="base_link",
    nominal_base_height=0.31,
    min_base_height=0.14,
    foot_radius=0.022,
    target_swing_clearance_flat=0.07,
    target_swing_clearance_stairs=0.10,
    max_stair_step_height=0.17,
    action_scale=0.25,
    head_cam_lever_m=(0.288, 0.010, 0.077),
    cam_grid_size=(1.2, 0.9),
    cam_grid_offset=(0.75, 0.0),
    cam_grid_resolution=0.1,
    spatial_cam_grid_size=(1.38, 1.14),  # 24 x 20 @ 6 cm
    spatial_cam_grid_offset=(0.84, 0.0),
    spatial_cam_grid_resolution=0.06,
    spatial_wm_grid_size=(1.52, 1.20),  # 20 x 16 @ 8 cm
    spatial_wm_grid_resolution=0.08,
    body_collision_spheres_xyr=(
      (0.29, 0.0, 0.14),
      (0.00, 0.0, 0.16),
      (-0.24, 0.0, 0.14),
    ),
  ),
  "go1": QuadRobotSpec(
    name="go1",
    base_body_name="trunk",
    nominal_base_height=0.29,
    min_base_height=0.13,
    foot_radius=0.023,
    target_swing_clearance_flat=0.07,
    target_swing_clearance_stairs=0.09,
    max_stair_step_height=0.15,
    action_scale=GO1_ACTION_SCALE,
    head_cam_lever_m=(0.280, 0.000, 0.060),
    cam_grid_size=(1.2, 0.9),
    cam_grid_offset=(0.75, 0.0),
    cam_grid_resolution=0.1,
    spatial_cam_grid_size=(1.38, 1.14),  # 24 x 20 @ 6 cm
    spatial_cam_grid_offset=(0.84, 0.0),
    spatial_cam_grid_resolution=0.06,
    spatial_wm_grid_size=(1.52, 1.20),  # 20 x 16 @ 8 cm
    spatial_wm_grid_resolution=0.08,
    body_collision_spheres_xyr=(
      (0.28, 0.0, 0.14),
      (0.00, 0.0, 0.15),
      (-0.23, 0.0, 0.14),
    ),
  ),
  "b2": QuadRobotSpec(
    name="b2",
    base_body_name="base_link",
    nominal_base_height=0.47,
    min_base_height=0.22,
    foot_radius=0.032,
    target_swing_clearance_flat=0.10,
    target_swing_clearance_stairs=0.15,
    max_stair_step_height=0.22,
    action_scale=0.25,
    head_cam_lever_m=(0.276, 0.013, 0.000),
    cam_grid_size=(1.6, 1.1),
    cam_grid_offset=(0.95, 0.0),
    cam_grid_resolution=0.1,
    spatial_cam_grid_size=(1.62, 1.38),  # 28 x 24 @ 6 cm
    spatial_cam_grid_offset=(0.99, 0.0),
    spatial_cam_grid_resolution=0.06,
    wm_grid_size=(2.0, 1.2),
    spatial_wm_grid_size=(1.84, 1.20),  # 24 x 16 @ 8 cm
    spatial_wm_grid_resolution=0.08,
    body_collision_spheres_xyr=(
      (0.38, 0.0, 0.21),
      (0.00, 0.0, 0.24),
      (-0.34, 0.0, 0.21),
    ),
  ),
}


def get_quad_entity_cfg(robot_name: QuadRobotName) -> EntityCfg:
  if robot_name == "go2":
    return get_go2_robot_cfg()
  if robot_name == "go1":
    return get_go1_robot_cfg()
  if robot_name == "b2":
    return get_b2_robot_cfg()
  raise ValueError(f"Unknown quadruped robot: {robot_name!r}")
