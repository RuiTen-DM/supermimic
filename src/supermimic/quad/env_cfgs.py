"""MuJoCo Warp environment configurations for quadruped flat, stair, and obstacle-avoidance tasks."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Literal

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from supermimic.quad.goal_command import LocalGoalCommand, LocalGoalCommandCfg
from supermimic.quad.obstacle_terrains import (
  ChicaneBlocksTerrainCfg,
  InvertedStairsWithPillarsTerrainCfg,
  PillarForestTerrainCfg,
  StairsWithPillarsTerrainCfg,
)
from supermimic.quad.robots import QUAD_SPECS, QuadRobotName, get_quad_entity_cfg

QuadTaskMode = Literal["flat", "stairs", "avoid"]

_ROBOT_CFG = SceneEntityCfg("robot")


def _asset_attr_obs(attr_name: str):
  def fn(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG) -> object:
    return getattr(env.scene[asset_cfg.name].data, attr_name)

  return fn


def _goal_cmd_b_obs(env: ManagerBasedRlEnv, command_name: str = "twist") -> object:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, LocalGoalCommand)
  return term.goal_cmd_b


def _goal_w_obs(env: ManagerBasedRlEnv, command_name: str = "twist") -> object:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, LocalGoalCommand)
  return term.goal_w


_root_pos_w = _asset_attr_obs("root_link_pos_w")
_root_quat_w = _asset_attr_obs("root_link_quat_w")
_root_lin_vel_w = _asset_attr_obs("root_link_lin_vel_w")
_root_ang_vel_w = _asset_attr_obs("root_link_ang_vel_w")
_joint_pos = _asset_attr_obs("joint_pos")
_joint_vel = _asset_attr_obs("joint_vel")


def make_continuous_stairs_terrain_cfg(max_step_height: float = 0.17) -> TerrainGeneratorCfg:
  """Balanced continuous ascending & descending stairs + slopes + rough terrain suite."""
  h_easy = min(0.06, max_step_height * 0.45)
  h_med = min(0.11, max_step_height * 0.70)
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=6.0,
    num_rows=8,
    num_cols=6,
    curriculum=True,
    sub_terrains={
      "flat": flat(proportion=0.15),
      "stairs_up_moderate": pyramid_stairs(
        proportion=0.25,
        step_height_range=(0.03, h_med),
        step_width=0.32,
        platform_width=2.0,
        border_width=0.6,
      ),
      "stairs_down_inv": pyramid_stairs_inv(
        proportion=0.25,
        step_height_range=(0.03, max_step_height),
        step_width=0.30,
        platform_width=2.0,
        border_width=0.6,
      ),
      "stairs_up_steep": pyramid_stairs(
        proportion=0.15,
        step_height_range=(h_easy, max_step_height),
        step_width=0.28,
        platform_width=1.8,
        border_width=0.5,
      ),
      "slopes": hf_pyramid_slope(
        proportion=0.10,
        slope_range=(0.05, 0.45),
        platform_width=1.8,
        border_width=0.4,
      ),
      "rough": random_rough(
        proportion=0.10,
        noise_range=(0.01, 0.05),
        noise_step=0.01,
        border_width=0.4,
      ),
    },
    add_lights=True,
  )


def make_avoid_stairs_terrain_cfg(max_step_height: float = 0.17) -> TerrainGeneratorCfg:
  """Combined pillar forests, chicane barriers, and continuous stairs with obstacle pillars."""
  h_med = min(0.12, max_step_height * 0.75)
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=6.0,
    num_rows=8,
    num_cols=5,
    curriculum=True,
    sub_terrains={
      "pillars": PillarForestTerrainCfg(
        proportion=0.30,
        min_pillars=9,
        max_pillars=20,
      ),
      "chicane_blocks": ChicaneBlocksTerrainCfg(
        proportion=0.20,
        min_blocks=6,
        max_blocks=14,
      ),
      "stairs_with_pillars": StairsWithPillarsTerrainCfg(
        proportion=0.25,
        step_height_range=(0.03, h_med),
        step_width=0.33,
        platform_width=2.1,
        border_width=0.55,
      ),
      "inv_stairs_with_pillars": InvertedStairsWithPillarsTerrainCfg(
        proportion=0.15,
        step_height_range=(0.03, max_step_height),
        step_width=0.32,
        platform_width=2.1,
        border_width=0.55,
      ),
      "clean_stairs": pyramid_stairs(
        proportion=0.10,
        step_height_range=(0.04, max_step_height),
        step_width=0.30,
        platform_width=2.0,
        border_width=0.55,
      ),
    },
    add_lights=True,
  )


def make_quad_env_cfg(
  robot_name: QuadRobotName = "go2",
  mode: QuadTaskMode = "stairs",
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build a quadruped SuperMimic environment configuration for Go2, Go1, or B2."""
  spec = QUAD_SPECS[robot_name]
  cfg = make_velocity_env_cfg()
  is_perceptive = mode in ("stairs", "avoid")
  is_avoid = mode == "avoid"

  cfg.scene.entities = {"robot": get_quad_entity_cfg(robot_name)}
  cfg.viewer.body_name = spec.base_body_name
  if is_avoid:
    cfg.viewer.distance = 3.8
    cfg.viewer.elevation = -22.0

  action_cfg = cfg.actions["joint_pos"]
  assert isinstance(action_cfg, JointPositionActionCfg)
  action_cfg.scale = spec.action_scale

  foot_geoms = tuple(f"{s}_foot_collision" for s in spec.foot_site_names)

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = spec.base_body_name
      sensor.pattern = GridPatternCfg(
        size=spec.wm_grid_size, resolution=spec.wm_grid_resolution, offset=(0.0, 0.0)
      )
    elif sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in spec.foot_site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=foot_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (*(cfg.scene.sensors or ()), feet_ground_cfg)

  cfg.observations["actor"] = ObservationGroupCfg(
    terms={
      "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
      ),
      "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel, params={"biased": True}),
      "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel),
      "actions": ObservationTermCfg(func=envs_mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=_root_pos_w),
      "root_ori": ObservationTermCfg(func=_root_quat_w),
      "joint_pos": ObservationTermCfg(func=_joint_pos),
      "root_lin_vel": ObservationTermCfg(func=_root_lin_vel_w),
      "root_ang_vel": ObservationTermCfg(func=_root_ang_vel_w),
      "joint_vel": ObservationTermCfg(func=_joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  if is_avoid:
    cfg.commands["twist"] = LocalGoalCommandCfg(
      entity_name="robot",
      resampling_time_range=(6.0, 10.0),
      rel_standing_envs=0.10,
      rel_heading_envs=0.0,
      rel_forward_envs=0.0,
      heading_command=False,
      debug_vis=True,
      goal_distance_range=(2.8, 5.2),
      speed_range=(0.45, 1.15),
      arrival_radius=0.40,
      chain_prob=0.78,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.2, 1.2),
        lin_vel_y=(-1.2, 1.2),
        ang_vel_z=(-1.2, 1.2),
        heading=None,
      ),
    )
    cfg.observations["command"] = ObservationGroupCfg(
      terms={
        "goal_cmd": ObservationTermCfg(func=_goal_cmd_b_obs, params={"command_name": "twist"}),
      },
      concatenate_terms=True,
      enable_corruption=False,
    )
    cfg.observations["goal_w"] = ObservationGroupCfg(
      terms={
        "goal_w": ObservationTermCfg(func=_goal_w_obs, params={"command_name": "twist"}),
      },
      concatenate_terms=True,
      enable_corruption=False,
    )
    cfg.curriculum.pop("command_vel", None)
  else:
    cfg.observations["command"] = ObservationGroupCfg(
      terms={
        "twist": ObservationTermCfg(
          func=envs_mdp.generated_commands, params={"command_name": "twist"}
        ),
      },
      concatenate_terms=True,
      enable_corruption=False,
    )
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.resampling_time_range = (4.0, 8.0)
    twist_cmd.ranges = UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.8, 1.4) if is_perceptive else (-1.2, 1.8),
      lin_vel_y=(-0.5, 0.5) if is_perceptive else (-0.8, 0.8),
      ang_vel_z=(-1.0, 1.0),
      heading=(-math.pi, math.pi),
    )

  cfg.observations.pop("critic", None)

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_geoms
  cfg.events["foot_friction"].params["axes"] = [0]
  cfg.events["foot_friction"].params["ranges"] = (0.35, 1.25)
  cfg.events["base_com"].params["asset_cfg"].body_names = (spec.base_body_name,)
  cfg.events["push_robot"].interval_range_s = (3.0, 6.0)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.4, 0.4),
    "y": (-0.4, 0.4),
    "z": (-0.2, 0.2),
    "roll": (-0.35, 0.35),
    "pitch": (-0.35, 0.35),
    "yaw": (-0.5, 0.5),
  }

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.08,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.12,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.18,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.40,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.65,
  }
  cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params["std_walking"]
  cfg.rewards["upright"].params["asset_cfg"].body_names = (spec.base_body_name,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (spec.base_body_name,)
  for r_name in ("foot_clearance", "foot_slip"):
    cfg.rewards[r_name].params["asset_cfg"].site_names = spec.foot_site_names

  if not is_perceptive:
    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = tuple(
      s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
    )
    cfg.curriculum.pop("terrain_levels", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"] = TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
    )
  else:
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30
    cfg.sim.mujoco.ccd_iterations = 300
    cfg.sim.mujoco.impratio = 10
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.contact_sensor_maxmatch = 450
    cfg.sim.nconmax = 64 if is_avoid else 45
    cfg.sim.njmax = 1500 if is_avoid else 1200
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    terrain_gen_cfg = (
      make_avoid_stairs_terrain_cfg(spec.max_stair_step_height)
      if is_avoid
      else make_continuous_stairs_terrain_cfg(spec.max_stair_step_height)
    )
    cfg.scene.terrain.terrain_generator = replace(terrain_gen_cfg)
    cfg.scene.terrain.max_init_terrain_level = 4
    cfg.rewards["upright"].params.pop("terrain_sensor_names", None)
    cfg.terminations["fell_over"] = TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(75.0)}
    )

  if play:
    cfg.episode_length_s = 60.0
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    if (
      is_perceptive
      and cfg.scene.terrain is not None
      and cfg.scene.terrain.terrain_generator is not None
    ):
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 4
      cfg.scene.terrain.terrain_generator.num_cols = len(
        cfg.scene.terrain.terrain_generator.sub_terrains
      )
      cfg.events["randomize_terrain"] = EventTermCfg(
        func=envs_mdp.randomize_terrain, mode="reset", params={}
      )

  return cfg
