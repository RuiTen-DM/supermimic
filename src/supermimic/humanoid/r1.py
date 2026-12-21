"""Unitree R1 humanoid: robot config and a low-speed, fast-response velocity-tracking task.

The task is mjlab's G1 flat velocity task (PPO, ``Mjlab-Velocity-Flat-Unitree-G1``) with the R1 robot and
these changes for a slow gait that follows command changes quickly:

- command ranges vx -0.4 ... 0.6 m/s, vy +-0.3 m/s, yaw rate +-0.8 rad/s, given directly (no heading
  controller); 15 % standing envs;
- commands resampled every 1-3 s instead of 3-8 s, so the policy is trained on frequent steps;
- G1's velocity-tracking terms (std 0.5 m/s, 0.71 rad/s) plus narrow ones (std 0.2 m/s and 0.3 rad/s,
  weight 1 each) that reward closing small errors, and a fall penalty (-200 x dt).

R1 has 24 joints (legs 6 + 6, waist roll and yaw, arms 5 + 5). Its motors are not published: the gains
use G1's per-motor armature and 10 Hz natural frequency (mjlab's G1 convention) and the torque limits of
the official R1 MJCF (88 / 139 / 50 / 25 Nm), which equal G1's. Calibrate against the real robot.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

R1_XML = Path(__file__).resolve().parent / "assets" / "r1" / "r1.xml"


def _act(
  names: tuple[str, ...], armature: float, effort: float, scale: float = 1.0
) -> BuiltinPositionActuatorCfg:
  """Position actuator at mjlab's G1 tuning: 10 Hz natural frequency, damping ratio 2 (x ``scale``)."""
  return BuiltinPositionActuatorCfg(
    target_names_expr=names,
    stiffness=scale * armature * g1.NATURAL_FREQ**2,
    damping=scale * 2.0 * g1.DAMPING_RATIO * armature * g1.NATURAL_FREQ,
    effort_limit=effort,
    armature=scale * armature,
  )


R1_ACTUATORS = (
  _act(
    (".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"),
    g1.ARMATURE_7520_14,
    88.0,
  ),
  _act((".*_hip_roll_joint",), g1.ARMATURE_7520_22, 88.0),
  _act((".*_knee_joint",), g1.ARMATURE_7520_22, 139.0),
  _act(
    (".*_ankle_pitch_joint", ".*_ankle_roll_joint", "waist_roll_joint"),
    g1.ARMATURE_5020,
    50.0,
    2.0,
  ),
  _act(
    (
      ".*_shoulder_pitch_joint",
      ".*_shoulder_roll_joint",
      ".*_shoulder_yaw_joint",
      ".*_elbow_joint",
      ".*_wrist_roll_joint",
    ),
    g1.ARMATURE_5020,
    25.0,
  ),
)

# Same convention as G1_ACTION_SCALE: a unit action moves the target by a quarter of effort / stiffness.
R1_ACTION_SCALE: dict[str, float] = {
  n: 0.25 * a.effort_limit / a.stiffness
  for a in R1_ACTUATORS
  for n in a.target_names_expr
}

R1_KNEES_BENT = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.72),
  joint_pos={
    ".*_hip_pitch_joint": -0.3,
    ".*_knee_joint": 0.6,
    ".*_ankle_pitch_joint": -0.3,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)


def get_r1_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=R1_KNEES_BENT,
    collisions=(g1.FULL_COLLISION,),
    spec_fn=lambda: mujoco.MjSpec.from_file(str(R1_XML)),
    articulation=EntityArticulationInfoCfg(
      actuators=R1_ACTUATORS, soft_joint_pos_limit_factor=0.9
    ),
  )


def r1_velocity_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """mjlab's G1 flat velocity task with the R1 robot and a slow, fast-response command profile."""
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_r1_robot_cfg()}

  cfg.actions["joint_pos"].scale = R1_ACTION_SCALE
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 6)
  )
  # R1 has no waist pitch joint; G1's per-joint pose stds otherwise match R1's joint names.
  for key in ("std_walking", "std_running"):
    cfg.rewards["pose"].params[key] = {
      k: v for k, v in cfg.rewards["pose"].params[key].items() if "waist_pitch" not in k
    }

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.viz.z_offset = 0.95
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_standing_envs = 0.15
  twist.resampling_time_range = (1.0, 3.0)
  twist.ranges.lin_vel_x = (-0.4, 0.6)
  twist.ranges.lin_vel_y = (-0.3, 0.3)
  twist.ranges.ang_vel_z = (-0.8, 0.8)
  # G1's command_vel curriculum rewrites these ranges from step 0 (vx +-1.0, yaw rate +-0.5) and again at
  # 120k env steps = iteration 5000 (vx -1.5 ... 2.0, yaw rate +-0.7). Without this line the first R1
  # baseline (2026-12-21) trained on G1's ranges, not on the ones above.
  cfg.curriculum.pop("command_vel", None)
  # Narrow kernels alone made the untrained policy's reward negative, and it learned to fall within
  # 0.25 s (first try, 2026-12-21). So G1's wide kernels stay, narrow ones are added on top for precise
  # tracking, and a fall costs -200 x dt = -4.
  cfg.rewards["track_linear_velocity_fine"] = RewardTermCfg(
    func=mdp.track_linear_velocity,
    weight=1.0,
    params={"command_name": "twist", "std": 0.2},
  )
  cfg.rewards["track_angular_velocity_fine"] = RewardTermCfg(
    func=mdp.track_angular_velocity,
    weight=1.0,
    params={"command_name": "twist", "std": 0.3},
  )
  cfg.rewards["termination"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0)
  return cfg
