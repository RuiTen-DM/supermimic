"""Local target waypoint / desired travel direction command generator for obstacle avoidance.

Subclasses ``UniformVelocityCommand`` so ``mjlab``'s ``terrain_levels_vel`` curriculum and
episode velocity metrics continue to work transparently while supplying the policy with:
  - ``goal_cmd_b [N, 3]``: ``[u_goal_x_body, u_goal_y_body, desired_speed_mps]``
  - ``goal_w [N, 3]``: ``[goal_x_w, goal_y_w, desired_speed_mps]`` (for differentiable BPTT)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import matrix_from_quat

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def compute_body_goal_cmd(
  root_pos_w: torch.Tensor,
  root_quat_w: torch.Tensor,
  goal_w: torch.Tensor,
  arrival_radius: float = 0.40,
) -> torch.Tensor:
  """Differentiably map world-frame ``goal_w [..., 3]`` to body-frame ``[ux_b, uy_b, v_des]``.

  Args:
    root_pos_w: ``(..., 3)`` world root position.
    root_quat_w: ``(..., 4)`` world root quaternion ``(w, x, y, z)``.
    goal_w: ``(..., 3)`` ``[goal_x_w, goal_y_w, v_des]``.
    arrival_radius: Smooth arrival deceleration radius in meters.
  """
  dx_w = goal_w[..., 0] - root_pos_w[..., 0]
  dy_w = goal_w[..., 1] - root_pos_w[..., 1]
  dist = torch.sqrt(dx_w * dx_w + dy_w * dy_w + 1e-6)

  w, x, y, z = root_quat_w.unbind(-1)
  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  yaw = torch.atan2(siny_cosp, cosy_cosp)
  c, s = torch.cos(yaw), torch.sin(yaw)

  dx_b = c * dx_w + s * dy_w
  dy_b = -s * dx_w + c * dy_w

  scale = torch.clamp(dist / arrival_radius, 0.0, 1.0)
  v_des = goal_w[..., 2] * scale
  active = (goal_w[..., 2] > 0.03).float()
  ux_b = active * scale * (dx_b / dist)
  uy_b = active * scale * (dy_b / dist)
  return torch.stack([ux_b, uy_b, v_des * active], dim=-1)


class LocalGoalCommand(UniformVelocityCommand):
  """Generates local target waypoints / desired travel directions with waypoint chaining."""

  cfg: LocalGoalCommandCfg

  def __init__(self, cfg: LocalGoalCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.goal_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_cmd_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_dir_angle = torch.zeros(self.num_envs, device=self.device)
    self.chain_waypoints = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

  def _sample_goal_for_envs(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    n = len(env_ids)
    pos_xy = self.robot.data.root_link_pos_w[env_ids, :2]
    # If called right at initial startup before first forward, fall back to env_origins
    zero_mask = pos_xy.abs().sum(dim=-1) < 1e-6
    if zero_mask.any():
      pos_xy = torch.where(
        zero_mask.unsqueeze(-1), self._env.scene.env_origins[env_ids, :2], pos_xy
      )

    angles = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
    dists = torch.empty(n, device=self.device).uniform_(*self.cfg.goal_distance_range)
    speeds = torch.empty(n, device=self.device).uniform_(*self.cfg.speed_range)
    is_stand = torch.empty(n, device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
    speeds = torch.where(is_stand, torch.zeros_like(speeds), speeds)

    self.goal_dir_angle[env_ids] = angles
    self.goal_w[env_ids, 0] = pos_xy[:, 0] + dists * torch.cos(angles)
    self.goal_w[env_ids, 1] = pos_xy[:, 1] + dists * torch.sin(angles)
    self.goal_w[env_ids, 2] = speeds
    self.is_standing_env[env_ids] = is_stand
    self.chain_waypoints[env_ids] = (
      torch.empty(n, device=self.device).uniform_(0.0, 1.0) <= self.cfg.chain_prob
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._sample_goal_for_envs(env_ids)
    self._sync_derived_commands()

  def _sync_derived_commands(self) -> None:
    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    self.goal_cmd_b = compute_body_goal_cmd(
      pos_w, quat_w, self.goal_w, arrival_radius=self.cfg.arrival_radius
    )
    # Keep vel_command_b populated as a nominal reference so curriculum & metrics remain informative
    v_des = self.goal_cmd_b[:, 2]
    self.vel_command_b[:, 0] = self.goal_cmd_b[:, 0] * v_des
    self.vel_command_b[:, 1] = self.goal_cmd_b[:, 1] * v_des
    yaw_err = torch.atan2(self.goal_cmd_b[:, 1], self.goal_cmd_b[:, 0] + 1e-6)
    self.vel_command_b[:, 2] = torch.clamp(1.2 * yaw_err, -1.2, 1.2) * (v_des > 0.05).float()

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids
    # Advance chained waypoints when the quadruped gets close so traversal stays continuous
    pos_xy = self.robot.data.root_link_pos_w[:, :2]
    dist = torch.norm(self.goal_w[:, :2] - pos_xy, dim=-1)
    reached = (dist < 0.50) & self.chain_waypoints & (self.goal_w[:, 2] > 0.05)
    if reached.any():
      r_ids = reached.nonzero(as_tuple=False).squeeze(-1)
      m = len(r_ids)
      d_ang = torch.empty(m, device=self.device).uniform_(-0.45, 0.45)
      new_ang = self.goal_dir_angle[r_ids] + d_ang
      new_dist = torch.empty(m, device=self.device).uniform_(*self.cfg.goal_distance_range)
      self.goal_dir_angle[r_ids] = new_ang
      self.goal_w[r_ids, 0] = pos_xy[r_ids, 0] + new_dist * torch.cos(new_ang)
      self.goal_w[r_ids, 1] = pos_xy[r_ids, 1] + new_dist * torch.sin(new_ang)
    self._sync_derived_commands()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    indices = visualizer.get_env_indices(self.num_envs)
    if not indices:
      return
    pos_ws = self.robot.data.root_link_pos_w.detach().cpu().numpy()
    mat_ws = matrix_from_quat(self.robot.data.root_link_quat_w).detach().cpu().numpy()
    g_cmds = self.goal_cmd_b.detach().cpu().numpy()
    goals_w = self.goal_w.detach().cpu().numpy()
    vels_b = self.robot.data.root_link_lin_vel_b.detach().cpu().numpy()

    for idx in indices:
      p_w = pos_ws[idx]
      if np.linalg.norm(p_w) < 1e-6:
        continue
      mat = mat_ws[idx]
      gc = g_cmds[idx]
      gw = goals_w[idx]
      vb = vels_b[idx]

      # Gold target-direction arrow above robot torso
      start = p_w + mat @ np.array([0.0, 0.0, 0.16])
      end = p_w + mat @ np.array([0.65 * gc[0], 0.65 * gc[1], 0.16])
      visualizer.add_arrow(start, end, color=(1.0, 0.78, 0.10, 0.90), width=0.020)

      # Cyan actual horizontal velocity arrow
      v_end = p_w + mat @ np.array([0.55 * vb[0], 0.55 * vb[1], 0.14])
      visualizer.add_arrow(start, v_end, color=(0.0, 0.85, 1.0, 0.75), width=0.015)

      # Gold vertical beacon pointing onto the world waypoint (goal_x_w, goal_y_w)
      if gw[2] > 0.05:
        b_top = np.array([gw[0], gw[1], p_w[2] + 0.55])
        b_bot = np.array([gw[0], gw[1], p_w[2] + 0.05])
        visualizer.add_arrow(b_top, b_bot, color=(1.0, 0.82, 0.12, 0.92), width=0.025)


@dataclass(kw_only=True)
class LocalGoalCommandCfg(UniformVelocityCommandCfg):
  """Configuration for local target waypoint / desired travel direction commands."""

  goal_distance_range: tuple[float, float] = (2.8, 5.2)
  speed_range: tuple[float, float] = (0.45, 1.15)
  arrival_radius: float = 0.40
  chain_prob: float = 0.78

  def build(self, env: ManagerBasedRlEnv) -> LocalGoalCommand:
    return LocalGoalCommand(self, env)
