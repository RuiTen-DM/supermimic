"""Differentiable World Model Environment for Quadruped Perceptive Locomotion, Stairs & Avoidance."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply
from tensordict import TensorDict

from supermimic.quad.goal_command import compute_body_goal_cmd
from supermimic.quad.quad_models import PerceptiveDynamics, QuadTerrainRepresentation
from supermimic.quad.robots import QuadRobotSpec
from supermimic.quad.terrain_map import (
  CameraRayOcclusionLUT,
  DifferentiableTerrainMap,
  blank_spatial_cam_scan,
  corrupt_head_camera_scan,
  make_grid_xy_offsets,
)
from supermimic.sim_context import SimContext
from supermimic.utils.gencoord_helpers import decompose_rep_state


@dataclass(frozen=True)
class QuadRewardCfg:
  """Analytic differentiable reward weights for omnidirectional, stair, and obstacle-avoidance tasks."""

  track_lin_vel_weight: float = 2.5
  track_lin_vel_std: float = 0.45
  track_ang_vel_weight: float = 1.5
  track_ang_vel_std: float = 0.50
  goal_progress_weight: float = 0.85
  base_height_weight: float = 1.0
  base_height_std: float = 0.08
  upright_weight: float = 1.0
  upright_std: float = 0.35
  posture_weight: float = 0.7
  ang_vel_xy_penalty: float = 0.05
  vert_vel_penalty: float = 0.25
  swing_clearance_penalty: float = 10.0
  swing_clearance_target_stairs: float | None = None
  """Override the robot's ``target_swing_clearance_stairs`` (Go2: 0.10 m) on stair tasks."""
  swing_clearance_lookahead_m: float = 0.0
  """> 0: a swinging foot must also clear the terrain this far ahead of it (along its horizontal
  velocity), so the clearance target sees a stair edge before the foot is over it."""
  stance_slip_penalty: float = 0.35
  obstacle_margin_m: float = 0.32
  obstacle_margin_penalty: float = 18.0
  backward_vel_penalty: float = 1.8
  action_rate_penalty: float = 0.06
  action_l2_penalty: float = 0.005
  joint_vel_penalty: float = 5e-4
  joint_limit_penalty: float = 2.0


class QuadWorldModelEnv:
  """Short-horizon differentiable imagination environment for quadruped locomotion & avoidance.

  Supports:
    - ``is_goal_mode=False`` (``flat`` / ``stairs``): body-frame ``[vx, vy, wz]`` velocity tracking;
    - ``is_goal_mode=True`` (``avoid``): world-frame local waypoint / desired direction ``goal_w``
      differentiably projected into body-frame ``cmd = [ux_b, uy_b, v_des]`` at every imagined step,
      paired with differentiable 2D ESDF obstacle barriers and tangent-flow bypass guidance.
  """

  def __init__(
    self,
    dynamics: PerceptiveDynamics,
    representation: QuadTerrainRepresentation,
    terrain_map: DifferentiableTerrainMap,
    sim_context: SimContext,
    spec: QuadRobotSpec,
    soft_joint_pos_limits: torch.Tensor,
    joint_names: list[str],
    is_stairs: bool,
    is_goal_mode: bool = False,
    use_spatial_perception: bool = True,
    reward_cfg: QuadRewardCfg = QuadRewardCfg(),
    termination_softness: float = 0.06,
    actor_uses_cam: bool = True,
    terrain_target: bool = False,
    device: str = "cuda:0",
  ) -> None:
    """``actor_uses_cam=False`` gives a blind actor: imagined observations carry an empty
    ``cam_scan`` while the world model and critic keep the privileged terrain map.
    ``terrain_target=True`` adds ``obs["terrain_target"]``: the privileged local height map
    ``(surface_z - base_z + nominal_base_height) / 0.1`` on the world-model grid, used to
    supervise the actor's terrain prediction head."""
    self.dynamics = dynamics
    self.representation = representation
    self.terrain_map = terrain_map
    self.sim_context = sim_context
    self.spec = spec
    self.is_stairs = is_stairs
    self.is_goal_mode = is_goal_mode
    self.use_spatial_perception = use_spatial_perception and is_stairs
    self.actor_uses_cam = actor_uses_cam
    if terrain_target and not self.use_spatial_perception:
      raise ValueError("terrain_target needs a stairs/avoid task with the spatial world-model map.")
    self.terrain_target = terrain_target
    self.cam_off: torch.Tensor | None = None
    self.cam_fault: torch.Tensor | None = None
    self.rcfg = reward_cfg
    self.termination_softness = termination_softness
    self.dt = representation.dt
    self.device = device

    self.soft_joint_limits = soft_joint_pos_limits.to(device).float()
    self._enc_bias_slice = sim_context.find("encoder_bias")

    posture_w = [
      3.5 if "hip" in jn else (0.6 if "thigh" in jn else 0.4) for jn in joint_names
    ]
    self.posture_weights = torch.tensor(posture_w, device=device, dtype=torch.float32)

    spheres = torch.tensor(spec.body_collision_spheres_xyr, device=device, dtype=torch.float32)
    self.sphere_offsets_xy = spheres[:, :2]  # [3, 2]
    self.sphere_radii = spheres[:, 2]  # [3]

    if is_stairs and self.use_spatial_perception:
      self.wm_offsets, self.wm_grid_shape = make_grid_xy_offsets(
        spec.spatial_wm_grid_size, spec.spatial_wm_grid_resolution, (0.0, 0.0), device=device
      )
      self.cam_offsets, self.cam_grid_shape = make_grid_xy_offsets(
        spec.spatial_cam_grid_size,
        spec.spatial_cam_grid_resolution,
        spec.spatial_cam_grid_offset,
        device=device,
      )
      self.ray_lut: CameraRayOcclusionLUT | None = CameraRayOcclusionLUT(
        self.cam_offsets, self.cam_grid_shape, spec.head_cam_lever_m
      ).to(device)
      self.spatial_wm_chw: tuple[int, int, int] | None = (
        2,
        self.wm_grid_shape[0],
        self.wm_grid_shape[1],
      )
      self.spatial_cam_chw: tuple[int, int, int] | None = (
        3,
        self.cam_grid_shape[0],
        self.cam_grid_shape[1],
      )
      self.wm_scan_dim = 2 * int(self.wm_offsets.shape[0])
      self.cam_scan_dim = 3 * int(self.cam_offsets.shape[0])
      self.target_clearance = spec.target_swing_clearance_stairs
    elif is_stairs:
      self.wm_offsets, self.wm_grid_shape = make_grid_xy_offsets(
        spec.wm_grid_size, spec.wm_grid_resolution, (0.0, 0.0), device=device
      )
      self.cam_offsets, self.cam_grid_shape = make_grid_xy_offsets(
        spec.cam_grid_size, spec.cam_grid_resolution, spec.cam_grid_offset, device=device
      )
      self.ray_lut = None
      self.spatial_wm_chw = None
      self.spatial_cam_chw = None
      self.wm_scan_dim = int(self.wm_offsets.shape[0])
      self.cam_scan_dim = int(self.cam_offsets.shape[0])
      self.target_clearance = spec.target_swing_clearance_stairs
    else:
      self.wm_offsets = torch.zeros((0, 2), device=device)
      self.cam_offsets = torch.zeros((0, 2), device=device)
      self.wm_grid_shape = (0, 0)
      self.cam_grid_shape = (0, 0)
      self.ray_lut = None
      self.spatial_wm_chw = None
      self.spatial_cam_chw = None
      self.wm_scan_dim = 0
      self.cam_scan_dim = 0
      self.target_clearance = spec.target_swing_clearance_flat
    if is_stairs and reward_cfg.swing_clearance_target_stairs is not None:
      self.target_clearance = float(reward_cfg.swing_clearance_target_stairs)
    if not actor_uses_cam:
      self.cam_scan_dim = 0
      self.spatial_cam_chw = None
    self.terrain_target_dim = int(self.wm_offsets.shape[0]) if terrain_target else 0

    extra_goal = reward_cfg.goal_progress_weight * 1.3 if is_goal_mode else 0.0
    self.max_step_reward = self.dt * (
      reward_cfg.track_lin_vel_weight
      + reward_cfg.track_ang_vel_weight
      + reward_cfg.base_height_weight
      + reward_cfg.upright_weight
      + reward_cfg.posture_weight
      + extra_goal
    )

  def query_scans(
    self, aux_state: torch.Tensor, corrupt_cam: bool = True, fault: torch.Tensor | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(wm_scan [B, D_wm], cam_scan [B, D_cam])`` at ``aux_state``."""
    b = aux_state.shape[0]
    if not self.is_stairs:
      empty = aux_state.new_zeros((b, 0))
      return empty, empty

    root_pos, root_quat = aux_state[:, :3], aux_state[:, 3:7]
    if self.use_spatial_perception and self.ray_lut is not None:
      wm_scan = self.terrain_map.query_wm_spatial_map(root_pos, root_quat, self.wm_offsets)
      if not self.actor_uses_cam:
        return wm_scan, aux_state.new_zeros((b, 0))
      cam_scan = self.terrain_map.query_spatial_cam_map(
        root_pos,
        root_quat,
        self.cam_offsets,
        self.cam_grid_shape,
        self.ray_lut,
        nominal_base_height=self.spec.nominal_base_height,
        corrupt=corrupt_cam,
        fault=fault,
      )
      return wm_scan, cam_scan

    wm_scan = self.terrain_map.query_yaw_grid(root_pos, root_quat, self.wm_offsets)
    if not self.actor_uses_cam:
      return wm_scan, aux_state.new_zeros((b, 0))
    clean_cam = self.terrain_map.query_yaw_grid(root_pos, root_quat, self.cam_offsets)
    cam_scan = (
      corrupt_head_camera_scan(clean_cam, self.cam_grid_shape, self.terrain_map.max_distance)
      if corrupt_cam
      else clean_cam
    )
    return wm_scan, cam_scan

  def _encoder_bias(self, sim_ctx: torch.Tensor) -> torch.Tensor | None:
    if self._enc_bias_slice is None:
      return None
    return self.sim_context.denormalize(sim_ctx, self._enc_bias_slice)

  def _body_spheres_esdf(
    self, aux_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(clearances [B, 3], normals_w [B, 3, 2], fwd_w [B, 2])``."""
    root_pos = aux_state[:, :3]
    root_quat = aux_state[:, 3:7]
    w, x, y, z = root_quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    fwd_w = torch.stack([cy, sy], dim=-1)

    ox = self.sphere_offsets_xy[:, 0].unsqueeze(0)
    oy = self.sphere_offsets_xy[:, 1].unsqueeze(0)
    sx = root_pos[:, 0:1] + cy.unsqueeze(-1) * ox - sy.unsqueeze(-1) * oy
    sy_w = root_pos[:, 1:2] + sy.unsqueeze(-1) * ox + cy.unsqueeze(-1) * oy
    pts = torch.stack([sx, sy_w], dim=-1)  # [B, 3, 2]
    esdf, normals = self.terrain_map.query_esdf_and_normal(pts)
    clearances = esdf - self.sphere_radii.unsqueeze(0)
    return clearances, normals, fwd_w

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"].detach()
    if self.is_goal_mode:
      self.goal_w = batch["goal_w"].detach()
      self.cmd = compute_body_goal_cmd(self.aux_state[:, :3], self.aux_state[:, 3:7], self.goal_w)
    else:
      self.goal_w = self.aux_state.new_zeros((self.aux_state.shape[0], 3))
      self.cmd = batch["cmd"].detach()
    self.cam_off = batch["cam_off"].detach() if "cam_off" in batch.keys() else None
    self.cam_fault = batch["cam_fault"].detach() if "cam_fault" in batch.keys() else None
    self.wm_scan, self.cam_scan = self.query_scans(
      self.aux_state, corrupt_cam=True, fault=self.cam_fault
    )
    self.cam_scan = self.blank_cam_scan(self.cam_scan, self.cam_off)
    return self.get_observations()

  def blank_cam_scan(self, cam_scan: torch.Tensor, off: torch.Tensor | None) -> torch.Tensor:
    """Blank the actor camera map where ``off`` (camera dropout); see ``blank_spatial_cam_scan``."""
    if off is None or cam_scan.shape[-1] == 0:
      return cam_scan
    if self.spatial_cam_chw is None:
      raise ValueError("Camera dropout needs the 3-channel spatial camera map.")
    return blank_spatial_cam_scan(cam_scan, off, self.spec.nominal_base_height)

  def get_observations(self) -> TensorDict:
    proprio = self.representation.synth_proprio(
      self.rep_state,
      self.last_actions,
      encoder_bias=self._encoder_bias(self.sim_ctx),
      noisy=True,
    )
    critic_parts = [self.rep_state, self.cmd, self.sim_ctx]
    if self.is_stairs:
      critic_parts.append(self.wm_scan)
    critic = torch.cat(critic_parts, dim=-1)
    obs = {
      "proprio": proprio,
      "cmd": self.cmd,
      "cam_scan": self.cam_scan,
      "critic": critic,
    }
    if self.terrain_target:
      obs["terrain_target"] = self.terrain_target_from_wm_scan(self.wm_scan)
    return TensorDict(obs, batch_size=[self.rep_state.shape[0]], device=self.rep_state.device)

  def terrain_target_from_wm_scan(self, wm_scan: torch.Tensor) -> torch.Tensor:
    """Height map target in 0.1 m units, 0 on flat ground at nominal base height."""
    elev_rel = wm_scan[:, : self.terrain_target_dim]  # (surface_z - base_z) / 1.5
    target = (elev_rel * 1.5 + self.spec.nominal_base_height) / 0.1
    return target.clamp(-10.0, 10.0)

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx, self.wm_scan
    )
    if self.is_goal_mode:
      self.cmd = compute_body_goal_cmd(self.aux_state[:, :3], self.aux_state[:, 3:7], self.goal_w)
    term_prob, clear_s, norm_s, fwd_w = self._compute_term_and_esdf(self.aux_state, self.rep_state)
    rewards = self._compute_reward(
      self.aux_state, self.rep_state, self.cmd, actions, self.last_actions, clear_s, norm_s, fwd_w
    )
    self.last_actions = actions
    self.wm_scan, self.cam_scan = self.query_scans(
      self.aux_state, corrupt_cam=True, fault=self.cam_fault
    )
    self.cam_scan = self.blank_cam_scan(self.cam_scan, self.cam_off)
    return self.get_observations(), rewards, term_prob

  def _compute_term_and_esdf(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    z_rel = rep_state[:, 0]
    g_b_z = rep_state[:, 3]
    tilt_err = (1.0 + g_b_z) / 0.66
    height_err = (self.spec.min_base_height - z_rel) / 0.08 + 1.0
    score = torch.maximum(tilt_err, height_err)

    if self.is_goal_mode and self.terrain_map.has_obstacles:
      clear_s, norm_s, fwd_w = self._body_spheres_esdf(aux_state)
      min_clear = clear_s.min(dim=-1).values
      crash_err = (-min_clear) / 0.04 + 1.0
      score = torch.maximum(score, crash_err)
      return torch.sigmoid((score - 1.0) / self.termination_softness), clear_s, norm_s, fwd_w

    if self.is_goal_mode:
      clear_s, norm_s, fwd_w = self._body_spheres_esdf(aux_state)
      return torch.sigmoid((score - 1.0) / self.termination_softness), clear_s, norm_s, fwd_w

    return torch.sigmoid((score - 1.0) / self.termination_softness), None, None, None

  def _compute_reward(
    self,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    cmd: torch.Tensor,
    actions: torch.Tensor,
    last_actions: torch.Tensor,
    clear_s: torch.Tensor | None,
    norm_s: torch.Tensor | None,
    fwd_w: torch.Tensor | None,
  ) -> torch.Tensor:
    rc = self.rcfg
    z_rel, g_b, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    z_rel = z_rel.squeeze(-1)

    pen_obs = torch.zeros_like(z_rel)
    pen_back = torch.zeros_like(z_rel)
    rew_prog = torch.zeros_like(z_rel)

    if self.is_goal_mode and clear_s is not None and norm_s is not None and fwd_w is not None:
      root_xy = aux_state[:, :2]
      delta_g = self.goal_w[:, :2] - root_xy
      dist_g = torch.sqrt((delta_g * delta_g).sum(dim=-1) + 1e-6)
      u_goal_w = delta_g / dist_g.unsqueeze(-1)
      arr_scale = torch.clamp(dist_g / 0.40, 0.0, 1.0)
      v_target = self.goal_w[:, 2] * arr_scale
      moving = (v_target > 0.06).float()

      # Lookahead obstacle probe + nose clearance for smooth tangent bypass around pillars
      probe_xy = root_xy + 0.65 * u_goal_w
      esdf_p, norm_p = self.terrain_map.query_esdf_and_normal(probe_xy)
      clear_nose = clear_s[:, 0]
      use_nose = (clear_nose < (esdf_p - 0.16)).unsqueeze(-1)
      d_front = torch.minimum(clear_nose, esdf_p - 0.16)
      n_obs = torch.where(use_nose, norm_s[:, 0], norm_p)

      into_obs = (-(n_obs * u_goal_w).sum(dim=-1)).clamp(0.0, 1.0)
      alpha = torch.clamp((0.68 - d_front) / 0.50, 0.0, 1.0) * torch.clamp(
        into_obs / 0.22, 0.0, 1.0
      )

      t_left = torch.stack([-n_obs[:, 1], n_obs[:, 0]], dim=-1)
      t_right = torch.stack([n_obs[:, 1], -n_obs[:, 0]], dim=-1)
      pref = u_goal_w + 0.22 * fwd_w
      pick_left = ((t_left * pref).sum(dim=-1) >= (t_right * pref).sum(dim=-1)).unsqueeze(-1)
      t_best = torch.where(pick_left, t_left, t_right).detach()

      raw_flow = (1.0 - 0.85 * alpha.unsqueeze(-1)) * u_goal_w + (
        0.85 * alpha.unsqueeze(-1)
      ) * t_best
      u_flow_w = raw_flow / torch.sqrt((raw_flow * raw_flow).sum(dim=-1, keepdim=True) + 1e-6)

      v_xy_w = quat_apply(aux_state[:, 3:7], v_b)[:, :2]
      des_vel_w = (v_target * moving).unsqueeze(-1) * u_flow_w
      lin_err = ((v_xy_w - des_vel_w) ** 2).sum(dim=-1)
      rew_lin = rc.track_lin_vel_weight * torch.exp(-lin_err / (rc.track_lin_vel_std**2))

      rew_prog = (
        rc.goal_progress_weight
        * torch.clamp((v_xy_w * u_goal_w).sum(dim=-1), -0.3, 1.25)
        * moving
      )

      cos_align = (fwd_w * u_flow_w).sum(dim=-1)
      rew_head = rc.track_ang_vel_weight * torch.exp(-(1.0 - cos_align) / 0.32)
      rew_stand_yaw = rc.track_ang_vel_weight * torch.exp(-(w_b[:, 2] ** 2) / 0.25)
      rew_ang = moving * rew_head + (1.0 - moving) * rew_stand_yaw

      pen_back = rc.backward_vel_penalty * moving * (F.relu(-v_b[:, 0] - 0.05) ** 2)
      pen_obs = rc.obstacle_margin_penalty * (
        F.relu(rc.obstacle_margin_m - clear_s) ** 2
      ).sum(dim=-1)
      cmd_speed = v_target
    else:
      lin_err = ((v_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=-1)
      rew_lin = rc.track_lin_vel_weight * torch.exp(-lin_err / (rc.track_lin_vel_std**2))

      ang_err = (w_b[:, 2] - cmd[:, 2]) ** 2
      rew_ang = rc.track_ang_vel_weight * torch.exp(-ang_err / (rc.track_ang_vel_std**2))
      cmd_speed = torch.sqrt((cmd[:, :2] ** 2).sum(dim=-1) + 0.25 * (cmd[:, 2] ** 2) + 1e-6)

    # Terrain-relative base height & upright posture
    h_err = (z_rel - self.spec.nominal_base_height) ** 2
    rew_h = rc.base_height_weight * torch.exp(-h_err / (rc.base_height_std**2))

    tilt_sq = (g_b[:, :2] ** 2).sum(dim=-1)
    rew_up = rc.upright_weight * torch.exp(-tilt_sq / (rc.upright_std**2))

    stand_scale = torch.where(cmd_speed < 0.08, 3.0, 1.0)
    q_err = (((qj - self.representation.default_joint_pos) ** 2) * self.posture_weights).mean(
      dim=-1
    )
    rew_pose = rc.posture_weight * torch.exp(-stand_scale * q_err / 0.25)

    # Differentiable FK foot-terrain stair clearance, anti-slip & foot-obstacle avoidance
    feet_pos_w, feet_vel_w = self.representation.feet_pos_vel_w(aux_state, rep_state)
    stair_z = self.terrain_map.query_points(feet_pos_w[..., :2])
    foot_clear = (feet_pos_w[..., 2] - stair_z) - self.spec.foot_radius
    foot_speed_xy = torch.sqrt(feet_vel_w[..., 0] ** 2 + feet_vel_w[..., 1] ** 2 + 1e-6)

    moving_mask = (cmd_speed > 0.08).float().unsqueeze(-1)
    swing_clear = foot_clear
    if rc.swing_clearance_lookahead_m > 0.0:
      dir_xy = (feet_vel_w[..., :2] / foot_speed_xy.unsqueeze(-1)).detach()
      ahead_z = self.terrain_map.query_points(
        feet_pos_w[..., :2] + rc.swing_clearance_lookahead_m * dir_xy
      )
      swing_clear = (feet_pos_w[..., 2] - torch.maximum(stair_z, ahead_z)) - self.spec.foot_radius
    clearance_deficit = F.relu(self.target_clearance - swing_clear)
    pen_clearance = rc.swing_clearance_penalty * (
      moving_mask * foot_speed_xy * (clearance_deficit**2)
    ).sum(dim=-1)

    contact_prob = torch.sigmoid((0.020 - foot_clear) / 0.008)
    pen_slip = rc.stance_slip_penalty * (
      contact_prob * (feet_vel_w[..., 0] ** 2 + feet_vel_w[..., 1] ** 2)
    ).sum(dim=-1)

    if self.is_goal_mode and self.terrain_map.has_obstacles:
      feet_esdf = self.terrain_map.query_esdf(feet_pos_w[..., :2])
      pen_obs = pen_obs + 4.5 * (F.relu(0.06 - feet_esdf) ** 2).sum(dim=-1)

    # Smoothness & joint limits
    pen_ang_xy = rc.ang_vel_xy_penalty * (w_b[:, :2] ** 2).sum(dim=-1)
    pen_vz = rc.vert_vel_penalty * (v_b[:, 2] ** 2)
    pen_act_rate = rc.action_rate_penalty * ((actions - last_actions) ** 2).sum(dim=-1)
    pen_act_l2 = rc.action_l2_penalty * (actions**2).sum(dim=-1)
    pen_jv = rc.joint_vel_penalty * (vj**2).sum(dim=-1)

    lo, hi = self.soft_joint_limits.unbind(-1)
    pen_jlim = rc.joint_limit_penalty * (F.relu(lo - qj) + F.relu(qj - hi)).sum(dim=-1)

    total = (
      rew_lin
      + rew_ang
      + rew_prog
      + rew_h
      + rew_up
      + rew_pose
      - pen_clearance
      - pen_slip
      - pen_obs
      - pen_back
      - pen_ang_xy
      - pen_vz
      - pen_act_rate
      - pen_act_l2
      - pen_jv
      - pen_jlim
    )
    return self.dt * total
