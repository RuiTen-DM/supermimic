"""Terrain-aware representation, multi-size spatial perceptive actors (S/M/L/XL), and world models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import mujoco
import numpy as np
import torch
import torch.nn as nn
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse

from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.quad.robots import QuadRobotSpec
from supermimic.quad.terrain_map import DifferentiableTerrainMap
from supermimic.utils.gencoord_helpers import (
  decompose_rep_state,
  decompose_state,
  rep_state_dim_from_num_joints,
)
from supermimic.utils.helpers import quat_integrate

QuadModelSize = Literal["small", "medium", "large", "xl"]


@dataclass(frozen=True)
class QuadModelPreset:
  """Multi-size parameter preset targeting Jetson Orin Nano 8GB deployment."""

  name: QuadModelSize
  cnn_stem_dim: int
  cnn_embed_dim: int
  cnn_num_blocks: int
  attn_num_queries: int
  attn_num_heads: int
  attn_out_dim: int
  gru_num_layers: int
  gru_hidden_dim: int
  actor_mlp_dims: tuple[int, ...]
  wm_cnn_dim: int
  dynamics_hidden_dims: tuple[int, ...]
  critic_hidden_dims: tuple[int, ...]


MODEL_SIZE_PRESETS: dict[QuadModelSize, QuadModelPreset] = {
  "small": QuadModelPreset(
    name="small",
    cnn_stem_dim=32,
    cnn_embed_dim=64,
    cnn_num_blocks=1,
    attn_num_queries=2,
    attn_num_heads=4,
    attn_out_dim=128,
    gru_num_layers=1,
    gru_hidden_dim=256,
    actor_mlp_dims=(512, 256, 128),
    wm_cnn_dim=64,
    dynamics_hidden_dims=(1024, 1024, 1024, 512),
    critic_hidden_dims=(512, 256, 128),
  ),
  "medium": QuadModelPreset(
    name="medium",
    cnn_stem_dim=64,
    cnn_embed_dim=160,
    cnn_num_blocks=2,
    attn_num_queries=4,
    attn_num_heads=4,
    attn_out_dim=256,
    gru_num_layers=2,
    gru_hidden_dim=384,
    actor_mlp_dims=(640, 384, 192),
    wm_cnn_dim=128,
    dynamics_hidden_dims=(1536, 1536, 1536, 768),
    critic_hidden_dims=(768, 512, 256),
  ),
  "large": QuadModelPreset(
    name="large",
    cnn_stem_dim=112,
    cnn_embed_dim=256,
    cnn_num_blocks=4,
    attn_num_queries=6,
    attn_num_heads=8,
    attn_out_dim=384,
    gru_num_layers=3,
    gru_hidden_dim=512,
    actor_mlp_dims=(1024, 512, 256),
    wm_cnn_dim=192,
    dynamics_hidden_dims=(2048, 2048, 2048, 1024),
    critic_hidden_dims=(1024, 768, 512),
  ),
  "xl": QuadModelPreset(
    name="xl",
    cnn_stem_dim=160,
    cnn_embed_dim=384,
    cnn_num_blocks=5,
    attn_num_queries=8,
    attn_num_heads=8,
    attn_out_dim=512,
    gru_num_layers=3,
    gru_hidden_dim=704,
    actor_mlp_dims=(1536, 1024, 512),
    wm_cnn_dim=256,
    dynamics_hidden_dims=(2560, 2560, 2560, 1280),
    critic_hidden_dims=(1280, 1024, 512),
  ),
}


class QuadTerrainRepresentation(nn.Module):
  """Altitude-invariant generalized-coordinate representation for 3D terrain & obstacles."""

  LOSS_WEIGHT_CONFIG = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  PROPRIO_NOISE = {
    "projected_gravity": 0.05,
    "base_ang_vel": 0.20,
    "joint_pos": 0.015,
    "joint_vel": 1.00,
    "actions": 0.0,
  }

  def __init__(
    self,
    num_joints: int,
    dt: float,
    decimation: int,
    default_joint_pos: torch.Tensor,
    terrain_map: DifferentiableTerrainMap,
    mj_model: mujoco.MjModel,
    robot_entity,
    spec: QuadRobotSpec,
    device: str = "cuda:0",
  ) -> None:
    super().__init__()
    self.num_joints = num_joints
    self.full_state_dim = 13 + 2 * num_joints
    self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
    self.prediction_dim = 6 + num_joints
    self.dt = dt
    self.substep_coeff = (decimation + 1) / (2 * decimation)
    self.terrain_map = terrain_map
    self.spec = spec

    self.register_buffer("default_joint_pos", default_joint_pos.clone().float())

    self.proprio_widths = [3, 3, num_joints, num_joints, num_joints]
    self.proprio_dim = sum(self.proprio_widths)
    noise_bounds = torch.cat(
      [
        torch.full((w,), h, device=device, dtype=torch.float32)
        for w, h in zip(self.proprio_widths, self.PROPRIO_NOISE.values(), strict=True)
      ]
    )
    self.register_buffer("proprio_noise_bounds", noise_bounds, persistent=False)

    calf_rows = [robot_entity.body_names.index(name) for name in spec.calf_body_names]
    self.calf_fk = ForwardKinematics(
      mj_model=mj_model,
      body_ids=robot_entity.indexing.body_ids,
      joint_q_adr=robot_entity.indexing.joint_q_adr,
      body_rows=torch.tensor(calf_rows, dtype=torch.long),
      dtype=torch.float32,
      device=device,
    )
    foot_offsets = []
    for s_name in spec.foot_site_names:
      try:
        sid = mj_model.site(f"robot/{s_name}").id
      except KeyError:
        sid = mj_model.site(s_name).id
      foot_offsets.append(mj_model.site_pos[sid].copy())

    self.register_buffer(
      "foot_offsets_calf",
      torch.from_numpy(np.asarray(foot_offsets, dtype=np.float32)).to(device),
    )

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., :7]

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    orig_shape = full_state.shape[:-1]
    flat = full_state.reshape(-1, self.full_state_dim)
    root_pos, root_quat, qj, root_lin_vel, root_ang_vel, vj = decompose_state(flat)

    terrain_z = self.terrain_map.query_points(root_pos[..., :2]).unsqueeze(-1)
    z_rel = root_pos[..., 2:3] - terrain_z

    world_down = torch.zeros_like(root_lin_vel)
    world_down[..., 2] = -1.0
    g_b = quat_apply_inverse(root_quat, world_down)
    v_b = quat_apply_inverse(root_quat, root_lin_vel)
    w_b = quat_apply_inverse(root_quat, root_ang_vel)

    rep = torch.cat([z_rel, g_b, v_b, w_b, qj, vj], dim=-1)
    return rep.reshape(*orig_shape, self.rep_state_dim)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    n_j = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + n_j]

    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)

    next_terrain_z = self.terrain_map.query_points(next_root_pos[..., :2]).unsqueeze(-1)
    next_z_rel = next_root_pos[..., 2:3] - next_terrain_z

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [next_z_rel, next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      dim=-1,
    )
    return next_aux, next_rep

  def feet_pos_vel_w(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable world-frame 3D position and linear velocity of the 4 feet ``(B, 4, 3)``."""
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    calf_pos_w, calf_quat_w, calf_lin_vel_w, calf_ang_vel_w = self.calf_fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    offset_b = self.foot_offsets_calf.unsqueeze(0).expand_as(calf_pos_w)
    offset_w = quat_apply(calf_quat_w.reshape(-1, 4), offset_b.reshape(-1, 3)).view_as(
      calf_pos_w
    )
    feet_pos_w = calf_pos_w + offset_w
    feet_vel_w = calf_lin_vel_w + torch.linalg.cross(calf_ang_vel_w, offset_w, dim=-1)
    return feet_pos_w, feet_vel_w

  def synth_proprio(
    self,
    rep_state: torch.Tensor,
    last_action: torch.Tensor,
    encoder_bias: torch.Tensor | None = None,
    noisy: bool = True,
  ) -> torch.Tensor:
    _, g_b, _, w_b, qj, vj = decompose_rep_state(rep_state)
    qj_rel = qj - self.default_joint_pos
    if encoder_bias is not None:
      qj_rel = qj_rel + encoder_bias
    obs = torch.cat([g_b, w_b, qj_rel, vj, last_action], dim=-1)
    if noisy:
      obs = obs + ((torch.rand_like(obs) * 2 - 1) * self.proprio_noise_bounds).detach()
    return obs

  def add_proprio_noise(self, proprio: torch.Tensor) -> torch.Tensor:
    return proprio + (
      (torch.rand_like(proprio) * 2 - 1) * self.proprio_noise_bounds
    ).detach()

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
    rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
    return {
      "root_pos": aux_state[..., :3],
      "root_ori": rot * math.sqrt(0.5),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }


class _SpatialTransformerBlock2d(nn.Module):
  """Pre-LN 2D Spatial Self-Attention + FFN block (pure Tensor-Core GEMM, 100% ONNX/TRT native)."""

  def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 4) -> None:
    super().__init__()
    assert dim % num_heads == 0
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    self.scale = self.head_dim**-0.5

    self.norm1 = nn.LayerNorm(dim)
    self.qkv = nn.Linear(dim, 3 * dim, bias=False)
    self.proj = nn.Linear(dim, dim)

    self.norm2 = nn.LayerNorm(dim)
    self.fc1 = nn.Linear(dim, dim * mlp_ratio)
    self.act = nn.GELU()
    self.fc2 = nn.Linear(dim * mlp_ratio, dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, n, d = x.shape
    # Split q / k / v along the channel axis (same values as view(b, n, 3, H, Dh)[:, :, i]).
    # The 5D view + index form exports as Reshape -> Gather, which TensorRT 10.3 (JetPack 6,
    # Orin) fuses into a wrong result; Split + 4D Reshape builds correctly.
    q, k, v = (
      t.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
      for t in self.qkv(self.norm1(x)).split(d, dim=-1)
    )
    attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1).to(dtype=v.dtype)
    ctx = (attn @ v).transpose(1, 2).reshape(b, n, d)
    x = x + self.proj(ctx)
    x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
    return x


class SpatialMapEncoder2d(nn.Module):
  """Pure Tensor-Core 2D Coord-Patch + Neighbor-Shift + Spatial Transformer encoder.

  Preserves every 6cm sub-pixel inside 4x4 spatial patches, mixes 2D 4-connected neighbors
  via zero-copy tensor shifts, and applies global 2D self-attention across all patches—running
  entirely on bfloat16 Tensor-Core GEMMs without cuDNN or col2im atomicAdd bottlenecks.
  """

  def __init__(
    self,
    in_channels: int,
    grid_hw: tuple[int, int],
    stem_dim: int,
    embed_dim: int,
    num_blocks: int,
    patch_size: int = 4,
  ) -> None:
    super().__init__()
    self.in_channels = in_channels
    self.h_y, self.w_x = grid_hw
    self.patch_size = patch_size
    assert self.h_y % patch_size == 0 and self.w_x % patch_size == 0
    self.hp = self.h_y // patch_size
    self.wp = self.w_x // patch_size
    self.num_tokens = self.hp * self.wp

    xs = torch.linspace(-1.0, 1.0, self.w_x, dtype=torch.float32)
    ys = torch.linspace(-1.0, 1.0, self.h_y, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    coord = torch.stack([gx, gy], dim=0).unsqueeze(0)  # [1, 2, H, W]
    self.register_buffer("coord_grid", coord, persistent=False)

    patch_in_dim = (in_channels + 2) * patch_size * patch_size
    self.patch_stem = nn.Linear(patch_in_dim, stem_dim)
    self.stem_norm = nn.LayerNorm(stem_dim)
    self.neighbor_fuse = nn.Linear(5 * stem_dim, embed_dim)
    self.fuse_norm = nn.LayerNorm(embed_dim)
    self.act = nn.GELU()

    heads = 8 if embed_dim % 8 == 0 else 4
    self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, embed_dim) * 0.02)
    self.blocks = nn.ModuleList(
      [_SpatialTransformerBlock2d(embed_dim, num_heads=heads) for _ in range(num_blocks)]
    )
    self.norm_out = nn.LayerNorm(embed_dim)

  def forward(self, scan_flat: torch.Tensor) -> torch.Tensor:
    b = scan_flat.shape[0]
    p = self.patch_size
    img = scan_flat.view(b, self.in_channels, self.h_y, self.w_x)
    coords = self.coord_grid.expand(b, -1, -1, -1).to(dtype=img.dtype)
    x = torch.cat([img, coords], dim=1)  # [B, C+2, H, W]

    # Reshape into 2D grid of fine 4x4 patches: [B, Hp, Wp, (C+2)*16]
    x = x.view(b, self.in_channels + 2, self.hp, p, self.wp, p)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, self.hp, self.wp, -1)
    s = self.act(self.stem_norm(self.patch_stem(x)))  # [B, Hp, Wp, stem_dim]

    # Zero-copy 2D 4-neighbor spatial shift mixing (up, down, left, right)
    z_row = torch.zeros_like(s[:, :1, :, :])
    z_col = torch.zeros_like(s[:, :, :1, :])
    s_up = torch.cat([z_row, s[:, :-1, :, :]], dim=1)
    s_dn = torch.cat([s[:, 1:, :, :], z_row], dim=1)
    s_lf = torch.cat([z_col, s[:, :, :-1, :]], dim=2)
    s_rt = torch.cat([s[:, :, 1:, :], z_col], dim=2)
    nbr = torch.cat([s, s_up, s_dn, s_lf, s_rt], dim=-1).reshape(b, self.num_tokens, -1)

    tokens = self.act(self.fuse_norm(self.neighbor_fuse(nbr))) + self.pos_embed.to(dtype=s.dtype)
    for blk in self.blocks:
      tokens = blk(tokens)
    return self.norm_out(tokens)


class ProprioSpatialCrossAttention(nn.Module):
  """Proprio- & goal-conditioned multi-head cross-attention over 2D spatial obstacle tokens."""

  def __init__(
    self,
    cond_dim: int,
    token_dim: int,
    num_queries: int,
    num_heads: int,
    out_dim: int,
  ) -> None:
    super().__init__()
    assert token_dim % num_heads == 0
    self.num_queries = num_queries
    self.num_heads = num_heads
    self.head_dim = token_dim // num_heads
    self.token_dim = token_dim
    self.scale = self.head_dim**-0.5

    self.q_gen = nn.Linear(cond_dim, num_queries * token_dim)
    self.q_norm = nn.LayerNorm(token_dim)
    self.kv_proj = nn.Linear(token_dim, 2 * token_dim, bias=False)
    self.attn_proj = nn.Linear(token_dim, token_dim)
    self.ffn_norm = nn.LayerNorm(token_dim)
    self.ffn1 = nn.Linear(token_dim, token_dim * 2)
    self.ffn2 = nn.Linear(token_dim * 2, token_dim)
    self.act = nn.GELU()
    self.out_proj = nn.Linear(num_queries * token_dim, out_dim)
    self.out_norm = nn.LayerNorm(out_dim)

  def forward(self, cond: torch.Tensor, spatial_tokens: torch.Tensor) -> torch.Tensor:
    b, n_tok, _ = spatial_tokens.shape
    q = self.q_norm(self.q_gen(cond).view(b, self.num_queries, self.token_dim))
    # [B, H, N, Dh] each; split instead of a 5D view + index (see _SpatialTransformerBlock2d).
    k, v = (
      t.reshape(b, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
      for t in self.kv_proj(spatial_tokens).split(self.token_dim, dim=-1)
    )
    qh = q.view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, Q, Dh]

    scores = (qh @ k.transpose(-2, -1)) * self.scale
    attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
    ctx = (attn @ v).transpose(1, 2).reshape(b, self.num_queries, self.token_dim)
    q = q + self.attn_proj(ctx)
    q = q + self.ffn2(self.act(self.ffn1(self.ffn_norm(q))))
    pooled = self.out_norm(self.out_proj(q.reshape(b, self.num_queries * self.token_dim)))
    return self.act(pooled)


class PerceptiveDynamics(nn.Module):
  """Differentiable forward dynamics conditioned on privileged local terrain & obstacle ESDF."""

  def __init__(
    self,
    representation: QuadTerrainRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    terrain_scan_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024, 512),
    spatial_wm_chw: tuple[int, int, int] | None = None,
    wm_cnn_dim: int = 128,
  ) -> None:
    super().__init__()
    self.representation = representation
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.terrain_scan_dim = terrain_scan_dim
    self.spatial_wm_chw = spatial_wm_chw
    self.dt = representation.dt

    self.register_buffer("action_scale", action_scale.clone().float())
    self.register_buffer("action_offset", action_offset.clone().float())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    if terrain_scan_dim > 0 and spatial_wm_chw is not None:
      c_wm, h_wm, w_wm = spatial_wm_chw
      assert c_wm * h_wm * w_wm == terrain_scan_dim
      self.wm_spatial_enc: SpatialMapEncoder2d | None = SpatialMapEncoder2d(
        in_channels=c_wm,
        grid_hw=(h_wm, w_wm),
        stem_dim=max(32, wm_cnn_dim // 2),
        embed_dim=wm_cnn_dim,
        num_blocks=1,
      )
      self.wm_pool = nn.Linear(self.wm_spatial_enc.num_tokens * wm_cnn_dim, wm_cnn_dim * 2)
      self.wm_pool_norm = nn.LayerNorm(wm_cnn_dim * 2)
      self.wm_act = nn.GELU()
      scan_feat_dim = wm_cnn_dim * 2
    else:
      self.wm_spatial_enc = None
      scan_feat_dim = terrain_scan_dim

    in_dim = self.num_rep_state + num_actions + sim_ctx_dim + scan_feat_dim
    self.mlp = build_mlp(in_dim, hidden_dims, output_dim=representation.prediction_dim)

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    terrain_scan: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_norm = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    with torch.autocast("cuda", torch.bfloat16, enabled=rep_state.is_cuda):
      parts = [state_norm, action_norm, sim_ctx]
      if self.terrain_scan_dim > 0:
        if self.wm_spatial_enc is not None:
          toks = self.wm_spatial_enc(terrain_scan).flatten(1)
          t_feat = self.wm_act(self.wm_pool_norm(self.wm_pool(toks)))
          parts.append(t_feat)
        else:
          parts.append(terrain_scan)
      x = torch.cat(parts, dim=-1)
      prediction = self.mlp(x).float()
    return self.representation.apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    return [self.state_normalizer, self.action_normalizer]


class PureLayerNormGRUCell(nn.Module):
  """Pure-PyTorch LayerNorm GRU cell: 100% ``torch.compile``, CUDA-Graph, and TensorRT safe."""

  def __init__(self, input_dim: int, hidden_dim: int) -> None:
    super().__init__()
    self.hidden_dim = hidden_dim
    self.x_proj = nn.Linear(input_dim, 3 * hidden_dim, bias=False)
    self.h_proj = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
    self.ln_x = nn.LayerNorm(3 * hidden_dim)
    self.ln_h = nn.LayerNorm(3 * hidden_dim)

  def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    gx = self.ln_x(self.x_proj(x))
    gh = self.ln_h(self.h_proj(h))
    xr, xz, xn = gx.chunk(3, dim=-1)
    hr, hz, hn = gh.chunk(3, dim=-1)
    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    n = torch.tanh(xn + r * hn)
    return (1.0 - z) * n + z * h


class StackedLayerNormGRU(nn.Module):
  """Multi-layer residual LayerNorm-GRU packing states into ``[B, num_layers * hidden_dim]``."""

  def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1) -> None:
    super().__init__()
    self.hidden_dim = hidden_dim
    self.num_layers = num_layers
    self.total_hidden_dim = num_layers * hidden_dim
    cells: list[PureLayerNormGRUCell] = []
    for layer_idx in range(num_layers):
      c_in = input_dim if layer_idx == 0 else hidden_dim
      cells.append(PureLayerNormGRUCell(c_in, hidden_dim))
    self.cells = nn.ModuleList(cells)

  def forward(self, x: torch.Tensor, h_packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h_slices = h_packed.chunk(self.num_layers, dim=-1)
    next_slices: list[torch.Tensor] = []
    curr = x
    for idx, cell in enumerate(self.cells):
      nh = cell(curr, h_slices[idx])
      curr = nh if idx == 0 else (curr + nh)
      next_slices.append(nh)
    return curr, torch.cat(next_slices, dim=-1)


class SpatialPerceptiveActor(nn.Module):
  """Multi-size (S/M/L/XL) 2D-Spatial + Cross-Attention + Stacked-GRU locomotion & avoidance policy.

  Shares the exact deployment signature ``(proprio, cmd, cam_scan, h_in) -> (actions, h_out)``
  with ``GruPerceptiveActor`` across all sizes (`0.85M` -> `3.7M` -> `11.5M` -> `26.6M`).
  """

  def __init__(
    self,
    proprio_dim: int,
    cmd_dim: int,
    cam_scan_dim: int,
    action_dim: int,
    spatial_cam_chw: tuple[int, int, int] | None = None,
    model_size: QuadModelSize = "medium",
    terrain_pred_dim: int = 0,
    gated_fusion: bool = False,
  ) -> None:
    """``terrain_pred_dim > 0`` adds a training-only head that predicts the privileged local
    height map from the GRU state (auxiliary loss); it is not part of ``forward`` or the ONNX.
    ``gated_fusion`` multiplies the camera embedding fed to the action decoder by a sigmoid gate
    computed from the GRU output (the attentional gate of Miki et al. 2022), so the recurrent
    belief can discount a camera map that disagrees with what the legs feel."""
    super().__init__()
    preset = MODEL_SIZE_PRESETS[model_size]
    self.model_size = model_size
    self.proprio_dim = proprio_dim
    self.cmd_dim = cmd_dim
    self.cam_scan_dim = cam_scan_dim
    self.action_dim = action_dim
    self.spatial_cam_chw = spatial_cam_chw
    self.terrain_pred_dim = terrain_pred_dim

    self.proprio_normalizer = _CudaGraphNormalization(proprio_dim)
    self.cmd_normalizer = _CudaGraphNormalization(cmd_dim)

    cond_dim = proprio_dim + cmd_dim
    if cam_scan_dim > 0 and spatial_cam_chw is not None:
      c_in, h_in, w_in = spatial_cam_chw
      assert c_in * h_in * w_in == cam_scan_dim
      self.spatial_encoder: SpatialMapEncoder2d | None = SpatialMapEncoder2d(
        in_channels=c_in,
        grid_hw=(h_in, w_in),
        stem_dim=preset.cnn_stem_dim,
        embed_dim=preset.cnn_embed_dim,
        num_blocks=preset.cnn_num_blocks,
      )
      self.cross_attn: ProprioSpatialCrossAttention | None = ProprioSpatialCrossAttention(
        cond_dim=cond_dim,
        token_dim=preset.cnn_embed_dim,
        num_queries=preset.attn_num_queries,
        num_heads=preset.attn_num_heads,
        out_dim=preset.attn_out_dim,
      )
      self.cam_fallback: nn.Sequential | None = None
      self.cam_normalizer: _CudaGraphNormalization | None = None
      feat_dim = cond_dim + preset.attn_out_dim
    elif cam_scan_dim > 0:
      self.spatial_encoder = None
      self.cross_attn = None
      self.cam_normalizer = _CudaGraphNormalization(cam_scan_dim)
      self.cam_fallback = build_mlp(
        cam_scan_dim, (preset.cnn_embed_dim,), output_dim=preset.attn_out_dim
      )
      feat_dim = cond_dim + preset.attn_out_dim
    else:
      self.spatial_encoder = None
      self.cross_attn = None
      self.cam_normalizer = None
      self.cam_fallback = None
      feat_dim = cond_dim

    self.gru_stack = StackedLayerNormGRU(
      input_dim=feat_dim,
      hidden_dim=preset.gru_hidden_dim,
      num_layers=preset.gru_num_layers,
    )
    self.gru_hidden_dim = self.gru_stack.total_hidden_dim
    self.decoder = build_mlp(
      preset.gru_hidden_dim + feat_dim,
      preset.actor_mlp_dims,
      output_dim=action_dim,
    )
    self.cam_gate: nn.Sequential | None = None
    if gated_fusion and self.cross_attn is not None:
      self.cam_gate = build_mlp(preset.gru_hidden_dim, (64, 64), output_dim=preset.attn_out_dim)
    self.terrain_head: nn.Sequential | None = (
      build_mlp(self.gru_hidden_dim, (256,), output_dim=terrain_pred_dim)
      if terrain_pred_dim > 0
      else None
    )

  def predict_terrain(self, h: torch.Tensor) -> torch.Tensor:
    """Predict the local height map ``[B, terrain_pred_dim]`` from the packed GRU state."""
    assert self.terrain_head is not None, "Actor was built without a terrain prediction head."
    return self.terrain_head(h)

  def deploy_parameters(self) -> int:
    """Parameter count of the deployed graph (excludes the training-only terrain head)."""
    head = sum(p.numel() for p in self.terrain_head.parameters()) if self.terrain_head else 0
    return sum(p.numel() for p in self.parameters()) - head

  def forward(
    self,
    proprio: torch.Tensor,
    cmd: torch.Tensor,
    cam_scan: torch.Tensor,
    h: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    p_n = self.proprio_normalizer(proprio)
    c_n = self.cmd_normalizer(cmd)
    cond = torch.cat([p_n, c_n], dim=-1)

    cam_emb: torch.Tensor | None = None
    if self.spatial_encoder is not None and self.cross_attn is not None:
      tokens = self.spatial_encoder(cam_scan)
      cam_emb = self.cross_attn(cond, tokens)
      feat = torch.cat([cond, cam_emb], dim=-1)
    elif self.cam_fallback is not None and self.cam_normalizer is not None:
      cam_emb = self.cam_fallback(self.cam_normalizer(cam_scan))
      feat = torch.cat([cond, cam_emb], dim=-1)
    else:
      feat = cond

    top_h, next_h = self.gru_stack(feat, h)
    if self.cam_gate is not None and cam_emb is not None:
      gate = torch.sigmoid(self.cam_gate(top_h))
      feat = torch.cat([cond, gate * cam_emb], dim=-1)
    raw_action = self.decoder(torch.cat([top_h, feat], dim=-1))
    action = 4.0 * torch.tanh(raw_action / 4.0)
    return action, next_h

  @torch.jit.unused
  def update_normalization(
    self, proprio: torch.Tensor, cmd: torch.Tensor, cam_scan: torch.Tensor
  ) -> None:
    self.proprio_normalizer.train()
    self.cmd_normalizer.train()
    self.proprio_normalizer.update(proprio.reshape(-1, self.proprio_dim))
    self.cmd_normalizer.update(cmd.reshape(-1, self.cmd_dim))
    self.proprio_normalizer.eval()
    self.cmd_normalizer.eval()
    if self.cam_normalizer is not None and self.cam_scan_dim > 0:
      self.cam_normalizer.train()
      self.cam_normalizer.update(cam_scan.reshape(-1, self.cam_scan_dim))
      self.cam_normalizer.eval()


class GruPerceptiveActor(nn.Module):
  """Legacy v1 1D-scan recurrent perceptive locomotion policy (kept for v1 checkpoints & tests)."""

  def __init__(
    self,
    proprio_dim: int,
    cmd_dim: int,
    cam_scan_dim: int,
    action_dim: int,
    cam_embed_dim: int = 64,
    gru_hidden_dim: int = 256,
    mlp_hidden_dims: tuple[int, ...] = (512, 256, 128),
  ) -> None:
    super().__init__()
    self.proprio_dim = proprio_dim
    self.cmd_dim = cmd_dim
    self.cam_scan_dim = cam_scan_dim
    self.action_dim = action_dim
    self.gru_hidden_dim = gru_hidden_dim
    self.spatial_cam_chw = None
    self.model_size = "legacy_v1"

    self.proprio_normalizer = _CudaGraphNormalization(proprio_dim)
    self.cmd_normalizer = _CudaGraphNormalization(cmd_dim)

    if cam_scan_dim > 0:
      self.cam_normalizer = _CudaGraphNormalization(cam_scan_dim)
      self.cam_encoder = nn.Sequential(
        nn.Linear(cam_scan_dim, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, cam_embed_dim),
        nn.LayerNorm(cam_embed_dim),
        nn.GELU(),
      )
      feat_dim = proprio_dim + cmd_dim + cam_embed_dim
    else:
      self.cam_normalizer = None
      self.cam_encoder = None
      feat_dim = proprio_dim + cmd_dim

    self.gru = PureLayerNormGRUCell(feat_dim, gru_hidden_dim)
    self.decoder = build_mlp(
      gru_hidden_dim + feat_dim, mlp_hidden_dims, output_dim=action_dim
    )

  def forward(
    self,
    proprio: torch.Tensor,
    cmd: torch.Tensor,
    cam_scan: torch.Tensor,
    h: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    p_n = self.proprio_normalizer(proprio)
    c_n = self.cmd_normalizer(cmd)
    if self.cam_scan_dim > 0 and self.cam_encoder is not None and self.cam_normalizer is not None:
      cam_emb = self.cam_encoder(self.cam_normalizer(cam_scan))
      feat = torch.cat([p_n, c_n, cam_emb], dim=-1)
    else:
      feat = torch.cat([p_n, c_n], dim=-1)

    next_h = self.gru(feat, h)
    raw_action = self.decoder(torch.cat([next_h, feat], dim=-1))
    action = 4.0 * torch.tanh(raw_action / 4.0)
    return action, next_h

  @torch.jit.unused
  def update_normalization(
    self, proprio: torch.Tensor, cmd: torch.Tensor, cam_scan: torch.Tensor
  ) -> None:
    self.proprio_normalizer.train()
    self.cmd_normalizer.train()
    self.proprio_normalizer.update(proprio.reshape(-1, self.proprio_dim))
    self.cmd_normalizer.update(cmd.reshape(-1, self.cmd_dim))
    self.proprio_normalizer.eval()
    self.cmd_normalizer.eval()
    if self.cam_scan_dim > 0 and self.cam_normalizer is not None:
      self.cam_normalizer.train()
      self.cam_normalizer.update(cam_scan.reshape(-1, self.cam_scan_dim))
      self.cam_normalizer.eval()
