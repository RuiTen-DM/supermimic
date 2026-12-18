"""ONNX & deployment metadata exporter for multi-size Unitree quadruped perceptive policies."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv

from supermimic.quad.quad_models import GruPerceptiveActor, SpatialPerceptiveActor
from supermimic.quad.robots import QuadRobotSpec
from supermimic.utils.helpers import extract_action_scale_offset

AnyQuadActor = GruPerceptiveActor | SpatialPerceptiveActor


class _FlatQuadOnnxWrapper(nn.Module):
  """Deploy graph for blind/flat quadruped locomotion: ``(proprio, cmd, h_in) -> (actions, h_out)``."""

  def __init__(self, actor: AnyQuadActor) -> None:
    super().__init__()
    self.actor = actor

  def forward(
    self, proprio: torch.Tensor, cmd: torch.Tensor, h_in: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    empty_cam = torch.zeros(
      (proprio.shape[0], 0), dtype=proprio.dtype, device=proprio.device
    )
    return self.actor(proprio, cmd, empty_cam, h_in)


class _PerceptiveQuadOnnxWrapper(nn.Module):
  """Deploy graph for perceptive stair & avoidance locomotion: ``(proprio, cmd, cam_scan, h_in) -> (actions, h_out)``."""

  def __init__(self, actor: AnyQuadActor) -> None:
    super().__init__()
    self.actor = actor

  def forward(
    self,
    proprio: torch.Tensor,
    cmd: torch.Tensor,
    cam_scan: torch.Tensor,
    h_in: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return self.actor(proprio, cmd, cam_scan, h_in)


def export_actor_onnx_file(actor: AnyQuadActor, onnx_file: Path | str) -> list[str]:
  """Write the deploy ONNX graph of ``actor`` (batch 1, opset 18) and return its input names."""
  actor_cpu = copy.deepcopy(actor).cpu().eval()
  p_dummy = torch.zeros(1, actor_cpu.proprio_dim)
  c_dummy = torch.zeros(1, actor_cpu.cmd_dim)
  h_dummy = torch.zeros(1, actor_cpu.gru_hidden_dim)

  if actor_cpu.cam_scan_dim > 0:
    wrapper: nn.Module = _PerceptiveQuadOnnxWrapper(actor_cpu).eval()
    cam_dummy = torch.zeros(1, actor_cpu.cam_scan_dim)
    inputs = (p_dummy, c_dummy, cam_dummy, h_dummy)
    in_names = ["proprio", "cmd", "cam_scan", "h_in"]
  else:
    wrapper = _FlatQuadOnnxWrapper(actor_cpu).eval()
    inputs = (p_dummy, c_dummy, h_dummy)
    in_names = ["proprio", "cmd", "h_in"]

  torch.onnx.export(
    wrapper,
    inputs,
    str(onnx_file),
    export_params=True,
    opset_version=18,
    input_names=in_names,
    output_names=["actions", "h_out"],
    dynamic_axes={},
    dynamo=False,
  )
  return in_names


def export_quad_actor_onnx(
  actor: AnyQuadActor,
  env: ManagerBasedRlEnv,
  spec: QuadRobotSpec,
  out_dir: Path | str,
  run_name: str,
  is_goal_mode: bool = False,
) -> list[str]:
  """Export ``policy_quad_deploy.onnx`` plus self-contained ``deploy_meta.json``.

  Targets NVIDIA Jetson Orin Nano 8GB (TensorRT FP16/INT8 via ``trtexec`` or ``onnxruntime-gpu``).
  """
  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  actor_cpu = copy.deepcopy(actor).cpu().eval()

  onnx_file = out_path / "policy_quad_deploy.onnx"
  in_names = export_actor_onnx_file(actor_cpu, onnx_file)

  robot = env.scene["robot"]
  scale, offset = extract_action_scale_offset(env)
  spatial_chw = getattr(actor_cpu, "spatial_cam_chw", None)
  model_size = getattr(actor_cpu, "model_size", "legacy_v1")
  deploy_params = getattr(actor_cpu, "deploy_parameters", None)
  param_count = (
    int(deploy_params())
    if callable(deploy_params)
    else sum(p.numel() for p in actor_cpu.parameters())
  )

  if actor_cpu.cam_scan_dim == 0:
    cam_spec = None
  elif spatial_chw is not None:
    cam_spec = {
      "lever_m_in_base": list(spec.head_cam_lever_m),
      "grid_size_xy_m": list(spec.spatial_cam_grid_size),
      "grid_offset_xy_m": list(spec.spatial_cam_grid_offset),
      "grid_resolution_m": spec.spatial_cam_grid_resolution,
      "spatial_chw": list(spatial_chw),
      "channels": [
        "0: (surface_z - base_z) / 1.5 in [-1, 1]",
        "1: non_climbable_obstacle_prob in [0, 1]",
        "2: camera_line_of_sight_vis_mask in {0, 1}",
      ],
    }
  else:
    cam_spec = {
      "lever_m_in_base": list(spec.head_cam_lever_m),
      "grid_size_xy_m": list(spec.cam_grid_size),
      "grid_offset_xy_m": list(spec.cam_grid_offset),
      "grid_resolution_m": spec.cam_grid_resolution,
      "spatial_chw": None,
      "height_normalization": "(base_z - terrain_hit_z) / 5.0",
    }

  meta = {
    "run_name": run_name,
    "robot_name": spec.name,
    "target_hardware": "NVIDIA Jetson Orin Nano 8GB (RJ45 unitree_sdk2 LowCmd)",
    "actor_architecture": actor_cpu.__class__.__name__,
    "model_size": model_size,
    "actor_parameters": param_count,
    "actor_parameters_millions": round(param_count / 1e6, 3),
    "control_dt_s": float(env.step_dt),
    "control_hz": round(1.0 / float(env.step_dt), 2),
    "joint_names": list(robot.joint_names),
    "default_joint_pos": robot.data.default_joint_pos[0].detach().cpu().tolist(),
    "action_scale": scale.squeeze(0).detach().cpu().tolist(),
    "action_offset": offset.squeeze(0).detach().cpu().tolist(),
    "proprio_dim": actor_cpu.proprio_dim,
    "proprio_layout": [
      "projected_gravity(3)",
      "base_ang_vel(3)",
      "joint_pos_rel(12)",
      "joint_vel(12)",
      "last_raw_action(12)",
    ],
    "command_mode": "local_goal_direction" if is_goal_mode else "body_twist",
    "cmd_dim": actor_cpu.cmd_dim,
    "cmd_layout": (
      ["goal_dir_x_body", "goal_dir_y_body", "desired_speed_mps"]
      if is_goal_mode
      else ["lin_vel_x_body", "lin_vel_y_body", "ang_vel_z_body"]
    ),
    "gru_hidden_dim": actor_cpu.gru_hidden_dim,
    "perceptive": actor_cpu.cam_scan_dim > 0,
    "cam_scan_dim": actor_cpu.cam_scan_dim,
    "training_terrain_head_dim": getattr(actor_cpu, "terrain_pred_dim", 0),
    "head_camera_spec": cam_spec,
    "onnx_inputs": in_names,
    "onnx_outputs": ["actions", "h_out"],
  }
  meta_file = out_path / "deploy_meta.json"
  with open(meta_file, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

  return [str(onnx_file), str(meta_file)]
