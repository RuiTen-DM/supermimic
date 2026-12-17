"""Headless evaluation, ONNX parity verification, and EGL MP4 rollout recorder for quadrupeds.

Supports both velocity-commanded tasks (``Flat`` / ``Stairs``) and local-goal / desired-direction
obstacle-avoidance tasks (``Avoid``), as well as all 4 Orin Nano model sizes (``S/M/L/XL``) and
legacy ``v1`` checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import mediapy as media
import mjlab
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks
from supermimic.quad.goal_command import LocalGoalCommand, compute_body_goal_cmd
from supermimic.quad.quad_learners import AnyQuadActor
from supermimic.quad.quad_models import (
  GruPerceptiveActor,
  QuadModelSize,
  QuadTerrainRepresentation,
  SpatialPerceptiveActor,
)
from supermimic.quad.robots import QUAD_SPECS
from supermimic.quad.terrain_map import (
  CameraRayOcclusionLUT,
  DifferentiableTerrainMap,
  corrupt_head_camera_scan,
  make_grid_xy_offsets,
)


@dataclass
class EvalQuadConfig:
  checkpoint_dir: str
  """Local checkpoint directory containing ``actor.pt``, ``deploy_meta.json``, and ``policy_quad_deploy.onnx``."""
  num_envs: int = 12
  num_steps: int = 360
  record_video: bool = True
  video_path: str | None = None
  cmd_vx: float = 0.85
  cmd_vy: float = 0.0
  cmd_wz: float = 0.0
  goal_distance_m: float = 6.0
  goal_angle_deg: float = 0.0
  align_spawn_yaw: bool = True
  terrain_col: int | None = None
  terrain_level: int = 2
  noisy_camera: bool = True
  verify_onnx: bool = True
  device: str | None = None


def verify_onnx_parity(actor: AnyQuadActor, onnx_path: Path) -> float:
  """Check max absolute discrepancy between PyTorch Actor and exported ONNX."""
  import onnxruntime as ort

  actor_cpu = actor.cpu().eval()
  p = torch.randn(1, actor_cpu.proprio_dim)
  c = torch.tensor([[0.85, 0.15, 0.75]])
  h = torch.randn(1, actor_cpu.gru_hidden_dim) * 0.1
  cam = torch.randn(1, actor_cpu.cam_scan_dim).clamp(-1.0, 1.0) * 0.3

  with torch.no_grad():
    pt_act, pt_h = actor_cpu(p, c, cam, h)

  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  feed = {"proprio": p.numpy(), "cmd": c.numpy(), "h_in": h.numpy()}
  if actor_cpu.cam_scan_dim > 0:
    feed["cam_scan"] = cam.numpy()
  ort_act, ort_h = sess.run(["actions", "h_out"], feed)

  return float(
    max(
      np.abs(pt_act.numpy() - ort_act).max(),
      np.abs(pt_h.numpy() - ort_h).max(),
    )
  )


def main() -> None:
  quad_tasks = list(supermimic.tasks.QUAD_TASK_SPECS.keys())
  chosen_task, remaining = tyro.cli(
    tyro.extras.literal_type_from_choices(quad_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  cfg = tyro.cli(EvalQuadConfig, args=remaining, config=mjlab.TYRO_FLAGS)

  configure_torch_backends()
  if torch.cuda.is_available():
    torch.backends.cudnn.enabled = False
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  ckpt_dir = Path(cfg.checkpoint_dir)
  if not (ckpt_dir / "actor.pt").exists():
    raise FileNotFoundError(f"Missing actor.pt in {ckpt_dir}")

  run_cfg_path = ckpt_dir / "run_config.json"
  run_meta = (
    json.loads(run_cfg_path.read_text(encoding="utf-8")) if run_cfg_path.exists() else {}
  )
  runner_meta = run_meta.get("runner_cfg", {})
  deploy_meta_path = ckpt_dir / "deploy_meta.json"
  deploy_meta = (
    json.loads(deploy_meta_path.read_text(encoding="utf-8"))
    if deploy_meta_path.exists()
    else {}
  )

  robot_name, mode = supermimic.tasks.QUAD_TASK_SPECS[chosen_task]
  is_stairs = mode in ("stairs", "avoid")
  is_goal_mode = mode == "avoid"
  spec = QUAD_SPECS[robot_name]  # type: ignore[index]

  use_spatial = bool(
    runner_meta.get(
      "use_spatial_perception",
      deploy_meta.get("actor_architecture") == "SpatialPerceptiveActor",
    )
  )
  model_size: QuadModelSize = runner_meta.get(
    "model_size", deploy_meta.get("model_size", "medium")
  )

  env_cfg = load_env_cfg(chosen_task, play=True)
  env_cfg.scene.num_envs = cfg.num_envs
  if cfg.align_spawn_yaw and "reset_base" in env_cfg.events:
    pose_r = dict(env_cfg.events["reset_base"].params["pose_range"])
    pose_r["yaw"] = (0.0, 0.0)
    pose_r["x"] = (-0.12, 0.12)
    pose_r["y"] = (-0.12, 0.12)
    env_cfg.events["reset_base"].params["pose_range"] = pose_r
  if cfg.terrain_col is not None:
    env_cfg.events.pop("randomize_terrain", None)
    if env_cfg.scene.terrain is not None and env_cfg.scene.terrain.terrain_generator is not None:
      env_cfg.scene.terrain.terrain_generator.curriculum = True

  render_mode = "rgb_array" if cfg.record_video else None
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if (
    cfg.terrain_col is not None
    and env.scene.terrain is not None
    and env.scene.terrain.terrain_origins is not None
  ):
    t_orig = env.scene.terrain.terrain_origins
    lvl = min(max(0, cfg.terrain_level), t_orig.shape[0] - 1)
    col = min(max(0, cfg.terrain_col), t_orig.shape[1] - 1)
    env.scene.terrain.env_origins[:] = t_orig[lvl, col].unsqueeze(0)

  terrain_map = DifferentiableTerrainMap.from_mj_model(
    mj_model=env.sim.mj_model,
    env_origins=env.scene.env_origins,
    is_flat=not is_stairs,
    resolution=float(runner_meta.get("terrain_map_resolution", 0.04)),
    max_climb_height=spec.max_stair_step_height,
    device=device,
  )
  robot = env.scene["robot"]
  rep = QuadTerrainRepresentation(
    num_joints=env.action_manager.total_action_dim,
    dt=env.step_dt,
    decimation=env.cfg.decimation,
    default_joint_pos=robot.data.default_joint_pos[0].to(device),
    terrain_map=terrain_map,
    mj_model=env.sim.mj_model,
    robot_entity=robot,
    spec=spec,
    device=device,
  ).to(device)

  ray_lut: CameraRayOcclusionLUT | None = None
  spatial_cam_chw: tuple[int, int, int] | None = None
  if is_stairs and use_spatial:
    cam_offsets, cam_grid_shape = make_grid_xy_offsets(
      spec.spatial_cam_grid_size,
      spec.spatial_cam_grid_resolution,
      spec.spatial_cam_grid_offset,
      device=device,
    )
    ray_lut = CameraRayOcclusionLUT(cam_offsets, cam_grid_shape, spec.head_cam_lever_m).to(
      device
    )
    spatial_cam_chw = (3, cam_grid_shape[0], cam_grid_shape[1])
    cam_dim = 3 * int(cam_offsets.shape[0])
  elif is_stairs:
    cam_offsets, cam_grid_shape = make_grid_xy_offsets(
      spec.cam_grid_size, spec.cam_grid_resolution, spec.cam_grid_offset, device=device
    )
    cam_dim = int(cam_offsets.shape[0])
  else:
    cam_offsets = torch.zeros((0, 2), device=device)
    cam_grid_shape = (0, 0)
    cam_dim = 0

  actor: AnyQuadActor
  if use_spatial:
    actor = SpatialPerceptiveActor(
      proprio_dim=rep.proprio_dim,
      cmd_dim=3,
      cam_scan_dim=cam_dim,
      action_dim=env.action_manager.total_action_dim,
      spatial_cam_chw=spatial_cam_chw,
      model_size=model_size,
    )
  else:
    gru_dim = int(runner_meta.get("actor_gru_dim", 256))
    cam_emb = int(runner_meta.get("actor_cam_embed_dim", 64))
    mlp_dims = tuple(runner_meta.get("actor_mlp_dims", [512, 256, 128]))
    actor = GruPerceptiveActor(
      proprio_dim=rep.proprio_dim,
      cmd_dim=3,
      cam_scan_dim=cam_dim,
      action_dim=env.action_manager.total_action_dim,
      cam_embed_dim=cam_emb,
      gru_hidden_dim=gru_dim,
      mlp_hidden_dims=mlp_dims,
    )
  actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location="cpu"))
  actor_params_m = round(sum(p.numel() for p in actor.parameters()) / 1e6, 3)

  onnx_path = ckpt_dir / "policy_quad_deploy.onnx"
  max_onnx_diff = None
  if cfg.verify_onnx and onnx_path.exists():
    max_onnx_diff = verify_onnx_parity(actor, onnx_path)
    print(f"[INFO] ONNX parity verified ({onnx_path.name}): max_abs_diff = {max_onnx_diff:.2e}")

  actor = actor.to(device).eval()

  obs, _ = env.reset()
  start_pos = robot.data.root_link_pos_w.clone()
  h = torch.zeros((cfg.num_envs, actor.gru_hidden_dim), device=device)

  goal_ang = math.radians(cfg.goal_angle_deg)
  goal_dir_w = torch.tensor(
    [math.cos(goal_ang), math.sin(goal_ang)], device=device, dtype=torch.float32
  )
  fixed_goal_w = torch.zeros((cfg.num_envs, 3), device=device, dtype=torch.float32)
  fixed_goal_w[:, 0] = start_pos[:, 0] + cfg.goal_distance_m * math.cos(goal_ang)
  fixed_goal_w[:, 1] = start_pos[:, 1] + cfg.goal_distance_m * math.sin(goal_ang)
  fixed_goal_w[:, 2] = cfg.cmd_vx

  fixed_twist_cmd = torch.tensor(
    [[cfg.cmd_vx, cfg.cmd_vy, cfg.cmd_wz]], device=device, dtype=torch.float32
  ).expand(cfg.num_envs, 3)

  cmd_term = env.command_manager.get_term("twist")
  if is_goal_mode and isinstance(cmd_term, LocalGoalCommand):
    cmd_term.goal_w[:] = fixed_goal_w
    cmd_term.chain_waypoints[:] = False

  spheres = torch.tensor(spec.body_collision_spheres_xyr, device=device, dtype=torch.float32)
  sphere_ox = spheres[:, 0].unsqueeze(0)
  sphere_oy = spheres[:, 1].unsqueeze(0)
  sphere_r = spheres[:, 2].unsqueeze(0)

  frames: list[np.ndarray] = []
  vel_errors: list[float] = []
  min_obs_clear_m = float("inf")
  obs_contact_steps = 0
  falls = 0
  infer_times_ms: list[float] = []

  with torch.inference_mode():
    for step_idx in range(cfg.num_steps):
      proprio = obs["actor"].to(device)
      full_state = obs["full_state"].to(device)
      root_pos = full_state[:, :3]
      root_quat = full_state[:, 3:7]

      if is_stairs and use_spatial and ray_lut is not None:
        cam_scan = terrain_map.query_spatial_cam_map(
          root_pos,
          root_quat,
          cam_offsets,
          cam_grid_shape,
          ray_lut,
          nominal_base_height=spec.nominal_base_height,
          corrupt=cfg.noisy_camera,
        )
      elif is_stairs:
        clean_cam = terrain_map.query_yaw_grid(root_pos, root_quat, cam_offsets)
        cam_scan = (
          corrupt_head_camera_scan(clean_cam, cam_grid_shape, terrain_map.max_distance)
          if cfg.noisy_camera
          else clean_cam
        )
      else:
        cam_scan = proprio.new_zeros((cfg.num_envs, 0))

      if is_goal_mode:
        if isinstance(cmd_term, LocalGoalCommand):
          cmd_term.goal_w[:] = fixed_goal_w
          cmd_term._sync_derived_commands()
        cmd_in = compute_body_goal_cmd(root_pos, root_quat, fixed_goal_w)
      else:
        cmd_in = fixed_twist_cmd

      t0 = time.perf_counter()
      actions, h = actor(proprio, cmd_in, cam_scan, h)
      if device.startswith("cuda"):
        torch.cuda.synchronize()
      infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

      obs, _, terminated, truncated, _ = env.step(actions)
      falls += int(terminated.sum().item())
      dones = (terminated | truncated).bool()
      if dones.any():
        rst_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        new_pos = robot.data.root_link_pos_w[rst_ids]
        fixed_goal_w[rst_ids, 0] = new_pos[:, 0] + cfg.goal_distance_m * math.cos(goal_ang)
        fixed_goal_w[rst_ids, 1] = new_pos[:, 1] + cfg.goal_distance_m * math.sin(goal_ang)
      h = torch.where(dones.unsqueeze(-1), torch.zeros_like(h), h)

      if terrain_map.has_obstacles:
        p_now = robot.data.root_link_pos_w
        q_now = robot.data.root_link_quat_w
        qw, qx, qy, qz = q_now.unbind(-1)
        yaw_now = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = torch.cos(yaw_now).unsqueeze(-1), torch.sin(yaw_now).unsqueeze(-1)
        sx = p_now[:, 0:1] + cy * sphere_ox - sy * sphere_oy
        sy_w = p_now[:, 1:2] + sy * sphere_ox + cy * sphere_oy
        s_esdf = terrain_map.query_esdf(torch.stack([sx, sy_w], dim=-1)) - sphere_r
        step_min = float(s_esdf.min().item())
        min_obs_clear_m = min(min_obs_clear_m, step_min)
        obs_contact_steps += int((s_esdf.min(dim=-1).values < -0.02).sum().item())

      if is_goal_mode:
        v_w = robot.data.root_link_lin_vel_w[:, :2]
        v_proj = (v_w * goal_dir_w.unsqueeze(0)).sum(dim=-1)
        rmse = float((v_proj - cfg.cmd_vx).abs().mean().item())
      else:
        v_b = robot.data.root_link_lin_vel_b[:, :2]
        rmse = torch.sqrt(((v_b - fixed_twist_cmd[:, :2]) ** 2).sum(dim=-1)).mean().item()
      vel_errors.append(rmse)

      if cfg.record_video and step_idx % 2 == 0:
        frame = env.render()
        if frame is not None:
          rgb = frame[0] if isinstance(frame, np.ndarray) and frame.ndim == 4 else frame
          frames.append(np.asarray(rgb, dtype=np.uint8))

  end_pos = robot.data.root_link_pos_w
  delta_xy = end_pos[:, :2] - start_pos[:, :2]
  disp_xy = torch.norm(delta_xy, dim=-1).mean().item()
  goal_prog = (delta_xy * goal_dir_w.unsqueeze(0)).sum(dim=-1).mean().item()
  delta_z = (end_pos[:, 2] - start_pos[:, 2]).abs().max().item()

  summary = {
    "task_id": chosen_task,
    "checkpoint_dir": str(ckpt_dir),
    "model_size": getattr(actor, "model_size", "legacy_v1"),
    "actor_params_millions": actor_params_m,
    "num_envs": cfg.num_envs,
    "num_steps": cfg.num_steps,
    "command_mode": "local_goal_direction" if is_goal_mode else "body_twist",
    "target_speed_mps": cfg.cmd_vx,
    "mean_goal_progress_m": round(goal_prog, 3),
    "mean_xy_displacement_m": round(disp_xy, 3),
    "max_altitude_change_m": round(delta_z, 3),
    "mean_speed_tracking_err_mps": round(float(np.mean(vel_errors[40:] or vel_errors)), 4),
    "min_obstacle_clearance_m": (
      round(min_obs_clear_m, 3) if math.isfinite(min_obs_clear_m) else None
    ),
    "obstacle_penetration_env_steps": obs_contact_steps,
    "total_fall_resets": falls,
    "onnx_max_abs_diff": float(f"{max_onnx_diff:.2e}") if max_onnx_diff is not None else None,
    "median_actor_infer_ms": round(float(np.median(infer_times_ms[10:] or infer_times_ms)), 3),
  }
  print("[INFO] Evaluation Summary:\n" + json.dumps(summary, indent=2))
  (ckpt_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

  if cfg.record_video and frames:
    out_mp4 = Path(cfg.video_path) if cfg.video_path else (ckpt_dir / "eval_rollout.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / (env.step_dt * 2)))
    media.write_video(str(out_mp4), frames, fps=max(15, fps))
    print(f"[INFO] Saved EGL rollout video ({len(frames)} frames) -> {out_mp4}")

  env.close()


if __name__ == "__main__":
  main()
