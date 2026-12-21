"""Headless evaluation, ONNX parity verification, and EGL MP4 rollout recorder for quadrupeds.

Every env runs exactly one trial, taken from a seeded grid of cases
``(terrain column, terrain level, heading) x repeats``. The terrain layout, spawn poses, goals,
and sensor noise depend only on ``--seed``, so every checkpoint faces the same scenarios and
the results of different checkpoints can be compared.

Supports velocity-commanded tasks (``Flat`` / ``Stairs``) and local-goal obstacle-avoidance
tasks (``Avoid``), all 4 model sizes (``S/M/L/XL``) and legacy ``v1`` checkpoints.

Play-mode terrain grid of the ``Avoid`` tasks: 4 rows (difficulty = level / 3) x 5 columns:
``0 pillars``, ``1 chicane_blocks``, ``2 stairs_with_pillars`` (spawn on the top platform:
descent), ``3 inv_stairs_with_pillars`` (spawn in the pit: ascent), ``4 clean_stairs``
(descent). ``Stairs`` tasks: 6 columns ``0 flat``, ``1 stairs_up_moderate`` (pyramid, spawn on
top: descent first), ``2 stairs_down_inv`` (pit: ascent first), ``3 stairs_up_steep`` (pyramid:
descent), ``4 slopes``, ``5 rough``. Velocity-command tasks reach the same goals through a
proportional heading controller that turns the goal into a body twist, so both task families
report the same success metrics. Trials end when the robot reaches the goal, falls, is
otherwise terminated, or runs out of time.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import mediapy as media
import mjlab
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks
from supermimic.quad.env_cfgs import QuadTrainEnvOverrides, apply_train_env_overrides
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
  blank_spatial_cam_scan,
  corrupt_head_camera_scan,
  make_grid_xy_offsets,
)

RUNNING, REACHED, FELL, TERMINATED, TIMEOUT = 0, 1, 2, 3, 4
OUTCOME_NAMES = {
  RUNNING: "running",
  REACHED: "reached",
  FELL: "fell",
  TERMINATED: "terminated",
  TIMEOUT: "timeout",
}


@dataclass
class EvalQuadConfig:
  checkpoint_dir: str
  """Local checkpoint directory containing ``actor.pt``, ``deploy_meta.json``, and ``policy_quad_deploy.onnx``."""
  seed: int = 0
  """Seeds terrain generation, spawn jitter and sensor noise; keep it fixed across checkpoints."""
  terrain_cols: tuple[int, ...] | None = None
  """Terrain columns (terrain types) to test; default: every column of the task's grid."""
  terrain_levels: tuple[int, ...] = (2, 3)
  """Play-mode terrain rows to test (4 rows: difficulty = level / 3)."""
  num_headings: int = 8
  """Evenly spaced world headings per (column, level); spawn yaw faces the goal."""
  heading_offset_deg: float = 0.0
  repeats: int = 1
  """Copies of every case, differing only in spawn jitter and sensor noise."""
  num_envs: int | None = None
  """Optional: cycle or truncate the case list to exactly this many envs."""
  terrain_col: int | None = None
  """Legacy single-column override of ``terrain_cols``."""
  terrain_level: int | None = None
  """Legacy single-level override of ``terrain_levels``."""
  num_steps: int = 400
  """Trial time limit in policy steps (50 Hz)."""
  goal_distance_m: float = 3.6
  """Goal distance from spawn. 3.6 m stays inside the 8 m tile and crosses all its stairs."""
  success_radius_m: float = 0.40
  cmd_vx: float = 0.85
  """Desired speed towards the goal (goal mode and twist goal controller), else forward velocity."""
  cmd_vy: float = 0.0
  cmd_wz: float = 0.0
  twist_goal_controller: bool = True
  """Twist tasks: steer to the goal with ``vx = v * max(cos e, 0)``, ``wz = clip(k * e)``.
  If False, command the fixed twist ``(cmd_vx, cmd_vy, cmd_wz)`` and report survival instead."""
  heading_gain: float = 1.5
  max_yaw_rate: float = 1.0
  spawn_xy_jitter_m: float = 0.10
  collision_margin_m: float = 0.02
  """A body collision sphere deeper than this inside the obstacle ESDF counts as a collision."""
  noisy_camera: bool = True
  camera_off: bool = False
  cam_fault: tuple[float, float, float, float] | None = None
  """Simulated mapping failure for camera actors, applied to every env: (z bias m, x shift m,
  y shift m, noise amplitude m); see ``query_spatial_cam_map``."""
  """Blank the camera map of a camera actor (every cell occluded), e.g. to test a policy
  trained with ``cam_dropout_prob`` as a blind policy."""
  actuator_delay_lag: int | None = None
  """Fixed motor command delay for every env, in physics steps (5 ms each), to test latency."""
  pd_gain_scale: float | None = None
  """Fixed scale of every actuator's Kp and Kd, to test a gain mismatch with the real robot."""
  base_mass_add_kg: float | None = None
  """Fixed mass added to the base body, in kg."""
  verify_onnx: bool = True
  record_video: bool = True
  video_path: str | None = None
  video_env: int = 0
  """Env whose trial is filmed."""
  video_elevation_deg: float = -60.0
  """Tracking-camera elevation; steep enough to see into pits (the task default -22 deg is
  occluded by the stair blocks)."""
  video_distance_m: float = 3.5
  record_inputs_path: str | None = None
  """Save the actor inputs and outputs of env ``video_env`` at every step (``proprio``, ``cmd``,
  ``cam_scan``, ``actions``, ``h_in`` at step 0) to this ``.npz``, e.g. to replay them through a
  TensorRT engine on the Orin Nano."""
  summary_path: str | None = None
  """Defaults to ``<checkpoint_dir>/eval_summary.json``; per-env records go next to it."""
  device: str | None = None


@dataclass(frozen=True)
class TrialCase:
  col: int
  level: int
  heading_rad: float


def build_cases(
  cfg: EvalQuadConfig, has_grid: bool, n_grid_cols: int
) -> list[TrialCase]:
  if cfg.terrain_col is not None:
    cols: tuple[int, ...] = (cfg.terrain_col,)
  elif cfg.terrain_cols is not None:
    cols = tuple(cfg.terrain_cols)
  else:
    cols = tuple(range(n_grid_cols))
  levels = (
    (cfg.terrain_level,) if cfg.terrain_level is not None else tuple(cfg.terrain_levels)
  )
  if not has_grid:
    cols, levels = (-1,), (-1,)
  n_head = max(1, cfg.num_headings)
  offset = math.radians(cfg.heading_offset_deg)
  headings = [offset + 2.0 * math.pi * k / n_head for k in range(n_head)]
  cases = [TrialCase(c, lv, h) for c in cols for lv in levels for h in headings]
  cases = cases * max(1, cfg.repeats)
  if cfg.num_envs is not None:
    cases = [cases[i % len(cases)] for i in range(cfg.num_envs)]
  return cases


def reset_root_fixed_heading(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  yaw_rad: torch.Tensor,
  xy_jitter: float,
  z_range: tuple[float, float],
) -> None:
  """Reset event: spawn each env at its origin with its own fixed yaw plus a small xy jitter."""
  robot = env.scene["robot"]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  root = robot.data.default_root_state[env_ids].clone()
  n = len(env_ids)
  pos = root[:, :3] + env.scene.env_origins[env_ids]
  pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * xy_jitter
  pos[:, 2] += torch.empty(n, device=env.device).uniform_(*z_range)
  yaw = yaw_rad.to(env.device)[env_ids]
  zeros = torch.zeros_like(yaw)
  quat = quat_mul(root[:, 3:7], quat_from_euler_xyz(zeros, zeros, yaw))
  robot.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


def goal_twist_cmd(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  goal_w: torch.Tensor,
  heading_gain: float,
  max_yaw_rate: float,
) -> torch.Tensor:
  """Proportional heading controller: world goal ``[x, y, v]`` -> body twist ``[vx, 0, wz]``."""
  u = compute_body_goal_cmd(root_pos, root_quat, goal_w)  # [ux, uy, v * arrival scale]
  err = torch.atan2(u[:, 1], u[:, 0])
  speed = u[:, 2]
  vx = speed * torch.cos(err).clamp(min=0.0)
  wz = (heading_gain * err).clamp(-max_yaw_rate, max_yaw_rate) * (speed > 0.05).float()
  return torch.stack([vx, torch.zeros_like(vx), wz], dim=-1)


def verify_onnx_parity(actor: AnyQuadActor, onnx_path: Path) -> float:
  """Check max absolute discrepancy between PyTorch Actor and exported ONNX."""
  import onnxruntime as ort

  # Private generator: the global RNG stream must not depend on the model size.
  gen = torch.Generator().manual_seed(1234)
  actor_cpu = actor.cpu().eval()
  p = torch.randn(1, actor_cpu.proprio_dim, generator=gen)
  c = torch.tensor([[0.85, 0.15, 0.75]])
  h = torch.randn(1, actor_cpu.gru_hidden_dim, generator=gen) * 0.1
  cam = torch.randn(1, actor_cpu.cam_scan_dim, generator=gen).clamp(-1.0, 1.0) * 0.3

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


def _mean(xs: list[float]) -> float | None:
  return round(float(np.mean(xs)), 4) if xs else None


def _quantile(xs: list[float], q: float) -> float | None:
  return round(float(np.quantile(xs, q)), 4) if xs else None


def aggregate(records: list[dict], goal_mode: bool) -> dict:
  n = len(records)
  if n == 0:
    return {"n": 0}

  def rate(pred) -> float:
    return round(sum(1 for r in records if pred(r)) / n, 4)

  clear = [r["min_clearance_m"] for r in records if r["min_clearance_m"] is not None]
  out: dict = {
    "n": n,
    "fall_rate": rate(lambda r: r["outcome"] == "fell"),
    "terminated_rate": rate(lambda r: r["outcome"] == "terminated"),
    "collision_rate": rate(lambda r: r["collided"]),
    "min_clearance_m": round(min(clear), 4) if clear else None,
    "clearance_p10_m": _quantile(clear, 0.10),
    "clearance_median_m": _quantile(clear, 0.50),
    "mean_abs_dz_m": _mean([abs(r["dz_m"]) for r in records]),
  }
  if goal_mode:
    reached = [r for r in records if r["outcome"] == "reached"]
    out.update(
      {
        "success_rate": rate(lambda r: r["outcome"] == "reached"),
        "clean_success_rate": rate(
          lambda r: r["outcome"] == "reached" and not r["collided"]
        ),
        "timeout_rate": rate(lambda r: r["outcome"] == "timeout"),
        "mean_progress_m": _mean([r["progress_m"] for r in records]),
        "time_to_goal_s_median": _quantile([r["time_s"] for r in reached], 0.50),
        "speed_ratio_mean": _mean([r["speed_ratio"] for r in reached]),
        "path_efficiency_mean": _mean([r["path_efficiency"] for r in reached]),
      }
    )
  else:
    out.update(
      {
        "survival_rate": rate(lambda r: r["outcome"] in ("timeout", "running")),
        "mean_xy_displacement_m": _mean([r["displacement_m"] for r in records]),
      }
    )
  vel_errs = [r["vel_err_mps"] for r in records if r.get("vel_err_mps") is not None]
  if vel_errs:
    out["vel_err_mps_mean"] = _mean(vel_errs)
  return out


def print_table(groups: dict[str, dict], goal_mode: bool) -> None:
  if goal_mode:
    cols = [
      ("n", "n", "{:>4}"),
      ("succ", "success_rate", "{:>6.2f}"),
      ("clean", "clean_success_rate", "{:>6.2f}"),
      ("fall", "fall_rate", "{:>6.2f}"),
      ("coll", "collision_rate", "{:>6.2f}"),
      ("t_goal", "time_to_goal_s_median", "{:>7.2f}"),
      ("v_ratio", "speed_ratio_mean", "{:>7.2f}"),
      ("path_eff", "path_efficiency_mean", "{:>8.3f}"),
      ("clr_p10", "clearance_p10_m", "{:>7.3f}"),
      ("clr_min", "min_clearance_m", "{:>7.3f}"),
      ("vel_err", "vel_err_mps_mean", "{:>7.3f}"),
    ]
  else:
    cols = [
      ("n", "n", "{:>4}"),
      ("surv", "survival_rate", "{:>6.2f}"),
      ("fall", "fall_rate", "{:>6.2f}"),
      ("vel_err", "vel_err_mps_mean", "{:>7.3f}"),
      ("disp", "mean_xy_displacement_m", "{:>6.2f}"),
      ("|dz|", "mean_abs_dz_m", "{:>6.2f}"),
    ]
  width = max(len(k) for k in groups) + 2
  print(" " * width + " ".join(f"{h:>{len(fmt.format(0))}}" for h, _, fmt in cols))
  for name, agg in groups.items():
    cells = []
    for _, key, fmt in cols:
      val = agg.get(key)
      w = len(fmt.format(0))
      cells.append(f"{'-':>{w}}" if val is None else fmt.format(val))
    print(f"{name:<{width}}" + " ".join(cells))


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
    json.loads(run_cfg_path.read_text(encoding="utf-8"))
    if run_cfg_path.exists()
    else {}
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
  blind_actor = runner_meta.get("actor_perception", "camera") == "none"
  terrain_pred_dim = int(run_meta.get("actor_terrain_pred_dim", 0))
  # Every trial has a goal; twist tasks reach it through the heading controller.
  goal_trials = is_goal_mode or cfg.twist_goal_controller

  # ---- Environment: seeded curriculum grid, one trial case per env ----
  env_cfg = load_env_cfg(chosen_task, play=True)
  env_cfg.seed = cfg.seed
  if (
    cfg.actuator_delay_lag is not None
    or cfg.pd_gain_scale is not None
    or cfg.base_mass_add_kg is not None
  ):
    apply_train_env_overrides(
      env_cfg,
      QuadTrainEnvOverrides(
        actuator_delay_lag=(cfg.actuator_delay_lag, cfg.actuator_delay_lag)
        if cfg.actuator_delay_lag is not None
        else None,
        pd_gain_scale=(cfg.pd_gain_scale, cfg.pd_gain_scale)
        if cfg.pd_gain_scale is not None
        else None,
        base_mass_add_kg=(cfg.base_mass_add_kg, cfg.base_mass_add_kg)
        if cfg.base_mass_add_kg is not None
        else None,
      ),
    )
  gen_cfg = (
    env_cfg.scene.terrain.terrain_generator
    if env_cfg.scene.terrain is not None
    else None
  )
  has_grid = gen_cfg is not None
  terrain_names: list[str] = []
  if gen_cfg is not None:
    gen_cfg.seed = cfg.seed
    # Curriculum layout: one column per terrain type, difficulty = row / (num_rows - 1).
    gen_cfg.curriculum = True
    env_cfg.events.pop("randomize_terrain", None)
    terrain_names = list(gen_cfg.sub_terrains.keys())

  cases = build_cases(cfg, has_grid, len(terrain_names))
  if gen_cfg is not None:
    for c in cases:
      if not (0 <= c.col < len(terrain_names) and 0 <= c.level < gen_cfg.num_rows):
        raise ValueError(
          f"Case (col={c.col}, level={c.level}) is outside the play-mode grid "
          f"({gen_cfg.num_rows} rows x {len(terrain_names)} cols: {terrain_names})."
        )
  num_envs = len(cases)
  env_cfg.scene.num_envs = num_envs
  if not 0 <= cfg.video_env < num_envs:
    raise ValueError(f"--video-env {cfg.video_env} is outside [0, {num_envs}).")

  yaw_t = torch.tensor(
    [c.heading_rad for c in cases], dtype=torch.float32, device=device
  )
  if "reset_base" in env_cfg.events:
    old_term = env_cfg.events["reset_base"]
    z_range = tuple(old_term.params.get("pose_range", {}).get("z", (0.0, 0.0)))
    env_cfg.events["reset_base"] = replace(
      old_term,
      func=reset_root_fixed_heading,
      params={"yaw_rad": yaw_t, "xy_jitter": cfg.spawn_xy_jitter_m, "z_range": z_range},
    )
  env_cfg.viewer.env_idx = cfg.video_env
  env_cfg.viewer.max_extra_envs = 0  # film only the tracked trial
  env_cfg.viewer.elevation = cfg.video_elevation_deg
  env_cfg.viewer.distance = cfg.video_distance_m

  render_mode = "rgb_array" if cfg.record_video else None
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if has_grid:
    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    t_orig = terrain.terrain_origins
    rows = torch.tensor(
      [c.level for c in cases], dtype=torch.long, device=t_orig.device
    )
    cols = torch.tensor([c.col for c in cases], dtype=torch.long, device=t_orig.device)
    terrain.env_origins[:] = t_orig[rows, cols].to(terrain.env_origins.device)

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
  if blind_actor or not is_stairs:
    cam_offsets = torch.zeros((0, 2), device=device)
    cam_grid_shape = (0, 0)
    cam_dim = 0
  elif use_spatial:
    cam_offsets, cam_grid_shape = make_grid_xy_offsets(
      spec.spatial_cam_grid_size,
      spec.spatial_cam_grid_resolution,
      spec.spatial_cam_grid_offset,
      device=device,
    )
    ray_lut = CameraRayOcclusionLUT(
      cam_offsets, cam_grid_shape, spec.head_cam_lever_m
    ).to(device)
    spatial_cam_chw = (3, cam_grid_shape[0], cam_grid_shape[1])
    cam_dim = 3 * int(cam_offsets.shape[0])
  else:
    cam_offsets, cam_grid_shape = make_grid_xy_offsets(
      spec.cam_grid_size, spec.cam_grid_resolution, spec.cam_grid_offset, device=device
    )
    cam_dim = int(cam_offsets.shape[0])

  # ---- Actor ----
  actor: AnyQuadActor
  if use_spatial:
    actor = SpatialPerceptiveActor(
      proprio_dim=rep.proprio_dim,
      cmd_dim=3,
      cam_scan_dim=cam_dim,
      action_dim=env.action_manager.total_action_dim,
      spatial_cam_chw=spatial_cam_chw,
      model_size=model_size,
      terrain_pred_dim=terrain_pred_dim,
      gated_fusion=bool(runner_meta.get("actor_gated_fusion", False)),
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
  deploy_params = getattr(actor, "deploy_parameters", None)
  n_params = (
    deploy_params()
    if callable(deploy_params)
    else sum(p.numel() for p in actor.parameters())
  )
  actor_params_m = round(n_params / 1e6, 3)

  onnx_path = ckpt_dir / "policy_quad_deploy.onnx"
  max_onnx_diff = None
  if cfg.verify_onnx and onnx_path.exists():
    max_onnx_diff = verify_onnx_parity(actor, onnx_path)
    print(
      f"[INFO] ONNX parity verified ({onnx_path.name}): max_abs_diff = {max_onnx_diff:.2e}"
    )

  actor = actor.to(device).eval()
  # Mean value of the learned camera gate (``actor_gated_fusion``) per step: how much of the
  # camera embedding reaches the action decoder (1 = all, 0 = none).
  gate_now: dict[str, torch.Tensor] = {}
  cam_gate_mod = getattr(actor, "cam_gate", None)
  if cam_gate_mod is not None:
    cam_gate_mod.register_forward_hook(
      lambda _m, _i, out: gate_now.__setitem__("g", torch.sigmoid(out).mean(dim=-1))
    )

  # ---- Trials ----
  # Re-seed right before the reset so that spawns and noise do not depend on what ran above
  # (model construction consumes a model-size-dependent amount of RNG).
  obs, _ = env.reset(seed=cfg.seed)
  start_pos = robot.data.root_link_pos_w.clone()
  h = torch.zeros((num_envs, actor.gru_hidden_dim), device=device)

  goal_w = torch.zeros((num_envs, 3), device=device, dtype=torch.float32)
  goal_w[:, 0] = start_pos[:, 0] + cfg.goal_distance_m * torch.cos(yaw_t)
  goal_w[:, 1] = start_pos[:, 1] + cfg.goal_distance_m * torch.sin(yaw_t)
  goal_w[:, 2] = cfg.cmd_vx
  fixed_twist_cmd = torch.tensor(
    [[cfg.cmd_vx, cfg.cmd_vy, cfg.cmd_wz]], device=device, dtype=torch.float32
  ).expand(num_envs, 3)

  cmd_term = env.command_manager.get_term("twist")
  if is_goal_mode and isinstance(cmd_term, LocalGoalCommand):
    cmd_term.goal_w[:] = goal_w
    cmd_term.chain_waypoints[:] = False

  term_mgr = env.termination_manager
  has_fell_term = "fell_over" in term_mgr.active_terms

  spheres = torch.tensor(
    spec.body_collision_spheres_xyr, device=device, dtype=torch.float32
  )
  sphere_ox = spheres[:, 0].unsqueeze(0)
  sphere_oy = spheres[:, 1].unsqueeze(0)
  sphere_r = spheres[:, 2].unsqueeze(0)

  outcome = torch.full((num_envs,), RUNNING, dtype=torch.long, device=device)
  end_step = torch.zeros(num_envs, dtype=torch.long, device=device)
  last_pos = start_pos.clone()
  path_len = torch.zeros(num_envs, device=device)
  min_clear = torch.full((num_envs,), float("inf"), device=device)
  collided = torch.zeros(num_envs, dtype=torch.bool, device=device)
  vel_err_sum = torch.zeros(num_envs, device=device)
  vel_err_cnt = torch.zeros(num_envs, device=device)
  vel_err_warmup = 40
  gate_sum = torch.zeros(num_envs, device=device)
  gate_cnt = torch.zeros(num_envs, device=device)

  cam_fault_t = (
    torch.tensor([cfg.cam_fault], device=device, dtype=torch.float32).expand(
      num_envs, 4
    )
    if cfg.cam_fault is not None
    else None
  )

  frames: list[np.ndarray] = []
  infer_times_ms: list[float] = []
  rec_in: dict[str, list[np.ndarray]] = {
    "proprio": [],
    "cmd": [],
    "cam_scan": [],
    "actions": [],
  }
  rec_h0: np.ndarray | None = None
  rec_open = cfg.record_inputs_path is not None
  steps_run = 0

  with torch.inference_mode():
    for step_idx in range(cfg.num_steps):
      proprio = obs["actor"].to(device)
      full_state = obs["full_state"].to(device)
      root_pos = full_state[:, :3]
      root_quat = full_state[:, 3:7]

      if cam_dim == 0:
        cam_scan = proprio.new_zeros((num_envs, 0))
      elif ray_lut is not None:
        cam_scan = terrain_map.query_spatial_cam_map(
          root_pos,
          root_quat,
          cam_offsets,
          cam_grid_shape,
          ray_lut,
          nominal_base_height=spec.nominal_base_height,
          corrupt=cfg.noisy_camera,
          fault=cam_fault_t,
        )
        if cfg.camera_off:
          cam_scan = blank_spatial_cam_scan(
            cam_scan,
            torch.ones(num_envs, dtype=torch.bool, device=device),
            spec.nominal_base_height,
          )
      else:
        clean_cam = terrain_map.query_yaw_grid(root_pos, root_quat, cam_offsets)
        cam_scan = (
          corrupt_head_camera_scan(clean_cam, cam_grid_shape, terrain_map.max_distance)
          if cfg.noisy_camera
          else clean_cam
        )

      if is_goal_mode:
        if isinstance(cmd_term, LocalGoalCommand):
          cmd_term.goal_w[:] = goal_w
          cmd_term._sync_derived_commands()
        cmd_in = compute_body_goal_cmd(root_pos, root_quat, goal_w)
      elif goal_trials:
        cmd_in = goal_twist_cmd(
          root_pos, root_quat, goal_w, cfg.heading_gain, cfg.max_yaw_rate
        )
      else:
        cmd_in = fixed_twist_cmd

      if rec_open and rec_h0 is None:
        rec_h0 = h[cfg.video_env].float().cpu().numpy()
      t0 = time.perf_counter()
      actions, h = actor(proprio, cmd_in, cam_scan, h)
      if "g" in gate_now:
        running = (outcome == RUNNING).float()
        gate_sum += gate_now["g"].float() * running
        gate_cnt += running
      if device.startswith("cuda"):
        torch.cuda.synchronize()
      infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
      if rec_open:
        v = cfg.video_env
        rec_in["proprio"].append(proprio[v].float().cpu().numpy())
        rec_in["cmd"].append(cmd_in[v].float().cpu().numpy())
        rec_in["cam_scan"].append(cam_scan[v].float().cpu().numpy())
        rec_in["actions"].append(actions[v].float().cpu().numpy())

      obs, _, terminated, truncated, _ = env.step(actions)
      steps_run = step_idx + 1
      terminated = terminated.bool()
      truncated = truncated.bool()

      # Envs that ended this step were already auto-reset: their post-step state is a respawn.
      active = outcome == RUNNING
      fell_term = (
        term_mgr.get_term("fell_over").bool()
        if has_fell_term
        else torch.zeros_like(terminated)
      )
      fell_now = active & fell_term
      term_now = active & terminated & ~fell_now
      trunc_now = active & truncated & ~terminated
      outcome[fell_now] = FELL
      outcome[term_now] = TERMINATED
      outcome[trunc_now] = TIMEOUT
      ended = fell_now | term_now | trunc_now
      end_step[ended] = steps_run
      alive = active & ~ended
      # Stop recording at the end of the recorded trial (reset or goal reached).
      if rec_open and bool(ended[cfg.video_env] | (outcome[cfg.video_env] != RUNNING)):
        rec_open = False

      pos = robot.data.root_link_pos_w
      seg = torch.norm(pos[:, :2] - last_pos[:, :2], dim=-1)
      path_len += torch.where(alive, seg, torch.zeros_like(seg))
      last_pos = torch.where(alive.unsqueeze(-1), pos, last_pos)

      if terrain_map.has_obstacles:
        q_now = robot.data.root_link_quat_w
        qw, qx, qy, qz = q_now.unbind(-1)
        yaw_now = torch.atan2(
          2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)
        )
        cy, sy = torch.cos(yaw_now).unsqueeze(-1), torch.sin(yaw_now).unsqueeze(-1)
        sx = pos[:, 0:1] + cy * sphere_ox - sy * sphere_oy
        sy_w = pos[:, 1:2] + sy * sphere_ox + cy * sphere_oy
        s_esdf = terrain_map.query_esdf(torch.stack([sx, sy_w], dim=-1)) - sphere_r
        env_min = s_esdf.min(dim=-1).values
        min_clear = torch.where(alive, torch.minimum(min_clear, env_min), min_clear)
        collided |= alive & (env_min < -cfg.collision_margin_m)

      if not is_goal_mode and step_idx >= vel_err_warmup:
        # Body-frame tracking error of the twist actually commanded this step.
        v_b = robot.data.root_link_lin_vel_b[:, :2]
        err = torch.norm(v_b - cmd_in[:, :2], dim=-1)
        vel_err_sum += torch.where(alive, err, torch.zeros_like(err))
        vel_err_cnt += alive.float()
      if goal_trials:
        dist = torch.norm(goal_w[:, :2] - pos[:, :2], dim=-1)
        reached = alive & (dist < cfg.success_radius_m)
        outcome[reached] = REACHED
        end_step[reached] = steps_run

      h = torch.where((terminated | truncated).unsqueeze(-1), torch.zeros_like(h), h)

      if cfg.record_video and step_idx % 2 == 0:
        frame = env.render()
        if frame is not None:
          rgb = frame[0] if isinstance(frame, np.ndarray) and frame.ndim == 4 else frame
          frames.append(np.asarray(rgb, dtype=np.uint8))

      if goal_trials and not bool((outcome == RUNNING).any()):
        break

  if cfg.record_inputs_path is not None and rec_in["proprio"]:
    rec_path = Path(cfg.record_inputs_path)
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      rec_path,
      h0=rec_h0,
      **{k: np.stack(v) for k, v in rec_in.items()},
    )
    print(
      f"[INFO] Recorded {len(rec_in['proprio'])} steps of env {cfg.video_env} to {rec_path}"
    )

  still_running = outcome == RUNNING
  outcome[still_running] = TIMEOUT
  end_step[still_running] = steps_run

  # ---- Per-env records ----
  dt = env.step_dt
  disp = torch.norm(last_pos[:, :2] - start_pos[:, :2], dim=-1)
  progress = cfg.goal_distance_m - torch.norm(goal_w[:, :2] - last_pos[:, :2], dim=-1)
  dz = last_pos[:, 2] - start_pos[:, 2]
  records: list[dict] = []
  for i, case in enumerate(cases):
    t_s = float(end_step[i].item()) * dt
    out_name = OUTCOME_NAMES[int(outcome[i].item())]
    p_len = float(path_len[i].item())
    clr = float(min_clear[i].item())
    rec = {
      "env_id": i,
      "terrain": terrain_names[case.col] if has_grid else "plane",
      "col": case.col,
      "level": case.level,
      "heading_deg": round(math.degrees(case.heading_rad), 1),
      "outcome": out_name,
      "time_s": round(t_s, 3),
      "displacement_m": round(float(disp[i].item()), 3),
      "path_length_m": round(p_len, 3),
      "dz_m": round(float(dz[i].item()), 3),
      "min_clearance_m": round(clr, 4) if math.isfinite(clr) else None,
      "collided": bool(collided[i].item()),
    }
    if goal_trials:
      prog = float(progress[i].item())
      rec["progress_m"] = round(prog, 3)
      rec["speed_ratio"] = round(prog / max(t_s, 1e-6) / max(cfg.cmd_vx, 1e-6), 4)
      rec["path_efficiency"] = round(float(disp[i].item()) / max(p_len, 1e-6), 4)
    if not is_goal_mode:
      cnt = float(vel_err_cnt[i].item())
      rec["vel_err_mps"] = (
        round(float(vel_err_sum[i].item()) / cnt, 4) if cnt > 0 else None
      )
    if cam_gate_mod is not None:
      gc = float(gate_cnt[i].item())
      rec["gate_mean"] = round(float(gate_sum[i].item()) / gc, 4) if gc > 0 else None
    records.append(rec)

  by_terrain: dict[str, dict] = {}
  by_terrain_level: dict[str, dict] = {}
  if has_grid:
    for col in sorted({c.col for c in cases}):
      name = terrain_names[col]
      by_terrain[name] = aggregate([r for r in records if r["col"] == col], goal_trials)
      for lv in sorted({c.level for c in cases}):
        sub = [r for r in records if r["col"] == col and r["level"] == lv]
        if sub:
          by_terrain_level[f"{name}@L{lv}"] = aggregate(sub, goal_trials)
  overall = aggregate(records, goal_trials)

  summary = {
    "task_id": chosen_task,
    "checkpoint_dir": str(ckpt_dir),
    "model_size": getattr(actor, "model_size", "legacy_v1"),
    "actor_params_millions": actor_params_m,
    "eval_protocol": {
      "seed": cfg.seed,
      "num_envs": num_envs,
      "terrain_cols": sorted({c.col for c in cases}),
      "terrain_levels": sorted({c.level for c in cases}),
      "num_headings": cfg.num_headings,
      "repeats": cfg.repeats,
      "num_steps": cfg.num_steps,
      "steps_run": steps_run,
      "control_dt_s": dt,
      "command_mode": (
        "local_goal_direction"
        if is_goal_mode
        else ("body_twist_goal_controller" if goal_trials else "body_twist_fixed")
      ),
      "actor_perception": "none" if blind_actor else "camera",
      "desired_speed_mps": cfg.cmd_vx,
      "goal_distance_m": cfg.goal_distance_m if goal_trials else None,
      "success_radius_m": cfg.success_radius_m if goal_trials else None,
      "collision_margin_m": cfg.collision_margin_m,
      "noisy_camera": cfg.noisy_camera,
      "camera_off": cfg.camera_off,
      "cam_fault": list(cfg.cam_fault) if cfg.cam_fault is not None else None,
      "actuator_delay_lag": cfg.actuator_delay_lag,
      "pd_gain_scale": cfg.pd_gain_scale,
      "base_mass_add_kg": cfg.base_mass_add_kg,
    },
    "gate_mean": round(float((gate_sum / gate_cnt.clamp(min=1)).mean().item()), 4)
    if cam_gate_mod is not None
    else None,
    "overall": overall,
    "by_terrain": by_terrain,
    "by_terrain_level": by_terrain_level,
    "onnx_max_abs_diff": float(f"{max_onnx_diff:.2e}")
    if max_onnx_diff is not None
    else None,
    "median_actor_infer_ms_batch": round(
      float(np.median(infer_times_ms[10:] or infer_times_ms)), 3
    ),
  }

  print(
    f"[INFO] {chosen_task} | {summary['model_size']} ({actor_params_m}M) | seed={cfg.seed}"
  )
  print_table({"ALL": overall, **by_terrain, **by_terrain_level}, goal_trials)

  summary_path = (
    Path(cfg.summary_path) if cfg.summary_path else ckpt_dir / "eval_summary.json"
  )
  summary_path.parent.mkdir(parents=True, exist_ok=True)
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
  per_env_path = summary_path.with_name(summary_path.stem + "_per_env.jsonl")
  per_env_path.write_text(
    "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
  )
  print(f"[INFO] Wrote {summary_path} and {per_env_path}")

  if cfg.record_video and frames:
    out_mp4 = (
      Path(cfg.video_path) if cfg.video_path else (ckpt_dir / "eval_rollout.mp4")
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(1.0 / (env.step_dt * 2)))
    media.write_video(str(out_mp4), frames, fps=max(15, fps))
    print(f"[INFO] Saved EGL rollout video ({len(frames)} frames) -> {out_mp4}")

  env.close()


if __name__ == "__main__":
  main()
