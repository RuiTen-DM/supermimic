"""Unit tests for Multi-Size Spatial Perceptive Quadruped SuperMimic, ESDF, Ray Occlusion & Logger."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from supermimic.quad.goal_command import compute_body_goal_cmd
from supermimic.quad.quad_models import (
  GruPerceptiveActor,
  QuadModelSize,
  SpatialPerceptiveActor,
)
from supermimic.quad.terrain_map import (
  CameraRayOcclusionLUT,
  DifferentiableTerrainMap,
  corrupt_head_camera_scan,
  make_grid_xy_offsets,
)
from supermimic.utils.logger import Logger


def test_differentiable_terrain_map_gradients() -> None:
  """Verify bilinear grid_sample terrain lookup carries smooth spatial gradients."""
  xs = torch.linspace(-4.0, 4.0, 81)
  stair_row = torch.floor((xs + 4.0) / 0.4) * 0.12
  hmap = stair_row.unsqueeze(0).repeat(61, 1).unsqueeze(0).unsqueeze(0)
  tmap = DifferentiableTerrainMap(
    hmap=hmap,
    x_min=-4.0,
    x_max=4.0,
    y_min=-3.0,
    y_max=3.0,
    max_distance=5.0,
    resolution=0.10,
    max_climb_height=0.17,
  )
  # Pure 12cm staircase must NOT trigger false-positive non-climbable obstacles
  assert not tmap.has_obstacles

  xy = torch.tensor([[0.15, 0.0], [1.25, -0.2]], requires_grad=True)
  z = tmap.query_points(xy)
  z.sum().backward()
  assert xy.grad is not None
  assert torch.isfinite(xy.grad).all()
  assert xy.grad[:, 0].abs().sum() > 0.0

  offsets, shape = make_grid_xy_offsets((1.2, 0.9), 0.1, (0.75, 0.0))
  root_pos = torch.tensor([[0.0, 0.0, 0.5]], requires_grad=True)
  root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
  scan = tmap.query_yaw_grid(root_pos, root_quat, offsets)
  assert scan.shape == (1, offsets.shape[0])
  noisy = corrupt_head_camera_scan(scan, shape)
  assert noisy.shape == scan.shape


def test_esdf_and_camera_ray_occlusion_behind_pillar() -> None:
  """Verify tall pillars generate accurate signed ESDF gradients and cast geometric camera shadows."""
  res = 0.04
  xs = torch.arange(-3.0, 3.0 + 0.5 * res, res)
  ys = torch.arange(-3.0, 3.0 + 0.5 * res, res)
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  # Place a 0.78m cylindrical pillar of radius 0.20m centered at (x=0.80, y=0.0)
  in_pillar = ((gx - 0.80) ** 2 + gy**2) <= (0.20**2)
  hmap = torch.where(in_pillar, torch.full_like(gx, 0.78), torch.zeros_like(gx))
  tmap = DifferentiableTerrainMap(
    hmap=hmap.unsqueeze(0).unsqueeze(0),
    x_min=-3.0,
    x_max=float(xs[-1]),
    y_min=-3.0,
    y_max=float(ys[-1]),
    resolution=res,
    max_climb_height=0.17,
  )
  assert tmap.has_obstacles

  # Query ESDF inside pillar, near pillar surface, and far away
  pts = torch.tensor([[0.80, 0.0], [0.40, 0.0], [-1.0, 0.0]], requires_grad=True)
  esdf, normals = tmap.query_esdf_and_normal(pts)
  assert esdf[0].item() < 0.0  # Inside solid pillar
  assert 0.12 < esdf[1].item() < 0.28  # ~0.20m outside radius-0.20m pillar at x=0.80
  assert normals[1, 0].item() < -0.85  # Outward normal on -X face points in -X direction!
  esdf.sum().backward()
  assert pts.grad is not None and torch.isfinite(pts.grad).all()

  # Verify head-camera line-of-sight ray occlusion casts shadow behind pillar (x > 1.05, y ~ 0)
  cam_off, cam_shape = make_grid_xy_offsets((1.38, 1.14), 0.06, (0.84, 0.0))
  lut = CameraRayOcclusionLUT(cam_off, cam_shape, (0.288, 0.0, 0.077))
  r_pos = torch.tensor([[0.0, 0.0, 0.31]])
  r_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  spatial = tmap.query_spatial_cam_map(
    r_pos, r_quat, cam_off, cam_shape, lut, nominal_base_height=0.31, corrupt=False
  ).view(1, 3, cam_shape[0], cam_shape[1])

  vis_ch = spatial[0, 2]  # [20, 24]
  mid_y = cam_shape[0] // 2
  # Front of pillar (ix=5 -> x ~ 0.45m) is visible; directly behind pillar (ix=20 -> x ~ 1.35m) is occluded!
  assert vis_ch[mid_y, 5].item() > 0.5
  assert vis_ch[mid_y, 20].item() < 0.5


@pytest.mark.parametrize(
  ("size", "min_m", "max_m"),
  [
    ("small", 0.55, 1.40),
    ("medium", 2.50, 5.20),
    ("large", 8.50, 15.50),
    ("xl", 20.00, 33.00),
  ],
)
def test_multi_size_spatial_perceptive_actors(
  size: QuadModelSize, min_m: float, max_m: float
) -> None:
  """Verify all 4 Orin Nano model sizes (S/M/L/XL) scale cleanly and run recurrently."""
  chw = (3, 20, 24)
  cam_dim = chw[0] * chw[1] * chw[2]
  actor = SpatialPerceptiveActor(
    proprio_dim=42,
    cmd_dim=3,
    cam_scan_dim=cam_dim,
    action_dim=12,
    spatial_cam_chw=chw,
    model_size=size,
  )
  params_m = sum(p.numel() for p in actor.parameters()) / 1e6
  assert min_m <= params_m <= max_m, f"{size} actor had {params_m:.2f}M params"

  b = 4
  p = torch.randn(b, 42)
  c = torch.randn(b, 3)
  cam = torch.randn(b, cam_dim).clamp(-1.0, 1.0)
  h0 = torch.zeros(b, actor.gru_hidden_dim)
  actor.update_normalization(p, c, cam)
  act, h1 = actor(p, c, cam, h0)
  assert act.shape == (b, 12)
  assert h1.shape == (b, actor.gru_hidden_dim)
  assert torch.isfinite(act).all() and (act.abs() <= 4.0).all()


def test_blind_actor_with_terrain_prediction_head(tmp_path: Path) -> None:
  """A blind actor ignores cam_scan, its terrain head trains the GRU, and ONNX excludes the head."""
  import numpy as np
  import onnx
  import onnxruntime as ort

  from supermimic.quad.quad_exporter import _FlatQuadOnnxWrapper

  k_terrain = 19 * 15
  actor = SpatialPerceptiveActor(
    proprio_dim=42,
    cmd_dim=3,
    cam_scan_dim=0,
    action_dim=12,
    model_size="medium",
    terrain_pred_dim=k_terrain,
  )
  head_params = sum(p.numel() for p in actor.terrain_head.parameters())
  assert actor.deploy_parameters() == sum(p.numel() for p in actor.parameters()) - head_params
  assert actor.spatial_encoder is None and actor.cam_fallback is None

  b = 4
  p, c = torch.randn(b, 42), torch.randn(b, 3)
  h = torch.zeros(b, actor.gru_hidden_dim)
  act_a, h_a = actor(p, c, torch.zeros(b, 0), h)
  act_b, _ = actor(p, c, torch.randn(b, 1440), h)  # any cam input is ignored
  assert torch.allclose(act_a, act_b)

  pred = actor.predict_terrain(h_a)
  assert pred.shape == (b, k_terrain)
  pred.pow(2).mean().backward()
  gru_grad = sum(
    p.grad.abs().sum() for p in actor.gru_stack.parameters() if p.grad is not None
  )
  assert gru_grad > 0, "terrain loss must reach the GRU"

  onnx_file = tmp_path / "blind.onnx"
  torch.onnx.export(
    _FlatQuadOnnxWrapper(actor.eval()),
    (p[:1], c[:1], h[:1]),
    str(onnx_file),
    input_names=["proprio", "cmd", "h_in"],
    output_names=["actions", "h_out"],
    opset_version=18,
    dynamo=False,
  )
  sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
  assert [i.name for i in sess.get_inputs()] == ["proprio", "cmd", "h_in"]
  onnx_params = sum(int(np.prod(t.dims)) for t in onnx.load(str(onnx_file)).graph.initializer)
  assert onnx_params < actor.deploy_parameters() + 1000


def test_differentiable_body_goal_cmd() -> None:
  """Verify body-frame local goal direction rotates differentiably with yaw."""
  pos = torch.tensor([[1.0, 2.0, 0.31]], requires_grad=True)
  # 90 deg yaw (+Y in world) -> quat = (cos(45°), 0, 0, sin(45°))
  s45 = 2.0**-0.5
  quat = torch.tensor([[s45, 0.0, 0.0, s45]], requires_grad=True)
  goal = torch.tensor([[1.0, 5.0, 0.9]])  # 3m along +Y in world -> straight ahead (+X) in body!
  cmd = compute_body_goal_cmd(pos, quat, goal)
  assert cmd.shape == (1, 3)
  assert cmd[0, 0].item() > 0.98
  assert abs(cmd[0, 1].item()) < 0.05
  assert abs(cmd[0, 2].item() - 0.9) < 0.05
  cmd.sum().backward()
  assert pos.grad is not None and quat.grad is not None


def test_gru_perceptive_actor_parameter_budget_and_shapes() -> None:
  """Verify legacy GruPerceptiveActor remains backward-compatible."""
  actor = GruPerceptiveActor(
    proprio_dim=42,
    cmd_dim=3,
    cam_scan_dim=130,
    action_dim=12,
    cam_embed_dim=64,
    gru_hidden_dim=256,
    mlp_hidden_dims=(512, 256, 128),
  )
  n_params = sum(p.numel() for p in actor.parameters())
  assert 500_000 <= n_params <= 1_500_000

  b = 8
  p = torch.randn(b, 42)
  c = torch.randn(b, 3)
  cam = torch.randn(b, 130)
  h0 = torch.zeros(b, 256)
  actor.update_normalization(p, c, cam)
  act, h1 = actor(p, c, cam, h0)
  assert act.shape == (b, 12)
  assert h1.shape == (b, 256)
  assert (act.abs() <= 4.0).all()


def test_local_logger_without_wandb(tmp_path: Path) -> None:
  """Verify Logger writes metrics.jsonl and run_config.json cleanly offline."""
  logger = Logger(
    run_name="unit-test-quad",
    num_envs=4,
    max_episode_length=100,
    device="cpu",
    log_dir=tmp_path,
    backend="local",
    config={"robot": "go2"},
  )
  logger.process_env_step(
    rewards=torch.ones(4),
    terminated=torch.tensor([True, False, False, False]),
    extras={},
  )
  logger.log(
    it=0,
    total_it=10,
    collect_time=0.1,
    wm_learn_time=0.2,
    policy_learn_time=0.3,
    loss_dict={"Loss/state": torch.tensor(0.05), "Policy/reward": 2.1},
    num_collected_steps=40,
  )
  logger.close()
  assert (tmp_path / "run_config.json").exists()
  assert (tmp_path / "metrics.jsonl").exists()


def test_train_env_overrides_stairs() -> None:
  """Training-only overrides change commands, curriculum and terrain mix; defaults change nothing."""
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.quad.curriculum import terrain_levels_vel_tunable
  from supermimic.quad.env_cfgs import QuadTrainEnvOverrides, apply_train_env_overrides

  base = load_env_cfg("SuperMimic-Quad-Stairs-Go2", play=False)
  apply_train_env_overrides(base, QuadTrainEnvOverrides())
  assert base.curriculum["terrain_levels"].func is not terrain_levels_vel_tunable
  assert len(base.curriculum["command_vel"].params["velocity_stages"]) == 3

  cfg = load_env_cfg("SuperMimic-Quad-Stairs-Go2", play=False)
  ov = QuadTrainEnvOverrides(
    cmd_lin_vel_x=(-0.5, 1.0),
    cmd_rel_forward_envs=0.4,
    demote_fraction=0.3,
    top_keep=3,
    terrain_proportions=(0.1, 0.2, 0.35, 0.15, 0.1, 0.1),
    max_step_height=0.2,
  )
  apply_train_env_overrides(cfg, ov)
  twist = cfg.commands["twist"]
  assert twist.ranges.lin_vel_x == (-0.5, 1.0) and twist.rel_forward_envs == 0.4
  stages = cfg.curriculum["command_vel"].params["velocity_stages"]
  assert len(stages) == 1 and stages[0]["lin_vel_x"] == (-0.5, 1.0)
  term = cfg.curriculum["terrain_levels"]
  assert term.func is terrain_levels_vel_tunable
  assert term.params["demote_fraction"] == 0.3 and term.params["top_keep"] == 3
  subs = cfg.scene.terrain.terrain_generator.sub_terrains
  assert subs["stairs_down_inv"].proportion == 0.35
  assert subs["stairs_down_inv"].step_height_range[1] == 0.2
  assert subs["stairs_up_moderate"].step_height_range[1] < 0.15  # moderate stairs untouched
  with pytest.raises(ValueError):
    apply_train_env_overrides(cfg, QuadTrainEnvOverrides(terrain_proportions=(1.0,)))


def test_blank_spatial_cam_scan() -> None:
  """Camera dropout blanks only the selected envs, to the encoding of fully occluded cells."""
  from supermimic.quad.terrain_map import blank_spatial_cam_scan

  k = 6
  cam = torch.rand(3, 3 * k)
  off = torch.tensor([True, False, True])
  out = blank_spatial_cam_scan(cam, off, nominal_base_height=0.3)
  assert torch.equal(out[1], cam[1])
  for i in (0, 2):
    assert torch.allclose(out[i, :k], torch.full((k,), -0.2))  # flat ground at -0.3 m / 1.5
    assert torch.count_nonzero(out[i, k:]) == 0  # obstacle and visibility channels
  assert blank_spatial_cam_scan(cam, None, 0.3) is cam


def test_camera_fault_model_and_gated_actor() -> None:
  """Mapping faults shift / offset / perturb the camera map; the gated actor keeps the ONNX contract."""
  res = 0.04
  xs = torch.arange(-3.0, 3.0 + 0.5 * res, res)
  gx, gy = torch.meshgrid(xs, xs, indexing="xy")
  hmap = torch.where(gx > 0.5, torch.full_like(gx, 0.15), torch.zeros_like(gx))  # one 15 cm step
  tmap = DifferentiableTerrainMap(
    hmap=hmap.unsqueeze(0).unsqueeze(0),
    x_min=-3.0,
    x_max=float(xs[-1]),
    y_min=-3.0,
    y_max=float(xs[-1]),
    resolution=res,
    max_climb_height=0.17,
  )
  cam_off, cam_shape = make_grid_xy_offsets((1.38, 1.14), 0.06, (0.84, 0.0))
  lut = CameraRayOcclusionLUT(cam_off, cam_shape, (0.288, 0.0, 0.077))
  r_pos = torch.tensor([[0.0, 0.0, 0.31]] * 2)
  r_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)

  def query(fault: torch.Tensor | None) -> torch.Tensor:
    return tmap.query_spatial_cam_map(
      r_pos, r_quat, cam_off, cam_shape, lut, nominal_base_height=0.31, corrupt=False, fault=fault
    )

  clean = query(None)
  assert torch.allclose(query(torch.zeros(2, 4)), clean)
  k = cam_shape[0] * cam_shape[1]
  vis = clean[:, 2 * k :] > 0.5
  biased = query(torch.tensor([[0.06, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
  delta = (biased[0, :k] - clean[0, :k]) * 1.5
  # Seen cells move up by the bias, weighted by the soft line-of-sight visibility (> 0.45).
  assert ((delta[vis[0]] > 0.025) & (delta[vis[0]] < 0.0601)).all()
  assert torch.allclose(biased[1], clean[1])
  shifted = query(torch.tensor([[0.0, 0.3, 0.0, 0.0]] * 2))  # map built 0.3 m ahead: step looks closer
  assert (shifted[0, :k] > clean[0, :k] + 1e-3).any()
  noisy = query(torch.tensor([[0.0, 0.0, 0.0, 0.08]] * 2))
  err = (noisy[:, :k] - clean[:, :k]).abs() * 1.5  # noise <= 0.08 m plus outliers of 0.24 m
  assert (err <= 0.32 + 1e-4).all() and (err > 1e-3).any()

  actor = SpatialPerceptiveActor(
    proprio_dim=42,
    cmd_dim=3,
    cam_scan_dim=3 * k,
    action_dim=12,
    spatial_cam_chw=(3, cam_shape[0], cam_shape[1]),
    model_size="small",
    gated_fusion=True,
  )
  assert actor.cam_gate is not None
  h = torch.zeros(2, actor.gru_hidden_dim)
  actions, h_out = actor(torch.randn(2, 42), torch.randn(2, 3), clean, h)
  assert actions.shape == (2, 12) and h_out.shape == h.shape


def test_attention_qkv_split_matches_5d_view_and_has_no_gather(tmp_path: Path) -> None:
  """q / k / v come from a channel split (TensorRT 10.3 on the Orin miscompiles the 5D view +
  index form); the values must equal the old view(b, n, 3, H, Dh)[:, :, i] layout, and the
  exported graph must not contain Gather on the attention path."""
  import onnx

  from supermimic.quad.quad_exporter import export_actor_onnx_file
  from supermimic.quad.quad_models import (
    ProprioSpatialCrossAttention,
    _SpatialTransformerBlock2d,
  )

  torch.manual_seed(0)
  blk = _SpatialTransformerBlock2d(40, num_heads=8).eval()
  x = torch.randn(2, 30, 40)
  b, n, d = x.shape
  qkv = blk.qkv(blk.norm1(x)).view(b, n, 3, blk.num_heads, blk.head_dim)
  q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
  attn = torch.softmax((q @ k.transpose(-2, -1)) * blk.scale, dim=-1)
  ref = x + blk.proj((attn @ v).transpose(1, 2).reshape(b, n, d))
  ref = ref + blk.fc2(blk.act(blk.fc1(blk.norm2(ref))))
  torch.testing.assert_close(blk(x), ref)

  xa = ProprioSpatialCrossAttention(
    cond_dim=12, token_dim=40, num_queries=2, num_heads=4, out_dim=16
  ).eval()
  cond, tok = torch.randn(2, 12), torch.randn(2, 30, 40)
  kv = xa.kv_proj(tok).view(2, 30, 2, 4, 10)
  q = xa.q_norm(xa.q_gen(cond).view(2, 2, 40))
  qh = q.view(2, 2, 4, 10).transpose(1, 2)
  k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
  a = torch.softmax((qh @ k.transpose(-2, -1)) * xa.scale, dim=-1)
  q = q + xa.attn_proj((a @ v).transpose(1, 2).reshape(2, 2, 40))
  q = q + xa.ffn2(xa.act(xa.ffn1(xa.ffn_norm(q))))
  ref = xa.act(xa.out_norm(xa.out_proj(q.reshape(2, 80))))
  torch.testing.assert_close(xa(cond, tok), ref)

  actor = SpatialPerceptiveActor(
    proprio_dim=42,
    cmd_dim=3,
    cam_scan_dim=1440,
    action_dim=12,
    spatial_cam_chw=(3, 20, 24),
    model_size="small",
  )
  path = tmp_path / "actor.onnx"
  export_actor_onnx_file(actor, path)
  ops = {node.op_type for node in onnx.load(str(path)).graph.node}
  assert "Gather" not in ops or all(
    "blocks" not in node.name and "cross_attn" not in node.name
    for node in onnx.load(str(path)).graph.node
    if node.op_type == "Gather"
  )


def test_train_env_dynamics_randomization_overrides():
  """Motor delay, PD gain scale and base payload overrides reach the env config."""
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.quad.env_cfgs import QuadTrainEnvOverrides, apply_train_env_overrides

  cfg = load_env_cfg("SuperMimic-Quad-Stairs-Go2", play=False)
  apply_train_env_overrides(
    cfg,
    QuadTrainEnvOverrides(
      actuator_delay_lag=(1, 3), pd_gain_scale=(0.9, 1.1), base_mass_add_kg=(0.0, 1.0)
    ),
  )
  acts = cfg.scene.entities["robot"].articulation.actuators
  assert all(a.delay_min_lag == 1 and a.delay_max_lag == 3 for a in acts)
  assert cfg.events["pd_gains"].params["kp_range"] == (0.9, 1.1)
  assert cfg.events["base_mass"].params["operation"] == "add"
  # Defaults change nothing.
  cfg2 = load_env_cfg("SuperMimic-Quad-Stairs-Go2", play=False)
  apply_train_env_overrides(cfg2, QuadTrainEnvOverrides())
  assert "pd_gains" not in cfg2.events and "base_mass" not in cfg2.events
  assert all(a.delay_max_lag == 0 for a in cfg2.scene.entities["robot"].articulation.actuators)


@pytest.mark.parametrize("robot", ["go2", "b2", "go2w", "b2w", "a2", "as2"])
def test_quad_robot_assets_follow_stack_conventions(robot: str) -> None:
  """Every robot MJCF compiles as a 12-DoF quadruped with the names the quad stack looks up."""
  import mujoco

  from supermimic.quad.robots import QUAD_SPECS, get_quad_entity_cfg

  spec = QUAD_SPECS[robot]
  model = get_quad_entity_cfg(robot).spec_fn().compile()
  free = mujoco.mjtJoint.mjJNT_FREE
  hinge = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != free]
  assert len(hinge) == 12 and not any("wheel" in n for n in hinge)
  assert model.body(spec.base_body_name) is not None
  for leg, calf in zip(spec.foot_site_names, spec.calf_body_names, strict=True):
    site = model.site(leg)
    assert model.site_bodyid[site.id] == model.body(calf).id
    assert model.geom(f"{leg}_foot_collision") is not None
  for name in ("head_camera", "imu"):
    assert model.site(name) is not None
  assert model.sensor("imu_ang_vel") is not None


def test_r1_humanoid_asset_and_velocity_task() -> None:
  """R1 compiles with 24 joints and the names mjlab's G1 velocity task looks up."""
  import re

  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.humanoid.r1 import R1_ACTION_SCALE, get_r1_robot_cfg

  model = get_r1_robot_cfg().spec_fn().compile()
  assert model.njnt - 1 == 24
  for name in ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"):
    assert model.body(name) is not None
  for side in ("left", "right"):
    assert model.site(f"{side}_foot") is not None
    for i in range(1, 6):
      assert model.geom(f"{side}_foot{i}_collision") is not None
  assert model.sensor("imu_ang_vel") is not None and model.sensor("root_angmom") is not None
  joints = [model.joint(i).name for i in range(1, model.njnt)]
  assert all(any(re.fullmatch(k, j) for k in R1_ACTION_SCALE) for j in joints)
  cfg = load_env_cfg("SuperMimic-Velocity-Flat-R1")
  assert cfg.commands["twist"].ranges.lin_vel_x == (-0.4, 0.6)
  assert cfg.commands["twist"].resampling_time_range == (1.0, 3.0)
  # No curriculum term may rewrite the command ranges (G1's command_vel did, from step 0).
  assert "command_vel" not in cfg.curriculum
