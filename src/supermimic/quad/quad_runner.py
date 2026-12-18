"""Unified multi-size World-Model + Recurrent Spatial BPTT Runner for Unitree Quadrupeds."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Literal

import torch
from tensordict import TensorDict

from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.models import build_mlp
from supermimic.quad.env_cfgs import QuadTrainEnvOverrides
from supermimic.quad.quad_exporter import export_quad_actor_onnx
from supermimic.quad.quad_learners import (
  AnyQuadActor,
  QuadActorCriticLearner,
  QuadPolicyLearnerCfg,
  QuadWorldModelLearner,
)
from supermimic.quad.quad_models import (
  MODEL_SIZE_PRESETS,
  GruPerceptiveActor,
  PerceptiveDynamics,
  QuadModelSize,
  QuadTerrainRepresentation,
  SpatialPerceptiveActor,
)
from supermimic.quad.quad_wm_env import QuadRewardCfg, QuadWorldModelEnv
from supermimic.quad.robots import QUAD_SPECS, QuadRobotName
from supermimic.quad.terrain_map import DifferentiableTerrainMap, make_grid_xy_offsets
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import Ratio
from supermimic.sim_context import SimContext
from supermimic.utils.helpers import extract_action_scale_offset
from supermimic.utils.logger import Logger, LoggerBackend

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper


@dataclass
class QuadRunnerCfg:
  """Configuration for multi-size quadruped perceptive world-model locomotion & avoidance."""

  project: str = "supermimic-quad"
  run_name: str | None = None
  logger_backend: LoggerBackend = "auto"
  log_root: str = "logs"
  archive_dir: str | None = None
  """Optional persistent backup directory (e.g. ``/root/gpufree-share/supermimic_quad/checkpoints``)."""
  warmstart_dir: str | None = None
  warmstart_actor: bool = False

  # Multi-size family targeting Jetson Orin Nano 8GB: "small" | "medium" | "large" | "xl"
  model_size: QuadModelSize = "medium"
  use_spatial_perception: bool = True
  actor_perception: Literal["camera", "none"] = "camera"
  """``none`` trains a blind (proprio + cmd + GRU) actor; the world model and critic keep the
  privileged terrain map. Set ``policy.terrain_pred_weight > 0`` to add the terrain head."""
  cam_dropout_prob: float = 0.0
  cam_fault_probs: tuple[float, float] = (0.0, 0.0)
  """Camera actors only: per-episode share of (offset, noisy) mapping-failure modes, after Miki et
  al. 2022 (who use 0.3 / 0.1). Offset: constant height bias +/- cam_fault_z_m and xy shift
  +/- cam_fault_xy_m; noisy: per-cell noise of amplitude cam_fault_noise_m plus outliers."""
  cam_fault_z_m: float = 0.10
  cam_fault_xy_m: float = 0.06
  cam_fault_noise_m: float = 0.08
  actor_gated_fusion: bool = False
  """Gate the camera embedding with a sigmoid of the GRU state before the action decoder (the
  attentional gate of Miki et al. 2022), so the policy can learn to discount a bad map."""
  """Camera actors only: share of episodes in which the actor's camera map is blanked (every
  cell reads as occluded), in the real env and in imagination, so one policy also walks blind."""

  buffer_size: int = 240
  max_iterations: int = 3500
  replay_ratio: int = 16
  log_interval: int = 10
  save_interval: int = 500
  termination_softness: float = 0.06
  terrain_map_resolution: float = 0.04

  # Legacy v1 overrides (used only when use_spatial_perception=False)
  dynamics_hidden_dims: tuple[int, ...] = (1024, 1024, 1024, 512)
  actor_gru_dim: int = 256
  actor_cam_embed_dim: int = 64
  actor_mlp_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)

  wm: WorldModelLearnerCfg = field(
    default_factory=lambda: WorldModelLearnerCfg(
      lr=2e-4,
      num_batches=8,
      batch_size=2048,
      horizon=8,
      nominal_error_root_pose_pos=0.01,
      nominal_error_root_pose_ori=0.02,
      nominal_error_joint_pos=0.08,
      nominal_error_joint_vel=2.5,
    )
  )
  policy: QuadPolicyLearnerCfg = field(default_factory=QuadPolicyLearnerCfg)
  rewards: QuadRewardCfg = field(default_factory=QuadRewardCfg)
  train_env: QuadTrainEnvOverrides = field(default_factory=QuadTrainEnvOverrides)
  """Training-only env changes (commands, curriculum, terrain mix); applied by ``train_quad.py``."""


def count_parameters(module: torch.nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


def _deploy_param_count(actor: torch.nn.Module) -> int:
  fn = getattr(actor, "deploy_parameters", None)
  return int(fn()) if callable(fn) else count_parameters(actor)


def sample_quad_start(
  buffer: ReplayBuffer, burn_in: int, batch_size: int, has_cam: bool
) -> TensorDict:
  """Sample start state ``t`` plus ``burn_in`` causal history steps ``t-burn_in .. t-1``."""
  if burn_in <= 0:
    td = buffer.sample(1, batch_size).squeeze(1)
    if not has_cam:
      td = td.set("cam_scan", td["proprio"].new_zeros((batch_size, 0)))
    return td.set("init_h", td["actor_h"])

  window, padded = buffer.sample_causal(burn_in + 1, batch_size)
  curr = window[:, -1]
  init_h = torch.where(
    padded[:, 0:1], torch.zeros_like(window["actor_h"][:, 0]), window["actor_h"][:, 0]
  )
  burn_cam = (
    window["cam_scan"][:, :-1]
    if has_cam
    else curr["proprio"].new_zeros((batch_size, burn_in, 0))
  )
  out = curr.clone()
  if not has_cam:
    out = out.set("cam_scan", curr["proprio"].new_zeros((batch_size, 0)))
  out = (
    out.set("init_h", init_h)
    .set("burn_pad", padded[:, :-1])
    .set("burn_proprio", window["proprio"][:, :-1])
    .set("burn_cmd", window["cmd"][:, :-1])
    .set("burn_cam", burn_cam)
  )
  return out


class QuadSuperMimicRunner:
  """Trains a differentiable world model and multi-size recurrent perceptive quadruped policy."""

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: QuadRunnerCfg,
    task_id: str,
    robot_name: QuadRobotName,
    is_stairs: bool,
    is_goal_mode: bool = False,
    device: str = "cuda:0",
  ) -> None:
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.robot_name = robot_name
    self.spec = QUAD_SPECS[robot_name]
    self.is_stairs = is_stairs
    self.is_goal_mode = is_goal_mode
    self.device = device

    self._init_components()

  def _init_components(self) -> None:
    if torch.cuda.is_available():
      # Avoid container cuDNN v9 execution-plan descriptor bug on small Conv2d maps;
      # ATen native im2col + cuBLAS GEMM is faster on 20x24 -> 5x6 grids and CUDA-graph safe.
      torch.backends.cudnn.enabled = False
    # Auto-cap single-graph captured BPTT batch size on 44-48GB GPUs for Large/XL presets;
    # Ratio() automatically scales update frequency so total sample replay ratio stays identical.
    if self.cfg.model_size == "large" and self.cfg.policy.batch_size > 512:
      self.cfg.policy.batch_size = 512
      self.cfg.policy.num_batches = 1
      self.cfg.wm.batch_size = min(768, self.cfg.wm.batch_size)
      self.cfg.wm.num_batches = min(4, self.cfg.wm.num_batches)
      self.cfg.buffer_size = min(140, self.cfg.buffer_size)
    elif self.cfg.model_size == "xl" and self.cfg.policy.batch_size > 384:
      self.cfg.policy.batch_size = 384
      self.cfg.policy.num_batches = 1
      self.cfg.wm.batch_size = min(512, self.cfg.wm.batch_size)
      self.cfg.wm.num_batches = min(4, self.cfg.wm.num_batches)
      self.cfg.buffer_size = min(120, self.cfg.buffer_size)
    unwrapped = self.env.unwrapped
    self.env.reset()
    num_actions = self.env.num_actions
    robot = unwrapped.scene["robot"]
    preset = MODEL_SIZE_PRESETS[self.cfg.model_size]

    self.terrain_map = DifferentiableTerrainMap.from_mj_model(
      mj_model=unwrapped.sim.mj_model,
      env_origins=unwrapped.scene.env_origins,
      is_flat=not self.is_stairs,
      resolution=self.cfg.terrain_map_resolution,
      max_climb_height=self.spec.max_stair_step_height,
      device=self.device,
    )

    self.sim_context = SimContext.from_env(unwrapped)
    default_joint_pos = robot.data.default_joint_pos[0].to(self.device)

    self.representation = QuadTerrainRepresentation(
      num_joints=num_actions,
      dt=unwrapped.step_dt,
      decimation=unwrapped.cfg.decimation,
      default_joint_pos=default_joint_pos,
      terrain_map=self.terrain_map,
      mj_model=unwrapped.sim.mj_model,
      robot_entity=robot,
      spec=self.spec,
      device=self.device,
    ).to(self.device)

    action_scale, action_offset = extract_action_scale_offset(self.env)
    use_spatial = self.cfg.use_spatial_perception and self.is_stairs

    wm_scan_dim = 0
    spatial_wm_chw: tuple[int, int, int] | None = None
    if self.is_stairs and use_spatial:
      wm_off, wm_shape = make_grid_xy_offsets(
        self.spec.spatial_wm_grid_size,
        self.spec.spatial_wm_grid_resolution,
        (0.0, 0.0),
        device=self.device,
      )
      wm_scan_dim = 2 * int(wm_off.shape[0])
      spatial_wm_chw = (2, wm_shape[0], wm_shape[1])
    elif self.is_stairs:
      wm_off, _ = make_grid_xy_offsets(
        self.spec.wm_grid_size, self.spec.wm_grid_resolution, (0.0, 0.0), device=self.device
      )
      wm_scan_dim = int(wm_off.shape[0])

    dyn_dims = (
      preset.dynamics_hidden_dims
      if self.cfg.use_spatial_perception
      else self.cfg.dynamics_hidden_dims
    )
    self.dynamics = PerceptiveDynamics(
      representation=self.representation,
      num_actions=num_actions,
      sim_ctx_dim=self.sim_context.output_dim,
      terrain_scan_dim=wm_scan_dim,
      action_scale=action_scale,
      action_offset=action_offset,
      hidden_dims=dyn_dims,
      spatial_wm_chw=spatial_wm_chw,
      wm_cnn_dim=preset.wm_cnn_dim,
    ).to(self.device)

    self.wm_env = QuadWorldModelEnv(
      dynamics=self.dynamics,
      representation=self.representation,
      terrain_map=self.terrain_map,
      sim_context=self.sim_context,
      spec=self.spec,
      soft_joint_pos_limits=robot.data.soft_joint_pos_limits[0],
      joint_names=list(robot.joint_names),
      is_stairs=self.is_stairs,
      is_goal_mode=self.is_goal_mode,
      use_spatial_perception=self.cfg.use_spatial_perception,
      reward_cfg=self.cfg.rewards,
      termination_softness=self.cfg.termination_softness,
      actor_uses_cam=self.cfg.actor_perception == "camera",
      terrain_target=self.cfg.policy.terrain_pred_weight > 0.0,
      device=self.device,
    )
    self.actor_uses_cam = self.wm_env.cam_scan_dim > 0
    self.cam_dropout = float(self.cfg.cam_dropout_prob)
    if self.cam_dropout > 0.0 and (not self.actor_uses_cam or self.wm_env.spatial_cam_chw is None):
      raise ValueError("cam_dropout_prob > 0 needs a camera actor with the spatial camera map.")
    self.cam_faults = sum(self.cfg.cam_fault_probs) > 0.0
    if self.cam_faults and (not self.actor_uses_cam or self.wm_env.spatial_cam_chw is None):
      raise ValueError("cam_fault_probs needs a camera actor with the spatial camera map.")
    if torch.cuda.is_available() and torch.device(self.device).type == "cuda":
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self.actor: AnyQuadActor
    if self.cfg.use_spatial_perception:
      self.actor = SpatialPerceptiveActor(
        proprio_dim=self.representation.proprio_dim,
        cmd_dim=3,
        cam_scan_dim=self.wm_env.cam_scan_dim,
        action_dim=num_actions,
        spatial_cam_chw=self.wm_env.spatial_cam_chw,
        model_size=self.cfg.model_size,
        terrain_pred_dim=self.wm_env.terrain_target_dim,
        gated_fusion=self.cfg.actor_gated_fusion,
      ).to(self.device)
      critic_dims = preset.critic_hidden_dims
    else:
      if self.wm_env.terrain_target_dim > 0:
        raise ValueError("The terrain prediction head needs use_spatial_perception=True.")
      self.actor = GruPerceptiveActor(
        proprio_dim=self.representation.proprio_dim,
        cmd_dim=3,
        cam_scan_dim=self.wm_env.cam_scan_dim,
        action_dim=num_actions,
        cam_embed_dim=self.cfg.actor_cam_embed_dim,
        gru_hidden_dim=self.cfg.actor_gru_dim,
        mlp_hidden_dims=self.cfg.actor_mlp_dims,
      ).to(self.device)
      critic_dims = self.cfg.critic_hidden_dims

    critic_in_dim = (
      self.representation.rep_state_dim
      + 3
      + self.sim_context.output_dim
      + self.wm_env.wm_scan_dim
    )
    self.critic = build_mlp(critic_in_dim, critic_dims, output_dim=1).to(self.device)

    print(
      f"[INFO] QuadSuperMimic Parameter Summary ({self.task_id} | size={self.cfg.model_size}):\n"
      f"  • Deployed Actor ({self.actor.__class__.__name__}) : {_deploy_param_count(self.actor) / 1e6:.3f} M params (terrain head dim={self.wm_env.terrain_target_dim})\n"
      f"  • Training PerceptiveDynamics              : {count_parameters(self.dynamics) / 1e6:.3f} M params\n"
      f"  • Training PrivilegedCritic                : {count_parameters(self.critic) / 1e6:.3f} M params\n"
      f"  • Proprio={self.representation.proprio_dim}D | Cmd=3D (goal_mode={self.is_goal_mode}) | "
      f"CamScan={self.wm_env.cam_scan_dim}D ({self.wm_env.spatial_cam_chw}) | "
      f"WMScan={self.wm_env.wm_scan_dim}D | GRUState={self.actor.gru_hidden_dim}D"
    )

    if self.cfg.warmstart_dir is not None:
      self._load_warmstart(Path(self.cfg.warmstart_dir))

    schema: dict[str, FieldSpec] = {
      "state": FieldSpec(self.representation.full_state_dim),
      "proprio": FieldSpec(self.representation.proprio_dim),
      "cmd": FieldSpec(3),
      "action": FieldSpec(num_actions),
      "prev_action": FieldSpec(num_actions),
      "actor_h": FieldSpec(self.actor.gru_hidden_dim),
      "sim_ctx": FieldSpec(self.sim_context.output_dim),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self.is_goal_mode:
      schema["goal_w"] = FieldSpec(3)
    if self.actor_uses_cam:
      schema["cam_scan"] = FieldSpec(self.wm_env.cam_scan_dim)
    if self.cam_dropout > 0.0:
      schema["cam_off"] = FieldSpec(dtype=torch.bool)
    if self.cam_faults:
      schema["cam_fault"] = FieldSpec(4)

    self.replay_buffer = ReplayBuffer(
      schema=schema,
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.wm_learner = QuadWorldModelLearner(
      self.dynamics, self.representation, self.wm_env, self.cfg.wm, device=self.device
    )
    self.policy_learner = QuadActorCriticLearner(
      self.actor, self.critic, self.wm_env, self.cfg.policy, device=self.device
    )

    self._actor_hidden = torch.zeros(
      (self.env.num_envs, self.actor.gru_hidden_dim), device=self.device
    )
    self._cam_off = torch.rand(self.env.num_envs, device=self.device) < self.cam_dropout
    self._cam_fault = self._sample_cam_fault(self.env.num_envs)
    self._pending_norms: list[
      tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = []

  def _sample_cam_fault(self, n: int) -> torch.Tensor:
    """Per-episode mapping-failure parameters ``[n, 4]`` (z bias, x shift, y shift, noise)."""
    out = torch.zeros((n, 4), device=self.device)
    if not self.cam_faults:
      return out
    p_off, p_noisy = self.cfg.cam_fault_probs
    u = torch.rand(n, device=self.device)
    is_off = u < p_off
    is_noisy = (u >= p_off) & (u < p_off + p_noisy)

    def sym() -> torch.Tensor:
      return torch.rand(n, device=self.device) * 2.0 - 1.0

    out[:, 0] = torch.where(is_off, sym() * self.cfg.cam_fault_z_m, out[:, 0])
    out[:, 1] = torch.where(is_off, sym() * self.cfg.cam_fault_xy_m, out[:, 1])
    out[:, 2] = torch.where(is_off, sym() * self.cfg.cam_fault_xy_m, out[:, 2])
    out[:, 3] = torch.where(is_noisy, torch.full_like(out[:, 3], self.cfg.cam_fault_noise_m), out[:, 3])
    return out

  def _load_warmstart(self, ckpt_dir: Path) -> None:
    wm_path = ckpt_dir / "world_model.pt"
    if wm_path.exists():
      bundle = torch.load(wm_path, map_location=self.device)
      self.dynamics.load_state_dict(bundle["dynamics"])
      self.sim_context.load_state_dict(bundle["sim_context"])
      print(f"[INFO] Warm-started PerceptiveDynamics from {wm_path}")
    if self.cfg.warmstart_actor and (ckpt_dir / "actor.pt").exists():
      self.actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location=self.device))
      print(f"[INFO] Warm-started Actor from {ckpt_dir / 'actor.pt'}")

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      clean_proprio = obs["actor"].to(self.device)
      cmd = obs["command"].to(self.device)
      goal_w = obs["goal_w"].to(self.device) if self.is_goal_mode else None
      sim_ctx = self.sim_context.read(self.env.unwrapped)

      aux_state = self.representation.extract_aux_state(curr_states)
      if self.actor_uses_cam:
        _, cam_scan = self.wm_env.query_scans(
          aux_state, corrupt_cam=True, fault=self._cam_fault if self.cam_faults else None
        )
        if self.cam_dropout > 0.0:
          cam_scan = self.wm_env.blank_cam_scan(cam_scan, self._cam_off)
      else:
        cam_scan = clean_proprio.new_zeros((clean_proprio.shape[0], 0))
      noisy_proprio = self.representation.add_proprio_noise(clean_proprio)

      pre_h = self._actor_hidden.clone()
      self.actor.eval()
      actions, next_h = self.actor(noisy_proprio, cmd, cam_scan, self._actor_hidden)

      raw_actions = actions.detach().clone()
      prev_action = self.env.unwrapped.action_manager.action.clone()

      _, rewards, dones, extras = self.env.step(raw_actions)
      truncated = extras.get(
        "time_outs",
        torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
      )
      terminated = self.env.unwrapped.termination_manager.terminated.bool() & ~truncated.bool()

      fields: dict[str, torch.Tensor] = {
        "state": curr_states,
        "proprio": clean_proprio,
        "cmd": cmd,
        "action": raw_actions,
        "prev_action": prev_action,
        "actor_h": pre_h,
        "sim_ctx": sim_ctx,
        "terminated": terminated,
        "truncated": truncated.bool(),
      }
      if self.is_goal_mode and goal_w is not None:
        fields["goal_w"] = goal_w
      if self.actor_uses_cam:
        fields["cam_scan"] = cam_scan
      if self.cam_dropout > 0.0:
        fields["cam_off"] = self._cam_off.clone()
      if self.cam_faults:
        fields["cam_fault"] = self._cam_fault.clone()
      self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

      reset_mask = dones.bool().unsqueeze(-1)
      self._actor_hidden = torch.where(reset_mask, torch.zeros_like(next_h), next_h)
      if self.cam_dropout > 0.0:
        redraw = torch.rand_like(self._cam_off, dtype=torch.float32) < self.cam_dropout
        self._cam_off = torch.where(dones.bool(), redraw, self._cam_off)
      if self.cam_faults:
        fresh = self._sample_cam_fault(self.env.num_envs)
        self._cam_fault = torch.where(dones.bool().unsqueeze(-1), fresh, self._cam_fault)

      self._pending_norms.append(
        (
          curr_states.clone(),
          raw_actions.clone(),
          noisy_proprio.clone(),
          cmd.clone(),
          cam_scan.clone(),
        )
      )
      self.logger.process_env_step(rewards, terminated, extras)

    self._flush_norms()
    return self.env.num_envs

  def _flush_norms(self) -> None:
    if not self._pending_norms:
      return
    states, acts, proprios, cmds, cams = zip(*self._pending_norms, strict=True)
    self.wm_learner.update_normalization(torch.cat(states), torch.cat(acts))
    self.actor.update_normalization(torch.cat(proprios), torch.cat(cmds), torch.cat(cams))
    self._pending_norms.clear()

  def save_checkpoint(self, log_dir: Path, step: int) -> None:
    wm_bundle = {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
      "step": step,
    }
    torch.save(wm_bundle, log_dir / "world_model.pt")
    torch.save(self.actor.state_dict(), log_dir / "actor.pt")
    torch.save(self.critic.state_dict(), log_dir / "critic.pt")
    export_quad_actor_onnx(
      actor=self.actor,
      env=self.env.unwrapped,
      spec=self.spec,
      out_dir=log_dir,
      run_name=self.run_name,
      is_goal_mode=self.is_goal_mode,
    )
    if self.cfg.archive_dir:
      arch = Path(self.cfg.archive_dir) / self.task_id / log_dir.name
      arch.mkdir(parents=True, exist_ok=True)
      for fname in (
        "world_model.pt",
        "actor.pt",
        "critic.pt",
        "policy_quad_deploy.onnx",
        "deploy_meta.json",
        "run_config.json",
        "metrics.jsonl",
      ):
        src = log_dir / fname
        if src.exists():
          shutil.copy2(src, arch / fname)

  def run(self) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    self.run_name = self.cfg.run_name or f"{self.task_id}-{self.cfg.model_size}-{timestamp}"
    log_dir = Path(self.cfg.log_root, self.task_id, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)

    full_cfg = {
      "task_id": self.task_id,
      "robot_name": self.robot_name,
      "is_stairs": self.is_stairs,
      "is_goal_mode": self.is_goal_mode,
      "model_size": self.cfg.model_size,
      "actor_params": _deploy_param_count(self.actor),
      "dynamics_params": count_parameters(self.dynamics),
      "critic_params": count_parameters(self.critic),
      "actor_terrain_pred_dim": self.wm_env.terrain_target_dim,
      "num_envs": self.env.num_envs,
      "runner_cfg": asdict(self.cfg),
      "robot_spec": asdict(self.spec),
    }
    self.logger = Logger(
      run_name=self.run_name,
      num_envs=self.env.num_envs,
      max_episode_length=self.env.max_episode_length,
      device=self.device,
      log_dir=log_dir,
      backend=self.cfg.logger_backend,
      project=self.cfg.project,
      config=full_cfg,
    )

    self.env.reset()
    self._actor_hidden.zero_()
    print(f"[INFO] Starting QuadSuperMimic loop for {self.cfg.max_iterations} steps -> {log_dir}")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    min_ready = max(self.cfg.wm.horizon, self.cfg.policy.burn_in + 2)
    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0

    try:
      for step in range(self.cfg.max_iterations):
        num_collected_steps += self.step()

        for _ in range(should_train(step)):
          if self.replay_buffer.num_transitions < min_ready:
            continue

          data = (
            self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
            for _ in range(self.cfg.wm.num_batches)
          )
          starts = (
            sample_quad_start(
              self.replay_buffer,
              self.cfg.policy.burn_in,
              self.cfg.policy.batch_size,
              has_cam=self.actor_uses_cam,
            )
            for _ in range(self.cfg.policy.num_batches)
          )

          t_wm = time.time()
          wm_logs = self.wm_learner.update(data)
          wm_learn_time += time.time() - t_wm

          t_pol = time.time()
          pol_logs = self.policy_learner.update(starts)
          policy_learn_time += time.time() - t_pol

          loss_dict.update(wm_logs)
          loss_dict.update(pol_logs)

        if step % self.cfg.log_interval == 0:
          elapsed = time.time() - start_time
          collect_time = max(0.0, elapsed - (wm_learn_time + policy_learn_time))
          self.logger.log(
            it=log_count,
            total_it=max(1, self.cfg.max_iterations // self.cfg.log_interval),
            collect_time=collect_time,
            wm_learn_time=wm_learn_time,
            policy_learn_time=policy_learn_time,
            loss_dict=loss_dict,
            num_collected_steps=num_collected_steps,
          )
          log_count += 1
          start_time = time.time()
          wm_learn_time = 0.0
          policy_learn_time = 0.0
          num_collected_steps = 0

        if step > 0 and step % self.cfg.save_interval == 0:
          self.save_checkpoint(log_dir, step)

      self.save_checkpoint(log_dir, self.cfg.max_iterations)
    finally:
      self.logger.close()
      close_fn = getattr(self.env, "close", None)
      if close_fn is not None:
        close_fn()

    return log_dir
