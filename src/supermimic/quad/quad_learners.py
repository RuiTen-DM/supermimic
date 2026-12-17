"""Supervised Perceptive World Model Learner and Recurrent BPTT Actor-Critic Learner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)
from supermimic.learners.policy_learner import gae_returns
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.quad.quad_models import (
  GruPerceptiveActor,
  PerceptiveDynamics,
  QuadTerrainRepresentation,
  SpatialPerceptiveActor,
)
from supermimic.quad.quad_wm_env import QuadWorldModelEnv

AnyQuadActor = GruPerceptiveActor | SpatialPerceptiveActor


class QuadWorldModelLearner:
  """Trains ``PerceptiveDynamics`` over k-step windows conditioned on local terrain & ESDF."""

  def __init__(
    self,
    dynamics: PerceptiveDynamics,
    representation: QuadTerrainRepresentation,
    wm_env: QuadWorldModelEnv,
    cfg: WorldModelLearnerCfg,
    device: str = "cuda:0",
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.wm_env = wm_env
    self.cfg = cfg
    self.device = device

    self._all_params = list(dynamics.parameters())
    self.optimizers = build_optimizers([dynamics], cfg.lr, device=device)
    self.loss_group_weights = {
      name: 1.0 / getattr(cfg, attr) ** 2
      for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
    }

    self._compiled_rollout = torch.compile(self._rollout)
    self._compiled_compute_losses = torch.compile(self._compute_losses)
    self._compiled_represent = torch.compile(self.representation.represent)
    self._captured_update = CapturedUpdate(
      self._update_from,
      lambda: graph_state([dynamics, representation], self.optimizers),
    )

  def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
    rep_states = self.representation.represent(states)
    rep_flat = rep_states.reshape(-1, rep_states.shape[-1])
    act_flat = actions.reshape(-1, actions.shape[-1])
    for n in self.dynamics.normalizers():
      n.train()
    self.dynamics.state_normalizer.update(rep_flat)
    self.dynamics.action_normalizer.update(self.dynamics.proc(act_flat))
    for n in self.dynamics.normalizers():
      n.eval()

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for p in self._all_params:
      p.requires_grad_(True)
    batches = torch.stack([td.select("state", "action", "sim_ctx") for td in data])
    return self._captured_update(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []
    for td in batches.unbind(0):
      full_states = td["state"]
      actions = td["action"]
      all_rep = self._compiled_represent(full_states)
      all_aux = self.representation.extract_aux_state(full_states)

      init_rep = all_rep[:, 0, :]
      init_aux = all_aux[:, 0, :]
      sim_ctx = td["sim_ctx"][:, 0]

      pred_rep, pred_aux = self._compiled_rollout(init_rep, actions, init_aux, sim_ctx)
      loss_state, group_mse = self._compiled_compute_losses(
        pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:]
      )
      _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)
      stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

    names = ["state", *self.loss_group_weights]
    means = torch.stack(stats).mean(0)
    return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

  def _rollout(
    self,
    init_rep_state: torch.Tensor,
    actions: torch.Tensor,
    init_aux: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    rep_state, aux = init_rep_state, init_aux
    pred_rep: list[torch.Tensor] = []
    pred_aux: list[torch.Tensor] = []
    for k in range(actions.shape[1] - 1):
      wm_scan, _ = self.wm_env.query_scans(aux, corrupt_cam=False)
      aux, rep_state = self.dynamics(rep_state, actions[:, k], aux, sim_ctx, wm_scan)
      pred_rep.append(rep_state)
      pred_aux.append(aux)
    return torch.stack(pred_rep, dim=1), torch.stack(pred_aux, dim=1)

  def _compute_losses(
    self,
    pred_rep: torch.Tensor,
    pred_aux: torch.Tensor,
    gt_rep: torch.Tensor,
    gt_aux: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    pred_blocks = self.representation.loss_blocks(pred_rep, pred_aux)
    gt_blocks = self.representation.loss_blocks(gt_rep, gt_aux)
    sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
    group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
    widths = torch.stack([group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()])
    weights = torch.stack(
      [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
    )
    loss_state = (group_mse * weights * widths).sum() / widths.sum()
    return loss_state, group_mse


@dataclass
class QuadPolicyLearnerCfg:
  lr: float = 3e-4
  num_batches: int = 1
  batch_size: int = 2048
  horizon: int = 24
  burn_in: int = 4
  gamma: float = 0.985
  lam: float = 0.95
  survival_masking: bool = True
  beta2: float = 0.95
  grad_clip_value: float = 0.2
  terrain_pred_weight: float = 0.0
  """Weight of the auxiliary loss that trains the actor's GRU state to predict the privileged
  local height map (MSE in 0.1 m units, imagined steps). 0 disables the terrain head."""


class QuadActorCriticLearner:
  """Recurrent BPTT Actor-Critic learner with R2D2 causal GRU burn-in."""

  def __init__(
    self,
    actor: AnyQuadActor,
    critic: nn.Module,
    wm_env: QuadWorldModelEnv,
    cfg: QuadPolicyLearnerCfg,
    device: str = "cuda:0",
  ) -> None:
    self.actor = actor
    self.critic = critic
    self.wm_env = wm_env
    self.cfg = cfg
    self.device = device

    self.actor_params = list(actor.parameters())
    self.actor_optimizers = build_optimizers(
      [actor], cfg.lr, betas=(0.9, cfg.beta2), device=device
    )
    self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
    self._v_max = wm_env.max_step_reward / (1.0 - cfg.gamma)

    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def _graph_state(self) -> list[torch.Tensor]:
    modules = [self.actor, self.critic, self.wm_env.dynamics, self.wm_env.representation]
    return graph_state(modules, [*self.actor_optimizers, *self.critic_optimizers])

  def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _burn_in_hidden(self, start: TensorDict) -> torch.Tensor:
    """Refresh stored GRU hidden state over ``burn_in`` causal history steps (no grad)."""
    h = start["init_h"]
    if self.cfg.burn_in <= 0:
      return h
    pad_mask = start["burn_pad"]
    p_seq = start["burn_proprio"]
    c_seq = start["burn_cmd"]
    cam_seq = start["burn_cam"]
    with torch.no_grad():
      for k in range(self.cfg.burn_in):
        valid = (~pad_mask[:, k]).unsqueeze(-1)
        p_noisy = self.wm_env.representation.add_proprio_noise(p_seq[:, k])
        _, next_h = self.actor(p_noisy, c_seq[:, k], cam_seq[:, k], h)
        h = torch.where(valid, next_h, h)
    return h.detach()

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = starts.shape[0]
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    h = self._burn_in_hidden(start)
    obs = self.wm_env.reset(start)
    ret: torch.Tensor | float = 0.0
    survival: torch.Tensor | float = 1.0
    rollout: list[TensorDict] = []
    use_terrain = cfg.terrain_pred_weight > 0.0
    terrain_sq_err: list[torch.Tensor] = []
    terrain_var: list[torch.Tensor] = []

    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions, next_h = self._rollout_actor(
          obs["proprio"], obs["cmd"], obs["cam_scan"], h
        )
        actions = actions.float()
        h = next_h.float()
      if use_terrain:
        # The state after consuming obs t predicts the height map around the robot at t.
        target = obs["terrain_target"].detach()
        pred = self.actor.predict_terrain(h)
        terrain_sq_err.append((pred - target).pow(2).mean())
        terrain_var.append(target.var(dim=0).mean().detach())
      next_obs, reward, term_prob = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + (cfg.gamma**t) * survival * reward
      if cfg.survival_masking:
        survival = survival * (1.0 - term_prob)
      obs = next_obs

    self.critic.requires_grad_(False)
    v_last = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if cfg.survival_masking else (1.0 - term_prob)
    ret = ret + (cfg.gamma**cfg.horizon) * v_last * alive

    loss_actor = (-ret).mean()
    terrain_logs: dict[str, torch.Tensor] = {}
    if use_terrain:
      terrain_mse = torch.stack(terrain_sq_err).mean()
      loss_actor = loss_actor + cfg.terrain_pred_weight * terrain_mse
      r2 = 1.0 - terrain_mse.detach() / torch.stack(terrain_var).mean().clamp(min=1e-6)
      terrain_logs = {"terrain_pred_mse": terrain_mse.detach(), "terrain_pred_r2": r2}
    grad_norm = _optimize_step(
      self.actor_optimizers, loss_actor, self.actor_params, 1.0, cfg.grad_clip_value
    )
    assert grad_norm is not None

    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_val = self.critic(obs["critic"])
    targets = gae_returns(
      values,
      last_val,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      cfg.gamma,
      cfg.lam,
    ).clamp(max=self._v_max)
    c_obs, c_tgt = steps["critic"].flatten(0, 1), targets.flatten(0, 1)
    perm = torch.randperm(len(c_tgt) // 4 * 4, device=c_tgt.device)
    self.critic.requires_grad_(True)
    c_losses = []
    for _ in range(4):
      for idx in perm.view(4, -1):
        c_loss = (c_tgt[idx] - self.critic(c_obs[idx])).pow(2).mean()
        _optimize_step(
          self.critic_optimizers, c_loss, self.critic.parameters(), max_norm=1.0
        )
        c_losses.append(c_loss.detach())

    return {
      "return": ret.mean().detach(),
      "grad_norm": grad_norm.detach(),
      "value_function": torch.stack(c_losses).mean(),
      **terrain_logs,
    }
