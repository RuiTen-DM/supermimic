"""Terrain curriculum variants for quadruped stair training."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv


def terrain_levels_vel_tunable(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  promotion_fraction: float = 0.8,
  min_commanded_distance: float = 1.0,
  demote_fraction: float = 0.5,
  top_keep: int = 0,
) -> dict[str, torch.Tensor]:
  """mjlab ``terrain_levels_vel`` with a tunable demotion threshold and graduation rule.

  An env is promoted when it walked more than ``min(promotion_fraction * commanded, size / 2)``
  and demoted when it walked less than ``demote_fraction * commanded`` (mjlab: 0.5). An env
  promoted past the top row is sent to a random row: any row when ``top_keep == 0`` (mjlab),
  otherwise one of the ``top_keep`` hardest rows, so solved envs keep training on hard terrain.
  Also logs, per terrain type, the share of envs on the two hardest rows (``top2/<name>``).
  """
  asset = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None
  gen = terrain.cfg.terrain_generator
  assert gen is not None
  cmd = env.command_manager.get_term(command_name)

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - cmd.episode_start_pos_w[env_ids], dim=1
  )
  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded = torch.norm(cmd.commanded_displacement_w[env_ids], dim=1) + torch.norm(
    cmd.command[env_ids, :2], dim=1
  ) * time_left.clamp(min=0.0)
  move_up = distance > torch.clamp(commanded * promotion_fraction, max=gen.size[0] / 2)
  move_up &= commanded >= min_commanded_distance
  move_down = (distance < commanded * demote_fraction) & ~move_up
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  if top_keep > 0 and terrain.terrain_origins is not None:
    max_level = terrain.max_terrain_level
    levels = terrain.terrain_levels
    new = levels[env_ids] + move_up.long() - move_down.long()
    grad = new >= max_level
    low = max(max_level - top_keep, 0)
    new = torch.where(grad, torch.randint_like(new, low, max_level), new.clamp(min=0))
    levels[env_ids] = new.to(levels.dtype)
    terrain.env_origins[env_ids] = terrain.terrain_origins[
      levels[env_ids], terrain.terrain_types[env_ids]
    ]
  else:
    terrain.update_env_origins(env_ids, move_up, move_down)

  levels_f = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {"mean": levels_f.mean(), "max": levels_f.max()}
  names = list(gen.sub_terrains.keys())
  assert terrain.terrain_origins is not None
  if terrain.terrain_origins.shape[1] == len(names):
    top2 = terrain.terrain_levels >= terrain.max_terrain_level - 2
    for i, name in enumerate(names):
      mask = terrain.terrain_types == i
      if mask.any():
        result[name] = levels_f[mask].mean()
        result[f"top2/{name}"] = top2[mask].float().mean()
  return result
