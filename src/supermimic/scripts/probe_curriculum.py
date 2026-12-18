"""Probe the terrain curriculum: run a trained actor in the *training* env and record every
promotion / demotion decision of ``terrain_levels_vel``.

Envs are spread evenly over (terrain column x level) cells and, by default, kept on their
cell (``--fixed-levels``), so the output is P(promote | terrain, level) under the training
command distribution. Each episode end is written to ``<out>.jsonl`` with the walked and
commanded distance, the climb, how the episode ended, and the commands seen; a per-cell
table is printed and written to ``<out>.json``.

Example:
  python src/supermimic/scripts/probe_curriculum.py SuperMimic-Quad-Stairs-Go2 \
    --checkpoint-dir logs/SuperMimic-Quad-Stairs-Go2/<run> --terrain-cols 2, \
    --num-envs 1024 --num-steps 3000 --out /tmp/probe_pit
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mjlab
import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks
from supermimic.quad.quad_models import QuadModelSize, SpatialPerceptiveActor
from supermimic.quad.robots import QUAD_SPECS
from supermimic.quad.terrain_map import (
  CameraRayOcclusionLUT,
  DifferentiableTerrainMap,
  make_grid_xy_offsets,
)


@dataclass
class ProbeCfg:
  checkpoint_dir: str
  out: str
  """Output stem: writes ``<out>.jsonl`` (one record per episode) and ``<out>.json``."""
  num_envs: int = 1024
  num_steps: int = 3000
  seed: int = 0
  terrain_cols: tuple[int, ...] | None = None
  """Terrain columns to fill (default: all)."""
  levels: tuple[int, ...] | None = None
  """Curriculum rows to fill (default: all)."""
  fixed_levels: bool = True
  """Keep every env on its cell instead of applying the promotion / demotion."""
  device: str | None = None


class _Recorder:
  """Per-env episode accumulators, read and cleared by the curriculum hook at reset."""

  def __init__(self, num_envs: int, device: str) -> None:
    z = lambda: torch.zeros(num_envs, device=device)  # noqa: E731
    self.steps = z()
    self.cmd_vx = z()
    self.cmd_vy = z()
    self.cmd_wz = z()
    self.cmd_speed = z()
    self.backward = z()
    self.standing = z()
    self.start_z = z()
    self.max_dz = z()
    self.records: list[dict] = []
    self.fixed_levels = True
    self.terrain_names: list[str] = []

  def clear(self, ids: torch.Tensor) -> None:
    for t in (
      self.steps,
      self.cmd_vx,
      self.cmd_vy,
      self.cmd_wz,
      self.cmd_speed,
      self.backward,
      self.standing,
      self.max_dz,
    ):
      t[ids] = 0.0


_REC: _Recorder | None = None


def probe_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  promotion_fraction: float = 0.8,
  min_commanded_distance: float = 1.0,
) -> dict[str, torch.Tensor]:
  """Same decision as mjlab ``terrain_levels_vel``, recorded instead of (optionally) applied."""
  rec = _REC
  terrain = env.scene.terrain
  if rec is None or terrain is None or env.common_step_counter == 0:
    return {}
  asset = env.scene["robot"]
  gen = terrain.cfg.terrain_generator
  cmd = env.command_manager.get_term(command_name)
  pos = asset.data.root_link_pos_w[env_ids]
  distance = torch.norm(pos[:, :2] - cmd.episode_start_pos_w[env_ids], dim=1)
  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded = torch.norm(cmd.commanded_displacement_w[env_ids], dim=1) + torch.norm(
    cmd.command[env_ids, :2], dim=1
  ) * time_left.clamp(min=0.0)
  need = torch.clamp(commanded * promotion_fraction, max=gen.size[0] / 2)
  move_up = (distance > need) & (commanded >= min_commanded_distance)
  move_down = (distance < commanded * 0.5) & ~move_up

  tm = env.termination_manager
  fell = (
    tm.get_term("fell_over")[env_ids].bool()
    if "fell_over" in tm.active_terms
    else torch.zeros_like(move_up)
  )
  timeout = env.episode_length_buf[env_ids] >= env.max_episode_length
  n = rec.steps[env_ids].clamp(min=1.0)
  cols = {
    "terrain_id": terrain.terrain_types[env_ids],
    "level": terrain.terrain_levels[env_ids],
    "distance_m": distance,
    "commanded_m": commanded,
    "need_m": need,
    "up": move_up,
    "down": move_down,
    "fell": fell,
    "timeout": timeout,
    "ep_len_s": env.episode_length_buf[env_ids] * env.step_dt,
    "max_dz_m": torch.maximum(rec.max_dz[env_ids], pos[:, 2] - rec.start_z[env_ids]),
    "cmd_vx": rec.cmd_vx[env_ids] / n,
    "cmd_vy": rec.cmd_vy[env_ids] / n,
    "cmd_wz": rec.cmd_wz[env_ids] / n,
    "cmd_speed": rec.cmd_speed[env_ids] / n,
    "backward_frac": rec.backward[env_ids] / n,
    "standing_frac": rec.standing[env_ids] / n,
  }
  host = {k: v.detach().float().cpu().tolist() for k, v in cols.items()}
  for i in range(len(env_ids)):
    r = {k: host[k][i] for k in host}
    r["terrain"] = rec.terrain_names[int(r["terrain_id"])]
    r["level"] = int(r["level"])
    for k in ("up", "down", "fell", "timeout"):
      r[k] = bool(r[k])
    rec.records.append(r)
  rec.clear(env_ids)
  if not rec.fixed_levels:
    terrain.update_env_origins(env_ids, move_up, move_down)
  return {}


def _summarize(records: list[dict]) -> dict[str, dict]:
  cells: dict[str, list[dict]] = defaultdict(list)
  for r in records:
    cells[f"{r['terrain']}@L{r['level']}"].append(r)
  out = {}
  for key in sorted(cells, key=lambda k: (k.split("@")[0], int(k.split("@L")[1]))):
    rs = cells[key]
    n = len(rs)
    moving = [r for r in rs if r["commanded_m"] >= 1.0]
    fwd = [r for r in moving if r["cmd_vx"] > 0.2 and r["backward_frac"] < 0.2]
    bwd = [r for r in moving if r["backward_frac"] >= 0.5]
    out[key] = {
      "n": n,
      "up": sum(r["up"] for r in rs) / n,
      "down": sum(r["down"] for r in rs) / n,
      "fell": sum(r["fell"] for r in rs) / n,
      "dist_mean": sum(r["distance_m"] for r in rs) / n,
      "commanded_mean": sum(r["commanded_m"] for r in rs) / n,
      "max_dz_mean": sum(r["max_dz_m"] for r in rs) / n,
      "n_forward": len(fwd),
      "up_forward": sum(r["up"] for r in fwd) / len(fwd) if fwd else None,
      "n_backward": len(bwd),
      "up_backward": sum(r["up"] for r in bwd) / len(bwd) if bwd else None,
      "n_still": n - len(moving),
    }
  return out


def main() -> None:
  global _REC
  quad_tasks = list(supermimic.tasks.QUAD_TASK_SPECS.keys())
  task, remaining = tyro.cli(
    tyro.extras.literal_type_from_choices(quad_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  cfg = tyro.cli(ProbeCfg, args=remaining, config=mjlab.TYRO_FLAGS)
  configure_torch_backends()
  if torch.cuda.is_available():
    torch.backends.cudnn.enabled = False
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  ckpt = Path(cfg.checkpoint_dir)
  run_meta = json.loads((ckpt / "run_config.json").read_text())
  runner_meta = run_meta.get("runner_cfg", {})
  model_size: QuadModelSize = runner_meta.get("model_size", "medium")
  blind = runner_meta.get("actor_perception", "camera") == "none"
  robot_name, mode = supermimic.tasks.QUAD_TASK_SPECS[task]
  spec = QUAD_SPECS[robot_name]  # type: ignore[index]
  if mode == "avoid":
    raise ValueError("Probe supports velocity-command tasks only (Flat / Stairs).")

  env_cfg = load_env_cfg(task, play=False)
  env_cfg.seed = cfg.seed
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=probe_terrain_levels, params={"command_name": "twist"}
  )
  gen = env_cfg.scene.terrain.terrain_generator
  assert gen is not None
  gen.seed = cfg.seed
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  names = list(gen.sub_terrains.keys())
  cols = (
    list(cfg.terrain_cols) if cfg.terrain_cols is not None else list(range(len(names)))
  )
  levels = list(cfg.levels) if cfg.levels is not None else list(range(gen.num_rows))
  cells = [(c, lv) for c in cols for lv in levels]
  idx = torch.arange(cfg.num_envs, device=device) % len(cells)
  cell_c = torch.tensor([c for c, _ in cells], device=device)[idx]
  cell_l = torch.tensor([lv for _, lv in cells], device=device)[idx]
  terrain.terrain_types[:] = cell_c.to(terrain.terrain_types.dtype)
  terrain.terrain_levels[:] = cell_l.to(terrain.terrain_levels.dtype)
  terrain.env_origins[:] = terrain.terrain_origins[cell_l, cell_c]

  rec = _Recorder(cfg.num_envs, device)
  rec.fixed_levels = cfg.fixed_levels
  rec.terrain_names = names
  _REC = rec

  cam_dim = 0
  terrain_map = ray_lut = cam_offsets = cam_shape = None
  spatial_chw = None
  if not blind:
    terrain_map = DifferentiableTerrainMap.from_mj_model(
      mj_model=env.sim.mj_model,
      env_origins=env.scene.env_origins,
      is_flat=False,
      resolution=float(runner_meta.get("terrain_map_resolution", 0.04)),
      max_climb_height=spec.max_stair_step_height,
      device=device,
    )
    cam_offsets, cam_shape = make_grid_xy_offsets(
      spec.spatial_cam_grid_size,
      spec.spatial_cam_grid_resolution,
      spec.spatial_cam_grid_offset,
      device=device,
    )
    ray_lut = CameraRayOcclusionLUT(cam_offsets, cam_shape, spec.head_cam_lever_m).to(
      device
    )
    spatial_chw = (3, cam_shape[0], cam_shape[1])
    cam_dim = 3 * int(cam_offsets.shape[0])

  obs, _ = env.reset(seed=cfg.seed)
  proprio_dim = int(obs["actor"].shape[-1])
  actor = SpatialPerceptiveActor(
    proprio_dim=proprio_dim,
    cmd_dim=3,
    cam_scan_dim=cam_dim,
    action_dim=env.action_manager.total_action_dim,
    spatial_cam_chw=spatial_chw,
    model_size=model_size,
    terrain_pred_dim=int(run_meta.get("actor_terrain_pred_dim", 0)),
    gated_fusion=bool(runner_meta.get("actor_gated_fusion", False)),
  )
  actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location="cpu"))
  actor = actor.to(device).eval()
  robot = env.scene["robot"]
  rec.start_z[:] = robot.data.root_link_pos_w[:, 2]
  h = torch.zeros((cfg.num_envs, actor.gru_hidden_dim), device=device)

  with torch.inference_mode():
    for step in range(cfg.num_steps):
      proprio = obs["actor"].to(device)
      cmd = obs["command"].to(device)
      if cam_dim:
        fs = obs["full_state"].to(device)
        cam = terrain_map.query_spatial_cam_map(  # type: ignore[union-attr]
          fs[:, :3],
          fs[:, 3:7],
          cam_offsets,
          cam_shape,
          ray_lut,
          nominal_base_height=spec.nominal_base_height,
          corrupt=True,
        )
      else:
        cam = proprio.new_zeros((cfg.num_envs, 0))
      rec.steps += 1.0
      rec.cmd_vx += cmd[:, 0]
      rec.cmd_vy += cmd[:, 1]
      rec.cmd_wz += cmd[:, 2]
      speed = torch.norm(cmd[:, :2], dim=-1)
      rec.cmd_speed += speed
      rec.backward += (cmd[:, 0] < -0.1).float()
      rec.standing += (speed < 0.05).float()
      actions, h = actor(proprio, cmd, cam, h)
      obs, _, terminated, truncated, _ = env.step(actions)
      done = (terminated | truncated).bool()
      z = robot.data.root_link_pos_w[:, 2]
      rec.start_z = torch.where(done, z, rec.start_z)
      rec.max_dz = torch.where(
        done, torch.zeros_like(z), torch.maximum(rec.max_dz, z - rec.start_z)
      )
      h = torch.where(done.unsqueeze(-1), torch.zeros_like(h), h)
      if (step + 1) % 500 == 0:
        print(
          f"[INFO] step {step + 1}/{cfg.num_steps}: {len(rec.records)} episodes recorded"
        )

  out = Path(cfg.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.with_suffix(".jsonl").open("w") as f:
    for r in rec.records:
      f.write(json.dumps(r) + "\n")
  summary = _summarize(rec.records)
  out.with_suffix(".json").write_text(
    json.dumps({"checkpoint": str(ckpt), "cfg": vars(cfg), "cells": summary}, indent=2)
  )
  print(
    f"{'cell':<26}{'n':>5}{'up':>7}{'down':>7}{'fell':>7}{'dist':>7}{'cmd':>7}{'dz':>7}{'up_fwd':>8}{'up_bwd':>8}"
  )
  for key, s in summary.items():
    uf = "-" if s["up_forward"] is None else f"{s['up_forward']:.2f}"
    ub = "-" if s["up_backward"] is None else f"{s['up_backward']:.2f}"
    print(
      f"{key:<26}{s['n']:>5}{s['up']:>7.2f}{s['down']:>7.2f}{s['fell']:>7.2f}"
      f"{s['dist_mean']:>7.2f}{s['commanded_mean']:>7.2f}{s['max_dz_mean']:>7.2f}{uf:>8}{ub:>8}"
    )


if __name__ == "__main__":
  main()
