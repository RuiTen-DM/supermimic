"""Procedural pillar, chicane-block, and stairs-with-pillars sub-terrains for MuJoCo Warp.

Uses ``mjGEOM_CAPSULE`` (embedded below floor level so the trunk above ground is a pure
vertical cylinder) and ``mjGEOM_BOX`` so all robot-obstacle contacts use MuJoCo Warp's
fast analytic capsule/box-sphere/capsule kernels with zero GJK/CCD overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
from mjlab.terrains.primitive_terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_plane

_CORAL_PILLAR = (0.92, 0.36, 0.24, 1.0)
_AMBER_BLOCK = (0.88, 0.58, 0.18, 1.0)
_SLATE_FLOOR = (0.46, 0.49, 0.53, 1.0)


def _sample_spaced_pillars(
  rng: np.random.Generator,
  size_xy: tuple[float, float],
  num_target: int,
  clear_center_radius: float,
  border_margin: float,
  min_center_dist: float,
) -> list[tuple[float, float]]:
  """Rejection-sample 2D pillar centers outside the central spawn pad with guaranteed gaps."""
  cx, cy = 0.5 * size_xy[0], 0.5 * size_xy[1]
  x_lo, x_hi = border_margin, size_xy[0] - border_margin
  y_lo, y_hi = border_margin, size_xy[1] - border_margin
  centers: list[tuple[float, float]] = []
  for _ in range(num_target * 35):
    if len(centers) >= num_target:
      break
    px = float(rng.uniform(x_lo, x_hi))
    py = float(rng.uniform(y_lo, y_hi))
    if math.hypot(px - cx, py - cy) < clear_center_radius:
      continue
    if all(math.hypot(px - qx, py - qy) >= min_center_dist for qx, qy in centers):
      centers.append((px, py))
  return centers


def _add_round_pillar(
  body: mujoco.MjsBody,
  px: float,
  py: float,
  base_z: float,
  radius: float,
  height_above_ground: float,
) -> mujoco.MjsGeom:
  """Add a vertical cylindrical pillar via embedded ``mjGEOM_CAPSULE``."""
  half_len = 0.5 * height_above_ground
  # Shift down by radius*0.5 so the bottom cap sits underground and top reaches ~height_above_ground
  z_center = base_z + half_len - 0.35 * radius
  return body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
    size=(radius, half_len, 0.0),
    pos=(px, py, z_center),
  )


@dataclass(kw_only=True)
class PillarForestTerrainCfg(SubTerrainCfg):
  """Flat corridor/arena populated with cylindrical pillars requiring active lateral weaving."""

  min_pillars: int = 8
  max_pillars: int = 20
  radius_range: tuple[float, float] = (0.13, 0.23)
  pillar_height: float = 0.78
  clear_spawn_radius: float = 1.35
  min_center_spacing: float = 0.98
  border_margin: float = 0.75

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    origin = np.array([0.5 * self.size[0], 0.5 * self.size[1], 0.0])
    floor_geoms = make_plane(body, self.size, 0.0, center_zero=False)
    geoms = [TerrainGeometry(geom=floor_geoms[0], color=_SLATE_FLOOR)]

    n_pillars = int(round(self.min_pillars + difficulty * (self.max_pillars - self.min_pillars)))
    centers = _sample_spaced_pillars(
      rng=rng,
      size_xy=self.size,
      num_target=n_pillars,
      clear_center_radius=self.clear_spawn_radius,
      border_margin=self.border_margin,
      min_center_dist=self.min_center_spacing,
    )
    for px, py in centers:
      rad = float(rng.uniform(*self.radius_range))
      g = _add_round_pillar(body, px, py, 0.0, rad, self.pillar_height)
      geoms.append(TerrainGeometry(geom=g, color=_CORAL_PILLAR))

    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class ChicaneBlocksTerrainCfg(SubTerrainCfg):
  """Discrete rotated rectangular barriers & blocks forcing S-curve detours."""

  min_blocks: int = 6
  max_blocks: int = 15
  length_range: tuple[float, float] = (0.38, 0.88)
  thickness_range: tuple[float, float] = (0.20, 0.36)
  block_height: float = 0.68
  clear_spawn_radius: float = 1.40
  min_center_spacing: float = 1.18
  border_margin: float = 0.85

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    body = spec.body("terrain")
    origin = np.array([0.5 * self.size[0], 0.5 * self.size[1], 0.0])
    floor_geoms = make_plane(body, self.size, 0.0, center_zero=False)
    geoms = [TerrainGeometry(geom=floor_geoms[0], color=_SLATE_FLOOR)]

    n_blocks = int(round(self.min_blocks + difficulty * (self.max_blocks - self.min_blocks)))
    centers = _sample_spaced_pillars(
      rng=rng,
      size_xy=self.size,
      num_target=n_blocks,
      clear_center_radius=self.clear_spawn_radius,
      border_margin=self.border_margin,
      min_center_dist=self.min_center_spacing,
    )
    for px, py in centers:
      lx = float(rng.uniform(*self.length_range))
      ly = float(rng.uniform(*self.thickness_range))
      yaw = float(rng.uniform(-math.pi, math.pi))
      quat = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * lx, 0.5 * ly, 0.5 * self.block_height),
        pos=(px, py, 0.5 * self.block_height),
        quat=quat,
      )
      geoms.append(TerrainGeometry(geom=g, color=_AMBER_BLOCK))

    return TerrainOutput(origin=origin, geometries=geoms)


def _pyramid_surface_z(
  px: float,
  py: float,
  size_xy: tuple[float, float],
  border_width: float,
  platform_width: float,
  step_width: float,
  step_height: float,
  inverted: bool,
) -> float:
  """Exact tread surface elevation Z of a pyramid (or inverted pyramid) staircase at (px, py)."""
  inner_w = size_xy[0] - 2 * border_width
  inner_h = size_xy[1] - 2 * border_width
  num_steps = max(
    0,
    int(
      min(
        (inner_w - platform_width) / (2 * step_width),
        (inner_h - platform_width) / (2 * step_width),
      )
    ),
  )
  dx_edge = min(px - border_width, size_xy[0] - border_width - px)
  dy_edge = min(py - border_width, size_xy[1] - border_width - py)
  d_edge = min(dx_edge, dy_edge)
  if d_edge < 0.0 or num_steps == 0:
    return 0.0
  step_idx = min(num_steps, int(d_edge // step_width))
  z_level = (step_idx + 1) * step_height
  return -z_level if inverted else z_level


@dataclass(kw_only=True)
class StairsWithPillarsTerrainCfg(BoxPyramidStairsTerrainCfg):
  """Continuous pyramid staircase with vertical pillars mounted on treads and borders."""

  min_pillars: int = 5
  max_pillars: int = 12
  pillar_radius_range: tuple[float, float] = (0.13, 0.18)
  pillar_height: float = 0.74
  clear_spawn_radius: float = 1.38
  min_center_spacing: float = 1.05

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    out = super().function(difficulty, spec, rng)
    body = spec.body("terrain")
    step_height = self.step_height_range[0] + difficulty * (
      self.step_height_range[1] - self.step_height_range[0]
    )
    n_pillars = int(round(self.min_pillars + difficulty * (self.max_pillars - self.min_pillars)))
    centers = _sample_spaced_pillars(
      rng=rng,
      size_xy=self.size,
      num_target=n_pillars,
      clear_center_radius=self.clear_spawn_radius,
      border_margin=0.65,
      min_center_dist=self.min_center_spacing,
    )
    for px, py in centers:
      surf_z = _pyramid_surface_z(
        px,
        py,
        self.size,
        self.border_width,
        self.platform_width,
        self.step_width,
        step_height,
        inverted=False,
      )
      rad = float(rng.uniform(*self.pillar_radius_range))
      g = _add_round_pillar(body, px, py, surf_z, rad, self.pillar_height)
      out.geometries.append(TerrainGeometry(geom=g, color=_CORAL_PILLAR))
    return out


@dataclass(kw_only=True)
class InvertedStairsWithPillarsTerrainCfg(BoxInvertedPyramidStairsTerrainCfg):
  """Inverted stairs bowl with vertical pillars on treads for ascending out around obstacles."""

  min_pillars: int = 5
  max_pillars: int = 11
  pillar_radius_range: tuple[float, float] = (0.13, 0.18)
  pillar_height: float = 0.74
  clear_spawn_radius: float = 1.38
  min_center_spacing: float = 1.05

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    out = super().function(difficulty, spec, rng)
    body = spec.body("terrain")
    step_height = self.step_height_range[0] + difficulty * (
      self.step_height_range[1] - self.step_height_range[0]
    )
    n_pillars = int(round(self.min_pillars + difficulty * (self.max_pillars - self.min_pillars)))
    centers = _sample_spaced_pillars(
      rng=rng,
      size_xy=self.size,
      num_target=n_pillars,
      clear_center_radius=self.clear_spawn_radius,
      border_margin=0.65,
      min_center_dist=self.min_center_spacing,
    )
    for px, py in centers:
      surf_z = _pyramid_surface_z(
        px,
        py,
        self.size,
        self.border_width,
        self.platform_width,
        self.step_width,
        step_height,
        inverted=True,
      )
      rad = float(rng.uniform(*self.pillar_radius_range))
      g = _add_round_pillar(body, px, py, surf_z, rad, self.pillar_height)
      out.geometries.append(TerrainGeometry(geom=g, color=_CORAL_PILLAR))
    return out
