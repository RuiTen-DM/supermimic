"""Differentiable global terrain elevation field, obstacle ESDF, and 3-channel camera sampler.

Rasterizes group-0 static MuJoCo terrain & obstacle geometry once at startup into three
aligned GPU maps (~18 MB total VRAM at 4 cm resolution):
  1. ``hmap``: world surface elevation ``Z(x, y)``;
  2. ``obs_map``: non-climbable vertical obstacle occupancy ``O(x, y) ∈ [0, 1]`` (pillars,
     tall boxes, walls where local cliff jump exceeds ``max_climb_height``, zero on stairs);
  3. ``esdf_map``: exact 2D Signed Euclidean Distance Field ``ESDF(x, y)`` in meters
     (``> 0`` outside obstacles, ``< 0`` inside obstacle interiors), giving smooth analytic
     repulsive & tangent-bypass gradients ``∇ESDF`` throughout 24-step BPTT.

Also builds a static line-of-sight horizon lookup table for the head-mounted camera so
3-channel spatial perception ``[elev_rel, obs_prob, vis_mask]`` models genuine geometric
ray-occlusion shadows behind pillars and steep descending stair risers in O(1) GPU gather time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_grid_xy_offsets(
  size: tuple[float, float],
  resolution: float,
  offset: tuple[float, float] = (0.0, 0.0),
  device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, tuple[int, int]]:
  """Match ``mjlab.sensor.GridPatternCfg.generate_rays`` exact coordinate layout.

  Returns:
    ``(xy_offsets [K, 2], (num_y, num_x))`` where ``K = num_y * num_x``.
  """
  size_x, size_y = size
  xs = torch.arange(
    -size_x / 2, size_x / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32
  )
  ys = torch.arange(
    -size_y / 2, size_y / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32
  )
  grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
  xy = torch.stack([grid_x.flatten() + offset[0], grid_y.flatten() + offset[1]], dim=-1)
  return xy, (int(grid_x.shape[0]), int(grid_x.shape[1]))


def _edt_2d_meters(binary_free: np.ndarray, resolution: float) -> np.ndarray:
  """Exact 2D Euclidean distance transform in meters (SciPy with pure-NumPy fallback)."""
  if not binary_free.any():
    return np.zeros_like(binary_free, dtype=np.float32)
  if binary_free.all():
    return np.full(binary_free.shape, 5.0, dtype=np.float32)
  try:
    from scipy.ndimage import distance_transform_edt

    return (distance_transform_edt(binary_free) * resolution).astype(np.float32)
  except ImportError:
    # Separable Felzenszwalb & Huttenlocher 1D squared distance transform fallback
    inf = 1e10
    f = np.where(binary_free, inf, 0.0).astype(np.float64)

    def _edt_1d_rows(arr: np.ndarray) -> np.ndarray:
      out = np.empty_like(arr)
      n = arr.shape[1]
      q = np.arange(n, dtype=np.float64)
      for r in range(arr.shape[0]):
        row = arr[r]
        # Vectorized min over local window (±128 cells = ±5.12m @ 4cm)
        idx = np.arange(n)
        d2 = (idx[:, None] - q[None, :]) ** 2 + row[None, :]
        out[r] = d2.min(axis=1)
      return out

    d_x = _edt_1d_rows(f)
    d_xy = _edt_1d_rows(d_x.T).T
    return (np.sqrt(np.maximum(d_xy, 0.0)) * resolution).astype(np.float32)


def compute_obstacle_and_esdf_maps(
  hmap_t: torch.Tensor,
  resolution: float,
  max_climb_height: float = 0.17,
  max_distance: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Classify non-climbable vertical obstacles vs climbable stairs and build 2D ESDF.

  Args:
    hmap_t: ``[1, 1, H_y, W_x]`` elevation tensor in meters.
    resolution: Grid cell size in meters.
    max_climb_height: Maximum traversable stair step height (e.g. ``0.17 m`` for Go2).
    max_distance: Upper clamp for obstacle-free ESDF values.

  Returns:
    ``(obs_map [1, 1, H_y, W_x], esdf_map [1, 1, H_y, W_x])`` on ``hmap_t.device``.
  """
  r_wall = max(1, int(round(0.08 / max(resolution, 1e-4))))
  r_solid = max(2, int(round(0.48 / max(resolution, 1e-4))))

  z_min_near = -F.max_pool2d(-hmap_t, kernel_size=2 * r_wall + 1, stride=1, padding=r_wall)
  z_min_wide = -F.max_pool2d(-hmap_t, kernel_size=2 * r_solid + 1, stride=1, padding=r_solid)

  wall_thresh = max_climb_height + 0.06
  solid_thresh = 2.0 * max_climb_height + 0.09
  obs_mask = ((hmap_t - z_min_near) > wall_thresh) | ((hmap_t - z_min_wide) > solid_thresh)

  obs_smooth = F.avg_pool2d(obs_mask.float(), kernel_size=3, stride=1, padding=1)
  obs_np = obs_mask[0, 0].detach().cpu().numpy()

  if not obs_np.any():
    esdf_t = torch.full_like(hmap_t, float(max_distance))
    return obs_smooth, esdf_t

  dist_out = _edt_2d_meters(~obs_np, resolution)
  dist_in = _edt_2d_meters(obs_np, resolution)
  esdf_np = np.clip(
    dist_out - np.maximum(0.0, dist_in - 0.5 * resolution), -2.0, float(max_distance)
  )
  esdf_t = (
    torch.from_numpy(esdf_np).unsqueeze(0).unsqueeze(0).to(device=hmap_t.device, dtype=torch.float32)
  )
  return obs_smooth, esdf_t


class CameraRayOcclusionLUT(nn.Module):
  """Precomputed O(1) GPU gather indices for head-camera geometric ray occlusion."""

  def __init__(
    self,
    local_xy_offsets: torch.Tensor,
    grid_shape: tuple[int, int],
    head_cam_lever_m: tuple[float, float, float],
    horiz_fov_deg: float = 104.0,
    num_ray_samples: int = 6,
  ) -> None:
    super().__init__()
    device = local_xy_offsets.device
    h_y, w_x = grid_shape
    k_pts = local_xy_offsets.shape[0]
    assert k_pts == h_y * w_x

    xs_2d = local_xy_offsets[:, 0].view(h_y, w_x)
    ys_2d = local_xy_offsets[:, 1].view(h_y, w_x)
    x0 = float(xs_2d[0, 0].item())
    y0 = float(ys_2d[0, 0].item())
    dx = float((xs_2d[0, 1] - xs_2d[0, 0]).item()) if w_x > 1 else 0.06
    dy = float((ys_2d[1, 0] - ys_2d[0, 0]).item()) if h_y > 1 else 0.06

    cam_x, cam_y, cam_z = head_cam_lever_m
    self.cam_z_rel = float(cam_z)

    rel_x = local_xy_offsets[:, 0] - cam_x
    rel_y = local_xy_offsets[:, 1] - cam_y
    dist_cam = torch.sqrt(rel_x * rel_x + rel_y * rel_y).clamp(min=0.04)

    half_fov = math.radians(0.5 * horiz_fov_deg)
    bearing = torch.atan2(rel_y.abs(), rel_x.clamp(min=0.03))
    fov_mask = ((rel_x > -0.14) & (bearing <= half_fov)).float()

    fracs = torch.linspace(0.20, 0.88, num_ray_samples, device=device, dtype=torch.float32)
    # Sample intermediate points along the 2D ray from head camera to each grid cell
    rx = cam_x + rel_x.unsqueeze(-1) * fracs.unsqueeze(0)  # [K, S]
    ry = cam_y + rel_y.unsqueeze(-1) * fracs.unsqueeze(0)  # [K, S]

    ix = torch.round((rx - x0) / max(dx, 1e-5)).long()
    iy = torch.round((ry - y0) / max(dy, 1e-5)).long()
    in_bounds = (ix >= 0) & (ix < w_x) & (iy >= 0) & (iy < h_y)

    ix_safe = ix.clamp(0, w_x - 1)
    iy_safe = iy.clamp(0, h_y - 1)
    flat_idx = iy_safe * w_x + ix_safe  # [K, S]
    self_idx = torch.arange(k_pts, device=device, dtype=torch.long).unsqueeze(-1)
    prev_dist = dist_cam[flat_idx]
    valid_prev = in_bounds & (flat_idx != self_idx) & (prev_dist < dist_cam.unsqueeze(-1) - 0.02)

    self.register_buffer("dist_cam", dist_cam, persistent=False)
    self.register_buffer("fov_mask", fov_mask, persistent=False)
    self.register_buffer("ray_prev_idx", flat_idx, persistent=False)
    self.register_buffer("has_prev_mask", valid_prev, persistent=False)


class DifferentiableTerrainMap(nn.Module):
  """Static world-frame elevation, obstacle occupancy, and ESDF queried via ``grid_sample``."""

  def __init__(
    self,
    hmap: torch.Tensor | None,
    x_min: float = -50.0,
    x_max: float = 50.0,
    y_min: float = -50.0,
    y_max: float = 50.0,
    max_distance: float = 5.0,
    resolution: float = 0.04,
    max_climb_height: float = 0.17,
    obs_map: torch.Tensor | None = None,
    esdf_map: torch.Tensor | None = None,
  ) -> None:
    super().__init__()
    self.is_flat = hmap is None
    self.x_min = float(x_min)
    self.x_max = float(x_max)
    self.y_min = float(y_min)
    self.y_max = float(y_max)
    self.max_distance = float(max_distance)
    self.resolution = float(resolution)
    self.max_climb_height = float(max_climb_height)

    if hmap is None:
      self.register_buffer("hmap", torch.zeros(1, 1, 2, 2), persistent=False)
      self.register_buffer("obs_map", torch.zeros(1, 1, 2, 2), persistent=False)
      self.register_buffer(
        "esdf_map", torch.full((1, 1, 2, 2), float(max_distance)), persistent=False
      )
      self.has_obstacles = False
    else:
      h_f = hmap.float()
      if obs_map is None or esdf_map is None:
        obs_map, esdf_map = compute_obstacle_and_esdf_maps(
          h_f, resolution=resolution, max_climb_height=max_climb_height, max_distance=max_distance
        )
      self.register_buffer("hmap", h_f, persistent=False)
      self.register_buffer("obs_map", obs_map.float(), persistent=False)
      self.register_buffer("esdf_map", esdf_map.float(), persistent=False)
      self.has_obstacles = bool((obs_map > 0.1).any().item())

  @classmethod
  def from_mj_model(
    cls,
    mj_model: mujoco.MjModel,
    env_origins: torch.Tensor,
    is_flat: bool,
    resolution: float = 0.04,
    margin: float = 8.0,
    max_distance: float = 5.0,
    max_climb_height: float = 0.17,
    device: str | torch.device = "cpu",
  ) -> DifferentiableTerrainMap:
    """Rasterize group-0 static terrain & obstacle geoms once at startup via ``mj_ray``."""
    if is_flat:
      return cls(
        None,
        max_distance=max_distance,
        resolution=resolution,
        max_climb_height=max_climb_height,
      ).to(device)

    t0 = time.time()
    origins_np = env_origins.detach().cpu().numpy()
    x_min = float(origins_np[:, 0].min() - margin)
    x_max = float(origins_np[:, 0].max() + margin)
    y_min = float(origins_np[:, 1].min() - margin)
    y_max = float(origins_np[:, 1].max() + margin)

    xs = np.arange(x_min, x_max + 0.5 * resolution, resolution, dtype=np.float64)
    ys = np.arange(y_min, y_max + 0.5 * resolution, resolution, dtype=np.float64)
    x_max = float(xs[-1])
    y_max = float(ys[-1])
    w_x, h_y = len(xs), len(ys)

    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    z_top = 15.0
    heights = np.zeros((h_y, w_x), dtype=np.float32)

    def _raycast_rows(row_range: tuple[int, int]) -> None:
      r0, r1 = row_range
      pnt = np.array([0.0, 0.0, z_top], dtype=np.float64)
      vec_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
      gid_out = np.zeros(1, dtype=np.int32)
      for iy in range(r0, r1):
        pnt[1] = ys[iy]
        for ix in range(w_x):
          pnt[0] = xs[ix]
          d = mujoco.mj_ray(mj_model, mj_data, pnt, vec_down, geomgroup, 1, -1, gid_out)
          heights[iy, ix] = float(z_top - d) if d >= 0.0 else 0.0

    num_workers = min(16, max(1, h_y))
    chunk = (h_y + num_workers - 1) // num_workers
    ranges = [(i, min(i + chunk, h_y)) for i in range(0, h_y, chunk)]
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
      list(pool.map(_raycast_rows, ranges))

    hmap_t = torch.from_numpy(heights).unsqueeze(0).unsqueeze(0).to(device)
    obs_t, esdf_t = compute_obstacle_and_esdf_maps(
      hmap_t, resolution=resolution, max_climb_height=max_climb_height, max_distance=max_distance
    )
    dt_ms = (time.time() - t0) * 1000.0
    mem_mb = (hmap_t.numel() * 3 * 4) / (1024 * 1024)
    obs_pct = float((obs_t > 0.25).float().mean().item() * 100.0)
    print(
      f"[INFO] Rasterized differentiable terrain+ESDF map: {w_x}x{h_y} @ {resolution*100:.1f}cm "
      f"({mem_mb:.1f} MB VRAM, obstacle coverage={obs_pct:.2f}%) in {dt_ms:.0f} ms"
    )
    return cls(
      hmap=hmap_t,
      x_min=x_min,
      x_max=x_max,
      y_min=y_min,
      y_max=y_max,
      max_distance=max_distance,
      resolution=resolution,
      max_climb_height=max_climb_height,
      obs_map=obs_t,
      esdf_map=esdf_t,
    ).to(device)

  def _normalize_xy_grid(self, xy_w: torch.Tensor) -> torch.Tensor:
    flat_xy = xy_w.reshape(1, 1, -1, 2)
    norm_x = 2.0 * (flat_xy[..., 0] - self.x_min) / max(self.x_max - self.x_min, 1e-6) - 1.0
    norm_y = 2.0 * (flat_xy[..., 1] - self.y_min) / max(self.y_max - self.y_min, 1e-6) - 1.0
    return torch.stack([norm_x, norm_y], dim=-1)

  def query_points(self, xy_w: torch.Tensor) -> torch.Tensor:
    """Query terrain world Z at arbitrary world XY coordinates ``(..., 2)``."""
    if self.is_flat:
      return torch.zeros_like(xy_w[..., 0])
    orig_shape = xy_w.shape[:-1]
    sampled = F.grid_sample(
      self.hmap,
      self._normalize_xy_grid(xy_w),
      mode="bilinear",
      padding_mode="border",
      align_corners=True,
    )
    return sampled.reshape(orig_shape)

  def query_obs(self, xy_w: torch.Tensor) -> torch.Tensor:
    """Query non-climbable obstacle probability ``[0, 1]`` at world XY ``(..., 2)``."""
    if self.is_flat:
      return torch.zeros_like(xy_w[..., 0])
    orig_shape = xy_w.shape[:-1]
    sampled = F.grid_sample(
      self.obs_map,
      self._normalize_xy_grid(xy_w),
      mode="bilinear",
      padding_mode="border",
      align_corners=True,
    )
    return sampled.reshape(orig_shape)

  def query_esdf(self, xy_w: torch.Tensor) -> torch.Tensor:
    """Query signed 2D obstacle distance in meters at world XY ``(..., 2)``."""
    if self.is_flat:
      return torch.full_like(xy_w[..., 0], self.max_distance)
    orig_shape = xy_w.shape[:-1]
    sampled = F.grid_sample(
      self.esdf_map,
      self._normalize_xy_grid(xy_w),
      mode="bilinear",
      padding_mode="border",
      align_corners=True,
    )
    return sampled.reshape(orig_shape)

  def query_esdf_and_normal(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Query signed obstacle distance ``(...)`` and unit outward normal ``(..., 2)``."""
    d_c = self.query_esdf(xy_w)
    if self.is_flat:
      zeros = torch.zeros_like(xy_w)
      zeros[..., 0] = 1.0
      return d_c, zeros
    eps = max(self.resolution, 0.04)
    dx_vec = torch.zeros_like(xy_w)
    dx_vec[..., 0] = eps
    dy_vec = torch.zeros_like(xy_w)
    dy_vec[..., 1] = eps
    gx = (self.query_esdf(xy_w + dx_vec) - self.query_esdf(xy_w - dx_vec)) / (2.0 * eps)
    gy = (self.query_esdf(xy_w + dy_vec) - self.query_esdf(xy_w - dy_vec)) / (2.0 * eps)
    grad = torch.stack([gx, gy], dim=-1)
    norm = torch.sqrt((grad * grad).sum(dim=-1, keepdim=True) + 1e-6)
    return d_c, grad / norm

  def _yaw_aligned_world_points(
    self, root_pos_w: torch.Tensor, root_quat_w: torch.Tensor, local_xy_offsets: torch.Tensor
  ) -> torch.Tensor:
    w, x, y, z = root_quat_w.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    lx = local_xy_offsets[:, 0]
    ly = local_xy_offsets[:, 1]
    wx = root_pos_w[..., 0:1] + c * lx - s * ly
    wy = root_pos_w[..., 1:2] + s * lx + c * ly
    return torch.stack([wx, wy], dim=-1)

  def query_yaw_grid(
    self,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    local_xy_offsets: torch.Tensor,
  ) -> torch.Tensor:
    """Legacy 1D normalized clearance ``(root_z - hit_z) / max_distance`` on yaw-aligned grid."""
    batch_shape = root_pos_w.shape[:-1]
    num_pts = local_xy_offsets.shape[0]
    if self.is_flat:
      rel = (root_pos_w[..., 2:3] / self.max_distance).clamp(-1.0, 1.0)
      return rel.expand(*batch_shape, num_pts)

    pts_w = self._yaw_aligned_world_points(root_pos_w, root_quat_w, local_xy_offsets)
    hit_z = self.query_points(pts_w)
    clearance = (root_pos_w[..., 2:3] - hit_z).clamp(-self.max_distance, self.max_distance)
    return clearance / self.max_distance

  def query_wm_spatial_map(
    self,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    local_xy_offsets: torch.Tensor,
  ) -> torch.Tensor:
    """Query privileged 2-channel surrounding map ``[elev_rel, esdf_norm]`` ``[B, 2 * K_wm]``."""
    b = root_pos_w.shape[0]
    k_pts = local_xy_offsets.shape[0]
    if self.is_flat:
      elev = (-root_pos_w[:, 2:3] / 1.5).clamp(-1.0, 1.0).expand(b, k_pts)
      esdf_n = torch.ones((b, k_pts), device=root_pos_w.device, dtype=root_pos_w.dtype)
      return torch.cat([elev, esdf_n], dim=-1)

    pts_w = self._yaw_aligned_world_points(root_pos_w, root_quat_w, local_xy_offsets)
    hit_z = self.query_points(pts_w)
    esdf = self.query_esdf(pts_w)
    elev_rel = ((hit_z - root_pos_w[:, 2:3]) / 1.5).clamp(-1.0, 1.0)
    esdf_norm = (esdf / 1.5).clamp(-1.0, 1.0)
    return torch.cat([elev_rel, esdf_norm], dim=-1)

  def query_spatial_cam_map(
    self,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    local_xy_offsets: torch.Tensor,
    grid_shape: tuple[int, int],
    ray_lut: CameraRayOcclusionLUT,
    nominal_base_height: float = 0.31,
    corrupt: bool = True,
    fault: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Query 3-channel forward spatial perception map ``[B, 3 * H_y * W_x]``.

    ``fault`` (``[B, 4]``: z bias m, x shift m, y shift m, noise amplitude m) simulates mapping
    failures (Miki et al. 2022): the map is built at a world-frame xy shift from the robot, every
    seen height is offset by the bias, and seen cells get uniform noise of that amplitude plus
    5 % outliers of +/- 3x the amplitude. Rows of zeros leave the map unchanged.

    Channels (reshaped to ``[B, 3, H_y, W_x]``):
      - Channel 0 (``elev_rel``): ``(surface_z - root_z) / 1.5`` in ``[-1, 1]`` (masked in shadows);
      - Channel 1 (``obs_prob``): non-climbable vertical obstacle probability ``[0, 1]``;
      - Channel 2 (``vis_mask``): line-of-sight & camera horizontal FOV visibility ``[0, 1]``.
    """
    b = root_pos_w.shape[0]
    h_y, w_x = grid_shape
    k_pts = h_y * w_x

    if self.is_flat:
      vis = ray_lut.fov_mask.unsqueeze(0).expand(b, k_pts)
      dz = -root_pos_w[:, 2:3].expand(b, k_pts)
      elev = ((vis * dz + (1.0 - vis) * (-nominal_base_height)) / 1.5).clamp(-1.0, 1.0)
      obs = torch.zeros_like(elev)
      if corrupt:
        elev = elev + (torch.rand_like(elev) * 2.0 - 1.0) * (0.02 / 1.5) * vis
      return torch.stack([elev, obs, vis], dim=1).reshape(b, 3 * k_pts)

    query_root = root_pos_w
    if fault is not None:
      query_root = root_pos_w + F.pad(fault[:, 1:3], (0, 1))
    pts_w = self._yaw_aligned_world_points(query_root, root_quat_w, local_xy_offsets)
    hit_z = self.query_points(pts_w)  # [B, K]
    obs_p = self.query_obs(pts_w)  # [B, K]
    dz = hit_z - root_pos_w[:, 2:3]  # [B, K]
    if fault is not None:
      dz = dz + fault[:, 0:1]

    # Geometric line-of-sight occlusion from head-mounted camera (detached shadow mask)
    with torch.no_grad():
      slope = (dz - ray_lut.cam_z_rel) / ray_lut.dist_cam.unsqueeze(0)
      gathered = slope[:, ray_lut.ray_prev_idx]  # [B, K, S]
      prev_slopes = torch.where(
        ray_lut.has_prev_mask.unsqueeze(0), gathered, torch.full_like(gathered, -1e4)
      )
      max_prev_slope = prev_slopes.max(dim=-1).values
      los_vis = (
        torch.sigmoid((slope - (max_prev_slope - 0.04)) / 0.025) * ray_lut.fov_mask.unsqueeze(0)
      )
      hard_vis = (los_vis > 0.45).float()

    occluded_prior_z = -nominal_base_height
    vis_dz = los_vis * dz + (1.0 - los_vis) * occluded_prior_z
    vis_obs = (los_vis * obs_p).clamp(0.0, 1.0)

    if corrupt:
      img_z = vis_dz.view(b, 1, h_y, w_x)
      dx = F.pad((img_z[:, :, :, 1:] - img_z[:, :, :, :-1]).abs(), (0, 1, 0, 0))
      dy = F.pad((img_z[:, :, 1:, :] - img_z[:, :, :-1, :]).abs(), (0, 0, 0, 1))
      is_edge = (dx + dy) > 0.04
      smoothed = F.avg_pool2d(F.pad(img_z, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
      drop_mask = torch.rand_like(img_z) < torch.where(is_edge, 0.18, 0.02)
      noisy_z = torch.where(drop_mask, smoothed, img_z).view(b, k_pts)
      bias = (torch.rand((b, 1), device=dz.device, dtype=dz.dtype) * 2.0 - 1.0) * 0.015
      jitter = (torch.rand_like(noisy_z) * 2.0 - 1.0) * 0.022
      vis_dz = noisy_z + (bias + jitter) * hard_vis
      obs_jitter = (torch.rand_like(vis_obs) * 2.0 - 1.0) * 0.04 * hard_vis
      vis_obs = (vis_obs + obs_jitter).clamp(0.0, 1.0)

    if fault is not None:
      amp = fault[:, 3:4]
      noise = (torch.rand_like(vis_dz) * 2.0 - 1.0) * amp
      outlier = (torch.rand_like(vis_dz) < 0.05).float() * torch.sign(torch.rand_like(vis_dz) - 0.5)
      vis_dz = vis_dz + (noise + outlier * 3.0 * amp) * hard_vis

    elev_norm = (vis_dz / 1.5).clamp(-1.0, 1.0)
    return torch.stack([elev_norm, vis_obs, hard_vis], dim=1).reshape(b, 3 * k_pts)


def blank_spatial_cam_scan(
  cam_scan: torch.Tensor, off: torch.Tensor | None, nominal_base_height: float
) -> torch.Tensor:
  """Replace the 3-channel camera map of envs where ``off`` with a map in which every cell is
  occluded: elevation = flat ground at nominal base height, obstacle 0, visibility 0. This is
  exactly how ``query_spatial_cam_map`` encodes cells it cannot see."""
  if off is None or cam_scan.shape[-1] == 0:
    return cam_scan
  k = cam_scan.shape[-1] // 3
  blank = cam_scan.new_zeros(cam_scan.shape[-1])
  blank[:k] = max(-1.0, -nominal_base_height / 1.5)
  return torch.where(off.reshape(-1, 1).bool(), blank.unsqueeze(0), cam_scan)


def corrupt_head_camera_scan(
  clean_scan: torch.Tensor,
  grid_shape: tuple[int, int],
  max_distance: float = 5.0,
  bias_m: float = 0.015,
  jitter_m: float = 0.025,
  edge_dropout_prob: float = 0.20,
) -> torch.Tensor:
  """Legacy 1D head-camera stereo + portrait-RGB elevation artifact simulation."""
  inv_scale = 1.0 / max_distance
  b = clean_scan.shape[0]
  h_g, w_g = grid_shape
  img = clean_scan.view(b, 1, h_g, w_g)

  dx = F.pad((img[:, :, :, 1:] - img[:, :, :, :-1]).abs(), (0, 1, 0, 0))
  dy = F.pad((img[:, :, 1:, :] - img[:, :, :-1, :]).abs(), (0, 0, 0, 1))
  is_edge = (dx + dy) > (0.03 * inv_scale)

  smoothed = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
  drop_prob = torch.where(is_edge, edge_dropout_prob, 0.03)
  drop_mask = torch.rand_like(img) < drop_prob
  degraded = torch.where(drop_mask, smoothed, img)

  bias = (torch.rand((b, 1, 1, 1), device=clean_scan.device, dtype=clean_scan.dtype) * 2 - 1) * (
    bias_m * inv_scale
  )
  jitter = (torch.rand_like(degraded) * 2 - 1) * (jitter_m * inv_scale)
  return (degraded + bias + jitter).view_as(clean_scan)
