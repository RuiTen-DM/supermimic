"""Viewer-thread Dear ImGui Studio plugin: Unitree Go2 Navigation & Teleop Console.

Provides:
  1. Interactive 2D Top-Down Facility Radar (click or drag anywhere to set target waypoint);
  2. Real-time WASD / Arrow-Key & virtual D-pad compass-heading drive with automatic pillar dodging;
  3. One-click 5-station Autonomous Patrol Circuit & preset mission buttons;
  4. Hot-swappable ONNX policy selector (`Small 0.84M` / `Medium 3.50M` / `Large 10.68M`);
  5. Live 20x24 Head-Camera 3-Channel Spatial Perception HUD (elevation + red obstacles + LOS shadows)
     and 3D viewport overlays (`viewer.extra_geoms`).
"""

from __future__ import annotations

import math
import os
import pathlib

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
import numpy as np

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent
ARENA_X_MIN, ARENA_X_MAX = -2.2, 12.2
ARENA_Y_MIN, ARENA_Y_MAX = -5.0, 5.0

MODEL_KEYS = ("medium", "large", "xl", "small")
MODEL_LABELS = (
  "Medium  (3.50M | Orin Nano Default)",
  "Large   (10.68M | Heavy Perceptive)",
  "XL      (24.64M | Teacher Ceiling)",
  "Small   (0.84M | Ultra-Light)",
)

MODE_KEYS = ("waypoint", "wasd", "patrol")
MODE_LABELS = (
  "Click-to-Go Waypoint",
  "WASD Direct Walk (No Waypoint)",
  "Auto 5-Point Patrol Loop",
)

PRESET_GOALS: tuple[tuple[str, float, float], ...] = (
  ("Home (0,0)", 0.0, 0.0),
  ("Pillar Hall", 2.9, 0.5),
  ("Stair Top", 7.2, -0.2),
  ("Far Dock", 10.6, 0.0),
  ("North Lane", 6.8, 3.5),
  ("South Blocks", 6.5, -3.4),
)


def _u32(r: float, g: float, b: float, a: float = 1.0) -> int:
  return int(imgui.ColorConvertFloat4ToU32(imgui.Vec4(r, g, b, a)))


class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive Unitree Go2 Navigation Mission & Perceptive Teleop Console."""

  window_open: bool = True

  # Scene builder controls
  seed: int = 7
  step_height: float = 0.10
  num_pillars: int = 14
  num_blocks: int = 6

  # Navigation controls
  model_idx: int = 0  # 0=medium, 1=large, 2=small
  mode_idx: int = 0  # 0=waypoint, 1=wasd, 2=patrol
  goal_x: float = 10.6
  goal_y: float = 0.0
  cruise_speed: float = 0.85
  estop: bool = False
  noisy_camera: bool = False
  show_3d_cam_grid: bool = True
  show_3d_arrows: bool = True
  lock_clean_view: bool = True
  follow_cam: bool = False
  camera_rel_wasd: bool = True
  latched_body_yaw: float = 0.0
  prev_key_sig: tuple[int, int] = (0, 0)

  wasd_fwd: float = 0.0
  wasd_turn: float = 0.0
  pad_fwd: float = 0.0
  pad_turn: float = 0.0

  telemetry: user_messages.NavTelemetrySnapshot = user_messages.NavTelemetrySnapshot()
  trail_xy: list[tuple[float, float]] | None = None

  def _restore_clean_3d_view(self) -> None:
    """Restore arena static geoms/skybox and hide bloated autoconnect/collision geoms.

    MuJoCo Studio's default orbit camera binds single-letter keys `D` -> toggle mjVIS_STATIC
    (hides floor/stairs/pillars -> black screen!) and `A` -> toggle mjVIS_AUTOCONNECT (draws
    bloated grey capsules between every robot joint!). Enforcing clean defaults after App.update()
    lets WASD and Arrow keys steer Go2 cleanly with zero visual corruption.
    """
    vopt = self.viewer.vis_options
    mujoco.mjv_defaultOption(vopt)
    vopt.geomgroup[0] = 1  # Static floor, stairs, pillars, chicane blocks
    vopt.geomgroup[1] = 1  # Target beacon & start pad decals
    vopt.geomgroup[2] = 1  # Go2 visual meshes
    vopt.geomgroup[3] = 0  # Hide Go2 collision primitives
    vopt.geomgroup[4] = 0
    vopt.geomgroup[5] = 0
    vopt.sitegroup[5] = 0  # Hide Go2 internal foot/IMU sites
    if hasattr(self.viewer, "render_flags") and self.viewer.render_flags is not None:
      self.viewer.render_flags.flags = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1]

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.window_open = True
      self.trail_xy = []
      self.lock_clean_view = True
      self._restore_clean_3d_view()

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.NavTelemetrySnapshot) -> None:
    self.telemetry = snapshot
    if self.mode_idx == 2:  # patrol updates goal automatically
      self.goal_x = snapshot.goal_x
      self.goal_y = snapshot.goal_y
    if self.trail_xy is None:
      self.trail_xy = []
    if snapshot.sim_time < 0.05:
      self.trail_xy.clear()
    if not self.trail_xy or math.hypot(
      snapshot.robot_x - self.trail_xy[-1][0], snapshot.robot_y - self.trail_xy[-1][1]
    ) > 0.12:
      self.trail_xy.append((snapshot.robot_x, snapshot.robot_y))
      if len(self.trail_xy) > 220:
        self.trail_xy = self.trail_xy[-220:]

  def _send_scene_config(self) -> None:
    self.viewer.send_to_sim(
      user_messages.SceneConfigSnapshot(
        seed=self.seed,
        step_height=self.step_height,
        num_pillars=self.num_pillars,
        num_blocks=self.num_blocks,
      )
    )

  def _send_nav_control(self) -> None:
    self.viewer.send_to_sim(
      user_messages.NavControlSnapshot(
        model_key=MODEL_KEYS[self.model_idx],
        control_mode=MODE_KEYS[self.mode_idx],
        goal_x=self.goal_x,
        goal_y=self.goal_y,
        cruise_speed=self.cruise_speed,
        wasd_fwd=self.wasd_fwd,
        wasd_turn=self.wasd_turn,
        estop=self.estop,
        noisy_camera=self.noisy_camera,
      )
    )

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    if self.lock_clean_view:
      self._restore_clean_3d_view()
    self.viewer.extra_geoms.clear()
    if self.viewer.data is None or self.viewer.model is None or self.viewer.model.nbody < 2:
      return

    t = self.telemetry
    if self.follow_cam:
      self.viewer.camera.lookat[:] = [t.robot_x, t.robot_y, t.robot_z + 0.08]
    eye3 = np.eye(3, dtype=np.float64).ravel()
    z3 = np.zeros(3, dtype=np.float64)

    if self.show_3d_arrows:
      origin = np.array([t.robot_x, t.robot_y, t.robot_z + 0.18], dtype=np.float64)
      cy, sy = math.cos(t.robot_yaw), math.sin(t.robot_yaw)

      # Gold target-direction 3D arrow
      gx_w = cy * t.cmd_ux_b - sy * t.cmd_uy_b
      gy_w = sy * t.cmd_ux_b + cy * t.cmd_uy_b
      if math.hypot(gx_w, gy_w) > 0.05:
        g_arrow = mujoco.MjvGeom()
        mujoco.mjv_initGeom(
          g_arrow,
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          z3,
          z3,
          eye3,
          np.array([1.0, 0.80, 0.10, 0.92], dtype=np.float32),
        )
        mujoco.mjv_connector(
          g_arrow,
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          0.022,
          origin,
          origin + np.array([0.65 * gx_w, 0.65 * gy_w, 0.0], dtype=np.float64),
        )
        self.viewer.extra_geoms.append(g_arrow)

      # Cyan actual velocity 3D arrow
      vx_w = cy * t.vel_x_b - sy * t.vel_y_b
      vy_w = sy * t.vel_x_b + cy * t.vel_y_b
      if math.hypot(vx_w, vy_w) > 0.05:
        v_arrow = mujoco.MjvGeom()
        mujoco.mjv_initGeom(
          v_arrow,
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          z3,
          z3,
          eye3,
          np.array([0.05, 0.85, 1.0, 0.82], dtype=np.float32),
        )
        mujoco.mjv_connector(
          v_arrow,
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          0.016,
          origin - np.array([0.0, 0.0, 0.03]),
          origin + np.array([0.55 * vx_w, 0.55 * vy_w, -0.03], dtype=np.float64),
        )
        self.viewer.extra_geoms.append(v_arrow)

    # Live 3D head-camera perception point cloud (10x12 subsampled = 120 points)
    if (
      self.show_3d_cam_grid
      and len(t.cam_pts_w_flat) == 360
      and len(t.cam_obs_flat) == 480
      and len(t.cam_vis_flat) == 480
    ):
      pts = np.asarray(t.cam_pts_w_flat, dtype=np.float64).reshape(10, 12, 3)
      obs_sub = np.asarray(t.cam_obs_flat, dtype=np.float32).reshape(20, 24)[::2, ::2]
      vis_sub = np.asarray(t.cam_vis_flat, dtype=np.float32).reshape(20, 24)[::2, ::2]
      dot_size = np.array([0.018, 0.0, 0.0], dtype=np.float64)
      for iy in range(10):
        for ix in range(12):
          if vis_sub[iy, ix] < 0.5:
            continue  # Occluded shadow behind pillar or outside camera frustum!
          is_obs = obs_sub[iy, ix] > 0.30
          rgba = (
            np.array([1.0, 0.22, 0.18, 0.90], dtype=np.float32)
            if is_obs
            else np.array([0.12, 0.92, 0.68, 0.72], dtype=np.float32)
          )
          pt_pos = pts[iy, ix].copy()
          pt_pos[2] += 0.015
          dot = mujoco.MjvGeom()
          mujoco.mjv_initGeom(
            dot,
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            dot_size,
            pt_pos,
            eye3,
            rgba,
          )
          self.viewer.extra_geoms.append(dot)

  def _camera_forward_azimuth_rad(self) -> float:
    """Return horizontal world XY forward angle (rad) of the active 3D viewport camera."""
    cam = self.viewer.camera
    if (
      cam.type == int(mujoco.mjtCamera.mjCAMERA_FIXED)
      and self.viewer.model is not None
      and self.viewer.data is not None
      and 0 <= cam.fixedcamid < self.viewer.model.ncam
    ):
      cmat = self.viewer.data.cam_xmat[cam.fixedcamid].reshape(3, 3)
      fx, fy = -float(cmat[0, 2]), -float(cmat[1, 2])
      if math.hypot(fx, fy) > 1e-4:
        return math.atan2(fy, fx)
    return math.radians(float(cam.azimuth))

  def _poll_keyboard_teleop(self) -> None:
    io = imgui.GetIO()
    if io.WantCaptureKeyboard:
      return

    # Use Enter for robot E-Stop so Space remains MuJoCo Studio's native Sim Pause/Resume key
    if imgui.IsKeyPressed(imgui.Key.Enter) or imgui.IsKeyPressed(imgui.Key.KeypadEnter):
      self.estop = not self.estop
      self._send_nav_control()

    k_fwd = 0.0
    k_left = 0.0
    if imgui.IsKeyDown(imgui.Key.W) or imgui.IsKeyDown(imgui.Key.UpArrow):
      k_fwd += 1.0
    if imgui.IsKeyDown(imgui.Key.S) or imgui.IsKeyDown(imgui.Key.DownArrow):
      k_fwd -= 1.0
    if imgui.IsKeyDown(imgui.Key.A) or imgui.IsKeyDown(imgui.Key.LeftArrow):
      k_left += 1.0
    if imgui.IsKeyDown(imgui.Key.D) or imgui.IsKeyDown(imgui.Key.RightArrow):
      k_left -= 1.0

    in_fwd = k_fwd if abs(k_fwd) > 0.01 else self.pad_fwd
    in_left = k_left if abs(k_left) > 0.01 else self.pad_turn

    # Auto-switch into direct WASD walk mode as soon as movement keys are pressed
    if (abs(in_fwd) > 0.01 or abs(in_left) > 0.01) and self.mode_idx != 1:
      self.mode_idx = 1
      self.estop = False

    key_sig = (int(round(in_fwd * 10)), int(round(in_left * 10)))
    if key_sig != self.prev_key_sig:
      if key_sig != (0, 0):
        self.latched_body_yaw = self.telemetry.robot_yaw
      self.prev_key_sig = key_sig

    dir_wx, dir_wy = 0.0, 0.0
    mag = math.hypot(in_fwd, in_left)
    if mag > 0.05:
      ref_ang = self._camera_forward_azimuth_rad() if self.camera_rel_wasd else self.latched_body_yaw
      cf, sf = math.cos(ref_ang), math.sin(ref_ang)
      # Forward = (cf, sf), Left = (-sf, cf)
      raw_x = (in_fwd * cf - in_left * sf) / mag
      raw_y = (in_fwd * sf + in_left * cf) / mag
      dir_wx, dir_wy = raw_x, raw_y

    if self.mode_idx == 1 and (
      abs(dir_wx - self.wasd_fwd) > 1e-3 or abs(dir_wy - self.wasd_turn) > 1e-3
    ):
      self.wasd_fwd = dir_wx
      self.wasd_turn = dir_wy
      self._send_nav_control()

  def build_minimap_gui(self) -> None:
    """Interactive 2D top-down facility map: click or drag anywhere to set target waypoint."""
    imgui.TextUnformatted("2D Top-Down Facility Map (Click / Drag to Set Target):")
    map_w, map_h = 340.0, 236.0
    p0 = imgui.GetCursorScreenPos()
    x0, y0 = float(p0.x), float(p0.y)
    imgui.InvisibleButton("##nav_arena_minimap", imgui.Vec2(map_w, map_h))
    if imgui.IsItemActive():
      mp = imgui.GetIO().MousePos
      u = min(max((float(mp.x) - x0) / map_w, 0.02), 0.98)
      v = min(max((float(mp.y) - y0) / map_h, 0.02), 0.98)
      self.goal_x = ARENA_X_MIN + u * (ARENA_X_MAX - ARENA_X_MIN)
      self.goal_y = ARENA_Y_MAX - v * (ARENA_Y_MAX - ARENA_Y_MIN)
      self.mode_idx = 0
      self.estop = False
      self._send_nav_control()
    imgui.SetItemTooltip(
      "Click or drag anywhere on the 2D map\n"
      "to command Go2 to navigate there while\n"
      "climbing stairs and dodging pillars."
    )

    def to_px(wx: float, wy: float) -> tuple[float, float]:
      sx = x0 + ((wx - ARENA_X_MIN) / (ARENA_X_MAX - ARENA_X_MIN)) * map_w
      sy = y0 + ((ARENA_Y_MAX - wy) / (ARENA_Y_MAX - ARENA_Y_MIN)) * map_h
      return sx, sy

    ppm = map_w / (ARENA_X_MAX - ARENA_X_MIN)
    dl = imgui.GetWindowDrawList()
    dl.AddRectFilled(imgui.Vec2(x0, y0), imgui.Vec2(x0 + map_w, y0 + map_h), _u32(0.08, 0.11, 0.16, 1.0), 6.0)

    # Meter grid lines
    grid_col = _u32(0.18, 0.23, 0.30, 0.65)
    for gx_m in range(-2, 13, 2):
      px_g, _ = to_px(float(gx_m), 0.0)
      dl.AddLine(imgui.Vec2(px_g, y0), imgui.Vec2(px_g, y0 + map_h), grid_col, 1.0)
    for gy_m in range(-4, 5, 2):
      _, py_g = to_px(0.0, float(gy_m))
      dl.AddLine(imgui.Vec2(x0, py_g), imgui.Vec2(x0 + map_w, py_g), grid_col, 1.0)

    t = self.telemetry
    xs0, xp0, xp1, xs1, shw = t.stairs_bounds
    # Staircase & mezzanine regions
    s_tl = to_px(xs0, shw)
    s_br = to_px(xs1, -shw)
    dl.AddRectFilled(imgui.Vec2(*s_tl), imgui.Vec2(*s_br), _u32(0.16, 0.40, 0.80, 0.50), 2.0)
    p_tl = to_px(xp0, shw)
    p_br = to_px(xp1, -shw)
    dl.AddRectFilled(imgui.Vec2(*p_tl), imgui.Vec2(*p_br), _u32(0.28, 0.62, 0.96, 0.65), 2.0)

    # Chicane blocks
    blk_col = _u32(0.90, 0.60, 0.18, 0.92)
    for bx, by, bl, bw, _byaw in t.blocks_xy_lw_yaw:
      bcx, bcy = to_px(bx, by)
      hw = max(3.0, 0.5 * bl * ppm)
      hh = max(2.5, 0.5 * bw * ppm)
      dl.AddRectFilled(imgui.Vec2(bcx - hw, bcy - hh), imgui.Vec2(bcx + hw, bcy + hh), blk_col, 1.5)

    # Coral pillars
    pil_col = _u32(0.94, 0.36, 0.24, 0.96)
    for px, py, prad in t.pillars_xyr:
      pcx, pcy = to_px(px, py)
      dl.AddCircleFilled(imgui.Vec2(pcx, pcy), max(3.2, prad * ppm), pil_col, 14)

    # Breadcrumb trail
    if self.trail_xy and len(self.trail_xy) >= 2:
      trail_col = _u32(0.22, 0.85, 0.95, 0.55)
      for i in range(1, len(self.trail_xy)):
        ax, ay = to_px(*self.trail_xy[i - 1])
        bx_p, by_p = to_px(*self.trail_xy[i])
        dl.AddLine(imgui.Vec2(ax, ay), imgui.Vec2(bx_p, by_p), trail_col, 1.6)

    # Robot position, camera frustum cone & heading triangle
    rx_p, ry_p = to_px(t.robot_x, t.robot_y)
    if self.mode_idx != 1:
      gx_p, gy_p = to_px(t.goal_x, t.goal_y)
      dl.AddLine(imgui.Vec2(rx_p, ry_p), imgui.Vec2(gx_p, gy_p), _u32(1.0, 0.82, 0.14, 0.45), 1.5)

    fov_half = math.radians(52.0)
    f_len = 1.45 * ppm
    f1 = (rx_p + f_len * math.cos(t.robot_yaw + fov_half), ry_p - f_len * math.sin(t.robot_yaw + fov_half))
    f2 = (rx_p + f_len * math.cos(t.robot_yaw - fov_half), ry_p - f_len * math.sin(t.robot_yaw - fov_half))
    dl.AddTriangleFilled(
      imgui.Vec2(rx_p, ry_p), imgui.Vec2(*f1), imgui.Vec2(*f2), _u32(0.15, 0.88, 0.72, 0.16)
    )

    # Goal crosshair (hidden in target-free WASD direct walk mode)
    if self.mode_idx != 1:
      gold = _u32(1.0, 0.84, 0.12, 1.0)
      dl.AddCircle(imgui.Vec2(gx_p, gy_p), 6.5, gold, 16, 2.0)
      dl.AddCircleFilled(imgui.Vec2(gx_p, gy_p), 2.8, gold, 10)

    # Robot triangle
    cy, sy = math.cos(t.robot_yaw), math.sin(t.robot_yaw)
    nose = imgui.Vec2(rx_p + 9.0 * cy, ry_p - 9.0 * sy)
    rl = imgui.Vec2(rx_p - 6.0 * cy - 5.2 * sy, ry_p + 6.0 * sy - 5.2 * cy)
    rr = imgui.Vec2(rx_p - 6.0 * cy + 5.2 * sy, ry_p + 6.0 * sy + 5.2 * cy)
    dl.AddTriangleFilled(nose, rl, rr, _u32(0.15, 0.95, 1.0, 1.0))
    dl.AddRect(imgui.Vec2(x0, y0), imgui.Vec2(x0 + map_w, y0 + map_h), _u32(0.32, 0.40, 0.52, 1.0), 6.0)

  def build_camera_hud_gui(self) -> None:
    """Render live 20x24 3-channel head-camera spatial perception heatmap."""
    t = self.telemetry
    if len(t.cam_elev_flat) != 480 or len(t.cam_obs_flat) != 480 or len(t.cam_vis_flat) != 480:
      return
    imgui.TextUnformatted("Head-Camera 3-Ch Perception [Elev | Red=Obstacle | Dark=Shadow]:")
    cell = 6.5
    hud_w = 20 * cell  # Lateral Y (-0.57m .. +0.57m)
    hud_h = 24 * cell  # Forward X (+0.15m .. +1.53m)
    p0 = imgui.GetCursorScreenPos()
    x0, y0 = float(p0.x), float(p0.y)
    imgui.InvisibleButton("##cam_3ch_hud", imgui.Vec2(hud_w, hud_h))
    dl = imgui.GetWindowDrawList()

    for iy in range(20):
      # Left of image = +Y (left of dog), Right of image = -Y (right of dog)
      col_x = x0 + (19 - iy) * cell
      for ix in range(24):
        # Bottom of image = near nose (+0.15m), Top = far (+1.53m)
        row_y = y0 + (23 - ix) * cell
        idx = iy * 24 + ix
        vis = t.cam_vis_flat[idx]
        obs = t.cam_obs_flat[idx]
        elev = t.cam_elev_flat[idx]
        if vis < 0.5:
          c = _u32(0.09, 0.11, 0.15, 1.0)
        elif obs > 0.32:
          inten = min(1.0, 0.45 + 0.65 * obs)
          c = _u32(0.96 * inten, 0.24 * inten, 0.18 * inten, 1.0)
        else:
          # Map elev_norm (-0.5 .. +0.4) to teal -> bright sky-blue stair ramp
          lvl = min(max((elev + 0.35) / 0.65, 0.0), 1.0)
          c = _u32(0.10 + 0.25 * lvl, 0.42 + 0.46 * lvl, 0.55 + 0.42 * lvl, 1.0)
        dl.AddRectFilled(
          imgui.Vec2(col_x, row_y), imgui.Vec2(col_x + cell - 0.5, row_y + cell - 0.5), c
        )
    dl.AddRect(imgui.Vec2(x0, y0), imgui.Vec2(x0 + hud_w, y0 + hud_h), _u32(0.35, 0.45, 0.58, 1.0))

  def build_control_table_gui(self) -> None:
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##nav_form_table", 2, flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("ONNX Policy:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      m_changed, self.model_idx = imgui.Combo("##onnx_model", self.model_idx, MODEL_LABELS)
      if m_changed:
        self._send_nav_control()

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Nav Mode:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      mode_ch, self.mode_idx = imgui.Combo("##nav_mode", self.mode_idx, MODE_LABELS)
      if mode_ch:
        self.estop = False
        self._send_nav_control()

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Speed (m/s):")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      sp_ch, self.cruise_speed = imgui.SliderFloat("##cruise_speed", self.cruise_speed, 0.0, 1.20)
      if sp_ch:
        self._send_nav_control()

      imgui.EndTable()

  def build_virtual_dpad_gui(self) -> None:
    """On-screen hold-to-drive buttons complementing physical WASD / Arrow keys."""
    imgui.TextUnformatted("Drive: [Arrows or W/A/S/D] | [Enter]=Robot Stop | [Space]=Sim Pause:")
    self.pad_fwd = 0.0
    self.pad_turn = 0.0
    flags = int(imgui.TableFlags.SizingStretchSame) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable("##dpad_table", 3, flags):
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.Button("NW##dpad_nw", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_fwd, self.pad_turn, self.mode_idx, self.estop = 1.0, 0.8, 1, False
      imgui.TableNextColumn()
      imgui.Button("Forward (W)##dpad_w", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_fwd, self.mode_idx, self.estop = 1.0, 1, False
      imgui.TableNextColumn()
      imgui.Button("NE##dpad_ne", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_fwd, self.pad_turn, self.mode_idx, self.estop = 1.0, -0.8, 1, False

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.Button("Left (A)##dpad_a", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_turn, self.mode_idx, self.estop = 1.0, 1, False
      imgui.TableNextColumn()
      stop_lbl = "RESUME###EStopBtn" if self.estop else "STOP (Enter)###EStopBtn"
      if imgui.Button(stop_lbl, imgui.Vec2(-1, 0)):
        self.estop = not self.estop
        self._send_nav_control()
      imgui.TableNextColumn()
      imgui.Button("Right (D)##dpad_d", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_turn, self.mode_idx, self.estop = -1.0, 1, False
      imgui.TableNextRow()
      imgui.TableNextColumn()
      if imgui.Button("Patrol Loop##dpad_patrol", imgui.Vec2(-1, 0)):
        self.mode_idx = 2
        self.estop = False
        self._send_nav_control()
      imgui.TableNextColumn()
      imgui.Button("Backward (S)##dpad_s", imgui.Vec2(-1, 0))
      if imgui.IsItemActive():
        self.pad_fwd, self.mode_idx, self.estop = -1.0, 1, False
      imgui.TableNextColumn()
      if imgui.Button("Home (0,0)##dpad_home", imgui.Vec2(-1, 0)):
        self.goal_x, self.goal_y = 0.0, 0.0
        self.mode_idx = 0
        self.estop = False
        self._send_nav_control()
      imgui.EndTable()

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not imgui.GetIO().WantCaptureKeyboard and imgui.IsKeyPressed(imgui.Key.F1):
      self.window_open = not self.window_open

    # Add permanent menu items in the top menu bar (`View` + top-level `Go2 Console`)
    if imgui.BeginMainMenuBar():
      if imgui.BeginMenu("View"):
        imgui.Separator()
        if imgui.MenuItem("Go2 Navigation Console", "F1", self.window_open):
          self.window_open = not self.window_open
        imgui.EndMenu()
      if imgui.MenuItem("Go2 Console (F1)", "", self.window_open):
        self.window_open = not self.window_open
      imgui.EndMainMenuBar()

    if not self.window_open:
      self._poll_keyboard_teleop()
      if imgui.Begin("Go2 Console###Go2ReopenLauncher"):
        if imgui.Button("Open Go2 Navigation Console (F1)"):
          self.window_open = True
      imgui.End()
      return

    expanded, self.window_open = imgui.Begin(
      "Go2 Perceptive Navigation Console###Go2NavConsole", self.window_open
    )
    try:
      if not expanded:
        return

      t = self.telemetry
      imgui.TextUnformatted(
        f"Policy: {t.active_model_label} | ONNX: {t.onnx_infer_ms:.2f} ms | t={t.sim_time:.1f}s"
      )
      imgui.TextUnformatted(
        f"Pos: ({t.robot_x:5.2f}, {t.robot_y:5.2f}, z={t.robot_z:4.2f}m) | "
        f"Speed: {t.speed_xy:.2f} m/s | ObsClear: {t.min_esdf_clear:.2f}m"
      )
      if self.mode_idx == 2 and t.patrol_wp_name:
        imgui.TextUnformatted(f"Active Patrol Leg -> {t.patrol_wp_name} (dist {t.goal_dist:.2f}m)")
      elif self.mode_idx == 1:
        frame_lbl = "Screen-Camera" if self.camera_rel_wasd else "Dog-Body"
        imgui.TextUnformatted(f"Mode: Direct WASD Walk [{frame_lbl}] (Hold to walk, release to stop)")
      else:
        imgui.TextUnformatted(
          f"Target: ({t.goal_x:5.2f}, {t.goal_y:5.2f}) | Dist: {t.goal_dist:.2f}m"
        )
      imgui.Separator()

      self.build_control_table_gui()

      # Quick preset navigation waypoints
      imgui.TextUnformatted("Quick Mission Targets:")
      p_flags = int(imgui.TableFlags.SizingStretchSame) | int(imgui.TableFlags.NoPadOuterX)
      if imgui.BeginTable("##preset_goals", 3, p_flags):
        for idx, (lbl, gx, gy) in enumerate(PRESET_GOALS):
          if idx % 3 == 0:
            imgui.TableNextRow()
          imgui.TableNextColumn()
          if imgui.Button(f"{lbl}##preset_{idx}", imgui.Vec2(-1, 0)):
            self.goal_x, self.goal_y = gx, gy
            self.mode_idx = 0
            self.estop = False
            self._send_nav_control()
        imgui.EndTable()

      imgui.Separator()
      self.build_minimap_gui()
      imgui.Separator()
      self.build_virtual_dpad_gui()
      self._poll_keyboard_teleop()
      imgui.Separator()

      # Overlays & Camera HUD
      c1, self.show_3d_cam_grid = imgui.Checkbox("3D Cam", self.show_3d_cam_grid)
      imgui.SameLine()
      c2, self.show_3d_arrows = imgui.Checkbox("Arrows", self.show_3d_arrows)
      imgui.SameLine()
      c3, self.noisy_camera = imgui.Checkbox("Noise", self.noisy_camera)
      if c3:
        self._send_nav_control()
      c4, self.lock_clean_view = imgui.Checkbox("Lock View", self.lock_clean_view)
      imgui.SameLine()
      _, self.camera_rel_wasd = imgui.Checkbox("Cam-Rel WASD", self.camera_rel_wasd)
      imgui.SameLine()
      _, self.follow_cam = imgui.Checkbox("Follow Dog", self.follow_cam)
      if c4 and self.lock_clean_view:
        self._restore_clean_3d_view()
      del c1, c2

      self.build_camera_hud_gui()
      imgui.Separator()

      # Quick respawn & live arena geometry controls
      if imgui.Button("Respawn @ Start (0,0)"):
        self.viewer.send_to_sim(user_messages.RespawnEvent(x=0.0, y=0.0, yaw_deg=0.0))
      imgui.SameLine()
      if imgui.Button("Respawn @ Stair Top"):
        self.viewer.send_to_sim(user_messages.RespawnEvent(x=7.2, y=0.0, yaw_deg=0.0))

      if imgui.BeginTable("##arena_geom_table", 2, int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)):
        imgui.TableSetupColumn("L", int(imgui.TableColumnFlags.WidthFixed))
        imgui.TableSetupColumn("C", int(imgui.TableColumnFlags.WidthStretch))

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Stair Riser (m):")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        sh_ch, self.step_height = imgui.SliderFloat("##step_h", self.step_height, 0.04, 0.16)

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Pillar Count:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        np_ch, self.num_pillars = imgui.SliderInt("##n_pillars", self.num_pillars, 2, 22)

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Arena Seed:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        sd_ch, seed_val = imgui.InputInt("##arena_seed", self.seed)
        if sd_ch:
          self.seed = max(0, seed_val)

        if sh_ch or np_ch or sd_ch:
          self._send_scene_config()
        imgui.EndTable()
    finally:
      imgui.End()
