"""Step-response evaluation of a velocity-tracking policy (mjlab velocity tasks, e.g. SuperMimic-Velocity-Flat-R1).

Every env runs the same scripted command sequence (standing, forward, stop, backward, lateral, turning,
combined), starting from a different random state. For each command change the script reports:

- ``t90_s``: time from the change until the measured velocity along the changed axis has covered 90 %
  of the change (velocities smoothed with a centred 0.2 s window, so gait oscillation does not trigger it);
- ``ss_err``: mean absolute tracking error over the last second of the segment (m/s or rad/s);
- ``overshoot``: largest excursion past the target, as a fraction of the change;
- the fall rate over the whole sequence.

Commands are written into the command term before each env step; the policy sees a new command one
control step (20 ms) after it is written, which is included in ``t90_s``.

  python src/supermimic/scripts/eval_velocity_step.py SuperMimic-Velocity-Flat-R1 \\
    --checkpoint logs/rsl_rl/r1_velocity/<run>/model_10000.pt --num-envs 32 --out <dir>/step_response.json
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import supermimic.tasks  # noqa: F401  (registers the SuperMimic tasks)

# (duration s, vx, vy, wz)
SCHEDULE: tuple[tuple[float, float, float, float], ...] = (
  (2.0, 0.0, 0.0, 0.0),
  (3.0, 0.5, 0.0, 0.0),
  (2.5, 0.0, 0.0, 0.0),
  (3.0, -0.3, 0.0, 0.0),
  (2.5, 0.0, 0.0, 0.0),
  (3.0, 0.0, 0.25, 0.0),
  (2.5, 0.0, 0.0, 0.0),
  (3.0, 0.0, 0.0, 0.8),
  (2.5, 0.0, 0.0, 0.0),
  (3.0, 0.3, 0.0, 0.5),
  (2.5, 0.0, 0.0, 0.0),
)


@dataclass
class Args:
  task: str
  checkpoint: str
  num_envs: int = 32
  seed: int = 0
  out: str = "step_response.json"
  video_path: str | None = None
  """Film env 0 through the whole sequence (every second control step)."""
  actuator_delay_lag: int = 0
  """Fixed motor command delay in physics steps (5 ms each), for robustness checks."""
  pd_gain_scale: float = 1.0
  """Fixed scale on every actuator's Kp and Kd, for robustness checks."""
  video_width: int = 640
  video_height: int = 480
  video_distance_m: float = 3.0
  device: str | None = None


def main() -> None:
  args = tyro.cli(Args)
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(args.seed)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  env_cfg.events.pop("push_robot", None)
  twist_cfg = env_cfg.commands["twist"]
  twist_cfg.resampling_time_range = (1e9, 1e9)
  twist_cfg.rel_standing_envs = 0.0
  twist_cfg.rel_heading_envs = 0.0
  if hasattr(twist_cfg, "init_velocity_prob"):
    twist_cfg.init_velocity_prob = 0.0
  agent_cfg = load_rl_cfg(args.task)
  if args.actuator_delay_lag or args.pd_gain_scale != 1.0:
    from supermimic.humanoid.r1 import apply_r1_dynamics_randomization

    apply_r1_dynamics_randomization(
      env_cfg,
      delay_lag=(args.actuator_delay_lag,) * 2 if args.actuator_delay_lag else None,
      pd_gain_scale=(args.pd_gain_scale,) * 2 if args.pd_gain_scale != 1.0 else None,
      delay_hold_prob=1.0,
    )

  env_cfg.viewer.env_idx = 0
  env_cfg.viewer.width = args.video_width
  env_cfg.viewer.height = args.video_height
  env_cfg.viewer.distance = args.video_distance_m
  render_mode = "rgb_array" if args.video_path else None
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(
    args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device
  )
  policy = runner.get_inference_policy(device=device)

  term = env.command_manager.get_term("twist")
  robot = env.scene["robot"]
  dt = env.step_dt
  steps = [round(d / dt) for d, *_ in SCHEDULE]
  cmd_seq = np.concatenate(
    [
      np.tile(np.array(c, dtype=np.float32), (n, 1))
      for n, (_, *c) in zip(steps, SCHEDULE, strict=True)
    ]
  )
  total = len(cmd_seq)

  obs = wrapped.get_observations()
  meas = np.zeros((total, args.num_envs, 3), dtype=np.float32)
  fell = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
  frames: list[np.ndarray] = []
  # Gait: peak foot height above the ground in each swing (from the task's foot height scan and foot
  # contact sensors), and landings per second, both while the command is non-zero.
  feet_h = env.scene["foot_height_scan"]
  feet_c = env.scene["feet_ground_contact"]
  peak = torch.zeros(args.num_envs, feet_h.num_frames, device=device)
  prev_air = torch.zeros_like(peak, dtype=torch.bool)
  swing_peaks: list[float] = []
  landings_moving = 0
  steps_moving = 0
  with torch.inference_mode():
    for t in range(total):
      for flag in ("is_standing_env", "is_heading_env", "is_world_env"):
        if hasattr(term, flag):
          getattr(term, flag)[:] = False
      term.vel_command_b[:] = torch.as_tensor(cmd_seq[t], device=device)
      obs, _, dones, _ = wrapped.step(policy(obs))
      fell |= dones.bool() & ~env.termination_manager.time_outs.bool()
      v = robot.data.root_link_lin_vel_b[:, :2]
      w = robot.data.root_link_ang_vel_b[:, 2:3]
      meas[t] = torch.cat([v, w], dim=-1).cpu().numpy()
      air = (feet_c.data.found.reshape(args.num_envs, -1) == 0) & ~dones.bool()[:, None]
      heights = feet_h.data.heights.reshape(args.num_envs, -1)
      peak = torch.where(air, torch.maximum(peak, heights), peak)
      landed = prev_air & ~air
      if np.abs(cmd_seq[t]).sum() > 1e-6:
        swing_peaks += peak[landed].tolist()
        landings_moving += int(landed.sum())
        steps_moving += 1
      peak = torch.where(landed | dones.bool()[:, None], torch.zeros_like(peak), peak)
      prev_air = air
      if args.video_path and t % 2 == 0:
        frame = env.render()
        if frame is not None:
          frames.append(
            np.asarray(frame[0] if frame.ndim == 4 else frame, dtype=np.uint8)
          )

  ok = ~fell.cpu().numpy()
  mean = meas[:, ok].mean(axis=1) if ok.any() else meas.mean(axis=1)
  k = max(1, round(0.2 / dt))
  smooth = np.stack(
    [
      np.convolve(
        np.pad(mean[:, a], (k // 2, k - 1 - k // 2), mode="edge"),
        np.ones(k) / k,
        mode="valid",
      )
      for a in range(3)
    ],
    axis=1,
  )
  axes = ("vx", "vy", "wz")
  transitions = []
  start = 0
  for i, n in enumerate(steps):
    if i > 0:
      prev, cur = cmd_seq[start - 1], cmd_seq[start]
      seg = smooth[start : start + n]
      for a in np.nonzero(np.abs(cur - prev) > 1e-6)[0]:
        change = float(cur[a] - prev[a])
        progress = (seg[:, a] - prev[a]) / change
        hit = np.nonzero(progress >= 0.9)[0]
        tail = mean[start + n - round(1.0 / dt) : start + n, a]
        transitions.append(
          {
            "t_s": round(start * dt, 2),
            "axis": axes[a],
            "from": float(prev[a]),
            "to": float(cur[a]),
            "t90_s": round(float(hit[0] * dt), 3) if len(hit) else None,
            "ss_err": round(float(np.abs(tail - cur[a]).mean()), 3),
            "overshoot": round(float(max(0.0, progress.max() - 1.0)), 3),
          }
        )
    start += n
  t90 = [x["t90_s"] for x in transitions if x["t90_s"] is not None]
  summary = {
    "task": args.task,
    "checkpoint": args.checkpoint,
    "num_envs": args.num_envs,
    "actuator_delay_lag": args.actuator_delay_lag,
    "pd_gain_scale": args.pd_gain_scale,
    "fall_rate": round(float(fell.float().mean()), 3),
    "t90_s_median": round(float(np.median(t90)), 3) if t90 else None,
    "t90_s_max": round(float(np.max(t90)), 3) if t90 else None,
    "missed_90pct": sum(x["t90_s"] is None for x in transitions),
    "swing_peak_height_m_median": round(float(np.median(swing_peaks)), 4)
    if swing_peaks
    else None,
    "swing_peak_height_m_p90": round(float(np.percentile(swing_peaks, 90)), 4)
    if swing_peaks
    else None,
    "landings_per_s_per_env": round(
      landings_moving / max(steps_moving * dt, 1e-9) / args.num_envs, 2
    ),
    "transitions": transitions,
  }
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(summary, indent=1))
  np.savez(
    out.with_suffix(".npz"),
    command=cmd_seq,
    measured_mean=mean,
    measured_smooth=smooth,
    dt=dt,
  )
  if args.video_path and frames:
    import mediapy as media

    media.write_video(args.video_path, frames, fps=int(round(1.0 / (2 * dt))))
  print(json.dumps({k: v for k, v in summary.items() if k != "transitions"}))
  for x in transitions:
    print(x)
  env.close()


if __name__ == "__main__":
  main()
