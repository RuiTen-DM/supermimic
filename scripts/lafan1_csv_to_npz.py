"""Convert LAFAN1 G1 retarget CSVs into mjlab motion ``.npz`` files, without W&B.

mjlab's ``csv_to_npz`` writes ``/tmp/motion.npz`` and uploads it to a W&B registry. This script reuses its
loader (30 FPS CSV -> 50 FPS, slerp for the root, finite-difference velocities) and writes one ``.npz`` per clip
into ``--out-dir``, which ``train.py --motion-file '<out-dir>/*.npz'`` (or a comma list) reads directly.

    .venv/bin/python scripts/lafan1_csv_to_npz.py ~/Code/data/lafan1_g1 ~/Code/data/lafan1_g1_npz [--only dance]

CSV layout (lvhaidong/LAFAN1_Retargeting_Dataset, g1/*.csv): root xyz, root quaternion xyzw, 29 G1 joint angles in
the order below. LAFAN1 is CC BY-NC-ND 4.0 (non-commercial).
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
from mjlab.scripts.csv_to_npz import MotionLoader

G1_JOINTS = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("csv_dir")
  ap.add_argument("out_dir")
  ap.add_argument("--only", default="", help="comma list of name prefixes to keep, e.g. dance,walk")
  ap.add_argument("--input-fps", type=float, default=30.0)
  ap.add_argument("--output-fps", type=float, default=50.0)
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()

  prefixes = [p for p in args.only.split(",") if p]
  files = sorted(glob.glob(os.path.join(os.path.expanduser(args.csv_dir), "*.csv")))
  if prefixes:
    files = [f for f in files if any(os.path.basename(f).startswith(p) for p in prefixes)]
  if not files:
    raise SystemExit(f"no CSV files in {args.csv_dir} (filter {prefixes})")
  out_dir = os.path.expanduser(args.out_dir)
  os.makedirs(out_dir, exist_ok=True)

  total_s = 0.0
  for path in files:
    m = MotionLoader(
      motion_file=path,
      joint_names=G1_JOINTS,
      input_fps=args.input_fps,
      output_fps=args.output_fps,
      device=args.device,
    )
    name = os.path.splitext(os.path.basename(path))[0]
    np.savez(
      os.path.join(out_dir, f"{name}.npz"),
      fps=[args.output_fps],
      joint_names=m.joint_names,
      joint_pos=m.motion_dof_poss.cpu().numpy(),
      joint_vel=m.motion_dof_vels.cpu().numpy(),
      root_pos_w=m.motion_base_poss.cpu().numpy(),
      root_quat_w=m.motion_base_rots.cpu().numpy(),
      root_lin_vel_w=m.motion_base_lin_vels.cpu().numpy(),
      root_ang_vel_w=m.motion_base_ang_vels.cpu().numpy(),
    )
    total_s += m.output_frames / args.output_fps
  print(f"{len(files)} clips, {total_s / 60:.1f} min of motion -> {out_dir}")


if __name__ == "__main__":
  main()
