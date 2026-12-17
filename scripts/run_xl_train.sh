#!/usr/bin/env bash
# Full 4000-iteration training of SuperMimic-Quad-Avoid-Go2 XL (24.64M deployed Actor)
# on NVIDIA L40S (46 GB VRAM), offline SwanLab + persistent JuiceFS checkpoint archiving.
set -euo pipefail

cd /root/gpufree-data/ws/supermimic
export PATH="/root/.local/bin:/root/.cargo/bin:/root/gpufree-data/ws/supermimic/.venv/bin:${PATH}"
export PYTHONPATH="/root/gpufree-data/ws/supermimic/src:${PYTHONPATH:-}"
export WANDB_MODE=disabled
export MUJOCO_GL=egl
export SWANLAB_LOG_DIR=/root/gpufree-data/swanlog
mkdir -p "${SWANLAB_LOG_DIR}" /root/gpufree-share/supermimic_quad/checkpoints

echo "[INFO] Starting SuperMimic-Quad-Avoid-Go2 XL (24.64M) training at $(date -Is) ..."
CUDA_VISIBLE_DEVICES=0 /root/gpufree-data/ws/supermimic/.venv/bin/python \
  src/supermimic/scripts/train_quad.py \
  SuperMimic-Quad-Avoid-Go2 \
  --num-envs 2048 \
  --runner.model-size xl \
  --runner.run-name go2_avoid_xl_v2 \
  --runner.logger-backend swanlab \
  --runner.max-iterations 4000 \
  --runner.archive-dir /root/gpufree-share/supermimic_quad/checkpoints

echo "[DONE] XL training completed at $(date -Is)"
