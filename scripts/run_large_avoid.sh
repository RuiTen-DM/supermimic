#!/usr/bin/env bash
# Train and evaluate Large (~10.7M Deployed Actor / 13.5M World Model) Go2 avoidance policy on L40S.
set -euo pipefail

export PATH="/root/.local/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONUNBUFFERED=1
export UV_CACHE_DIR="/root/gpufree-data/.cache/uv"
export UV_LINK_MODE=copy
export WANDB_MODE=disabled
export MUJOCO_GL=egl
export SWANLAB_LOG_DIR="/root/gpufree-data/swanlog"

cd /root/gpufree-data/ws/supermimic
ARCH_ROOT="/root/gpufree-share/supermimic_quad/checkpoints"

# Remove any partial aborted dir without actor.pt before training
for d in logs/SuperMimic-Quad-Avoid-Go2/*; do
  if [ -d "$d" ] && [ ! -f "$d/actor.pt" ]; then
    rm -rf "$d"
  fi
done

uv run --no-sync src/supermimic/scripts/train_quad.py SuperMimic-Quad-Avoid-Go2 \
  --num-envs 2048 \
  --runner.model-size large \
  --runner.run-name go2_avoid_large_v2 \
  --runner.logger-backend swanlab \
  --runner.max-iterations 2500 \
  --runner.log-interval 50 \
  --runner.save-interval 1250 \
  --runner.archive-dir "${ARCH_ROOT}"

LARGE_CKPT="$(ls -1dt logs/SuperMimic-Quad-Avoid-Go2/* | head -n 1)"
BNAME="$(basename "${LARGE_CKPT}")"

uv run --no-sync src/supermimic/scripts/eval_quad.py SuperMimic-Quad-Avoid-Go2 \
  --checkpoint-dir "${LARGE_CKPT}" --num-envs 8 --num-steps 360 --cmd-vx 0.85 \
  --terrain-col 0 --terrain-level 3 --video-path "${LARGE_CKPT}/eval_pillars.mp4"
cp "${LARGE_CKPT}/eval_summary.json" "${LARGE_CKPT}/eval_pillars_summary.json"

uv run --no-sync src/supermimic/scripts/eval_quad.py SuperMimic-Quad-Avoid-Go2 \
  --checkpoint-dir "${LARGE_CKPT}" --num-envs 8 --num-steps 360 --cmd-vx 0.85 \
  --terrain-col 2 --terrain-level 3 --video-path "${LARGE_CKPT}/eval_stairs_pillars.mp4"

mkdir -p "${ARCH_ROOT}/SuperMimic-Quad-Avoid-Go2/${BNAME}"
cp "${LARGE_CKPT}"/*.mp4 "${LARGE_CKPT}"/*summary.json "${ARCH_ROOT}/SuperMimic-Quad-Avoid-Go2/${BNAME}/"
echo "=== [LARGE COMPLETE] -> ${LARGE_CKPT} ==="
