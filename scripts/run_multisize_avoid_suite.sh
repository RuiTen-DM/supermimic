#!/usr/bin/env bash
# End-to-end multi-size (Small / Medium / Large / XL) benchmark, training, and
# evaluation suite for SuperMimic-Quad-Avoid-Go2 on L40S.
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
mkdir -p "${ARCH_ROOT}" logs

echo "=== [1/4] Benchmarking S / M / L / XL ONNX Export, Parity & Batch=1 Latency ==="
uv run --no-sync src/supermimic/scripts/benchmark_model_sizes.py
rm -rf logs/_onnx_bench_tmp
cp logs/model_size_benchmarks.json "${ARCH_ROOT}/model_size_benchmarks.json"

eval_and_archive() {
  local ckpt_dir="$1"
  local bname
  bname="$(basename "${ckpt_dir}")"
  echo "--- Evaluating ${ckpt_dir} on Pillar Forest (col=0) & Stairs+Pillars (col=2) ---"
  uv run --no-sync src/supermimic/scripts/eval_quad.py SuperMimic-Quad-Avoid-Go2 \
    --checkpoint-dir "${ckpt_dir}" --num-envs 8 --num-steps 360 --cmd-vx 0.85 \
    --terrain-col 0 --terrain-level 3 --video-path "${ckpt_dir}/eval_pillars.mp4"
  cp "${ckpt_dir}/eval_summary.json" "${ckpt_dir}/eval_pillars_summary.json"

  uv run --no-sync src/supermimic/scripts/eval_quad.py SuperMimic-Quad-Avoid-Go2 \
    --checkpoint-dir "${ckpt_dir}" --num-envs 8 --num-steps 360 --cmd-vx 0.85 \
    --terrain-col 2 --terrain-level 3 --video-path "${ckpt_dir}/eval_stairs_pillars.mp4"

  mkdir -p "${ARCH_ROOT}/SuperMimic-Quad-Avoid-Go2/${bname}"
  cp "${ckpt_dir}"/*.mp4 "${ckpt_dir}"/*summary.json "${ARCH_ROOT}/SuperMimic-Quad-Avoid-Go2/${bname}/"
}

echo "=== [2/4] Re-rendering deterministic Pillar & Stairs+Pillar videos for converged Medium (3.5M) ==="
if [ -d "logs/SuperMimic-Quad-Avoid-Go2/2026-12-16_15-08-13" ]; then
  eval_and_archive "logs/SuperMimic-Quad-Avoid-Go2/2026-12-16_15-08-13"
fi

echo "=== [3/4] Training Small (~0.85M Actor) Obstacle-Avoidance + Stairs Policy (2,500 iters) ==="
uv run --no-sync src/supermimic/scripts/train_quad.py SuperMimic-Quad-Avoid-Go2 \
  --num-envs 2048 \
  --runner.model-size small \
  --runner.run-name go2_avoid_small_v2 \
  --runner.logger-backend swanlab \
  --runner.max-iterations 2500 \
  --runner.log-interval 50 \
  --runner.save-interval 1250 \
  --runner.archive-dir "${ARCH_ROOT}"

SMALL_CKPT="$(ls -1dt logs/SuperMimic-Quad-Avoid-Go2/* | head -n 1)"
eval_and_archive "${SMALL_CKPT}"

echo "=== [4/4] Training Large (~12M Actor) Heavy-Perceptive Obstacle-Avoidance + Stairs Policy (3,000 iters) ==="
uv run --no-sync src/supermimic/scripts/train_quad.py SuperMimic-Quad-Avoid-Go2 \
  --num-envs 2048 \
  --runner.model-size large \
  --runner.run-name go2_avoid_large_v2 \
  --runner.logger-backend swanlab \
  --runner.max-iterations 3000 \
  --runner.log-interval 50 \
  --runner.save-interval 1000 \
  --runner.archive-dir "${ARCH_ROOT}"

LARGE_CKPT="$(ls -1dt logs/SuperMimic-Quad-Avoid-Go2/* | head -n 1)"
eval_and_archive "${LARGE_CKPT}"

echo "=== [ALL DONE] Multi-size S / M / L / XL suite complete! ==="
