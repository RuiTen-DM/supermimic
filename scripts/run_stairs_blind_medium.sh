#!/usr/bin/env bash
# Round 2 (2026-12-17): blind medium stair gait on SuperMimic-Quad-Stairs-Go2 on one L40S.
#   main:     blind actor + terrain-prediction head (policy.terrain_pred_weight=0.1)
#   ablation: blind actor without the head (terrain_pred_weight=0), trained concurrently
# Both are then evaluated with the seeded suite (seeds 0,1,2), alongside the v1 perceptive
# Stairs checkpoint 2026-12-16_11-31-27 as a reference.
set -euo pipefail

cd /root/gpufree-data/ws/supermimic
export PATH="/root/.local/bin:${PATH}"
export PYTHONPATH="/root/gpufree-data/ws/supermimic/src:${PYTHONPATH:-}"
export WANDB_MODE=disabled MUJOCO_GL=egl PYTHONUNBUFFERED=1 MJLAB_WARP_QUIET=1
export SWANLAB_LOG_DIR=/root/gpufree-data/swanlog
ARCH=/root/gpufree-share/supermimic_quad/checkpoints
TASK=SuperMimic-Quad-Stairs-Go2
LOGS=/root/gpufree-data/round2_logs
mkdir -p "${LOGS}" "${SWANLAB_LOG_DIR}" "${ARCH}"

train() {  # $1 run name, $2 terrain_pred_weight
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/supermimic/scripts/train_quad.py "${TASK}" \
    --num-envs 2048 \
    --runner.model-size medium \
    --runner.actor-perception none \
    --runner.policy.terrain-pred-weight "$2" \
    --runner.run-name "$1" \
    --runner.logger-backend swanlab \
    --runner.max-iterations 4000 \
    --runner.log-interval 20 \
    --runner.archive-dir "${ARCH}" > "${LOGS}/$1.train.log" 2>&1
}

evaluate() {  # $1 checkpoint dir
  for seed in 0 1 2; do
    video_args=(--record-video False)
    # Seed 0 films the pit ascent at the hardest level, heading 0 (env 40 of 6x2x8 cases).
    [ "${seed}" = 0 ] && video_args=(--video-env 40 --video-path "$1/eval_pit_ascent_L3.mp4")
    .venv/bin/python src/supermimic/scripts/eval_quad.py "${TASK}" \
      --checkpoint-dir "$1" --seed "${seed}" \
      --summary-path "$1/eval_suite_seed${seed}.json" "${video_args[@]}" \
      > "$1/eval_suite_seed${seed}.log" 2>&1
  done
  cp "$1"/eval_suite_seed* "$1"/*.mp4 "${ARCH}/${TASK}/$(basename "$1")/" 2>/dev/null || true
}

echo "[$(date -Is)] training main + ablation"
train go2_stairs_blind_medium_tp 0.1 &
sleep 90  # stagger startup (torch.compile / CUDA graph capture)
train go2_stairs_blind_medium_notp 0.0 &
wait

for name in go2_stairs_blind_medium_tp go2_stairs_blind_medium_notp; do
  dir="logs/${TASK}/$(grep -oE "logs/${TASK}/[0-9_-]+" "${LOGS}/${name}.train.log" | head -1 | xargs basename)"
  echo "[$(date -Is)] evaluating ${name} -> ${dir}"
  evaluate "${dir}"
done
echo "[$(date -Is)] evaluating v1 perceptive reference"
evaluate "logs/${TASK}/2026-12-16_11-31-27"
echo "[$(date -Is)] round 2 done"
