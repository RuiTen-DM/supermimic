#!/usr/bin/env bash
# Round 3 (2026-12-17): longer blind medium stair-gait training on SuperMimic-Quad-Stairs-Go2.
# Runs {no terrain head, terrain head @ 0.03} x training seeds {1, 2}, 12000 iters each, on one
# L40S. A medium run with 2048 envs needs ~15 GB, so at most MAX_PARALLEL (default 3) train at
# once; the rest queue. ONLY=<run name> restricts the script to one run. Afterwards every run gets
# the seeded eval suite (seeds 0, 1, 2).
set -euo pipefail

cd /root/gpufree-data/ws/supermimic
export PATH="/root/.local/bin:${PATH}"
export PYTHONPATH="/root/gpufree-data/ws/supermimic/src:${PYTHONPATH:-}"
export WANDB_MODE=disabled MUJOCO_GL=egl PYTHONUNBUFFERED=1 MJLAB_WARP_QUIET=1
export SWANLAB_LOG_DIR=/root/gpufree-data/swanlog
ARCH=/root/gpufree-share/supermimic_quad/checkpoints
TASK=SuperMimic-Quad-Stairs-Go2
LOGS=/root/gpufree-data/round3_logs
ITERS="${ITERS:-12000}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
ONLY="${ONLY:-}"
mkdir -p "${LOGS}" "${SWANLAB_LOG_DIR}" "${ARCH}"

# name:terrain_pred_weight:training_seed
RUNS=(
  "go2_stairs_blind_m_notp_s1:0.0:1"
  "go2_stairs_blind_m_notp_s2:0.0:2"
  "go2_stairs_blind_m_tp003_s1:0.03:1"
  "go2_stairs_blind_m_tp003_s2:0.03:2"
)

train() {  # $1 run name, $2 terrain_pred_weight, $3 training seed
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/supermimic/scripts/train_quad.py "${TASK}" \
    --env.seed "$3" \
    --num-envs 2048 \
    --runner.model-size medium \
    --runner.actor-perception none \
    --runner.policy.terrain-pred-weight "$2" \
    --runner.run-name "$1" \
    --runner.logger-backend swanlab \
    --runner.max-iterations "${ITERS}" \
    --runner.log-interval 50 \
    --runner.save-interval 1000 \
    --runner.archive-dir "${ARCH}" > "${LOGS}/$1.train.log" 2>&1
}

evaluate() {  # $1 checkpoint dir
  for seed in 0 1 2; do
    case "${seed}" in
      0) video_args=(--video-env 40 --video-path "$1/video_pit_ascent_L3_h0.mp4") ;;  # pit L3
      1) video_args=(--video-env 32 --video-path "$1/video_pit_ascent_L2_h0.mp4") ;;  # pit L2
      *) video_args=(--record-video False) ;;
    esac
    .venv/bin/python src/supermimic/scripts/eval_quad.py "${TASK}" \
      --checkpoint-dir "$1" --seed "${seed}" \
      --summary-path "$1/eval_suite_seed${seed}.json" "${video_args[@]}" \
      > "$1/eval_suite_seed${seed}.log" 2>&1
  done
  cp "$1"/eval_suite_seed* "$1"/*.mp4 "${ARCH}/${TASK}/$(basename "$1")/" 2>/dev/null || true
}

if [ -n "${ONLY}" ]; then
  selected=()
  for spec in "${RUNS[@]}"; do
    if [ "${spec%%:*}" = "${ONLY}" ]; then selected+=("${spec}"); fi
  done
  RUNS=("${selected[@]}")
fi

echo "[$(date -Is)] training ${#RUNS[@]} runs x ${ITERS} iters (max ${MAX_PARALLEL} at once)"
for spec in "${RUNS[@]}"; do
  IFS=: read -r name weight seed <<< "${spec}"
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ]; do sleep 30; done
  echo "[$(date -Is)] start ${name}"
  train "${name}" "${weight}" "${seed}" &
  sleep 90  # stagger startup (torch.compile / CUDA graph capture)
done
wait

for spec in "${RUNS[@]}"; do
  IFS=: read -r name _ _ <<< "${spec}"
  ts="$(grep -oE "logs/${TASK}/[0-9_-]+" "${LOGS}/${name}.train.log" | head -1 | xargs -r basename || true)"
  dir="logs/${TASK}/${ts}"
  if [ -z "${ts}" ] || [ ! -f "${dir}/actor.pt" ]; then
    echo "[$(date -Is)] ${name}: no actor.pt in ${dir}, skipping eval"
    continue
  fi
  echo "[$(date -Is)] evaluating ${name} -> ${dir}"
  evaluate "${dir}"
done
echo "[$(date -Is)] round 3 done"
