#!/usr/bin/env bash
# Job queue for SuperMimic-Quad-Stairs-Go2 training campaigns on one GPU server.
#
# Reads ${CAMPAIGN}/queue.txt, one job per line: `name|min_free_gb|train_quad.py args` (lines
# starting with # are skipped; lines may be appended while the queue runs). Starts a job when
# fewer than MAX_PARALLEL jobs run and the GPU has at least min_free_gb free. Each job:
#   1. trains (log: ${CAMPAIGN}/logs/<name>.train.log), retrying up to twice after a CUDA OOM;
#   2. runs the seeded eval suite (seeds 0-2; seed 0 films pit L3 heading 0 = env 40);
#   3. runs a 15 s pit-ascent test (pit L2/L3, seeds 0-2; seed 0 films L3 heading 0 = env 8);
#   4. probes the curriculum (P(promote | level) on pit and steep columns).
# State markers: ${CAMPAIGN}/state/<name>.{started,done,failed}; <name>.dir holds the run dir.
# Stop the queue with `touch ${CAMPAIGN}/STOP` (running jobs finish).
set -uo pipefail

CAMPAIGN="${CAMPAIGN:-/root/gpufree-data/campaign}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
STAGGER_S="${STAGGER_S:-150}"
TASK=SuperMimic-Quad-Stairs-Go2
ARCH=/root/gpufree-share/supermimic_quad/checkpoints

cd /root/gpufree-data/ws/supermimic
export PATH="/root/.local/bin:${PATH}"
export PYTHONPATH="/root/gpufree-data/ws/supermimic/src:${PYTHONPATH:-}"
export WANDB_MODE=disabled MUJOCO_GL=egl PYTHONUNBUFFERED=1 MJLAB_WARP_QUIET=1
export SWANLAB_LOG_DIR=/root/gpufree-data/swanlog
mkdir -p "${CAMPAIGN}/logs" "${CAMPAIGN}/state" "${SWANLAB_LOG_DIR}" "${ARCH}"
PY=.venv/bin/python

log() { echo "[$(date -Is)] $*" >> "${CAMPAIGN}/queue.log"; }

free_gb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'
}

run_job() {  # $1 name, $2.. train args
  local name="$1"; shift
  local tlog="${CAMPAIGN}/logs/${name}.train.log"
  local attempt dir ts
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 ${PY} src/supermimic/scripts/train_quad.py "${TASK}" \
      --runner.run-name "${name}" --runner.logger-backend swanlab \
      --runner.log-interval 50 --runner.save-interval 1000 \
      --runner.archive-dir "${ARCH}" "$@" > "${tlog}" 2>&1
    local rc=$?
    # The run dir is printed on the "Starting QuadSuperMimic loop ... -> logs/<task>/<ts>" line; earlier
    # lines can name other run dirs (e.g. "Warm-started ... from logs/<task>/<other ts>/actor.pt").
    ts="$(grep -E "Starting QuadSuperMimic loop" "${tlog}" | grep -oE "logs/${TASK}/[0-9_-]+" | tail -1 | xargs -r basename || true)"
    dir="logs/${TASK}/${ts}"
    if [ "${rc}" = 0 ] && [ -n "${ts}" ] && [ -f "${dir}/actor.pt" ]; then break; fi
    if grep -qiE "out of memory" "${tlog}" && [ "${attempt}" -lt 3 ]; then
      log "${name}: CUDA OOM (attempt ${attempt}), retrying in 300 s"
      mv "${tlog}" "${tlog%.log}.oom${attempt}.log"
      sleep 300
      continue
    fi
    log "${name}: training failed (see ${tlog})"
    touch "${CAMPAIGN}/state/${name}.failed"
    return 1
  done
  echo "${dir}" > "${CAMPAIGN}/state/${name}.dir"
  log "${name}: trained -> ${dir}; evaluating"

  local seed vargs
  for seed in 0 1 2; do
    if [ "${seed}" = 0 ]; then
      vargs=(--video-env 40 --video-path "${dir}/video_pit_ascent_L3_h0.mp4")
    else
      vargs=(--record-video False)
    fi
    ${PY} src/supermimic/scripts/eval_quad.py "${TASK}" --checkpoint-dir "${dir}" --seed "${seed}" \
      --summary-path "${dir}/eval_suite_seed${seed}.json" "${vargs[@]}" \
      > "${dir}/eval_suite_seed${seed}.log" 2>&1
  done
  for seed in 0 1 2; do
    if [ "${seed}" = 0 ]; then
      vargs=(--video-env 8 --video-path "${dir}/video_pit_L3_h0_15s.mp4")
    else
      vargs=(--record-video False)
    fi
    ${PY} src/supermimic/scripts/eval_quad.py "${TASK}" --checkpoint-dir "${dir}" --seed "${seed}" \
      --terrain-cols 2, --terrain-levels 2,3 --num-steps 750 --verify-onnx False \
      --summary-path "${dir}/pit15s_seed${seed}.json" "${vargs[@]}" \
      > "${dir}/pit15s_seed${seed}.log" 2>&1
  done
  ${PY} src/supermimic/scripts/probe_curriculum.py "${TASK}" --checkpoint-dir "${dir}" \
    --terrain-cols 2,3 --num-envs 1024 --num-steps 3000 --out "${dir}/probe_curriculum" \
    > "${dir}/probe_curriculum.log" 2>&1
  mkdir -p "${ARCH}/${TASK}/$(basename "${dir}")"
  cp "${dir}"/eval_suite_seed* "${dir}"/pit15s_seed* "${dir}"/probe_curriculum* "${dir}"/*.mp4 \
    "${ARCH}/${TASK}/$(basename "${dir}")/" 2>/dev/null || true
  touch "${CAMPAIGN}/state/${name}.done"
  log "${name}: done"
}

log "queue started (max ${MAX_PARALLEL} jobs)"
while [ ! -f "${CAMPAIGN}/STOP" ]; do
  started_one=0
  while IFS= read -r line || [ -n "${line}" ]; do
    [ -z "${line}" ] && continue
    case "${line}" in \#*) continue ;; esac
    IFS='|' read -r name need_gb args <<< "${line}"
    name="$(echo "${name}" | xargs)"
    [ -e "${CAMPAIGN}/state/${name}.started" ] && continue
    [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ] && break
    fgb="$(free_gb)"
    if [ "${fgb}" -lt "${need_gb}" ]; then
      break  # keep queue order: wait until the head job fits
    fi
    touch "${CAMPAIGN}/state/${name}.started"
    log "start ${name} (free ${fgb} GB, needs ${need_gb}): ${args}"
    # shellcheck disable=SC2086
    run_job "${name}" ${args} < /dev/null &
    started_one=1
    break
  done < "${CAMPAIGN}/queue.txt"
  if [ "${started_one}" = 1 ]; then sleep "${STAGGER_S}"; else sleep 30; fi
done
log "STOP found; waiting for running jobs"
wait
log "queue stopped"
