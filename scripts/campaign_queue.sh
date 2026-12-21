#!/usr/bin/env bash
# Job queue for SuperMimic-Quad-Stairs-Go2 training campaigns on one GPU server.
#
# Reads ${CAMPAIGN}/queue.txt, one job per line: `name|min_free_gb|train_quad.py args` (lines
# starting with # are skipped; the args may start with a task id such as SuperMimic-Quad-Stairs-B2 or
# SuperMimic-Quad-Avoid-Go2, default ${TASK}; lines
# starting with # are skipped; lines may be appended while the queue runs). Starts a job when
# fewer than MAX_PARALLEL jobs run and the GPU has at least min_free_gb free. Each job:
#   1. trains (log: ${CAMPAIGN}/logs/<name>.train.log), retrying up to twice after a CUDA OOM;
#   2. runs the seeded eval suite (seeds 0-2; seed 0 films pit L3 heading 0 = env 40);
#   3. runs a 15 s pit-ascent test (pit L2/L3, seeds 0-2; seed 0 films L3 heading 0 = env 8);
#   4. if ROBUST_CONDS is set (e.g. "nominal camoff zup8 zdn8 noise8 xfwd6"), runs the camera robustness
#      eval of scripts/eval_camera_robustness.sh for those map conditions into <run dir>/robust/;
#   5. if robustness results exist, screens the run against the Round 6 seed targets (scripts/screen_seeds.py,
#      <run dir>/screen.txt) and, with HELDOUT_IF_PASS=1, runs the held-out eval (seeds 3-5) of a run that
#      passes (scripts/heldout_eval.sh, <run dir>/heldout/);
#   6. probes the curriculum (P(promote | level) on pit and steep columns) unless RUN_PROBE=0.
# State markers: ${CAMPAIGN}/state/<name>.{started,done,failed}; <name>.dir holds the run dir.
# Stop the queue with `touch ${CAMPAIGN}/STOP` (running jobs finish).
set -uo pipefail

CAMPAIGN="${CAMPAIGN:-/root/gpufree-data/campaign}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
STAGGER_S="${STAGGER_S:-150}"
ROBUST_CONDS="${ROBUST_CONDS:-}"
RUN_PROBE="${RUN_PROBE:-1}"
HELDOUT_IF_PASS="${HELDOUT_IF_PASS:-0}"
TASK=SuperMimic-Quad-Stairs-Go2  # default task of a job whose args do not start with a task id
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

robust_args() {  # map condition -> eval_quad.py args (same conditions as scripts/eval_camera_robustness.sh)
  case "$1" in
    nominal) ;;
    camoff) echo "--camera-off True" ;;
    zup8) echo "--cam-fault 0.08,0,0,0" ;;
    zdn8) echo "--cam-fault -0.08,0,0,0" ;;
    noise8) echo "--cam-fault 0,0,0,0.08" ;;
    xfwd6) echo "--cam-fault 0,0.06,0,0" ;;
    lag2) echo "--actuator-delay-lag 2" ;;
    lag4) echo "--actuator-delay-lag 4" ;;
    kp08) echo "--pd-gain-scale 0.8" ;;
    kp12) echo "--pd-gain-scale 1.2" ;;
    *) return 1 ;;
  esac
}

run_eval() {  # $1 log file, rest: eval_quad.py args; waits for 1 GB of free GPU memory, retries 3 times after an out-of-memory
  local elog="$1"; shift
  local attempt waited
  for attempt in 1 2 3 4; do
    # A training job can hold nearly all GPU memory (Avoid ~45 GB); wait up to 20 min for 1 GB.
    waited=0
    while [ "$(free_gb)" -lt 1 ] && [ "${waited}" -lt 1200 ]; do sleep 30; waited=$((waited + 30)); done
    ${PY} src/supermimic/scripts/eval_quad.py "$@" > "${elog}" 2>&1 && return 0
    grep -qiE "out of memory" "${elog}" || return 1
    if [ "${attempt}" -lt 4 ]; then
      log "eval OOM (attempt ${attempt}): ${elog}; retrying in 120 s"
      sleep 120
    fi
  done
  return 1
}

run_job() {  # $1 name, $2.. train args (optionally starting with a task id)
  local name="$1"; shift
  local task="${TASK}"
  case "${1:-}" in SuperMimic-Quad-*) task="$1"; shift ;; esac
  # Eval columns: Stairs pit = col 2, steep descent = col 3; Avoid pillars = col 0, pit = col 3.
  local pit_col=2 robust_cols=2,3 suite_video_env=40
  case "${task}" in *Avoid*) pit_col=3; robust_cols=0,3; suite_video_env=56 ;; esac
  local tlog="${CAMPAIGN}/logs/${name}.train.log"
  local attempt dir ts
  for attempt in 1 2 3; do
    CUDA_VISIBLE_DEVICES=0 ${PY} src/supermimic/scripts/train_quad.py "${task}" \
      --runner.run-name "${name}" --runner.logger-backend swanlab \
      --runner.log-interval 50 --runner.save-interval 1000 \
      --runner.archive-dir "${ARCH}" "$@" > "${tlog}" 2>&1
    local rc=$?
    # The run dir is printed on the "Starting QuadSuperMimic loop ... -> logs/<task>/<ts>" line; earlier
    # lines can name other run dirs (e.g. "Warm-started ... from logs/<task>/<other ts>/actor.pt").
    ts="$(grep -E "Starting QuadSuperMimic loop" "${tlog}" | grep -oE "logs/${task}/[0-9_-]+" | tail -1 | xargs -r basename || true)"
    dir="logs/${task}/${ts}"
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
      vargs=(--video-env "${suite_video_env}" --video-path "${dir}/video_pit_ascent_L3_h0.mp4")
    else
      vargs=(--record-video False)
    fi
    run_eval "${dir}/eval_suite_seed${seed}.log" "${task}" --checkpoint-dir "${dir}" --seed "${seed}" \
      --summary-path "${dir}/eval_suite_seed${seed}.json" "${vargs[@]}"
  done
  for seed in 0 1 2; do
    if [ "${seed}" = 0 ]; then
      vargs=(--video-env 8 --video-path "${dir}/video_pit_L3_h0_15s.mp4")
    else
      vargs=(--record-video False)
    fi
    run_eval "${dir}/pit15s_seed${seed}.log" "${task}" --checkpoint-dir "${dir}" --seed "${seed}" \
      --terrain-cols "${pit_col}," --terrain-levels 2,3 --num-steps 750 --verify-onnx False \
      --summary-path "${dir}/pit15s_seed${seed}.json" "${vargs[@]}"
  done
  local cond cargs
  for cond in ${ROBUST_CONDS}; do
    cargs="$(robust_args "${cond}")" || { log "${name}: unknown robustness condition ${cond}"; continue; }
    mkdir -p "${dir}/robust"
    for seed in 0 1 2; do
      # shellcheck disable=SC2086
      run_eval "${dir}/robust/${cond}_seed${seed}.log" "${task}" --checkpoint-dir "${dir}" --seed "${seed}" \
        --terrain-cols "${robust_cols}" --terrain-levels 2,3 --record-video False --verify-onnx False ${cargs} \
        --summary-path "${dir}/robust/${cond}_seed${seed}.json"
    done
  done
  if [ -d "${dir}/robust" ] && [[ "${task}" == *Stairs* ]]; then
    local verdict
    ${PY} scripts/screen_seeds.py "${dir}" > "${dir}/screen.txt" 2>&1
    verdict="$(tail -1 "${dir}/screen.txt" | awk '{print $NF}')"
    log "${name}: screen ${verdict}"
    if [ "${HELDOUT_IF_PASS}" = 1 ] && [ "${verdict}" = PASS ]; then
      log "${name}: held-out eval (seeds 3-5)"
      bash scripts/heldout_eval.sh "${dir}"
      ${PY} scripts/screen_seeds.py --heldout "${dir}" > "${dir}/heldout/screen.txt" 2>&1
      log "${name}: held-out screen $(tail -1 "${dir}/heldout/screen.txt" | awk '{print $NF}')"
    fi
  fi
  if [ "${RUN_PROBE}" = 1 ]; then
    ${PY} src/supermimic/scripts/probe_curriculum.py "${task}" --checkpoint-dir "${dir}" \
      --terrain-cols 2,3 --num-envs 1024 --num-steps 3000 --out "${dir}/probe_curriculum" \
      > "${dir}/probe_curriculum.log" 2>&1
  fi
  mkdir -p "${ARCH}/${task}/$(basename "${dir}")"
  cp "${dir}"/eval_suite_seed* "${dir}"/pit15s_seed* "${dir}"/probe_curriculum* "${dir}"/*.mp4 \
    "${ARCH}/${task}/$(basename "${dir}")/" 2>/dev/null || true
  local sub
  for sub in robust heldout screen.txt; do
    [ -e "${dir}/${sub}" ] && cp -r "${dir}/${sub}" "${ARCH}/${task}/$(basename "${dir}")/"
  done
  touch "${CAMPAIGN}/state/${name}.done"
  log "${name}: done"
}

echo $$ > "${CAMPAIGN}/loop.pid"  # campaign/restart_loop.sh restarts only this process
log "queue started (max ${MAX_PARALLEL} jobs; robustness conditions: ${ROBUST_CONDS:-none}; held-out if pass: ${HELDOUT_IF_PASS}; probe: ${RUN_PROBE})"
while [ ! -f "${CAMPAIGN}/STOP" ]; do
  started_one=0
  while IFS= read -r line || [ -n "${line}" ]; do
    [ -z "${line}" ] && continue
    case "${line}" in \#*) continue ;; esac
    IFS='|' read -r name need_gb args <<< "${line}"
    name="$(echo "${name}" | xargs)"
    [ -e "${CAMPAIGN}/state/${name}.started" ] && continue
    [ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ] && break
    # A job that needs nearly the whole GPU (Avoid, ~45 GB) also waits until no eval is running:
    # evals start right after the previous training ends, so free memory alone races with them.
    if [ "${need_gb}" -ge 40 ] && pgrep -f "eval_quad.py|heldout_eval.sh" >/dev/null; then
      break
    fi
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
