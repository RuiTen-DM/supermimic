#!/usr/bin/env bash
# Watch the training server's campaign queue from a workstation and print one line per event:
# job started / trained / done (with its seed-screening row) / held-out result / failure / OOM,
# a training log that stopped moving (STALL), and the queue running empty (IDLE).
# Each run starts with one STATUS line (running jobs, training progress, GPU, jobs left).
# State (queue.log offset, alerts already sent) is kept in ${WATCH_STATE}, so a restart does not repeat
# events. Server-side logic: scripts/campaign_status.py.
#
#   bash scripts/watch_campaign.sh                       # until Ctrl-C
#   WATCH_MAX_S=1560 bash scripts/watch_campaign.sh      # exit after 26-28 min (inside a 30 min monitor)
set -uo pipefail
SERVER="${SERVER:-root@120.209.70.195}"
SERVER_PORT="${SERVER_PORT:-30431}"
SERVER_WS="${SERVER_WS:-/root/gpufree-data/ws/supermimic}"
STATE="${WATCH_STATE:-${HOME}/.cache/supermimic_watch}"
INTERVAL="${WATCH_INTERVAL_S:-120}"
MAX_S="${WATCH_MAX_S:-0}"
mkdir -p "${STATE}"
exec 9>"${STATE}/lock"
if ! flock -n 9; then echo "[watch] another watch_campaign.sh is running (${STATE}/lock)"; exit 1; fi

offset="$(cat "${STATE}/offset" 2>/dev/null || echo -1)"
t0=${SECONDS}; fails=0; snap=1
while :; do
  args="--offset ${offset}"; [ "${snap}" = 1 ] && args="${args} --snapshot"
  if out="$(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "${SERVER_PORT}" "${SERVER}" \
      "cd ${SERVER_WS} && python3 scripts/campaign_status.py ${args}" 2>&1)"; then
    fails=0; snap=0; idle=0
    while IFS= read -r l; do
      case "${l}" in
        OFFSET\ *) offset="${l#OFFSET }"; echo "${offset}" > "${STATE}/offset" ;;
        STALL\ *)
          key="${STATE}/stall_$(echo "${l}" | awk '{print $2}' | tr -d ':')"
          [ -e "${key}" ] || { echo "[watch] ${l}"; touch "${key}"; } ;;
        IDLE*)
          idle=1
          [ -e "${STATE}/idle" ] || { echo "[watch] ${l}"; touch "${STATE}/idle"; } ;;
        *) echo "${l}" ;;
      esac
    done <<< "${out}"
    [ "${idle}" = 0 ] && rm -f "${STATE}/idle"
  else
    fails=$((fails + 1))
    [ "${fails}" = 3 ] && echo "[watch] server unreachable 3 times in a row: $(echo "${out}" | tail -1 | cut -c1-200)"
  fi
  if [ "${MAX_S}" -gt 0 ] && [ $((SECONDS - t0)) -ge "${MAX_S}" ]; then exit 0; fi
  sleep "${INTERVAL}"
done
