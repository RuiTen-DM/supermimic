#!/usr/bin/env bash
# Restart only the campaign queue main loop; running job subshells keep going with their old job
# code. The loop PID comes from campaign/loop.pid (written by campaign_queue.sh); without it, the
# loop is the campaign_queue.sh whose parent is PID 1 and which has campaign_queue.sh children or none
# -- decided for all processes before anything is killed, because killing the loop re-parents its
# job subshells to PID 1. Usage: restart_loop.sh "<log message>"
set -uo pipefail
C=/root/gpufree-data/campaign
targets=()
if [ -f ${C}/loop.pid ] && kill -0 "$(cat ${C}/loop.pid)" 2>/dev/null; then
  targets=("$(cat ${C}/loop.pid)")
else
  for pid in $(pgrep -f "bash ${C}/campaign_queue.sh"); do
    [ "$(ps -o ppid= -p "$pid" | tr -d ' ')" = 1 ] || continue
    # a job subshell runs train_quad / eval_quad / heldout_eval as children; the loop only spawns job subshells
    if pgrep -P "$pid" -f "train_quad|eval_quad|heldout_eval|screen_seeds|probe_curriculum" >/dev/null; then continue; fi
    targets+=("$pid")
  done
fi
if [ "${#targets[@]}" -gt 1 ]; then echo "refusing: several loop candidates ${targets[*]}"; exit 1; fi
for pid in "${targets[@]}"; do echo "killing main loop $pid"; kill "$pid"; done
sleep 2
echo "[$(date -Is)] manual: queue main loop restarted: ${1:-}" >> ${C}/queue.log
cd /root/gpufree-data/ws/supermimic
(ROBUST_CONDS="${ROBUST_CONDS:-nominal camoff zup8 zdn8 noise8 xfwd6 lag2 lag4 kp08 kp12}" RUN_PROBE=0 HELDOUT_IF_PASS=1 \
  nohup bash ${C}/campaign_queue.sh >> ${C}/runner.out 2>&1 < /dev/null &)
sleep 5
ps -eo pid,ppid,cmd | grep -E "campaign_queue|train_quad" | grep -v grep | cut -c1-120
tail -2 ${C}/queue.log | cut -c1-200
