#!/usr/bin/env bash
# Held-out check of a picked SuperMimic-Quad-Stairs-Go2 camera checkpoint on eval seeds 3-5, which no
# checkpoint is picked on (AGENTS.md §4 "Train the Recommended Robust Camera Stair Policy"):
#   suite          <run>/heldout/eval_suite_seed<s>.json
#   15 s pit test  <run>/heldout/pit15s_seed<s>.json
#   camera off     <run>/heldout/robust/camoff_seed<s>.json   (pit + steep, levels 2-3)
#   map 8 cm low   <run>/heldout/robust/zdn8_seed<s>.json
# Existing result files are kept, so a re-run only fills gaps. Summarise with
#   python3 scripts/screen_seeds.py --heldout <run>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL=egl WANDB_MODE=disabled PYTHONUNBUFFERED=1 MJLAB_WARP_QUIET=1
PY=.venv/bin/python
d=${1:?usage: heldout_eval.sh <run dir>}
# The task is the run dir's parent (logs/<task>/<timestamp>), e.g. SuperMimic-Quad-Stairs-B2.
TASK=$(basename "$(dirname "$(cd "$d" && pwd)")")
case "$TASK" in SuperMimic-Quad-*) ;; *) TASK=SuperMimic-Quad-Stairs-Go2 ;; esac
out=$d/heldout
mkdir -p "$out/robust"

ev() {  # $1 summary path, rest: eval_quad.py args
  local summ=$1; shift
  [ -f "$summ" ] && return 0
  env -u PYTHONPATH $PY src/supermimic/scripts/eval_quad.py $TASK --checkpoint-dir "$d" \
    --verify-onnx False --record-video False --summary-path "$summ" "$@" > "${summ%.json}.log" 2>&1
}

for s in 3 4 5; do
  ev "$out/eval_suite_seed$s.json" --seed $s
  ev "$out/pit15s_seed$s.json" --seed $s --terrain-cols 2, --terrain-levels 2,3 --num-steps 750
  ev "$out/robust/camoff_seed$s.json" --seed $s --terrain-cols 2,3 --terrain-levels 2,3 --camera-off True
  ev "$out/robust/zdn8_seed$s.json" --seed $s --terrain-cols 2,3 --terrain-levels 2,3 --cam-fault -0.08,0,0,0
done
