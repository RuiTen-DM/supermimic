#!/usr/bin/env bash
# Robustness eval of a camera checkpoint on pit + steep (cols 2,3), levels 2,3, seeds 0-2:
# nominal, camera off, map +8 cm, map -8 cm, noisy map (8 cm + outliers), map shifted 6 cm forward,
# and dynamics mismatches: motor command delay 10 / 20 ms (lag2 / lag4) and Kp, Kd x0.8 / x1.2.
# CONDS selects conditions (default: the six map conditions), OUT the output subdir (default robust).
# The summary prints success % (falls %) per cell and the mean camera gate of gated actors.
#   CONDS="nominal lag2 lag4 kp08 kp12" OUT=robust2 bash scripts/eval_camera_robustness.sh <run dir>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MUJOCO_GL=egl WANDB_MODE=disabled
d=$1; out=$d/${OUT:-robust}; mkdir -p $out
TASK=$(basename "$(dirname "$(cd "$d" && pwd)")")  # logs/<task>/<timestamp>
case "$TASK" in SuperMimic-Quad-*) ;; *) TASK=SuperMimic-Quad-Stairs-Go2 ;; esac
CONDS="${CONDS:-nominal camoff zup8 zdn8 noise8 xfwd6}"
declare -A C=([nominal]="" [camoff]="--camera-off True" [zup8]="--cam-fault 0.08,0,0,0" [zdn8]="--cam-fault -0.08,0,0,0" [noise8]="--cam-fault 0,0,0,0.08" [xfwd6]="--cam-fault 0,0.06,0,0" [lag2]="--actuator-delay-lag 2" [lag4]="--actuator-delay-lag 4" [kp08]="--pd-gain-scale 0.8" [kp12]="--pd-gain-scale 1.2")
for cond in $CONDS; do
  for s in 0 1 2; do
    [ -f $out/${cond}_seed$s.json ] && continue
    env -u PYTHONPATH .venv/bin/python src/supermimic/scripts/eval_quad.py $TASK \
      --checkpoint-dir $d --seed $s --terrain-cols 2,3 --terrain-levels 2,3 --record-video False \
      --verify-onnx False ${C[$cond]} --summary-path $out/${cond}_seed$s.json > $out/${cond}_seed$s.log 2>&1
  done
done
python3 - $out $CONDS <<'PY'
import json, sys, glob, collections
out = sys.argv[1]
for cond in sys.argv[2:]:
  rs = []
  for f in sorted(glob.glob(f"{out}/{cond}_seed*_per_env.jsonl")):
    rs += [json.loads(l) for l in open(f) if l.strip()]
  if not rs: continue
  cell = collections.defaultdict(list)
  for r in rs: cell[(r["terrain"], r["level"])].append(r)
  parts = []
  for (t, lv), v in sorted(cell.items()):
    k = sum(x["outcome"] == "reached" for x in v); f = sum(x["outcome"] == "fell" for x in v)
    parts.append(f"{t[:9]}@L{lv} {100*k/len(v):3.0f}% (fall {100*f/len(v):2.0f}%)")
  gates = [r["gate_mean"] for r in rs if r.get("gate_mean") is not None]
  gate = f" | gate {sum(gates)/len(gates):.3f}" if gates else ""
  print(f"{cond:8} " + " | ".join(parts) + gate)
PY
