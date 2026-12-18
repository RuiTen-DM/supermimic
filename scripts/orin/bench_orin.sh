#!/usr/bin/env bash
# Build TensorRT engines on the Jetson and measure them. Run on the device:
#   bash bench_orin.sh <work dir>
# <work dir>/models/<label>/policy_quad_deploy.onnx are the models; <work dir>/inputs/<label>.npz
# (optional) are recorded inputs from `eval_quad.py --record-inputs-path` for a recurrent replay.
# For each model: an FP16 engine (and an FP32 one for labels listed in FP32_LABELS), a trtexec
# benchmark (GPU compute time and host latency, batch 1), and the replay with trt_replay.py.
# Results: <work dir>/results/<label>_{fp16,fp32}.{log,json}, replay_<label>_<prec>.npz.
set -uo pipefail
W=$(cd "$1" && pwd)
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
FP32_LABELS=${FP32_LABELS:-}
mkdir -p "$W/results"
{
  echo "host $(hostname)"; head -1 /etc/nv_tegra_release
  sudo -n nvpmodel -q 2>/dev/null | head -2 | tr '\n' ' '; echo
  dpkg -l tensorrt 2>/dev/null | awk '/^ii/{print "tensorrt", $3}'
  date -Is
} > "$W/results/device.txt"

for d in "$W"/models/*/; do
  label=$(basename "$d")
  precs="fp16"
  case " $FP32_LABELS " in *" $label "*) precs="fp16 fp32" ;; esac
  for prec in $precs; do
    flag=""; [ "$prec" = fp16 ] && flag="--fp16"
    eng="$W/results/${label}_${prec}.engine"
    echo "$(date -Is) $label $prec: build + benchmark"
    $TRTEXEC --onnx="$d/policy_quad_deploy.onnx" $flag --saveEngine="$eng" \
      --warmUp=2000 --duration=15 --useSpinWait > "$W/results/${label}_${prec}.log" 2>&1
    python3 - "$W/results/${label}_${prec}.log" "$eng" > "$W/results/${label}_${prec}.json" <<'EOF'
import json, os, re, sys
log = open(sys.argv[1]).read()
def stats(tag):
  m = re.search(tag + r": min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms", log)
  if not m: return None
  return dict(zip(["min", "max", "mean", "median", "p90", "p95", "p99"], map(float, m.groups())))
thr = re.search(r"Throughput: ([\d.]+) qps", log)
print(json.dumps({
  "passed": "PASSED" in log,
  "gpu_compute_ms": stats("GPU Compute Time"),
  "host_latency_ms": stats("Latency"),
  "throughput_qps": float(thr.group(1)) if thr else None,
  "engine_mb": round(os.path.getsize(sys.argv[2]) / 2**20, 2) if os.path.exists(sys.argv[2]) else None,
}))
EOF
    if [ -f "$W/inputs/$label.npz" ] && [ -f "$eng" ]; then
      python3 "$W/trt_replay.py" "$eng" "$W/inputs/$label.npz" "$W/results/replay_${label}_${prec}.npz" \
        --bench-steps 5000 > "$W/results/replay_${label}_${prec}.json" 2> "$W/results/replay_${label}_${prec}.err"
    fi
  done
done
echo "$(date -Is) all done"
