#!/usr/bin/env bash
# Pull lightweight training logs, metrics, ONNX policies, and MP4 rollout videos
# from the remote GPUFree server to ~/Code/supermimic/remote_logs/ using pure tar-over-SSH
# (works even on minimal containers without rsync) and build standalone offline HTML reports.
set -euo pipefail

SSH_PORT="${1:-30431}"
SSH_HOST="${2:-root@120.209.70.195}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_DIR="${ROOT_DIR}/remote_logs"

mkdir -p "${LOCAL_DIR}/swanlog" "${LOCAL_DIR}/checkpoints"

echo "[1/3] Pulling SwanLab logs -> ${LOCAL_DIR}/swanlog ..."
ssh -o BatchMode=yes -p "${SSH_PORT}" "${SSH_HOST}" \
  "tar -czf - -C /root/gpufree-data/swanlog ." | tar -xzf - -C "${LOCAL_DIR}/swanlog"

echo "[2/3] Pulling exported ONNX policies, metrics.jsonl & MP4 videos -> ${LOCAL_DIR}/checkpoints ..."
ssh -o BatchMode=yes -p "${SSH_PORT}" "${SSH_HOST}" \
  "tar -czf - --exclude='world_model.pt' --exclude='critic.pt' -C /root/gpufree-data/ws/supermimic/logs ." \
  | tar -xzf - -C "${LOCAL_DIR}/checkpoints"

echo "[3/3] Generating zero-dependency standalone HTML reports ..."
python3 "${ROOT_DIR}/src/supermimic/scripts/plot_local_report.py" "${LOCAL_DIR}/checkpoints"

echo "[DONE] All logs, ONNX weights, MP4 videos, and HTML dashboards are ready locally under:"
echo "  ${LOCAL_DIR}/checkpoints"
