#!/usr/bin/env bash
# Launch the local interactive Unitree Go2 Perceptive Navigation Simulator
# either as a native desktop OpenGL window (default) or local browser WebViewer (--web).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAV_DIR="${ROOT_DIR}/nav_sim"
PYTHON_BIN="${HOME}/.venvs/mujoco-studio/bin/python"

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "[ERROR] Missing ${PYTHON_BIN}. Run:"
  echo "  uv venv ~/.venvs/mujoco-studio --python 3.13"
  echo "  uv pip install --python ~/.venvs/mujoco-studio/bin/python 'mujoco>=4.0.1' onnxruntime scipy"
  exit 1
fi

GFX_MODE="${1:-opengl}"
cd "${NAV_DIR}"

if [ "${GFX_MODE}" = "--web" ] || [ "${GFX_MODE}" = "web" ]; then
  echo "[INFO] Launching Unitree Go2 Navigation Studio WebViewer -> http://localhost:8090"
  PYTHONPATH="${NAV_DIR}" exec "${PYTHON_BIN}" -m mujoco.studio.viewer \
    --plugins=sim_plugin.py,viewer_plugin.py \
    --gfx=web --port=8090 --private --hot_reload=all
else
  echo "[INFO] Launching Unitree Go2 Navigation Studio Native Desktop Window (--gfx=${GFX_MODE}) ..."
  PYTHONPATH="${NAV_DIR}" exec "${PYTHON_BIN}" -m mujoco.studio.viewer \
    --plugins=sim_plugin.py,viewer_plugin.py \
    --gfx="${GFX_MODE}" --hot_reload=all
fi
