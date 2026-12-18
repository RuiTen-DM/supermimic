"""Re-export ``policy_quad_deploy.onnx`` of a finished run from its ``actor.pt``.

Rebuilds the actor from ``deploy_meta.json`` and ``run_config.json`` (no simulator needed), loads
``actor.pt``, writes the ONNX graph with the current model code, and checks it against PyTorch
and against the previous ONNX file with ONNX Runtime. Use it after a change to the deploy graph
that keeps the weights, e.g. the q/k/v split that TensorRT 10.3 on the Orin Nano needs.

  python src/supermimic/scripts/reexport_onnx.py <run dir> [<run dir> ...]
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from supermimic.quad.quad_exporter import export_actor_onnx_file
from supermimic.quad.quad_models import GruPerceptiveActor, SpatialPerceptiveActor


def build_actor(run_dir: Path) -> torch.nn.Module:
  meta = json.loads((run_dir / "deploy_meta.json").read_text())
  cfg = json.loads((run_dir / "run_config.json").read_text())
  runner = cfg.get("runner_cfg", {})
  action_dim = len(meta["action_offset"])
  if meta["actor_architecture"] == "SpatialPerceptiveActor":
    chw = (meta.get("head_camera_spec") or {}).get("spatial_chw")
    actor = SpatialPerceptiveActor(
      proprio_dim=meta["proprio_dim"],
      cmd_dim=meta["cmd_dim"],
      cam_scan_dim=meta["cam_scan_dim"],
      action_dim=action_dim,
      spatial_cam_chw=tuple(chw) if chw else None,
      model_size=meta["model_size"],
      terrain_pred_dim=int(meta.get("training_terrain_head_dim", 0)),
      gated_fusion=bool(runner.get("actor_gated_fusion", False)),
    )
  else:
    actor = GruPerceptiveActor(
      proprio_dim=meta["proprio_dim"],
      cmd_dim=meta["cmd_dim"],
      cam_scan_dim=meta["cam_scan_dim"],
      action_dim=action_dim,
      cam_embed_dim=int(runner.get("actor_cam_embed_dim", 64)),
      gru_hidden_dim=meta["gru_hidden_dim"],
      mlp_hidden_dims=tuple(runner.get("actor_mlp_dims", [512, 256, 128])),
    )
  actor.load_state_dict(torch.load(run_dir / "actor.pt", map_location="cpu"))
  return actor.eval()


def run_onnx(path: Path, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
  import onnxruntime as ort

  sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  names = {i.name for i in sess.get_inputs()}
  return sess.run(["actions", "h_out"], {k: v for k, v in feed.items() if k in names})


def main() -> None:
  for arg in sys.argv[1:]:
    run_dir = Path(arg)
    actor = build_actor(run_dir)
    gen = torch.Generator().manual_seed(0)
    p = torch.randn(1, actor.proprio_dim, generator=gen)
    c = torch.randn(1, actor.cmd_dim, generator=gen)
    cam = torch.rand(1, actor.cam_scan_dim, generator=gen)
    h = torch.randn(1, actor.gru_hidden_dim, generator=gen) * 0.5
    with torch.inference_mode():
      a_ref, h_ref = actor(p, c, cam, h)
    feed = {
      "proprio": p.numpy(),
      "cmd": c.numpy(),
      "cam_scan": cam.numpy(),
      "h_in": h.numpy(),
    }
    old = run_dir / "policy_quad_deploy.onnx"
    with tempfile.TemporaryDirectory() as tmp:
      new = Path(tmp) / "policy_quad_deploy.onnx"
      export_actor_onnx_file(actor, new)
      a_new, h_new = run_onnx(new, feed)
      d_torch = max(
        float(np.abs(a_new - a_ref.numpy()).max()),
        float(np.abs(h_new - h_ref.numpy()).max()),
      )
      d_old = None
      if old.exists():
        a_old, h_old = run_onnx(old, feed)
        d_old = max(
          float(np.abs(a_new - a_old).max()), float(np.abs(h_new - h_old).max())
        )
      if d_torch > 1e-4 or (d_old is not None and d_old > 1e-4):
        raise RuntimeError(
          f"{run_dir}: re-exported ONNX differs (torch {d_torch:.2e}, old {d_old})"
        )
      shutil.copyfile(new, old)
    print(
      f"{run_dir}: re-exported; max diff vs torch {d_torch:.1e}, vs previous ONNX {d_old:.1e}"
    )


if __name__ == "__main__":
  main()
