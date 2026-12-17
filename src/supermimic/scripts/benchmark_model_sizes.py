"""Benchmark parameter counts, ONNX file sizes, parity, and batch=1 latency across S/M/L/XL."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import torch

from supermimic.quad.quad_models import (
  MODEL_SIZE_PRESETS,
  QuadModelSize,
  SpatialPerceptiveActor,
)


def benchmark_all_sizes(out_path: Path) -> list[dict[str, object]]:
  chw = (3, 20, 24)
  cam_dim = chw[0] * chw[1] * chw[2]
  results: list[dict[str, object]] = []
  tmp_dir = out_path.parent / "_onnx_bench_tmp"
  tmp_dir.mkdir(parents=True, exist_ok=True)

  providers = (
    ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers()
    else ["CPUExecutionProvider"]
  )

  for size in ("small", "medium", "large", "xl"):
    typed_size: QuadModelSize = size  # type: ignore[assignment]
    preset = MODEL_SIZE_PRESETS[typed_size]
    actor = SpatialPerceptiveActor(
      proprio_dim=42,
      cmd_dim=3,
      cam_scan_dim=cam_dim,
      action_dim=12,
      spatial_cam_chw=chw,
      model_size=typed_size,
    ).eval()
    params = sum(p.numel() for p in actor.parameters())

    p = torch.randn(1, 42)
    c = torch.tensor([[0.9, 0.1, 0.85]])
    cam = torch.randn(1, cam_dim).clamp(-1.0, 1.0)
    h = torch.zeros(1, actor.gru_hidden_dim)

    onnx_file = tmp_dir / f"policy_{size}.onnx"
    torch.onnx.export(
      actor,
      (p, c, cam, h),
      str(onnx_file),
      export_params=True,
      opset_version=18,
      input_names=["proprio", "cmd", "cam_scan", "h_in"],
      output_names=["actions", "h_out"],
      dynamic_axes={},
      dynamo=False,
    )
    onnx_mb = onnx_file.stat().st_size / (1024 * 1024)

    with torch.no_grad():
      pt_act, pt_h = actor(p, c, cam, h)

    sess = ort.InferenceSession(str(onnx_file), providers=providers)
    feed = {
      "proprio": p.numpy(),
      "cmd": c.numpy(),
      "cam_scan": cam.numpy(),
      "h_in": h.numpy(),
    }
    ort_act, ort_h = sess.run(["actions", "h_out"], feed)
    parity = float(
      max(np.abs(pt_act.numpy() - ort_act).max(), np.abs(pt_h.numpy() - ort_h).max())
    )

    for _ in range(80):
      sess.run(["actions", "h_out"], feed)
    times_ms: list[float] = []
    for _ in range(300):
      t0 = time.perf_counter()
      sess.run(["actions", "h_out"], feed)
      times_ms.append((time.perf_counter() - t0) * 1000.0)

    row = {
      "model_size": size,
      "actor_params_millions": round(params / 1e6, 3),
      "fp32_onnx_mb": round(onnx_mb, 2),
      "est_fp16_trt_mb": round(onnx_mb * 0.5, 2),
      "gru_layers": preset.gru_num_layers,
      "gru_hidden_per_layer": preset.gru_hidden_dim,
      "spatial_blocks": preset.cnn_num_blocks,
      "cross_attn_queries": preset.attn_num_queries,
      "onnx_max_abs_diff": float(f"{parity:.2e}"),
      "ort_batch1_median_ms": round(float(np.median(times_ms)), 3),
      "ort_provider": sess.get_providers()[0],
    }
    print(f"[BENCH] {row}")
    results.append(row)

  out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
  return results


if __name__ == "__main__":
  benchmark_all_sizes(Path("logs/model_size_benchmarks.json"))
