#!/usr/bin/env python3
"""Compare a TensorRT replay from the Jetson (``trt_replay.py``) with an FP32 ONNX Runtime replay.

Runs the same recorded inputs through ``policy_quad_deploy.onnx`` on the CPU, feeding ``h_out``
back like the Jetson loop, and reports the action difference per step. Also checks the ONNX
replay against the PyTorch actions saved during recording.

  python scripts/orin/compare_replay.py <run dir>/policy_quad_deploy.onnx inputs.npz trt_out.npz
"""

import argparse
import json

import numpy as np
import onnxruntime as ort


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("onnx")
  ap.add_argument("inputs")
  ap.add_argument("trt_out", nargs="+")
  args = ap.parse_args()

  rec = dict(np.load(args.inputs))
  sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
  names = [i.name for i in sess.get_inputs()]
  h = rec["h0"].reshape(1, -1).astype(np.float32)
  ref = []
  for t in range(rec["proprio"].shape[0]):
    feed = {"h_in": h}
    for n in ("proprio", "cmd", "cam_scan"):
      if n in names:
        feed[n] = rec[n][t].reshape(1, -1).astype(np.float32)
    a, h = sess.run(["actions", "h_out"], feed)
    ref.append(a[0])
  ref = np.stack(ref)
  torch_diff = float(np.abs(ref - rec["actions"]).max())
  scale = float(np.abs(ref).max())
  out = {
    "steps": int(ref.shape[0]),
    "onnx_vs_torch_max_abs": torch_diff,
    "action_abs_max": scale,
  }
  for path in args.trt_out:
    trt_a = np.load(path)["actions"]
    d = np.abs(trt_a - ref)
    per_step = d.max(axis=1)
    out[path] = {
      "max_abs": float(d.max()),
      "mean_abs": float(d.mean()),
      "max_abs_first_50_steps": float(per_step[:50].max()),
      "max_abs_last_50_steps": float(per_step[-50:].max()),
      "step_of_max": int(per_step.argmax()),
    }
  print(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
