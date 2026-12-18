#!/usr/bin/env python3
"""Replay recorded actor inputs through a TensorRT engine on the Jetson (recurrent, h fed back).

Needs only numpy, the TensorRT Python bindings and libcudart (all part of JetPack); no pycuda,
torch or onnxruntime. Inputs come from ``eval_quad.py --record-inputs-path``: ``proprio [T,42]``,
``cmd [T,3]``, ``cam_scan [T,C]`` (absent or empty for blind actors), ``h0 [D_h]``.

Each step copies the inputs host -> device, runs the engine, copies ``actions`` back and feeds
``h_out`` into ``h_in`` on the device, like a 50 Hz control loop would. The per-step wall time of
that whole sequence is reported, and the actions are saved for the parity check
(``scripts/orin/compare_replay.py``). With ``--bench-steps N`` it additionally loops the recorded
sequence for N steps to get a latency distribution.

  python3 trt_replay.py policy_fp16.engine inputs.npz out.npz --bench-steps 5000
"""

import argparse
import ctypes
import json
import time

import numpy as np
import tensorrt as trt

H2D, D2H, D2D = 1, 2, 3


def load_cudart():
  for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so", "libcudart.so.12"):
    try:
      return ctypes.CDLL(name)
    except OSError:
      continue
  raise OSError("libcudart not found")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("engine")
  ap.add_argument("inputs")
  ap.add_argument("out")
  ap.add_argument("--bench-steps", type=int, default=0)
  args = ap.parse_args()

  cud = load_cudart()

  def check(rc, what):
    if rc != 0:
      raise RuntimeError(f"{what} failed with cudaError {rc}")

  logger = trt.Logger(trt.Logger.WARNING)
  with open(args.engine, "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
  ctx = engine.create_execution_context()

  # Load every array once: indexing an NpzFile re-reads the array from the archive each time.
  rec = dict(np.load(args.inputs))
  host, dev = {}, {}
  for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    shape = tuple(engine.get_tensor_shape(name))
    dtype = trt.nptype(engine.get_tensor_dtype(name))
    host[name] = np.zeros(shape, dtype=dtype)
    ptr = ctypes.c_void_p()
    check(
      cud.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host[name].nbytes)),
      "cudaMalloc",
    )
    dev[name] = ptr
    ctx.set_tensor_address(name, ptr.value)
  stream = ctypes.c_void_p()
  check(cud.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")

  step_inputs = [n for n in ("proprio", "cmd", "cam_scan") if n in host]
  T = rec["proprio"].shape[0]

  def h2d(name, arr):
    a = np.ascontiguousarray(arr.reshape(host[name].shape).astype(host[name].dtype))
    check(
      cud.cudaMemcpy(
        dev[name], a.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes), H2D
      ),
      "H2D",
    )

  def step(t):
    for n in step_inputs:
      h2d(n, rec[n][t])
    if not ctx.execute_async_v3(stream.value):
      raise RuntimeError("execute_async_v3 failed")
    check(cud.cudaStreamSynchronize(stream), "sync")
    out = host["actions"]
    check(
      cud.cudaMemcpy(
        out.ctypes.data_as(ctypes.c_void_p),
        dev["actions"],
        ctypes.c_size_t(out.nbytes),
        D2H,
      ),
      "D2H",
    )
    check(
      cud.cudaMemcpy(
        dev["h_in"], dev["h_out"], ctypes.c_size_t(host["h_in"].nbytes), D2D
      ),
      "D2D",
    )
    return out.copy()

  # Parity replay from the recorded initial state.
  h2d("h_in", rec["h0"])
  for _ in range(3):  # untimed warm-up on step 0, then restart
    step(0)
  h2d("h_in", rec["h0"])
  actions, times = [], []
  for t in range(T):
    t0 = time.perf_counter()
    actions.append(step(t))
    times.append((time.perf_counter() - t0) * 1e3)
  h_final = np.zeros(host["h_out"].shape, host["h_out"].dtype)
  check(
    cud.cudaMemcpy(
      h_final.ctypes.data_as(ctypes.c_void_p),
      dev["h_out"],
      ctypes.c_size_t(h_final.nbytes),
      D2H,
    ),
    "D2H",
  )

  bench = []
  for k in range(args.bench_steps):
    t0 = time.perf_counter()
    step(k % T)
    bench.append((time.perf_counter() - t0) * 1e3)

  np.savez(
    args.out,
    actions=np.stack(actions).reshape(T, -1).astype(np.float32),
    h_final=h_final,
    step_ms=np.array(times),
  )
  all_ms = np.array(times[5:] + bench)
  stats = {
    "engine": args.engine,
    "steps": int(T),
    "timed_steps": int(all_ms.size),
    "step_ms_median": float(np.median(all_ms)),
    "step_ms_p90": float(np.percentile(all_ms, 90)),
    "step_ms_p99": float(np.percentile(all_ms, 99)),
    "step_ms_max": float(all_ms.max()),
  }
  print(json.dumps(stats))


if __name__ == "__main__":
  main()
