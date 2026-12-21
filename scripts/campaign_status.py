#!/usr/bin/env python3
"""Report what happened in a campaign_queue.sh run since a given queue.log line (runs on the server).

Prints one event per line, then `OFFSET <n>` with the queue.log line count to pass back next time:
  - queue.log lines after --offset, shortened ("start" lines lose their train args; "screen" lines are
    dropped because the "done" event carries the screening row);
  - for every "<job>: done" and "<job>: held-out screen" line, the job's row from scripts/screen_seeds.py;
  - `STALL <job> ...` when a job is still training but its training log has not changed for --stall-min;
  - `IDLE ...` when no job is running and no queued job is left;
  - with --snapshot, one `STATUS ...` line: running jobs with training progress, GPU use, jobs left.
--offset -1 starts at the end of queue.log. Only the standard library is used.

  python3 scripts/campaign_status.py --offset 120 --snapshot
"""

import argparse
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen_seeds  # noqa: E402

TARGETS = [16, 20, 20]


def jobs(campaign):
  """Job names in queue.txt order."""
  names = []
  with open(os.path.join(campaign, "queue.txt")) as f:
    for line in f:
      line = line.strip()
      if line and not line.startswith("#") and "|" in line:
        names.append(line.split("|", 1)[0].strip())
  return names


def state(campaign, name, kind):
  return os.path.exists(os.path.join(campaign, "state", f"{name}.{kind}"))


def run_dir(campaign, ws, name):
  p = os.path.join(campaign, "state", f"{name}.dir")
  if not os.path.exists(p):
    return None
  with open(p) as f:
    d = f.read().strip()
  return d if os.path.isabs(d) else os.path.join(ws, d)


def avoid_line(d):
  """Obstacle-avoidance run: success / falls / collisions per terrain over eval seeds 0-2."""
  rows = screen_seeds.load(
    [os.path.join(d, f"eval_suite_seed{s}_per_env.jsonl") for s in (0, 1, 2)]
  )
  if not rows:
    return "  seeds 0-2: no eval results"
  parts = []
  for t in sorted({r["terrain"] for r in rows}):
    v = [r for r in rows if r["terrain"] == t]
    k = sum(r["outcome"] == "reached" for r in v)
    f = sum(r["outcome"] == "fell" for r in v)
    c = sum(bool(r.get("collided")) for r in v)
    parts.append(f"{t} {k}/{len(v)} ({f}f {c}c)")
  k = sum(r["outcome"] == "reached" for r in rows)
  return f"  seeds 0-2: overall {k}/{len(rows)}; " + ", ".join(parts)


def row_line(d, heldout):
  if "Avoid" in d:
    return avoid_line(d)
  seeds, sub = ((3, 4, 5), "heldout") if heldout else ((0, 1, 2), "")
  r = screen_seeds.screen(d, seeds, sub, TARGETS)
  c = lambda k: f"{r[k]['reached']}/{r[k]['n']}" if r[k]["n"] else "-"  # noqa: E731
  verdict = "PASS" if r["pass"] else ("incomplete" if not r["complete"] else "fail")
  return (
    f"  {'held-out 3-5' if heldout else 'seeds 0-2'}: overall {c('overall')}, 17cm pit 8s {c('pit17_8s')}, "
    f"15s {c('pit17_15s')}, camoff 12cm {c('camoff_pit12')}, low map 12cm {c('zdn8_pit12')}, "
    f"camoff 17cm descent {c('camoff_steep17')} -> {verdict}"
  )


def progress(campaign, name):
  log = os.path.join(campaign, "logs", f"{name}.train.log")
  it, total = None, None
  try:
    with open(log, "rb") as f:
      f.seek(max(0, os.path.getsize(log) - 200_000))
      tail = f.read().decode("utf-8", "replace")
    m = re.findall(r"Learning iteration (\d+)/(\d+)", tail)
    if m:
      it, total = int(m[-1][0]), int(m[-1][1])
    age = time.time() - os.path.getmtime(log)
  except OSError:
    age = None
  return it, total, age


def gpu():
  try:
    out = subprocess.run(
      [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
      ],
      capture_output=True,
      text=True,
      timeout=20,
    )
    used, tot, util = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
    return f"GPU {int(used) // 1024}/{int(tot) // 1024} GB, {util} %"
  except Exception:  # noqa: BLE001
    return "GPU ?"


def main():
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--campaign", default="/root/gpufree-data/campaign")
  ap.add_argument("--ws", default="/root/gpufree-data/ws/supermimic")
  ap.add_argument("--offset", type=int, default=-1)
  ap.add_argument("--stall-min", type=float, default=20.0)
  ap.add_argument("--snapshot", action="store_true")
  a = ap.parse_args()

  with open(os.path.join(a.campaign, "queue.log")) as f:
    lines = f.read().splitlines()
  offset = len(lines) if a.offset < 0 else a.offset
  for line in lines[offset:]:
    m = re.match(r"\[(\S+?)T(\d\d:\d\d)\S*\] (.*)", line)
    hhmm, msg = (m.group(2), m.group(3)) if m else ("", line)
    if re.match(r"\S+: screen ", msg):
      continue
    ms = re.match(r"start (\S+) \(free (\d+) GB", msg)
    if ms:
      print(f"{hhmm} start {ms.group(1)} (GPU free {ms.group(2)} GB)")
      continue
    print(f"{hhmm} {msg[:220]}")
    md = re.match(r"(\S+): (done|held-out screen)", msg)
    if md:
      d = run_dir(a.campaign, a.ws, md.group(1))
      if d and os.path.isdir(d):
        print(row_line(d, heldout=md.group(2) != "done"))

  names = jobs(a.campaign)
  running = [
    n
    for n in names
    if state(a.campaign, n, "started")
    and not state(a.campaign, n, "done")
    and not state(a.campaign, n, "failed")
  ]
  pending = [n for n in names if not state(a.campaign, n, "started")]
  status = []
  for n in running:
    if run_dir(a.campaign, a.ws, n):
      status.append(f"{n} evaluating")
      continue
    it, total, age = progress(a.campaign, n)
    status.append(f"{n} training {it}/{total}" if it is not None else f"{n} starting")
    if age is not None and age > a.stall_min * 60:
      print(f"STALL {n}: training log unchanged for {age / 60:.0f} min")
  stopped = os.path.exists(os.path.join(a.campaign, "STOP"))
  if a.snapshot:
    nxt = f", next {pending[0]}" if pending else ""
    print(
      f"STATUS {time.strftime('%H:%M')}: {'; '.join(status) or 'nothing running'}; {gpu()}; "
      f"{len(pending)} queued{nxt}{'; STOP set' if stopped else ''}"
    )
  if not running and (not pending or stopped):
    print(
      f"IDLE: no job running, {len(pending)} queued{' (STOP set)' if stopped else ''}"
    )
  print(f"OFFSET {len(lines)}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
