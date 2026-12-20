#!/usr/bin/env python3
"""Screen SuperMimic-Quad-Stairs-Go2 camera checkpoints against the Round 6 seed targets.

Reads the per-trial files the queue and eval_quad.py write into each run dir and prints one row per
run: overall success of the seeded suite, 17 cm pit ascent within 8 s and 15 s, the 12 cm pit with the
camera off and with the map 8 cm low, and the 17 cm steep descent with the camera off. A run passes when
the 17 cm pit within 15 s, the camera-off 12 cm pit and the low-map 12 cm pit all reach the targets.

  python3 scripts/screen_seeds.py logs/SuperMimic-Quad-Stairs-Go2/2026-12-20_*            # eval seeds 0-2
  python3 scripts/screen_seeds.py --heldout logs/SuperMimic-Quad-Stairs-Go2/<run>          # eval seeds 3-5
  python3 scripts/screen_seeds.py --json out.json <run dirs>                               # also write rows

Only the standard library is used, so it runs on the server, the workstation and the Jetson alike.
"""

import argparse
import glob
import json
import os
import sys

PIT, STEEP = "stairs_down_inv", "stairs_up_steep"


def load(paths):
  rows = []
  for p in paths:
    if os.path.exists(p):
      with open(p) as f:
        rows += [json.loads(line) for line in f if line.strip()]
  return rows


def cell(rows, terrain, level):
  v = [r for r in rows if r["terrain"] == terrain and r["level"] == level]
  return {
    "reached": sum(r["outcome"] == "reached" for r in v),
    "fell": sum(r["outcome"] == "fell" for r in v),
    "n": len(v),
  }


def screen(run, seeds, sub, targets):
  base = os.path.join(run, sub) if sub else run

  def files(name):
    return [os.path.join(base, f"{name}_seed{s}_per_env.jsonl") for s in seeds]

  suite = load(files("eval_suite"))
  pit15 = load(files("pit15s"))
  camoff = load(files("robust/camoff"))
  zdn8 = load(files("robust/zdn8"))
  try:
    with open(os.path.join(run, "run_config.json")) as f:
      name = json.load(f).get("runner_cfg", {}).get("run_name", "")
  except (OSError, ValueError):
    name = ""
  row = {
    "run": os.path.basename(os.path.normpath(run)),
    "name": name,
    "seeds": list(seeds),
    "overall": {
      "reached": sum(r["outcome"] == "reached" for r in suite),
      "n": len(suite),
    },
    "pit17_8s": cell(suite, PIT, 3),
    "pit17_15s": cell(pit15, PIT, 3),
    "camoff_pit12": cell(camoff, PIT, 2),
    "zdn8_pit12": cell(zdn8, PIT, 2),
    "camoff_steep17": cell(camoff, STEEP, 3),
  }
  checks = [
    ("pit17_15s", targets[0]),
    ("camoff_pit12", targets[1]),
    ("zdn8_pit12", targets[2]),
  ]
  complete = all(row[k]["n"] > 0 for k, _ in checks)
  # Targets are given per 24 trials (3 eval seeds x 8 headings); scale them to the trials found.
  row["pass"] = complete and all(
    row[k]["reached"] >= t * row[k]["n"] / 24 for k, t in checks
  )
  row["complete"] = complete
  return row


def fmt(c):
  if not c["n"]:
    return "   -   "
  s = f"{c['reached']:2d}/{c['n']:<2d}"
  return s + (f" ({c['fell']}f)" if c.get("fell") else "     ")


def main():
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("runs", nargs="+", help="run dirs (globs allowed)")
  ap.add_argument(
    "--heldout", action="store_true", help="read <run>/heldout/, eval seeds 3-5"
  )
  ap.add_argument(
    "--targets",
    default="16,20,20",
    help="17 cm pit 15 s, camera-off 12 cm pit, low-map 12 cm pit, per 24 trials",
  )
  ap.add_argument("--json", help="also write the rows to this file")
  ap.add_argument(
    "--exit-code", action="store_true", help="exit 0 only if every run passes, else 1"
  )
  a = ap.parse_args()
  targets = [int(x) for x in a.targets.split(",")]
  seeds, sub = ((3, 4, 5), "heldout") if a.heldout else ((0, 1, 2), "")
  runs = sorted(
    {d for pat in a.runs for d in (glob.glob(pat) or [pat]) if os.path.isdir(d)}
  )
  rows = [screen(r, seeds, sub, targets) for r in runs]
  print(
    f"eval seeds {seeds}; targets per 24 trials: 17 cm pit 15 s >= {targets[0]}, "
    f"camera-off 12 cm pit >= {targets[1]}, map 8 cm low 12 cm pit >= {targets[2]}"
  )
  hdr = (
    f"{'run':20s} {'name':26s} {'overall':>9s}  {'17cm 8s':11s} {'17cm 15s':11s} "
    f"{'camoff 12cm':11s} {'low 12cm':11s} {'camoff 17dn':11s} result"
  )
  print(hdr)
  for r in rows:
    ov = f"{r['overall']['reached']}/{r['overall']['n']}" if r["overall"]["n"] else "-"
    res = "PASS" if r["pass"] else ("incomplete" if not r["complete"] else "-")
    print(
      f"{r['run']:20s} {r['name'][:26]:26s} {ov:>9s}  {fmt(r['pit17_8s']):11s} {fmt(r['pit17_15s']):11s} "
      f"{fmt(r['camoff_pit12']):11s} {fmt(r['zdn8_pit12']):11s} {fmt(r['camoff_steep17']):11s} {res}"
    )
  if a.json:
    with open(a.json, "w") as f:
      json.dump(rows, f, indent=1)
  if a.exit_code:
    return 0 if rows and all(r["pass"] for r in rows) else 1
  return 0


if __name__ == "__main__":
  sys.exit(main())
