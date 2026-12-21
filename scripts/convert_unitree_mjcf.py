#!/usr/bin/env python3
"""Convert Unitree quadruped MJCF files into SuperMimic quad assets.

Writes ``src/supermimic/quad/assets/<robot>/<robot>.xml`` for the robots in ``ROBOTS`` and prints
the numbers the robot spec in ``supermimic/quad/robots.py`` needs (mass, standing height, foot
radius, base and hip geometry). The output has the conventions the quad stack relies on:

- a free joint ``floating_base_joint`` on body ``base_link``;
- collision geoms named ``*_collision<i>``, feet named ``FL_foot_collision`` ... ``RR_foot_collision``;
- foot sites ``FL`` / ``FR`` / ``RL`` / ``RR`` in the calf bodies (the stack reads foot positions as
  calf frame + site offset), an ``imu`` site and a ``head_camera`` site in the base;
- the IMU sensors of ``go2.xml`` (``imu_ang_vel`` ...);
- no actuators (``robots.py`` adds them) and no meshes: every collision primitive gets a visual twin,
  so the file compiles without the vendor mesh folders.

Wheel-legged robots (Go2-W, B2-W) are converted with locked wheels: the wheel joints are removed, so
the wheel is a round foot welded to the calf and the robot is a 12-DoF quadruped. Driving the wheels
needs a wheel action and observations without wheel angles, which the stack does not have yet.

Sources (fetched 2026-12-21; not in this repo):
- Go2-W, B2-W: LooperRobotics/tinynav-sim ``mujoco/assets/{go2w,b2w}`` (from the company's
  unitree_rl_mjlab training models; calibrated inertials and collision geoms, the same lineage as
  ``assets/b2/b2.xml``);
- A2, AS2: unitreerobotics/unitree_mujoco ``unitree_robots/{a2,as2}`` (commit 1eb6642).

Usage: python scripts/convert_unitree_mjcf.py [--src-root ~/Code] [robot ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "src" / "supermimic" / "quad" / "assets"
LEGS = ("FL", "FR", "RL", "RR")

ROBOTS: dict[str, dict] = {
  "go2w": {
    "src": "tinynav-sim/mujoco/assets/go2w/go2w.xml",
    "origin": "LooperRobotics/tinynav-sim mujoco/assets/go2w/go2w.xml (unitree_rl_mjlab go2-depth model)",
    "lock_wheels": True,
    "head_camera": (0.288, 0.010, 0.077),  # same head as Go2
    "default_pose": {"hip": 0.0, "thigh": 0.8, "calf": -1.5},
  },
  "b2w": {
    "src": "tinynav-sim/mujoco/assets/b2w/b2w.xml",
    "origin": "LooperRobotics/tinynav-sim mujoco/assets/b2w/b2w.xml (unitree_rl_mjlab model)",
    "lock_wheels": True,
    "head_camera": (0.276, 0.013, 0.0),  # same head as B2
    "default_pose": {"hip": 0.0, "thigh": 0.8, "calf": -1.6},
  },
  "a2": {
    "src": "third_party/unitree_mujoco/unitree_robots/a2/a2.xml",
    "origin": "unitreerobotics/unitree_mujoco unitree_robots/a2/a2.xml @ 1eb6642",
    "lock_wheels": False,
    "head_camera": None,  # placed on the front of the base box
    "default_pose": {"hip": 0.0, "thigh": 0.8, "calf": -1.5},
  },
  "as2": {
    "src": "third_party/unitree_mujoco/unitree_robots/as2/as2.xml",
    "origin": "unitreerobotics/unitree_mujoco unitree_robots/as2/as2.xml @ 1eb6642",
    "lock_wheels": False,
    "head_camera": None,
    "default_pose": {"hip": 0.0, "thigh": 0.8, "calf": -1.5},
  },
}

RGBA = {
  "base": [0.30, 0.33, 0.36, 1],
  "leg": [0.55, 0.58, 0.62, 1],
  "foot": [0.1, 0.1, 0.1, 1],
}


def is_visual(g) -> bool:
  return g.type == mujoco.mjtGeom.mjGEOM_MESH or (g.contype == 0 and g.conaffinity == 0)


def leg_of(name: str) -> str | None:
  return next((leg for leg in LEGS if name.startswith(leg + "_")), None)


def convert(robot: str, cfg: dict, src_root: Path) -> Path:
  src = src_root / cfg["src"]
  spec = mujoco.MjSpec.from_file(str(src))
  spec.modelname = robot
  spec.meshdir = ""
  spec.texturedir = ""

  for el in list(spec.actuators) + list(spec.sensors) + list(spec.keys):
    spec.delete(el)
  for g in list(spec.geoms):
    if is_visual(g):
      spec.delete(g)
  for el in list(spec.meshes) + list(spec.textures) + list(spec.materials):
    spec.delete(el)

  base = spec.body("base_link")
  assert base is not None, "expected a base_link body"
  free = [j for j in base.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
  assert len(free) == 1, "expected one free joint on base_link"
  free[0].name = "floating_base_joint"

  if cfg["lock_wheels"]:
    for j in list(spec.joints):
      if j.name.endswith("_wheel_joint"):
        spec.delete(j)

  # Name collision geoms and find the feet.
  feet: dict[str, tuple] = {}
  for b in spec.bodies:
    if b.name == "world":
      continue
    leg = leg_of(b.name)
    count = 0
    for g in list(b.geoms):
      is_foot = leg is not None and (
        g.name == f"{leg}_foot_collision"
        or (g.classname is not None and g.classname.name == "foot")
        or (b.name.endswith("_foot") and g.type == mujoco.mjtGeom.mjGEOM_SPHERE)
      )
      if is_foot:
        g.name = f"{leg}_foot_collision"
        feet[leg] = (b, g)
      elif not (g.name.endswith("_collision") or "_collision" in g.name):
        g.name = f"{b.name}_collision{count}"
        count += 1
      kind = "foot" if is_foot else ("base" if b.name == "base_link" else "leg")
      vis = b.add_geom()
      vis.type = g.type
      vis.size = g.size
      vis.pos = g.pos
      vis.quat = g.quat
      vis.fromto = g.fromto
      vis.contype = 0
      vis.conaffinity = 0
      vis.group = 2
      vis.density = 0
      vis.mass = 0
      vis.rgba = RGBA[kind]
  assert set(feet) == set(LEGS), f"feet found: {sorted(feet)}"

  # Foot sites in the calf frame (the stack's FK = calf body + site offset).
  for leg, (body, geom) in feet.items():
    calf = spec.body(f"{leg}_calf")
    assert calf is not None, f"missing {leg}_calf"
    if body.name == calf.name:
      pos = np.array(geom.pos, dtype=float)
    else:  # foot in a fixed child body of the calf
      assert body.parent.name == calf.name and len(body.joints) == 0, body.name
      pos = np.array(body.pos, dtype=float) + np.array(geom.pos, dtype=float)
    for s in list(calf.sites):
      if s.name == leg:
        spec.delete(s)
    site = calf.add_site()
    site.name = leg
    site.pos = pos
    site.size = [float(geom.size[0])] * 3

  # Head camera: given, or the top front of the base collision geometry.
  for s in list(base.sites):
    if s.name == "head_camera":
      spec.delete(s)
  if cfg["head_camera"] is not None:
    cam = np.array(cfg["head_camera"], dtype=float)
  else:
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    bid = model.body("base_link").id
    front, top = -1.0, 0.0
    for gid in range(model.ngeom):
      if model.geom_bodyid[gid] != bid or model.geom_contype[gid] == 0:
        continue
      half = model.geom_rbound[gid]
      if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        half = model.geom_size[gid][0]
      x = model.geom_pos[gid][0] + half
      if x > front:
        front = x
        top = model.geom_pos[gid][2] + (
          model.geom_size[gid][2]
          if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
          else 0.0
        )
    cam = np.array([round(front - 0.02, 3), 0.0, round(top, 3)])
  site = base.add_site()
  site.name = "head_camera"
  site.pos = cam
  site.size = [0.02, 0.02, 0.02]
  site.rgba = [0, 0.8, 1, 1]

  assert any(s.name == "imu" for s in base.sites), "expected an imu site on base_link"
  for kind, name in (
    (mujoco.mjtSensor.mjSENS_GYRO, "imu_ang_vel"),
    (mujoco.mjtSensor.mjSENS_VELOCIMETER, "imu_lin_vel"),
    (mujoco.mjtSensor.mjSENS_ACCELEROMETER, "imu_lin_acc"),
  ):
    sens = spec.add_sensor()
    sens.type = kind
    sens.name = name
    sens.objtype = mujoco.mjtObj.mjOBJ_SITE
    sens.objname = "imu"
  up = spec.add_sensor()
  up.type = mujoco.mjtSensor.mjSENS_FRAMEZAXIS
  up.name = "imu_upvector"
  up.objtype = mujoco.mjtObj.mjOBJ_BODY
  up.objname = "world"
  up.reftype = mujoco.mjtObj.mjOBJ_SITE
  up.refname = "imu"
  am = spec.add_sensor()
  am.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
  am.name = "root_angmom"
  am.objtype = mujoco.mjtObj.mjOBJ_BODY
  am.objname = "base_link"

  spec.compile()
  out = ASSETS / robot / f"{robot}.xml"
  out.parent.mkdir(parents=True, exist_ok=True)
  header = (
    f"<!--\n  Unitree {robot.upper()} for SuperMimic quad, generated by scripts/convert_unitree_mjcf.py.\n"
    f"  Source: {cfg['origin']}.\n"
    "  Collision primitives and inertials from the source; visual twins of the collision geoms instead of meshes;\n"
    "  foot sites FL/FR/RL/RR in the calf frames, head_camera and imu sites, go2.xml-style IMU sensors.\n"
    + (
      "  Wheels locked: the wheel joints are removed, so each wheel is a round foot.\n"
      if cfg["lock_wheels"]
      else ""
    )
    + "  Regenerate instead of editing.\n-->\n"
  )
  out.write_text(header + spec.to_xml())
  return out


def summarize(robot: str, path: Path, pose: dict[str, float]) -> None:
  model = mujoco.MjModel.from_xml_path(str(path))
  data = mujoco.MjData(model)
  for leg in LEGS:
    for part in ("hip", "thigh", "calf"):
      j = model.joint(f"{leg}_{part}_joint")
      sign = -1.0 if part == "hip" and leg.endswith("R") else 1.0
      data.qpos[j.qposadr[0]] = sign * pose[part]
  data.qpos[2] = 0.0
  data.qpos[3:7] = [1, 0, 0, 0]
  mujoco.mj_kinematics(model, data)
  feet = {leg: data.site_xpos[model.site(leg).id].copy() for leg in LEGS}
  foot_r = float(model.geom_size[model.geom("FL_foot_collision").id][0])
  height = -min(p[2] for p in feet.values()) + foot_r
  hip_x = abs(model.body_pos[model.body("FL_hip").id][0])
  hip_y = abs(model.body_pos[model.body("FL_hip").id][1])
  calf_len = abs(model.site_pos[model.site("FL").id][2])
  thigh_len = abs(model.body_pos[model.body("FL_calf").id][2])
  print(
    f"{robot}: mass {model.body_subtreemass[1]:.1f} kg, standing height {height:.3f} m "
    f"(thigh {pose['thigh']}, calf {pose['calf']}), foot radius {foot_r:.3f} m, "
    f"hip x/y {hip_x:.3f}/{hip_y:.3f} m, thigh {thigh_len:.3f} m, calf to foot {calf_len:.3f} m, "
    f"head_camera {model.site_pos[model.site('head_camera').id].round(3).tolist()}, "
    f"nq {model.nq}, joints {model.njnt - 1}"
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("robots", nargs="*", default=list(ROBOTS))
  ap.add_argument("--src-root", default=str(Path.home() / "Code"))
  args = ap.parse_args()
  for robot in args.robots:
    path = convert(robot, ROBOTS[robot], Path(args.src_root).expanduser())
    summarize(robot, path, ROBOTS[robot]["default_pose"])


if __name__ == "__main__":
  main()
