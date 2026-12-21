#!/usr/bin/env python3
"""Convert the official Unitree R1 MJCF into a SuperMimic humanoid asset for the mjlab velocity task.

Source: unitreerobotics/unitree_mujoco ``unitree_robots/r1/R1_C++.xml`` (commit 1eb6642, sparse clone in
``~/Code/third_party/unitree_mujoco``). Output: ``src/supermimic/humanoid/assets/r1/r1.xml`` with the names
mjlab's G1 velocity task looks up:

- the 24 real joints: legs 6 + 6, waist roll and yaw, arms 5 + 5. The source also has five dummy
  bodies under ``world`` (``waist_pitch``, ``{left,right}_wrist_{pitch,yaw}``) with zero joint range, so
  that it exposes G1's 29 SDK joints; they are removed;
- collision geoms ``*_collision``; the foot contacts are ``{left,right}_foot{1..5}_collision`` (four corner
  spheres and the sole box), and the foot sites ``left_foot`` / ``right_foot`` are at the sole;
- mesh collision geoms (thighs, knees, waist, torso, shoulders, wrists) become boxes of the mesh's
  bounding size. Collision geoms go to group 3 (hidden in the viewers, as in mjlab's G1);
- the source's visual meshes stay, in group 2 with no mass, decimated (``MAX_FACES``, ``KEEP_FRACTION``)
  into ``assets/r1/meshes/*.msh`` (needs ``trimesh`` and ``fast_simplification``). Bodies without a visual mesh
  get visual twins of their collision primitives;
- the G1 IMU sensors (``imu_ang_vel``, ``imu_lin_vel``, ``imu_lin_acc``, ``imu_upvector``, ``root_angmom``)
  on the source's ``imu`` site in the pelvis; no actuators (``supermimic/humanoid/r1.py`` adds them).

Usage: python scripts/convert_unitree_r1.py [--src ~/Code/third_party/unitree_mujoco/unitree_robots/r1/R1_C++.xml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "supermimic" / "humanoid" / "assets" / "r1" / "r1.xml"
SRC = Path.home() / "Code/third_party/unitree_mujoco/unitree_robots/r1/R1_C++.xml"
DUMMY_ROOT_BODIES = (
  "waist_pitch",
  "left_wrist_pitch",
  "left_wrist_yaw",
  "right_wrist_pitch",
  "right_wrist_yaw",
)
RGBA = {"body": [0.75, 0.78, 0.85, 1], "foot": [0.15, 0.15, 0.15, 1]}
MESH_DIR = OUT.parent / "meshes"
MAX_FACES = 6000  # meshes above this keep max(MAX_FACES, KEEP_FRACTION x their faces)
KEEP_FRACTION = 0.25
NO_DECIMATE = (
  "head_yaw_link",
  "head_pitch_link",
)  # the visor falls apart when decimated


def _write_visual_mesh(src_file: Path, dst_file: Path) -> tuple[int, int]:
  """Decimates one source mesh and writes it in MuJoCo's binary .msh format (shared vertices, so about
  a third of the size of the STL)."""
  import numpy as np
  import trimesh

  mesh = trimesh.load(str(src_file), force="mesh")
  n0 = len(mesh.faces)
  if n0 > MAX_FACES and src_file.stem not in NO_DECIMATE:
    target = max(MAX_FACES, int(KEEP_FRACTION * n0))
    mesh = mesh.simplify_quadric_decimation(face_count=target, aggression=2)
  v = np.asarray(mesh.vertices, dtype=np.float32)
  f = np.asarray(mesh.faces, dtype=np.int32)
  dst_file.parent.mkdir(parents=True, exist_ok=True)
  with dst_file.open("wb") as out:
    np.array([len(v), 0, 0, len(f)], dtype=np.int32).tofile(
      out
    )  # nvertex, nnormal, ntexcoord, nface
    v.tofile(out)
    f.tofile(out)
  return n0, len(f)


def convert(src: Path) -> Path:
  ref = mujoco.MjModel.from_xml_path(
    str(src)
  )  # compiled with meshes: bounding boxes and frames
  spec = mujoco.MjSpec.from_file(str(src))
  spec.modelname = "r1"

  for name in DUMMY_ROOT_BODIES:
    spec.delete(spec.body(name))
  for el in list(spec.actuators) + list(spec.sensors) + list(spec.keys):
    spec.delete(el)

  # Collision geoms of the compiled reference, in body frames, keyed by (body, index among collisions).
  ref_cols: dict[str, list[tuple]] = {}
  for gid in range(ref.ngeom):
    if ref.geom_contype[gid] == 0 and ref.geom_conaffinity[gid] == 0:
      continue
    body = mujoco.mj_id2name(ref, mujoco.mjtObj.mjOBJ_BODY, ref.geom_bodyid[gid])
    ref_cols.setdefault(body, []).append(
      (
        int(ref.geom_type[gid]),
        ref.geom_size[gid].copy(),
        ref.geom_pos[gid].copy(),
        ref.geom_quat[gid].copy(),
      )
    )

  # Visual geoms: keep the meshes (decimated), drop any other visual primitive.
  visual_bodies: set[str] = set()
  used_meshes: set[str] = set()
  for b in spec.bodies:
    for g in list(b.geoms):
      if not (g.contype == 0 and g.conaffinity == 0):
        continue
      if g.type != mujoco.mjtGeom.mjGEOM_MESH:
        spec.delete(g)
        continue
      g.group = 2
      g.density = 0
      g.mass = 0
      g.material = ""
      visual_bodies.add(b.name)
      used_meshes.add(g.meshname)
  src_mesh_dir = src.parent / spec.meshdir
  if MESH_DIR.exists():
    for f in list(MESH_DIR.glob("*.stl")) + list(MESH_DIR.glob("*.msh")):
      f.unlink()
  faces = [0, 0]
  for m in list(spec.meshes):
    if m.name not in used_meshes:
      spec.delete(m)
      continue
    n0, n1 = _write_visual_mesh(src_mesh_dir / m.file, MESH_DIR / f"{m.name}.msh")
    faces[0] += n0
    faces[1] += n1
    m.file = f"{m.name}.msh"
    m.content_type = ""
  print(f"visual meshes: {len(used_meshes)}, faces {faces[0]} -> {faces[1]}")
  for el in list(spec.textures) + list(spec.materials):
    spec.delete(el)
  spec.meshdir = "meshes"
  spec.modelfiledir = str(
    OUT.parent
  )  # resolve meshdir against the output file, not the source

  for b in spec.bodies:
    if b.name in ("world", ""):
      continue
    cols = [g for g in b.geoms if not (g.contype == 0 and g.conaffinity == 0)]
    refs = ref_cols.get(b.name, [])
    assert len(cols) == len(refs), (b.name, len(cols), len(refs))
    side = "left" if b.name.startswith("left_") else "right"
    is_foot = b.name.endswith("_ankle_roll_link")
    spheres = 0
    for i, (g, (gtype, size, pos, quat)) in enumerate(zip(cols, refs, strict=True)):
      if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.meshname = ""
        g.size = size
      g.pos = pos
      g.quat = quat
      if is_foot:
        if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
          spheres += 1
          g.name = f"{side}_foot{spheres}_collision"
        else:
          g.name = f"{side}_foot5_collision"
      else:
        g.name = f"{b.name}_collision{i}" if len(cols) > 1 else f"{b.name}_collision"
      g.group = 3
      if b.name in visual_bodies:
        continue
      vis = b.add_geom()
      vis.type = g.type
      vis.size = g.size
      vis.pos = g.pos
      vis.quat = g.quat
      vis.contype = 0
      vis.conaffinity = 0
      vis.group = 2
      vis.density = 0
      vis.mass = 0
      vis.rgba = RGBA["foot" if is_foot else "body"]
    if is_foot:
      assert spheres == 4, (b.name, spheres)
      site = b.add_site()
      site.name = f"{side}_foot"
      # Midpoint of the four corner spheres (x -0.04 ... 0.115), at the sphere bottoms.
      site.pos = [0.0375, 0.0, -0.055]
      site.size = [0.01, 0.01, 0.01]
      site.rgba = [1, 0, 0, 1]

  pelvis = spec.body("pelvis")
  free = [j for j in pelvis.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
  assert len(free) == 1
  free[0].name = "floating_base_joint"
  assert any(s.name == "imu" for s in pelvis.sites)

  for kind, name in (
    (mujoco.mjtSensor.mjSENS_GYRO, "imu_ang_vel"),
    (mujoco.mjtSensor.mjSENS_VELOCIMETER, "imu_lin_vel"),
    (mujoco.mjtSensor.mjSENS_ACCELEROMETER, "imu_lin_acc"),
  ):
    s = spec.add_sensor()
    s.type, s.name, s.objtype, s.objname = kind, name, mujoco.mjtObj.mjOBJ_SITE, "imu"
  up = spec.add_sensor()
  up.type, up.name = mujoco.mjtSensor.mjSENS_FRAMEZAXIS, "imu_upvector"
  up.objtype, up.objname = mujoco.mjtObj.mjOBJ_BODY, "world"
  up.reftype, up.refname = mujoco.mjtObj.mjOBJ_SITE, "imu"
  am = spec.add_sensor()
  am.type, am.name = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM, "root_angmom"
  am.objtype, am.objname = mujoco.mjtObj.mjOBJ_BODY, "pelvis"

  OUT.parent.mkdir(parents=True, exist_ok=True)
  header = (
    "<!--\n  Unitree R1 (24 joints) for the SuperMimic humanoid velocity task, generated by\n"
    "  scripts/convert_unitree_r1.py from unitreerobotics/unitree_mujoco unitree_robots/r1/R1_C++.xml @ 1eb6642.\n"
    "  Dummy SDK joints removed, mesh collisions replaced by boxes (group 3), decimated visual meshes\n"
    "  (group 2, meshes/), foot sites at the soles, G1-style IMU sensors. Regenerate instead of editing.\n-->\n"
  )
  OUT.write_text(header + spec.to_xml())
  model = mujoco.MjModel.from_xml_path(
    str(OUT)
  )  # meshdir is relative to the output file

  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  sole = min(data.site_xpos[model.site(f"{s}_foot").id][2] for s in ("left", "right"))
  print(
    f"r1: mass {model.body_subtreemass[model.body('pelvis').id]:.1f} kg, {model.njnt - 1} joints, "
    f"pelvis {data.xpos[model.body('pelvis').id][2] - sole:.3f} m above the soles with straight legs"
  )
  return OUT


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", default=str(SRC))
  print(convert(Path(ap.parse_args().src).expanduser()))


if __name__ == "__main__":
  main()
