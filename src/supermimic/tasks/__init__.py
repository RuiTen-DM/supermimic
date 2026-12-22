"""Register SuperMimic tasks (humanoid tracking & quadruped perceptive locomotion/avoidance)."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from supermimic.quad.env_cfgs import make_quad_env_cfg

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# Humanoid G1 tracking tasks
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

for _tid, _cfg_fn in (
  ("SuperMimic-GenCoord-G1", gencoord_env_cfg),
  ("SuperMimic-MaxCoord-G1", maxcoord_env_cfg),
):
  try:
    register_mjlab_task(
      task_id=_tid,
      env_cfg=_cfg_fn(),
      play_env_cfg=_cfg_fn(play=True),
      rl_cfg=load_rl_cfg(BASE_TASK_ID),
    )
  except ValueError:
    pass

# Unitree Quadruped (Go2, Go1, B2) flat, continuous-stair, and local-goal obstacle-avoidance tasks
QUAD_BASE_RL_TASK = "Mjlab-Velocity-Flat-Unitree-Go1"

QUAD_TASK_SPECS = {
  "SuperMimic-Quad-Flat-Go2": ("go2", "flat"),
  "SuperMimic-Quad-Stairs-Go2": ("go2", "stairs"),
  "SuperMimic-Quad-Avoid-Go2": ("go2", "avoid"),
  "SuperMimic-Quad-Flat-Go1": ("go1", "flat"),
  "SuperMimic-Quad-Stairs-Go1": ("go1", "stairs"),
  "SuperMimic-Quad-Avoid-Go1": ("go1", "avoid"),
  "SuperMimic-Quad-Flat-B2": ("b2", "flat"),
  "SuperMimic-Quad-Stairs-B2": ("b2", "stairs"),
  "SuperMimic-Quad-Avoid-B2": ("b2", "avoid"),
  "SuperMimic-Quad-Flat-Go2W": ("go2w", "flat"),
  "SuperMimic-Quad-Stairs-Go2W": ("go2w", "stairs"),
  "SuperMimic-Quad-Avoid-Go2W": ("go2w", "avoid"),
  "SuperMimic-Quad-Flat-B2W": ("b2w", "flat"),
  "SuperMimic-Quad-Stairs-B2W": ("b2w", "stairs"),
  "SuperMimic-Quad-Avoid-B2W": ("b2w", "avoid"),
  "SuperMimic-Quad-Flat-A2": ("a2", "flat"),
  "SuperMimic-Quad-Stairs-A2": ("a2", "stairs"),
  "SuperMimic-Quad-Avoid-A2": ("a2", "avoid"),
  "SuperMimic-Quad-Flat-AS2": ("as2", "flat"),
  "SuperMimic-Quad-Stairs-AS2": ("as2", "stairs"),
  "SuperMimic-Quad-Avoid-AS2": ("as2", "avoid"),
}

for _q_tid, (_robot, _mode) in QUAD_TASK_SPECS.items():
  try:
    register_mjlab_task(
      task_id=_q_tid,
      env_cfg=make_quad_env_cfg(_robot, _mode, play=False),  # type: ignore[arg-type]
      play_env_cfg=make_quad_env_cfg(_robot, _mode, play=True),  # type: ignore[arg-type]
      rl_cfg=load_rl_cfg(QUAD_BASE_RL_TASK),
    )
  except ValueError:
    pass


# Unitree R1 humanoid: low-speed, fast-response velocity tracking with PPO (mjlab's G1 velocity task).
def _register_r1() -> None:
  from dataclasses import replace

  from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
  from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

  from supermimic.humanoid.r1 import r1_velocity_flat_env_cfg

  for task_id, dr in (
    ("SuperMimic-Velocity-Flat-R1", False),
    ("SuperMimic-Velocity-Flat-R1-DR", True),
  ):
    try:
      register_mjlab_task(
        task_id=task_id,
        env_cfg=r1_velocity_flat_env_cfg(dynamics_randomization=dr),
        play_env_cfg=r1_velocity_flat_env_cfg(play=True),
        rl_cfg=replace(unitree_g1_ppo_runner_cfg(), experiment_name="r1_velocity"),
        runner_cls=VelocityOnPolicyRunner,
      )
    except ValueError:
      pass


_register_r1()
