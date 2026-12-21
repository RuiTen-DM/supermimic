"""Play a PPO checkpoint through mjlab's play script, with the SuperMimic tasks registered.

For the humanoid velocity tasks (``SuperMimic-Velocity-Flat-R1``). Two viewers:

- ``--viewer viser``: a browser page with velocity sliders. Tick "Enable" in the "Twist" folder and drive
  vx / vy / yaw rate by hand; otherwise the task samples a new command every 1-3 s. ``--port N`` sets the
  page's port (default 8080); viser moves to the next free port when it is taken.
- ``--viewer native``: a MuJoCo desktop window; commands are sampled at random.

  python src/supermimic/scripts/play_ppo.py SuperMimic-Velocity-Flat-R1 --viewer viser --port 18080 \\
    --num-envs 1 --checkpoint-file logs/rsl_rl/r1_velocity/<run>/model_9999.pt
"""

import functools
import sys

from mjlab.scripts.play import main

import supermimic.tasks  # noqa: F401  (registers the SuperMimic tasks with mjlab)


def _pop_port(argv: list[str]) -> int | None:
  """Removes ``--port N`` / ``--port=N`` from argv (mjlab's play CLI has no port option)."""
  for i, arg in enumerate(argv):
    if arg == "--port" and i + 1 < len(argv):
      port = int(argv[i + 1])
      del argv[i : i + 2]
      return port
    if arg.startswith("--port="):
      del argv[i]
      return int(arg.split("=", 1)[1])
  return None


if __name__ == "__main__":
  port = _pop_port(sys.argv)
  if port is not None:
    import viser

    viser.ViserServer.__init__ = functools.partialmethod(
      viser.ViserServer.__init__, port=port
    )
  main()
