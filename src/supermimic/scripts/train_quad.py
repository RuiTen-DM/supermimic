"""Train Unitree quadruped (Go2, Go1, B2) locomotion, stair & obstacle-avoidance policies."""

from __future__ import annotations

from dataclasses import dataclass

import mjlab
import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks
from supermimic.quad.env_cfgs import apply_train_env_overrides
from supermimic.quad.quad_runner import QuadRunnerCfg, QuadSuperMimicRunner
from supermimic.scripts.train_utils import create_env, setup_device


@dataclass
class TrainQuadConfig:
  env: ManagerBasedRlEnvCfg
  runner: QuadRunnerCfg
  num_envs: int = 2048
  device: str | None = None

  @staticmethod
  def from_task(task_id: str) -> TrainQuadConfig:
    return TrainQuadConfig(
      env=load_env_cfg(task_id, play=False),
      runner=QuadRunnerCfg(),
    )


def main() -> None:
  quad_tasks = list(supermimic.tasks.QUAD_TASK_SPECS.keys())
  chosen_task, remaining = tyro.cli(
    tyro.extras.literal_type_from_choices(quad_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainQuadConfig,
    args=remaining,
    default=TrainQuadConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  robot_name, mode = supermimic.tasks.QUAD_TASK_SPECS[chosen_task]
  device = setup_device(args.device)
  print(f"[INFO] Building quadruped environment: {chosen_task} ({args.num_envs} envs on {device})")
  apply_train_env_overrides(args.env, args.runner.train_env)
  env = create_env(args.env, args.num_envs, device)

  runner = QuadSuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    robot_name=robot_name,  # type: ignore[arg-type]
    is_stairs=(mode in ("stairs", "avoid")),
    is_goal_mode=(mode == "avoid"),
    device=device,
  )
  runner.run()


if __name__ == "__main__":
  main()
