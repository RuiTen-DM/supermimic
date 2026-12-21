"""PPO training through mjlab's train script, with the SuperMimic tasks registered.

Used for the humanoid velocity tasks (``SuperMimic-Velocity-Flat-R1``), which are trained with mjlab's PPO
runner rather than the SuperMimic world-model runner:

  python src/supermimic/scripts/train_ppo.py SuperMimic-Velocity-Flat-R1 --env.scene.num-envs 4096 \\
    --agent.logger tensorboard --agent.max-iterations 10000
"""

from mjlab.scripts.train import main

import supermimic.tasks  # noqa: F401  (registers the SuperMimic tasks with mjlab)

if __name__ == "__main__":
  main()
