#!/bin/bash
# R1 low-speed velocity baseline on the L40S. Usage: r1_server_train.sh <run-name> <num-envs> <iters> [extra train_ppo args]
cd /root/gpufree-data/ws/supermimic
export WANDB_MODE=disabled MUJOCO_GL=egl
mkdir -p logs/r1_runs
NAME=$1; ENVS=${2:-4096}; ITERS=${3:-10000}; shift 3
env -u PYTHONPATH .venv/bin/python src/supermimic/scripts/train_ppo.py SuperMimic-Velocity-Flat-R1 \
  --env.scene.num-envs $ENVS --agent.max-iterations $ITERS --agent.logger tensorboard \
  --agent.save-interval 500 --agent.run-name $NAME "$@" > logs/r1_runs/$NAME.log 2>&1
D=$(ls -d logs/rsl_rl/r1_velocity/*_$NAME | tail -1)
CK=$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -1)
env -u PYTHONPATH .venv/bin/python src/supermimic/scripts/eval_velocity_step.py --task SuperMimic-Velocity-Flat-R1 \
  --checkpoint $CK --num-envs 32 --out $D/step_response.json --video-path $D/step_response_env0.mp4 > $D/step_response.log 2>&1
echo done > $D/.done
