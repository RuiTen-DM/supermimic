#!/bin/bash
# R1 velocity task on the L40S: train, then step-response eval (nominal with video, 20 ms motor delay, Kp/Kd x0.8).
# Usage: [TASK=SuperMimic-Velocity-Flat-R1-DR] r1_server_train.sh <run-name> <num-envs> <iters> [extra train_ppo args]
cd /root/gpufree-data/ws/supermimic
export WANDB_MODE=disabled MUJOCO_GL=egl
mkdir -p logs/r1_runs
TASK=${TASK:-SuperMimic-Velocity-Flat-R1}
NAME=$1; ENVS=${2:-4096}; ITERS=${3:-10000}; shift 3
env -u PYTHONPATH .venv/bin/python src/supermimic/scripts/train_ppo.py $TASK \
  --env.scene.num-envs $ENVS --agent.max-iterations $ITERS --agent.logger tensorboard \
  --agent.save-interval 500 --agent.run-name $NAME "$@" > logs/r1_runs/$NAME.log 2>&1
D=$(ls -d logs/rsl_rl/r1_velocity/*_$NAME | tail -1)
CK=$(ls $D/model_*.pt | sort -t_ -k2 -n | tail -1)
EVAL="env -u PYTHONPATH .venv/bin/python src/supermimic/scripts/eval_velocity_step.py --task $TASK --checkpoint $CK --num-envs 32"
$EVAL --out $D/step_response.json --video-path $D/step_response_env0.mp4 > $D/step_response.log 2>&1
$EVAL --actuator-delay-lag 4 --out $D/step_response_lag4.json > $D/step_response_lag4.log 2>&1
$EVAL --pd-gain-scale 0.8 --out $D/step_response_kp08.json > $D/step_response_kp08.log 2>&1
echo done > $D/.done
