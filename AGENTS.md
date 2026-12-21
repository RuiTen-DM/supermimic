# AGENTS.md — SuperMimic Quadruped Perceptive Locomotion, Obstacle Avoidance & Multi-Size Orin Nano Guide

This repository extends [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) (built on `mjlab` / MuJoCo Warp) with a **WandB-free multi-backend training & evaluation stack** and a **Unitree Quadruped Perceptive World-Model Locomotion & Obstacle-Avoidance subsystem (`supermimic.quad`)** targeting **Unitree Go2, Go1, and B2** deployed on **NVIDIA Jetson Orin Nano 8GB** (over RJ45 Gigabit Ethernet `unitree_sdk2`).

---

## 1. Repository Layout & Added Modules

```text
supermimic/
├── AGENTS.md                              # Architecture, workflows, and Orin Nano / server guide
├── docs/quad_status_2026-12-20.md         # Status report (Chinese): outputs, training cost, inputs, model sizes, Jetson results, deployment guide
├── scripts/
│   ├── pull_logs.sh                       # Tar-over-SSH lightweight log/ONNX/MP4 pull + offline HTML builder
│   ├── run_local_nav_sim.sh               # Standalone local Go2 interactive 3D navigation simulator launcher
│   ├── run_large_avoid.sh                 # Large (10.7M) avoidance train (2500 iters) + pillar/stairs eval
│   ├── run_multisize_avoid_suite.sh       # End-to-end S/M/L/XL benchmark + avoidance training & eval suite
│   ├── run_stairs_blind_medium.sh         # Round 2: blind medium stair gait (+/- terrain head) train & seeded eval
│   ├── run_stairs_blind_round3.sh         # Round 3: 4 x 12k-iter blind medium runs ({no head, head@0.03} x 2 seeds, MAX_PARALLEL=3) + eval
│   ├── eval_camera_robustness.sh          # Camera-actor robustness eval: pit + steep under camera off / map offset / noise / shift
│   ├── campaign_queue.sh                  # Server job queue: train queued Stairs-Go2 jobs under a GPU-memory check, then eval + 15 s pit test (+ robustness, screening, held-out, probe)
│   ├── screen_seeds.py                    # Screens camera run dirs against the seed targets (17 cm pit, camera off, low map); --heldout for seeds 3-5
│   ├── heldout_eval.sh                    # Held-out eval of one run on eval seeds 3-5 (suite, 15 s pit, camera off, map 8 cm low)
│   ├── campaign_status.py                 # Server side of the queue watcher: new queue.log events, screening rows, stalls, STATUS line
│   ├── watch_campaign.sh                  # Workstation-side watcher: polls the server every 2 min and prints one line per queue event
│   ├── orin/                              # Jetson tools: bench_orin.sh (TensorRT build + trtexec + replay), trt_replay.py (recurrent replay, numpy + TensorRT only), compare_replay.py (parity vs ONNX Runtime)
│   └── run_xl_train.sh                    # Full 4000-iteration XL (24.64M) L40S training script
├── nav_sim/                               # [NEW] Real-time interactive MuJoCo Studio Go2 navigation arena
│   ├── messages.py                        # Sim <-> Viewer snapshots (waypoints, WASD teleop, camera 3-ch telemetry)
│   ├── sim_plugin.py                      # 14m x 10m multi-zone facility (pillars + 6-step stairs + 50Hz ONNX)
│   └── viewer_plugin.py                   # Interactive 2D click-to-go radar, WASD drive, S/M/L/XL hot-swap & 3-ch HUD
├── src/supermimic/
│   ├── quad/                              # [NEW] Quadruped Perceptive & Avoidance SuperMimic package
│   │   ├── assets/
│   │   │   ├── go2/                       # Calibrated Go2 MJCF + decimated .msh meshes + head_camera site
│   │   │   └── b2/                        # Calibrated B2 (~60 kg) standalone MJCF + head_camera site
│   │   ├── robots.py                      # QuadRobotSpec (PD gains, head-camera grids, body collision spheres)
│   │   ├── obstacle_terrains.py           # PillarForest, ChicaneBlocks, StairsWithPillars, InvStairsWithPillars
│   │   ├── goal_command.py                # LocalGoalCommand (waypoint / desired direction + chaining + vis)
│   │   ├── terrain_map.py                 # DifferentiableTerrainMap (elevation + 2D ESDF + O(1) ray occlusion)
│   │   ├── quad_models.py                 # S/M/L/XL SpatialPerceptiveActor (2D Spatial Transformer + CrossAttn + Stacked GRU)
│   │   ├── quad_wm_env.py                 # QuadWorldModelEnv (ESDF obstacle barrier + tangent-flow bypass + stair FK)
│   │   ├── quad_learners.py               # QuadWorldModelLearner & QuadActorCriticLearner (R2D2 GRU burn-in)
│   │   ├── quad_exporter.py               # Self-contained ONNX + deploy_meta.json exporter for Orin Nano TensorRT
│   │   ├── env_cfgs.py                    # MuJoCo Warp flat, continuous-stair, and obstacle-avoidance env factories + training-only overrides
│   │   ├── curriculum.py                  # Terrain curriculum with tunable demotion threshold and graduation rule
│   │   └── quad_runner.py                 # QuadSuperMimicRunner (--runner.model-size {small,medium,large,xl})
│   ├── scripts/
│   │   ├── train_quad.py                  # CLI trainer for all 9 quadruped tasks
│   │   ├── eval_quad.py                   # WandB-free evaluator: ONNX parity + ESDF clearance + EGL .mp4 rollout
│   │   ├── probe_curriculum.py            # Runs a checkpoint in the training env and records P(promote / demote | terrain, level)
│   │   ├── reexport_onnx.py               # Re-exports a run's policy_quad_deploy.onnx from actor.pt (no simulator) and checks parity
│   │   ├── benchmark_model_sizes.py       # S/M/L/XL ONNX export parity & batch=1 latency benchmarker
│   │   ├── plot_local_report.py           # Zero-dependency standalone HTML report + multi-video viewer
│   │   └── train.py                       # Auto-routes SuperMimic-Quad-* tasks to train_quad.py
│   ├── tasks/__init__.py                  # Registers 9 quadruped tasks alongside upstream G1 tasks
│   ├── runners/supermimic_runner.py       # Safe offline checkpointing when WANDB_MODE=disabled
│   └── utils/logger.py                    # Multi-backend Logger: SwanLab / TensorBoard / JSONL / W&B
└── tests/
    └── test_quad_supermimic.py            # Unit tests for S/M/L/XL scaling, ESDF, ray occlusion, goal projection
```

---

## 2. Registered Quadruped Tasks (9 Tasks)

| Task ID | Robot | Mode | Command Interface (`cmd` 3D) | Forward Spatial Perception (`cam_scan`) |
| :--- | :--- | :--- | :--- | :--- |
| `SuperMimic-Quad-Flat-Go2` | Go2 (~15 kg) | `flat` | `[vx_b, vy_b, wz_b]` | `0D` (blind proprio) |
| `SuperMimic-Quad-Stairs-Go2` | Go2 (~15 kg) | `stairs` | `[vx_b, vy_b, wz_b]` | `[3, 20, 24]` (`1.38m × 1.14m @ 6cm`, `1440D`) |
| **`SuperMimic-Quad-Avoid-Go2`** | **Go2 (~15 kg)** | **`avoid`** | **`[u_goal_x_b, u_goal_y_b, v_des]`** | **`[3, 20, 24]` (`1.38m × 1.14m @ 6cm`, `1440D`)** |
| `SuperMimic-Quad-Flat-Go1` | Go1 (~12 kg) | `flat` | `[vx_b, vy_b, wz_b]` | `0D` |
| `SuperMimic-Quad-Stairs-Go1` | Go1 (~12 kg) | `stairs` | `[vx_b, vy_b, wz_b]` | `[3, 20, 24]` (`1440D`) |
| `SuperMimic-Quad-Avoid-Go1` | Go1 (~12 kg) | `avoid` | `[u_goal_x_b, u_goal_y_b, v_des]` | `[3, 20, 24]` (`1440D`) |
| `SuperMimic-Quad-Flat-B2` | B2 (~60 kg) | `flat` | `[vx_b, vy_b, wz_b]` | `0D` |
| `SuperMimic-Quad-Stairs-B2` | B2 (~60 kg) | `stairs` | `[vx_b, vy_b, wz_b]` | `[3, 24, 28]` (`1.62m × 1.38m @ 6cm`, `2016D`) |
| `SuperMimic-Quad-Avoid-B2` | B2 (~60 kg) | `avoid` | `[u_goal_x_b, u_goal_y_b, v_des]` | `[3, 24, 28]` (`2016D`) |

---

## 3. Multi-Size Model Family (`S / M / L / XL`) for Jetson Orin Nano 8GB

All 4 presets share the exact same ONNX input/output contract `(proprio [1,42], cmd [1,3], cam_scan [1,1440], h_in [1,D_h]) -> (actions [1,12], h_out [1,D_h])`:

| Model Size (`--runner.model-size`) | Deployed `SpatialPerceptiveActor` | Spatial Transformer + Cross-Attn | Stacked LayerNorm-GRU | Training `PerceptiveDynamics` (L40S only) | FP32 `.onnx` / FP16 TRT Size | ORT CUDA `batch=1` Median (L40S) | First-Batch Checkpoint (iters) | Eval Suite Success / Falls (n=240) | Pit Ascent `0.17 m` (L3) Success |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`small`** | **`0.837 M`** | `1` spatial block (`D=64`), `2` queries | `1 × 256` (`256D`) | `3.06 M` | `3.23 MB` / `1.61 MB` | `0.641 ms` | `2026-12-16_15-35-51` (2500) | `62%` [56, 68] / `17%` | `0%` |
| **`medium`** *(Recommended)* | **`3.501 M`** | `2` spatial blocks (`D=160`), `4` queries | `2 × 384` (`768D`) | `7.32 M` | `13.38 MB` / `6.69 MB` | `0.835 ms` | `2026-12-16_15-08-13` (4000) | `79%` [74, 84] / `1%` | `0%` |
| **`large`** | **`10.677 M`** | `4` spatial blocks (`D=256`), `6` queries | `3 × 512` (`1536D`) | `13.46 M` | `40.74 MB` / `20.37 MB` | `1.359 ms` | `2026-12-16_16-06-23` (2500) | `84%` [79, 88] / `3%` | `4%` (`17%` in 15 s) |
| **`xl`** *(Teacher Ceiling)* | **`24.637 M`** | `5` spatial blocks (`D=384`), `8` queries | `3 × 704` (`2112D`) | `21.49 M` | `93.96 MB` / `46.98 MB` | `1.130 ms` | `2026-12-17_11-18-11` (4000) | `90%` [86, 93] / `2%` | `21%` (`42%` in 15 s, `46%` falls) |

Notes: dynamics sizes are from each run's `run_config.json`; latency is ONNX Runtime CUDA on the L40S, **not** Orin Nano. On the Orin Nano with TensorRT 10.3 FP16 the GPU compute medians are S 0.34, M 0.61, L 0.99 and XL 1.32 ms; see §4 "Deploy and Benchmark on the Jetson Orin Nano". Eval columns come from the seeded suite in §4 (3 seeds × 80 trials, 95% Wilson interval in brackets); see §6 for the per-terrain breakdown. Training budgets differ (S/L 2500 iters, M/XL 4000), so L vs M is confounded. The earlier "Stairs+Pillars Speed Err / Falls" column came from the old single-tile eval and was dropped.

### Upgraded 3-Channel `6 cm` Spatial Perception & Differentiable ESDF Obstacle Avoidance
1. **3-Channel Spatial Map (`[3, 20, 24]` = `1440D`)**:
   - **Channel 0 (`elev_rel`)**: `(surface_z - base_z) / 1.5 ∈ [-1, 1]` (climbs stairs & slopes smoothly);
   - **Channel 1 (`obs_prob`)**: Non-climbable vertical obstacle probability `[0, 1]` (pillars, walls, blocks where vertical jump exceeds `max_stair_step_height + 6 cm`; strictly `0` on `≤17 cm` staircases);
   - **Channel 2 (`vis_mask`)**: O(1) geometric line-of-sight ray-occlusion & camera horizontal FOV mask `{0, 1}` cast from `head_cam_lever_m` (`[0.288, 0.010, 0.077] m`), masking out ground truth behind pillars and below steep descending stair risers so the stacked GRU learns genuine spatial memory.
2. **Local-Goal / Desired-Direction Interface (`cmd = [u_goal_x_body, u_goal_y_body, desired_speed_mps]`)**:
   - Onboard Orin Nano either passes a compass/corridor direction `[cos(ψ_des - ψ_odom), sin(ψ_des - ψ_odom), v_des]` or a `2–6 m` local waypoint vector scaled by `min(dist / 0.40, 1.0)`.
   - Inside `QuadWorldModelEnv` (`H=24` imagined steps), `cmd` is differentiably re-projected into the robot's turning body frame at every imagined step while **2D Signed Euclidean Distance Field (`ESDF`)** barriers + **tangent-flow bypass vectors** steer the robot smoothly around blocking pillars without dead-center local minima and bring it back onto the goal line after clearing the obstacle.

---

## 4. Common Training, Evaluation & Local Viewing Commands

### Train Multi-Size Stairs + Pillar Obstacle Avoidance (`SuperMimic-Quad-Avoid-Go2`)
```bash
cd /root/gpufree-data/ws/supermimic
export WANDB_MODE=disabled MUJOCO_GL=egl SWANLAB_LOG_DIR=/root/gpufree-data/swanlog

# Choose --runner.model-size from: small | medium | large | xl
CUDA_VISIBLE_DEVICES=0 uv run --no-sync src/supermimic/scripts/train_quad.py \
  SuperMimic-Quad-Avoid-Go2 \
  --num-envs 2048 \
  --runner.model-size medium \
  --runner.run-name go2_avoid_medium \
  --runner.logger-backend swanlab \
  --runner.max-iterations 4000 \
  --runner.archive-dir /root/gpufree-share/supermimic_quad/checkpoints
```

### Train a Blind Stair Gait with a Terrain-Prediction Head (`SuperMimic-Quad-Stairs-Go2`)
`--runner.actor-perception none` builds a blind actor (proprio + cmd + stacked GRU, ONNX inputs `proprio, cmd, h_in`); the world model and critic keep the privileged terrain map, and the swing-clearance reward still uses the true step height under each foot. `--runner.policy.terrain-pred-weight > 0` adds a training-only MLP head on the packed GRU state that regresses the privileged local height map on the world-model grid (`20 × 16 = 320` cells over `1.52 m × 1.2 m` @ 8 cm, target `(surface_z - base_z + 0.31) / 0.1`); the head is not exported. Logged as `Policy/terrain_pred_mse` and `Policy/terrain_pred_r2`.
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/supermimic/scripts/train_quad.py SuperMimic-Quad-Stairs-Go2 \
  --num-envs 2048 --runner.model-size medium \
  --runner.actor-perception none --runner.policy.terrain-pred-weight 0.1 \
  --runner.run-name go2_stairs_blind_medium_tp --runner.logger-backend swanlab \
  --runner.max-iterations 4000 --runner.archive-dir /root/gpufree-share/supermimic_quad/checkpoints
```
Stairs-task terrain names are misleading: `stairs_up_moderate` / `stairs_up_steep` are pyramids with the spawn on top (the robot descends first), `stairs_down_inv` is a pit (the robot ascends first).

### Train the Recommended Robust Camera Stair Policy (Rounds 4–7)
Medium camera actor with config D (the training env overrides below), gated camera fusion, per-episode map faults and camera dropout. About 39 min on the L40S, alone on the GPU (it needs about 30 GB). §6 "Round 4 summary", "Round 5 summary" and "Round 6 summary" explain the choices.

**Deployment checkpoint (since 2026-12-21):** `r7_camGFT003drop_D_s13` (`2026-12-20_21-20-21`), trained with the command below plus `--runner.policy.terrain-pred-weight 0.03 --env.seed 13`. It replaces `r6_camGFT003drop_D_s7` (`2026-12-18_18-27-08`, `--env.seed 7`): over eval seeds 0–5 it climbs the 17 cm pit within 8 s far more often (37 / 48 vs 24 / 48), keeps the camera-off fallback (12 cm pit 48 / 48 vs 42 / 48), and loses much less of the 17 cm climb under a 20 ms motor delay (54 % vs 4 %); s7 still has more 17 cm climbs given the full 15 s (46 / 48 vs 37 / 48). On the Orin Nano (2026-12-21) its TensorRT FP16 engine stays within 5.8e-3 of ONNX Runtime over a recorded 273-step 17 cm climb, at 0.61 ms GPU compute and 0.84 / 1.33 ms per control step (median / p99). §6 Round 7 / Round 8.

**Train many seeds and pick one.** Training seeds of this recipe differ much more than the recipe variants do. Over 8 seeds per variant, the 17 cm pit ascent with 15 s ranged from 0 to 24 of 24, and the 12 cm pit with the camera off from 5 to 23 of 24. The two abilities are uncorrelated across seeds, and the terrain head (0 or 0.03) makes no difference on average. To get a policy good on both:
- train about 8 seeds (`--env.seed N`);
- screen them on eval seeds 0–2 against the targets in §6 Round 6;
- confirm the pick on held-out eval seeds 3–5 (commands below).

Over Rounds 4–7, 2 of 24 seeds (s7, s13) passed the screen and the held-out check.
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/supermimic/scripts/train_quad.py SuperMimic-Quad-Stairs-Go2 \
  --num-envs 2048 --runner.max-iterations 12000 --runner.model-size medium --runner.actor-perception camera \
  --runner.train-env.cmd-lin-vel-x -0.5,1.0 --runner.train-env.cmd-rel-forward-envs 0.4 \
  --runner.train-env.demote-fraction 0.3 --runner.train-env.top-keep 3 \
  --runner.train-env.terrain-proportions 0.1,0.2,0.35,0.15,0.1,0.1 \
  --runner.actor-gated-fusion True --runner.cam-fault-probs 0.3,0.1 --runner.cam-dropout-prob 0.2 \
  --runner.run-name go2_stairs_cam_robust --runner.logger-backend swanlab \
  --runner.archive-dir /root/gpufree-share/supermimic_quad/checkpoints
```
- `--runner.cam-fault-probs OFFSET,NOISY`: share of episodes with a shifted / offset map (`cam_fault_z_m` 0.10, `cam_fault_xy_m` 0.06) and with a noisy map (`cam_fault_noise_m` 0.08 plus 5 % outliers).
- `--runner.cam-dropout-prob P`: share of episodes with a blank map, so the policy also walks without the camera.
- `--runner.actor-gated-fusion True`: `sigmoid(MLP(GRU output))` gate on the camera embedding.
- `--runner.policy.terrain-pred-weight W`: on a camera actor, W = 0.1 strengthens the blind fallback but costs 17 cm ascent (Round 4). W = 0.03 and W = 0 come out the same over 8 seeds each (Round 6).
- None of these change the ONNX inputs. Check a camera checkpoint with `scripts/eval_camera_robustness.sh <run dir>`; `CONDS="nominal camoff zup8 zdn8 noise8 xfwd6 lag2 lag4 kp08 kp12" OUT=robust2` adds motor delay (10 / 20 ms) and Kp, Kd ×0.8 / ×1.2 and prints the mean camera gate.
- Held-out check of a picked seed, for `s` in 3, 4, 5:
  - suite: `eval_quad.py SuperMimic-Quad-Stairs-Go2 --checkpoint-dir <run> --seed s --verify-onnx False --summary-path <run>/heldout/eval_suite_seed<s>.json`;
  - 15 s pit test: add `--terrain-cols 2, --terrain-levels 2,3 --num-steps 750 --summary-path <run>/heldout/pit15s_seed<s>.json`;
  - camera off and map 8 cm low: `--terrain-cols 2,3 --terrain-levels 2,3` with `--camera-off True` or `--cam-fault -0.08,0,0,0`, into `<run>/heldout/robust/{camoff,zdn8}_seed<s>.json`.

### Training-Only Env Overrides (`--runner.train-env.*`, Stairs / Flat tasks)
Applied by `train_quad.py` before the env is built and saved in `run_config.json` (`runner_cfg.train_env`); evaluation always uses the task's play config. Defaults change nothing.
- `cmd-lin-vel-x LO,HI`: forward-velocity command range. It replaces the `command_vel` curriculum, whose first stage sets `(-1.0, 1.0)`. Its later stages start at 120k env steps, and the runner takes one env step per iteration, so they are never reached.
- `cmd-rel-forward-envs P`: share of command segments that walk straight forward (default 0.2).
- `demote-fraction F`: demote when an env walked less than `F` × its commanded distance (mjlab: 0.5). Promotion is unchanged: walk more than `min(0.8 × commanded, 4 m)`.
- `top-keep K`: an env promoted past the top row goes to one of the `K` hardest rows. The mjlab default sends it to a random row, so a policy that always promotes sits at a mean level of only 4.67 / 7.
- `terrain-proportions a,b,...`: spawn share per column, in sub-terrain order (Stairs: flat, stairs_up_moderate, stairs_down_inv, stairs_up_steep, slopes, rough). Envs never change column during a run.
- `max-step-height H`: raises the step-height cap of the pit and steep-stair columns for training only.
- Dynamics randomization (all tasks; added 2026-12-20, Round 8):
  - `actuator-delay-lag LO,HI`: motor command delay in physics steps (5 ms each), e.g. `0,4` = 0–20 ms, through mjlab's actuator delay. Each physics step keeps the current lag with `actuator-delay-hold-prob` (default 0.9), otherwise draws a new one.
  - `pd-gain-scale LO,HI`: every actuator's Kp and Kd are scaled by independent draws from this range at each reset (`dr.pd_gains`).
  - `base-mass-add-kg LO,HI`: mass added to the base body at each reset (`dr.body_mass`, payload such as the Orin and a camera).
  - Before this, training randomized only foot friction, base COM, pushes and sensor noise.

Training-curriculum stairs: row `k` of 8 has difficulty `k / 7`. Pit steps are `0.03 + k/7 × 0.14 m` (L0 3 cm … L4 11 cm, L5 13 cm, L6 15 cm, L7 17 cm); steep-stair steps start at 6 cm, `0.06 + k/7 × 0.11 m` (L7 17 cm). Eval play mode has 4 rows (difficulty `k / 3`), so pit L2 ≈ 12 cm, steep L2 ≈ 13 cm, and L3 = 17 cm for both. With `max-step-height 0.20` the top training row is 20 cm for both columns (pit `0.03 + k/7 × 0.17`, 17 cm at about L6).

### Deploy and Benchmark on the Jetson Orin Nano
Tested on an Orin Nano 8GB developer kit (Super): JetPack 6 (L4T R36.5), TensorRT 10.3, power mode MAXN_SUPER. The navcore/tinynav stack was running on the device during the tests.

**Re-export older camera checkpoints first.** ONNX files exported before 2026-12-18 16:00 split q / k / v in the attention layers with a 5D `view` plus index (ONNX `Reshape` → `Gather`). TensorRT 10.3 builds that graph without error but computes wrong actions: on the first step the error was 0.5 for the medium camera actor and 2.5 for the large one, against actions of about ±4. FP16 and FP32 engines were equally wrong, and no builder optimization level fixed it. Blind actors were not affected.
- The model code now splits along the channel axis. The values are the same, so weights and training are unchanged.
- `reexport_onnx.py` rewrites a run's ONNX from `actor.pt` and checks the result against PyTorch and the previous file.
- All camera runs in `remote_logs/checkpoints/` and on the server (`logs/` and the archive) were re-exported on 2026-12-18. Runs trained with the new code export the fixed graph directly.
```bash
.venv/bin/python src/supermimic/scripts/reexport_onnx.py <run dir> [<run dir> ...]
```

Benchmark and parity check (`scripts/orin/`, needs only JetPack's TensorRT Python bindings and numpy on the device):
```bash
# 1. Record real actor inputs of one trial, e.g. a 17 cm pit climb (env 0 = L3, heading 0)
MUJOCO_GL=egl .venv/bin/python src/supermimic/scripts/eval_quad.py SuperMimic-Quad-Stairs-Go2 --checkpoint-dir <run> \
  --seed 0 --terrain-cols 2, --terrain-levels 3, --num-steps 750 --verify-onnx False --record-video False \
  --video-env 0 --record-inputs-path <work>/inputs/<label>.npz
# 2. <work>/models/<label>/policy_quad_deploy.onnx + scripts/orin/{bench_orin.sh,trt_replay.py} -> device, then on the device:
FP32_LABELS="<label>" bash bench_orin.sh <work>      # trtexec build + 15 s benchmark + recurrent replay
# 3. Back on the workstation: TensorRT actions vs ONNX Runtime over the whole replay
.venv/bin/python scripts/orin/compare_replay.py <run>/policy_quad_deploy.onnx <work>/inputs/<label>.npz <work>/results/replay_<label>_fp16.npz
```

Results (batch 1). GPU compute and host latency come from `trtexec`. The loop step is one Python control step in `trt_replay.py`: copy the inputs to the device, run the engine, copy the actions back, and feed `h_out` into `h_in`. The parity column is the largest action difference to ONNX Runtime FP32 over a recorded pit climb (231–398 steps, GRU state fed back; for the Avoid actor a climb out of the pit with pillars, for B2 a 22 cm pit); the actions span about ±4.

| Model | Actor params | GPU compute median / p99 (ms) | Host latency median (ms) | Loop step median / p99 (ms) | FP16 engine | Max action diff (mean) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stairs camera medium, recommended (`2026-12-20_21-20-21`, Round 7 s13), FP16 | 3.55 M | 0.61 / 0.61 | 0.63 | 0.84 / 1.33 | 7.8 MB | 5.8e-3 (9.0e-4) |
| Stairs camera medium, dynamics randomization (`2026-12-21_00-09-41`, Round 8 DR s1), FP16 | 3.55 M | 0.61 / 0.61 | 0.63 | 0.84 / 1.05 | 7.8 MB | 6.2e-3 (1.0e-3) |
| B2 stairs camera medium (`SuperMimic-Quad-Stairs-B2/2026-12-21_00-53-52`, 2016-D camera input), FP16 | 3.55 M | 0.62 / 0.63 | 0.65 | 0.85 / 1.03 | 7.8 MB | 8.4e-3 (9.5e-4) |
| Avoid camera medium, robust recipe (`SuperMimic-Quad-Avoid-Go2/2026-12-21_01-32-07`), FP16 | 3.55 M | 0.61 / 0.62 | 0.63 | 0.84 / 1.03 | 7.8 MB | 6.1e-3 (9.2e-4) |
| Stairs camera medium, Round 6 pick (`2026-12-18_18-27-08`), FP16 | 3.55 M | 0.61 / 0.61 | 0.63 | 0.85 / 1.32 | 7.8 MB | 9.4e-3 (9.9e-4) |
| Stairs camera medium, Round 5 pick (`2026-12-18_11-58-43`), FP16 | 3.55 M | 0.61 / 0.62 | 0.63 | 0.84 / 1.07 | 7.8 MB | 8.8e-3 (9.5e-4) |
| same, FP32 (TF32 allowed) | | 0.66 / 0.67 | 0.68 | 0.87 / 1.08 | 14.3 MB | 2.6e-3 (4.6e-5) |
| Stairs camera medium, fallback (`2026-12-17_23-30-42`), FP16 | 3.55 M | 0.61 / 0.62 | 0.63 | 0.84 / 1.04 | 7.8 MB | 6.1e-3 (9.4e-4) |
| Stairs camera large (`2026-12-18_01-02-35`), FP16 | 10.68 M | 0.99 / 0.99 | 1.01 | 1.23 / 1.56 | 21.6 MB | 2.4e-2 (1.5e-3) |
| Stairs blind medium (`2026-12-17_16-57-33`), FP16 | 1.99 M | 0.27 / 0.28 | 0.30 | – | 7.8 MB | – |
| Avoid small / medium / large / xl, FP16 | 0.84 / 3.50 / 10.68 / 24.64 M | 0.34 / 0.61 / 0.99 / 1.32 | 0.36 / 0.63 / 1.01 / 1.34 | – | 2.3 / 14.0 / 21.6 / 48.4 MB | – |

- At 50 Hz (20 ms per step) every model fits easily. The recommended medium camera actor takes under 1.1 ms per step at p99, including the copies.
- FP16 is only about 8 % faster than FP32 here, because batch-1 latency is dominated by kernel launches, not arithmetic; it halves the engine size. With the GRU state fed back, the FP16 error does not grow over a 300–400-step climb: the largest difference in the last 50 steps matches the first 50.
- The Avoid single-step parity was checked as well (FP16, at most 1.8e-3).
- The replay is open loop: recorded inputs, not a closed loop on the robot.
- Capturing the engine in a CUDA graph cut execute + sync from 0.70 to 0.45 ms in a quick test. The loop is already far inside the budget, so it is not used.

### Probe the Training Curriculum of a Checkpoint
```bash
.venv/bin/python src/supermimic/scripts/probe_curriculum.py SuperMimic-Quad-Stairs-Go2 \
  --checkpoint-dir logs/SuperMimic-Quad-Stairs-Go2/<TIMESTAMP> --terrain-cols 2,3 \
  --num-envs 1024 --num-steps 3000 --out <dir>/probe_curriculum
```
Spreads envs evenly over (column × level) cells, keeps them there, runs the training command distribution, and records each episode's promote / demote decision, walked and commanded distance, climb, fall, and command direction. It prints P(up), P(down), fall rate and P(up) for forward / backward commands per cell. Only `SpatialPerceptiveActor` checkpoints are supported; the v1 GRU checkpoint `2026-12-16_11-31-27` is not.

### Server Job Queue (`scripts/campaign_queue.sh`)
Each line of `/root/gpufree-data/campaign/queue.txt` is `name|min_free_gb|train_quad.py args`; lines can be appended while it runs. Up to `MAX_PARALLEL` (3) jobs run at once, and a job starts only when the GPU has `min_free_gb` free. Each job trains, then runs the seeded suite (seeds 0–2), a 15 s pit test (`pit15s_seed*.json`) and the curriculum probe (`probe_curriculum.json`) in its run dir. It retries twice after a CUDA OOM. State is in `campaign/state/`, the log in `campaign/queue.log`; `touch campaign/STOP` stops it after the running jobs.
- `ROBUST_CONDS="nominal camoff zup8 zdn8 noise8 xfwd6"` (or a subset) also runs the camera robustness eval of `scripts/eval_camera_robustness.sh` for those map conditions into `<run dir>/robust/`, so seeds can be screened without a local eval.
- `RUN_PROBE=0` skips the curriculum probe. It hits a Warp OOM when the next camera job is already training, and it does not help with picking seeds.
- With robustness results, every job is screened (`scripts/screen_seeds.py`, `<run dir>/screen.txt`, a `<job>: screen PASS|-` line in `queue.log`). `HELDOUT_IF_PASS=1` then runs `scripts/heldout_eval.sh` on a run that passes (eval seeds 3–5 into `<run dir>/heldout/`, logged as `<job>: held-out screen …`).
- Start it on the server from the `ws/supermimic` dir: `(ROBUST_CONDS="nominal camoff zup8 zdn8 noise8 xfwd6" RUN_PROBE=0 HELDOUT_IF_PASS=1 nohup bash /root/gpufree-data/campaign/campaign_queue.sh >> /root/gpufree-data/campaign/runner.out 2>&1 < /dev/null &)`.
- To restart the main loop without stopping running jobs, kill only the loop process (the `campaign_queue.sh` whose parent is PID 1 and that has no `train_quad.py` child). Running jobs keep their old job code; the new loop waits for GPU memory before it starts the next one.
- A job's args may start with a task id (`SuperMimic-Quad-Stairs-B2`, `SuperMimic-Quad-Avoid-Go2`); the default is `SuperMimic-Quad-Stairs-Go2`. Avoid jobs evaluate the pit test on column 3 and robustness on columns 0 (pillars) and 3 (pit), and are not screened.
- `campaign_queue.sh` writes its PID to `campaign/loop.pid`; `scripts/campaign_restart_loop.sh` (installed as `campaign/restart_loop.sh`) restarts only that loop. Killing the loop re-parents its job subshells to PID 1, so never pick the loop by "parent is PID 1" after killing anything.
- Screen any run dirs by hand: `python3 scripts/screen_seeds.py <run dirs>` (eval seeds 0–2) or `--heldout` (seeds 3–5); `--json` writes the rows.
- Watch the queue from the workstation: `bash scripts/watch_campaign.sh` prints one line per event (job start, trained, done with its screening row, held-out result, failure, OOM, a training log idle for 20 min, queue empty) and one `STATUS` line with training progress when it starts. `WATCH_MAX_S=1560` makes it exit within about 28 min (one poll interval later), so it ends before a 30 min monitor timeout. It keeps its place in `queue.log` in `~/.cache/supermimic_watch/`.

### Evaluate a Checkpoint (seeded multi-terrain trial suite)
Every env runs one trial from a fixed grid of cases: terrain columns × play-mode levels × headings (Avoid default `5 × {2,3} × 8 = 80` envs; Stairs `6 × {2,3} × 8 = 96`). Terrain, spawns, goals and sensor noise depend only on `--seed`, so different checkpoints face identical scenarios. Avoid play-mode columns: `0 pillars`, `1 chicane_blocks`, `2 stairs_with_pillars` (descent), `3 inv_stairs_with_pillars` (ascent out of a pit), `4 clean_stairs` (descent). Stairs columns: `0 flat`, `1 stairs_up_moderate` (descent), `2 stairs_down_inv` (pit ascent), `3 stairs_up_steep` (descent), `4 slopes`, `5 rough`. Play mode has 4 rows, so `level 3` = difficulty 1.0. Velocity-command tasks reach the same goals through a heading controller (`vx = v·max(cos e, 0)`, `wz = clip(1.5 e, ±1)`; disable with `--twist-goal-controller False`) and also report `vel_err_mps_mean`; blind actors are detected from `run_config.json`. Videos use a steep tracking camera (`--video-elevation-deg -60 --video-distance-m 3.5`), because the task's default -22° view is blocked by stair blocks inside pits. A trial ends on reaching the goal (`3.6 m`, radius `0.4 m`), a fall, another termination, or the time limit (`--num-steps 400` = 8 s).
```bash
MUJOCO_GL=egl uv run --no-sync src/supermimic/scripts/eval_quad.py \
  SuperMimic-Quad-Avoid-Go2 \
  --checkpoint-dir logs/SuperMimic-Quad-Avoid-Go2/<TIMESTAMP> \
  --seed 0 --cmd-vx 0.85 \
  --summary-path logs/SuperMimic-Quad-Avoid-Go2/<TIMESTAMP>/eval_suite_seed0.json \
  --video-env 56 --video-path logs/SuperMimic-Quad-Avoid-Go2/<TIMESTAMP>/eval_inv_stairs_L3.mp4
# Subsets use Python tuple syntax: --terrain-cols 0,2 --terrain-levels 3,
# Legacy single case: --terrain-col 2 --terrain-level 3 (8 headings on that tile)
```
Dynamics mismatch at eval time: `--actuator-delay-lag N` (fixed delay, N × 5 ms), `--pd-gain-scale S`, `--base-mass-add-kg M`. For gated camera actors every per-trial record has `gate_mean`, the mean of the camera gate over the trial (1 = the whole camera embedding reaches the decoder, 0 = none), and the summary has its average.
The summary JSON holds `overall`, `by_terrain`, and `by_terrain_level` blocks (success / clean-success / fall / collision rates, time to goal, speed ratio, path efficiency, clearance quantiles), and `<summary>_per_env.jsonl` holds one record per trial. Env index of a case = `col_idx * (n_levels * n_headings) + level_idx * n_headings + heading_idx`.

### Pull All Checkpoints, ONNX Models, Rollout MP4s & Offline HTML Reports to Local Workstation
```bash
~/Code/supermimic/scripts/pull_logs.sh 30431 root@120.209.70.195
```
(Or sync to SwanLab cloud directly from the server: `swanlab login` then `swanlab sync /root/gpufree-data/swanlog/run-* -p supermimic-quad`.)

---

## 5. Local Real-Time Interactive Navigation Simulator (`nav_sim/`)

Run the trained Jetson-Orin-Nano ONNX policies (`Medium 3.50M` / `Large 10.68M` / `Small 0.84M`) interactively on a local workstation (CPU `onnxruntime` `< 0.6 ms` @ 50 Hz + MuJoCo 4.1+ physics) inside a `14m × 10m` multi-zone inspection facility (coral pillar forest, chicane blocks, and 6-step ascending/descending staircase with obstacle pillars on the stairs/mezzanine):

```bash
# 1. Native desktop OpenGL window (recommended outside Antigravity)
~/Code/supermimic/scripts/run_local_nav_sim.sh

# 2. Local browser WebViewer (http://localhost:8090)
~/Code/supermimic/scripts/run_local_nav_sim.sh --web
```

- **Click-to-Go Waypoint Navigation**: Click or drag anywhere on the 2D Top-Down Facility Map (or click preset mission targets) to command a target waypoint; Go2 automatically weaves around pillars and climbs/descends stairs to dock at the beacon.
- **WASD / Arrow-Key Assisted Teleop**: Press `W/A/S/D` or Arrow keys (or hold the virtual D-pad buttons) to steer desired compass heading while local obstacle avoidance remains active (`Space` toggles emergency stop).
- **Autonomous 5-Point Patrol Loop**: Switch `Nav Mode` to `Auto 5-Point Patrol Loop` (or click `Patrol Loop`) for continuous multi-station facility inspection.
- **Hot-Swap ONNX Models & Live 3-Ch Camera HUD**: Switch `Medium (3.50M)` / `Large (10.68M)` / `Small (0.84M)` on the fly, toggle stereo depth noise, and inspect live `[elev_rel, obs_prob, vis_mask]` head-camera perception in both the 2D heatmap and 3D viewport point cloud.

---

## 6. Evaluation & Experiment Log

### 2026-12-17 — First batch, `SuperMimic-Quad-Avoid-Go2` S/M/L/XL, seeded eval suite (local RTX 3050 Ti)
- Protocol: `eval_quad.py` defaults (5 terrain columns × levels {2, 3} × 8 headings = 80 trials, goal `3.6 m`, `v_des = 0.85 m/s`, `8 s` limit, noisy camera), seeds `0, 1, 2` → 240 trials per model, 24 per terrain@level. Results: `remote_logs/local_eval_seed{0,1,2}/` (`*_summary.json`, `*_per_env.jsonl`, seed-0 videos of env 0), plus a 15 s pit-ascent re-test in `remote_logs/local_eval_inv_stairs_L3_15s/` (24 trials per model, videos of heading 0).
- Success rate % per terrain@level (each cell n = 24):

| Terrain @ level | S | M | L | XL |
| :--- | :--- | :--- | :--- | :--- |
| pillars L2 / L3 | 100 / 100 | 92 / 100 | 100 / 96 | 96 / 96 |
| chicane_blocks L2 / L3 | 92 / 92 | 88 / 79 | 92 / 88 | 92 / 96 |
| stairs_with_pillars (descent) L2 / L3 | 100 / 67 | 96 / 96 | 100 / 100 | 100 / 100 |
| clean_stairs (descent, ≤ 0.17 m) L2 / L3 | 62 / 8 | 100 / 96 | 100 / 62 | 100 / 100 |
| inv_stairs_with_pillars (pit ascent) L2 / L3 | 0 / 0 | 46 / 0 | 96 / 4 | 100 / 21 |

- Findings:
  1. Obstacle avoidance (pillars, chicane) is near-solved at every size; collision rate ≤ 6 %, size differences are within noise.
  2. S falls on descents with tall steps (clean_stairs L3: 92 % falls).
  3. **Ascending 0.17 m steps out of a pit is the weak spot for every size.** With a 15 s limit: S 0 %, M 0 % (it stands in front of the first riser, see video), L 17 %, XL 42 % but 46 % falls. This matches training: `inv_stairs_with_pillars` had the lowest curriculum level for every size (0.8 / 2.6 / 2.8 / 4.1 of 7).
  4. Bigger models walk slower (speed ratio 0.99 → 0.85; median time to goal 3.78 s → 4.26 s).
  5. L trained only 2500 iters; its slow, partly failing clean_stairs L3 (62 %) is probably under-training, not capacity.
- Caveats: the collision metric uses ESDF body spheres on a 4 cm grid, not physical contact; MuJoCo Warp is not fully deterministic; ascent is only tested as climbing out of a pit; each run keeps only its final checkpoint.

### Local workstation setup (slow PyPI)
Downloads from `files.pythonhosted.org` ran at ~100 KB/s here. Install the locked environment from a domestic mirror without touching `uv.lock` (hashes still verified):
```bash
uv venv --python 3.13 .venv   # if .venv does not exist yet
uv export --frozen --format requirements-txt --no-emit-project --no-emit-package mjlab --no-dev -o /tmp/req.txt
# warp-lang (linux) is locked to pypi.nvidia.com: move its block from /tmp/req.txt into /tmp/req_warp.txt
uv pip install --python .venv/bin/python --no-deps --require-hashes --index-url https://mirrors.cloud.tencent.com/pypi/simple -r /tmp/req.txt
uv pip install --python .venv/bin/python --no-deps --require-hashes --index-url https://pypi.nvidia.com/ -r /tmp/req_warp.txt
uv pip install --python .venv/bin/python --index-url https://mirrors.cloud.tencent.com/pypi/simple "onnxruntime>=1.19.0"
uv pip install --python .venv/bin/python --no-deps -e ../mjlab_research -e .
```
Tencent and Aliyun mirrors ran at ~13 MB/s; the Tsinghua mirror returned 403. `onnxruntime` is only in mjlab's dev group but `eval_quad.py` needs it for the ONNX parity check.

### 2026-12-17 — Round 2: blind medium stair gait on `SuperMimic-Quad-Stairs-Go2`
- Goal: learn the stair gait first without the camera; perception comes back later (e.g. as terrain prediction).
- `scripts/run_stairs_blind_medium.sh` on the L40S trains two runs concurrently, 2048 envs, 4000 iters, `--runner.actor-perception none`:
  - `go2_stairs_blind_medium_tp`: terrain head, `policy.terrain_pred_weight = 0.1`;
  - `go2_stairs_blind_medium_notp`: ablation without the head.
- The deployed blind medium actor has 1.988 M params (ONNX inputs `proprio [1,42]`, `cmd [1,3]`, `h_in [1,768]`); the training-only head adds a 320-cell output.
- After training, the script runs the seeded suite (seeds 0, 1, 2, Stairs columns × levels {2, 3} × 8 headings = 96 trials each) on both runs and on the v1 perceptive Stairs checkpoint `2026-12-16_11-31-27` as a reference. Seed 0 films the L3 pit ascent (env 40). Logs go to `/root/gpufree-data/round2_logs/`.
- A 40-iteration smoke run on 2026-12-17 checked training, ONNX export (ONNX/PyTorch max diff 8e-7) and eval end to end; its log dir was deleted.
- Runs (pulled to `remote_logs/checkpoints/SuperMimic-Quad-Stairs-Go2/`): `2026-12-17_16-09-17` = tp (with head), `2026-12-17_16-10-49` = notp (no head). Each took about 12 min while running concurrently; GPU memory for both together was about 10 GB.
- Success rate % pooled over seeds 0–2 (n = 288 per model overall, 24 per terrain@level):

| Terrain @ level | tp (blind + head) | notp (blind) | v1 perceptive (`11-31-27`) |
| :--- | :--- | :--- | :--- |
| overall | 82 [77, 86] | 86 [82, 90] | 77 [72, 81] |
| flat, stairs_up_moderate, slopes, rough (L2 & L3) | 100 | 100 | 100 |
| stairs_up_steep (descent ≤ 0.17 m) L2 / L3 | 100 / 67 | 100 / 67 | 50 / 42 |
| stairs_down_inv (pit ascent) L2 / L3 | 21 / 0 | 67 / 0 | 29 / 0 |
| fall rate overall | 3 % | 4 % | 14 % |

- Findings:
  1. Turning off the actor's perception did not hurt; both blind runs beat the v1 perceptive Stairs checkpoint, mostly on steep descents (83 % vs 46 %, falls 17 % vs 54 %).
  2. Pit ascent is still the bottleneck: 0 % at L3 (0.17 m risers) for every model.
  3. The terrain head did not help in this run. At pit L2 it was worse (21 % vs 67 %; the tp failures climb partway, median dz 0.37 m, then time out). Training curves and curricula of tp and notp are almost identical, though, and there is only one training seed per arm, so the head's effect is not separated from run-to-run noise. Head fit: R² fell from 0.64 to 0.39 as the curriculum got harder (RMSE about 8.7 cm).
  4. Training is not converged. At 4000 iters the curriculum was still climbing: mean terrain level 2.9 / 7, pit level 2.1 / 7. That means pit steps seen in training are about 7 cm, so 12–17 cm ascents are out of distribution.
- Pit-ascent videos rendered with the steep camera: `video_pit_ascent_L{2,3}_h0.mp4` in both run dirs. The `eval_pit_ascent_L3.mp4` files rendered on the server used the old camera and show only stair blocks.

### 2026-12-17 — Round 3: longer blind medium stair-gait training (12000 iters, 2 training seeds per arm)
- Why: Round 2 stopped while the curriculum was still climbing. It also had only one training seed per arm, so the terrain head's effect was not separated from noise.
- `scripts/run_stairs_blind_round3.sh` trains four runs on the L40S, 12000 iters each, 2048 envs, `--runner.actor-perception none`:
  - `go2_stairs_blind_m_notp_s{1,2}`: no terrain head;
  - `go2_stairs_blind_m_tp003_s{1,2}`: terrain head with `policy.terrain_pred_weight = 0.03`, lower than Round 2's 0.1 to reduce interference with gait learning.
  - Training seeds come from `--env.seed {1,2}` (the train logs confirm `Environment seed 1 / 2`).
- Each run is then evaluated with the seeded suite (seeds 0, 1, 2). Seed 0 films pit L3 heading 0 (env 40) and seed 1 films pit L2 heading 0 (env 32). Logs: `/root/gpufree-data/round3_logs/`, driver logs `/root/gpufree-data/round3_driver.log` and `round3b_driver.log`.
- GPU memory and time:
  - One medium run at 2048 envs takes about 15 GB on the L40S, so at most 3 runs fit at once. On the first launch `tp003_s2` died with a Warp CUDA out-of-memory error at env creation (log kept as `round3_logs/go2_stairs_blind_m_tp003_s2.oom.log`). The script now caps concurrency with `MAX_PARALLEL` (default 3) and can rerun one run with `ONLY=<name>`; `tp003_s2` was rerun alone afterwards.
  - Three concurrent runs took 55–57 min each; `tp003_s2` alone took 21 min. Running three at once is only about 10 % faster in total than running them one after another, so the GPU is saturated by a single run.
  - `--runner.save-interval 1000` overwrites the same `actor.pt`, so only the final (12000-iter) checkpoint exists.
- Runs (pulled to `remote_logs/checkpoints/SuperMimic-Quad-Stairs-Go2/`): `2026-12-17_16-56-01` = notp_s1, `2026-12-17_16-57-33` = notp_s2, `2026-12-17_16-59-06` = tp003_s1, `2026-12-17_18-09-00` = tp003_s2.
- Success rate % pooled over eval seeds 0–2 (n = 288 per run overall, 24 per terrain@level). The 15 s row is a separate pit-only eval (see below), n = 24 per cell.

| Terrain @ level | notp_s1 | notp_s2 | tp003_s1 | tp003_s2 | Round 2 notp (4000 iters) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| overall | 81 [76, 85] | 94 [90, 96] | 91 [87, 94] | 91 [87, 94] | 86 [82, 90] |
| flat, stairs_up_moderate, rough (L2 & L3) | 100 | 100 | 100 | 100 | 100 |
| slopes L2 / L3 | 100 / 92 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| stairs_up_steep (descent ≤ 0.17 m) L2 / L3 | 79 / 58 | 100 / 83 | 100 / 96 | 100 / 100 | 100 / 67 |
| stairs_down_inv (pit ascent) L2 / L3, 8 s | 42 / 0 | 100 / 42 | 100 / 0 | 96 / 0 | 67 / 0 |
| pit ascent L2 / L3, 15 s | 42 / 21 | 100 / 62 | 100 / 4 | 96 / 0 | 83 / 0 |
| fall rate overall | 5 % | 1 % | 0 % | 0 % | 4 % |
| speed ratio (reached trials) | 0.87 | 0.88 | 0.92 | 0.89 | 0.95 |

- Pooled per arm (both training seeds; n = 576 overall, 96 steep descent, 48 per pit level):

| Arm | Overall | Steep descent (falls) | Pit L2 | Pit L3 (8 s) |
| :--- | :--- | :--- | :--- | :--- |
| notp | 87 % [84, 90] | 80 % (15 %) | 71 % | 21 % |
| tp003 | 91 % [89, 93] | 99 % (1 %) | 98 % | 0 % |

- Findings:
  1. Training 3× longer helped. Three of the four runs reach 91–94 % overall (Round 2: 82–86 %). Pit ascent at L2 (about 12 cm steps) is solved by three runs (96–100 %), and steep-descent falls dropped.
  2. The two notp seeds differ a lot: 81 vs 94 % overall, pit L2 42 vs 100 %, steep L3 58 vs 83 %. notp_s1 mostly fails on diagonal approaches to the pit. The confidence intervals above cover eval noise only, not seed-to-seed variance, and two seeds per arm cannot measure that variance.
  3. With the terrain head (weight 0.03) both seeds were consistent: at least 96 % on steep descent and pit L2, and no falls. But neither tp seed climbs out of the L3 pit (0–4 % even with 15 s). In the videos they climb 2–3 of the 17 cm steps and then stall in place until the time limit. notp_s2 is the only run that climbs the L3 pit: 42 % in 8 s and 62 % in 15 s, slowly (median 7.1 s). So the head seems to make the gait more reliable at difficulties seen in training, but it did not help with 17 cm steps. With two seeds per arm this is a tendency, not a firm result.
  4. The curriculum reached its equilibrium, which is low for the pit. Mean terrain level peaked at about 5.1 / 7 near iter 8000 and settled at about 4.5 by 12000; the pit level ended at 4.6–4.7 / 7. The curriculum probe below shows what that means: pit promotion collapses above 11 cm, so pit envs spend only 6–38 % of their time on 15–17 cm rows and 0–8 % on 17 cm. (Corrected 2026-12-17: an earlier version of this entry said training never reaches 17 cm. That was based on the mean level alone. A policy that always promotes would also show a mean of 4.67, because mjlab sends envs that pass the top row to a random row.)
  5. The terrain head's fit got worse as the terrain got harder: R² 0.5–0.64 early, 0.18–0.21 at the end (MSE 3.1–3.7 in (0.1 m)² units, RMSE about 18–19 cm).
  6. Longer-trained policies walk slower: speed ratio 0.87–0.92 vs 0.95 in Round 2.
- 15 s pit re-test command (per run, seeds 0–2): `eval_quad.py SuperMimic-Quad-Stairs-Go2 --checkpoint-dir <run> --seed <s> --terrain-cols 2, --terrain-levels 2,3 --num-steps 750 --verify-onnx False`. Results and videos (`<run>_pit_L3_h0_15s.mp4`, seed 0 env 8 = L3 heading 0) are in `remote_logs/round3_pit15s/` (server: `/root/gpufree-data/round3_pit15s/`). The env count differs from the 8 s suite, so spawns differ too.
- Current best blind Stairs checkpoint: `2026-12-17_16-57-33` (notp_s2), the only one that climbs 17 cm steps. tp003_s2 (`2026-12-17_18-09-00`) is the most reliable up to 12 cm.

### 2026-12-17 — Curriculum probe of the Round 2/3 blind checkpoints
- Question: why does pit ascent stop improving? Is the pit curriculum stuck, and what makes promotion fail?
- Method: `probe_curriculum.py` on the five blind medium checkpoints, pit and steep columns, all 8 training rows, 1024 envs × 3000 steps (about 192 episodes per cell), training command distribution, levels held fixed. Data: `remote_logs/probe_curriculum/<run>.{json,jsonl,log}`.
- Pit (`stairs_down_inv`) P(promote) per training row (step height):

| Run | L3 (9 cm) | L4 (11 cm) | L5 (13 cm) | L6 (15 cm) | L7 (17 cm) | L5 / L6 / L7, forward commands | L5 / L6 / L7, backward commands |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R3 notp_s1 | 0.64 | 0.45 | 0.22 | 0.10 | 0.05 | 0.26 / 0.11 / 0.00 | 0.29 / 0.12 / 0.00 |
| R3 notp_s2 | 0.76 | 0.64 | 0.43 | 0.23 | 0.09 | 0.79 / 0.52 / 0.23 | 0.25 / 0.14 / 0.04 |
| R3 tp003_s1 | 0.74 | 0.59 | 0.37 | 0.14 | 0.04 | 0.74 / 0.28 / 0.02 | 0.08 / 0.02 / 0.08 |
| R3 tp003_s2 | 0.74 | 0.60 | 0.26 | 0.05 | 0.02 | 0.41 / 0.07 / 0.02 | 0.08 / 0.03 / 0.02 |
| R2 notp | 0.70 | 0.43 | 0.18 | 0.02 | 0.02 | 0.30 / 0.02 / 0.00 | 0.10 / 0.02 / 0.00 |

- Findings:
  1. Pit promotion collapses above 11 cm, so the pit curriculum settles around L4–L5 (11–13 cm). The stationary distribution implied by these rates (including mjlab's rule that an env passing the top row goes to a random row) has a mean of 4.3–5.2. That matches the logged pit levels (4.6–4.7), so the probe reproduces training.
  2. Pit envs spend 6–38 % of their time on 15–17 cm rows and 0–8 % on 17 cm. notp_s2 has the most (38 %), and it is also the only run that climbs the eval L3 pit.
  3. Backward commands are a large part of the failures. Training samples `vx ∈ (−1, 1)`, so over a third of command segments walk backward. On 13–15 cm pit steps, backward episodes promote far less often than forward ones (for notp_s2 at L5: 0.25 vs 0.79). Deployment only needs forward climbing.
  4. Steep descent at 17 cm (L7): P(promote) is 0.63–0.74 with 19–29 % falls for the Round 3 runs, and 0.42 with 71 % falls for Round 2 notp.
- Consequence for training: push more pit experience onto 13–17 cm steps and stop spending it on backward climbs. These are the Round 4 changes below.

### 2026-12-17/18 — Round 4: curriculum / command fixes and perception variants (overnight campaign, 19:09–08:52)
- Server job queue `scripts/campaign_queue.sh`, queue file `/root/gpufree-data/campaign/queue.txt`, job logs `/root/gpufree-data/campaign/logs/`. All jobs use 2048 envs and 12000 iters, and medium actors unless marked large (`L`) or longer (`24k`). Each is evaluated with the seeded suite, the 15 s pit test and the curriculum probe.
- Config `D` = `B` + `C`:
  - `B` (commands): `--runner.train-env.cmd-lin-vel-x -0.5,1.0 --runner.train-env.cmd-rel-forward-envs 0.4`;
  - `C` (curriculum): `--runner.train-env.demote-fraction 0.3 --runner.train-env.top-keep 3 --runner.train-env.terrain-proportions 0.1,0.2,0.35,0.15,0.1,0.1` (pit share 0.25 → 0.35).
- Queue (as of 20:40; edited while running, see `campaign/queue.log`): `r4_blind_D_s{1,2}`, `r4_blind_B_s1` (commands only), `r4_cam_D_s{1,2}` (camera actor), `r4_blind_DL1_s{1,2}` and `r4_blind_DL2_s1` (stair-edge swing clearance, below), `r4_tp01_D_s1`, `r4_tp003_D_s1` (terrain head 0.1 / 0.03), `r4_blindL_D_s1` (large blind actor), the camera variants below, `r4_camL_D_s1` (large camera actor), `r4_camDrop_D_s1` (camera + dropout 0.2), `r4_cam_D_24k_s1` (24000 iters), `r4_camGFdrop_D_s{1,2}` (gate + faults + dropout, no head), `r4_camL_D_s2`, `r4_camGFT003drop_D_s1` (as camGFTdrop with head weight 0.03). `r4_blind_C_s1` and `r4_blind_E_s1` (training step cap 0.20 m) were dropped after the first results.
- New reward option:
  - `--runner.rewards.swing-clearance-target-stairs` overrides the stair swing-clearance target (Go2: 0.10 m).
  - `--runner.rewards.swing-clearance-lookahead-m` makes a swinging foot also clear the terrain that far ahead of it along its horizontal velocity, so the penalty sees a riser before the foot is over it.
  - L1 = 0.12 m target / 0.06 m lookahead; L2 = 0.15 m / 0.10 m.
- New camera-actor option: `--runner.cam-dropout-prob P` blanks the camera map (every cell reads as occluded) in a share P of episodes, so one policy walks with or without the camera. `eval_quad.py --camera-off True` evaluates a camera actor blind.
- GPU memory: camera medium runs need about 30 GB at peak (policy BPTT through the spatial encoder) and then hold about 43 GB in PyTorch's cache. The first attempt of `r4_cam_D_s1` hit a CUDA OOM next to two blind runs, so camera jobs now need 32 GB free and train alone (about 37 min). Probes that run while a camera job holds the GPU hit a Warp OOM (`r4_blind_D_s2`, `r4_blind_B_s1`, `r4_cam_D_s{1,2}`, `r4_blind_DL2_s1`, `r4_camL_D_s1`); the first five were rerun at 02:40 while only the large camera run was training (about 3 min each), and the remaining camera runs at the end of the campaign (08:44–08:52).
- First results (pooled eval seeds 0–2, n = 288 per run; pit 15 s n = 24 per level):

| Run | Overall | Falls | Steep L2 / L3 | Pit L2 / L3, 8 s | Pit L2 / L3, 15 s | Speed ratio | Pit level at end / share on top 2 rows |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R3 notp_s1 | 81 [76, 85] | 5 % | 79 / 58 | 42 / 0 | 42 / 21 | 0.87 | 4.6 / – |
| R3 notp_s2 | 94 [90, 96] | 1 % | 100 / 83 | 100 / 42 | 100 / 62 | 0.88 | 4.7 / – |
| r4_blind_D_s1 (`2026-12-17_19-12-49`) | 90 [86, 93] | 1 % | 92 / 96 | 96 / 0 | 100 / 33 | 0.87 | 4.6 / 16 % |
| r4_blind_D_s2 (`2026-12-17_19-15-21`) | 87 [82, 90] | 3 % | 92 / 75 | 75 / 4 | 100 / 0 | 0.93 | 4.8 / 24 % |
| r4_blind_B_s1 (`2026-12-17_19-17-55`) | 89 [85, 92] | 2 % | 100 / 71 | 92 / 4 | 92 / 17 | 0.86 | 4.2 / – |

  - The curriculum and command changes did not change pit ascent at 17 cm: 0–33 % with 15 s, the same range as Round 3.
  - With top-keep, the steep-descent column now spends 81 % of the time on its two hardest rows, but the pit only 16–24 %. Pit promotion itself stays rare above 11 cm, so the limit looks like climbing ability, not the curriculum rule.
- Camera actor (`r4_cam_D_s{1,2}`, `2026-12-17_20-20-56` / `2026-12-17_21-00-27`, same config D):

| Run | Overall | Falls | Steep L2 / L3 | Pit L2 / L3, 8 s | Pit L2 / L3, 15 s | Speed ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| r4_cam_D_s1 | 95 [92, 97] | 0 % | 100 / 100 | 100 / 46 | 100 / 50 | 0.90 |
| r4_cam_D_s2 | 94 [91, 96] | 0 % | 100 / 100 | 100 / 29 | 100 / 58 | 0.88 |

  - With the same config and budget, the camera actor beats the blind one on both seeds:
    - overall 94–95 % vs 87–90 %;
    - no falls;
    - steep descent 100 / 100;
    - 17 cm pit ascent 54 % with 15 s (26 / 48), against 17 % (8 / 48) for blind D.
  - The two camera seeds agree closely, unlike the blind ones.
- Robustness of the plain camera actor (`r4_cam_D_s1`), `scripts/eval_camera_robustness.sh <run dir>` (writes `<run dir>/robust/`). Pit and steep columns, levels 2–3, seeds 0–2, n = 24 per cell; success %, falls in brackets:

| Map condition | Pit L2 | Pit L3 | Steep L2 | Steep L3 |
| :--- | :--- | :--- | :--- | :--- |
| nominal | 100 | 50 | 100 | 100 |
| camera off (`--camera-off True`) | 0 | 0 | 92 (4) | 62 (33) |
| map 8 cm too high (`--cam-fault 0.08,0,0,0`) | 100 | 54 (17) | 100 | 92 |
| map 8 cm too low (`--cam-fault -0.08,0,0,0`) | 4 | 0 | 100 | 96 (4) |
| noisy map, 8 cm + outliers (`--cam-fault 0,0,0,0.08`) | 100 | 50 | 100 | 100 |
| map shifted 6 cm forward (`--cam-fault 0,0.06,0,0`) | 100 | 38 (4) | 100 | 100 |

  - `r4_cam_D_s2` gives the same picture (pit L2 / L3; steep L2 / L3):
    - nominal 100 / 33, 100 / 100;
    - camera off 0 / 0, 100 / 100;
    - map 8 cm low 17 / 0, 100 / 100;
    - map 8 cm high 100 / 29, 96 / 62 (21 % falls);
    - noisy 100 / 38, 100 / 100;
    - shifted 6 cm forward 100 / 25, 100 / 92.
  - The plain camera actor depends on the map completely for climbing. Without the camera, or with a map 8 cm too low, it does not climb even the 12 cm pit that blind actors climb 96–100 % of the time.
  - This is the failure mode Miki et al. 2022 address with the gate and the fault noise model; the `r4_camGF*` runs test that fix.
- Stair-edge swing clearance (blind, config D), a negative result:

| Run | Overall | Falls | Steep L2 / L3 | Pit L2 / L3, 8 s | Pit L2 / L3, 15 s | Pit level at end / top-2 share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| r4_blind_DL1_s1 (0.12 m / 0.06 m) | 86 [82, 90] | 1 % | 100 / 79 | 54 / 0 | 54 / 0 | 3.7 / 3 % |
| r4_blind_DL1_s2 (0.12 m / 0.06 m) | 85 [80, 89] | 3 % | 100 / 54 | 71 / 0 | 83 / 0 | 3.6 / 2 % |
| r4_blind_DL2_s1 (0.15 m / 0.10 m) | 85 [80, 88] | 2 % | 71 / 54 | 92 / 0 | 100 / 0 | 3.7 / 3 % |

  - The higher clearance target with lookahead lowered the pit curriculum (3.6–3.7 vs 4.6–4.8) and removed 17 cm pit ascent entirely. Not pursued further.

- Terrain head on the blind actor with config D (the perception-weight sweep):

| Run | Overall | Falls | Steep L2 / L3 | Pit L2 / L3, 8 s | Pit L2 / L3, 15 s | Pit level at end / top-2 share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| r4_blind_D (no head), s1 / s2 | 90 / 87 | 1 / 3 % | 92 / 96, 92 / 75 | 96 / 0, 75 / 4 | 100 / 33, 100 / 0 | 4.6 / 16 %, 4.8 / 24 % |
| r4_tp003_D_s1 (weight 0.03, `2026-12-18_00-12-56`) | 89 [84, 92] | 1 % | 100 / 83 | 83 / 0 | 96 / 4 | 3.7 / 3 % |
| r4_tp01_D_s1 (weight 0.1, `2026-12-18_00-10-24`) | 85 [81, 89] | 2 % | 92 / 83 | 50 / 0 | 50 / 0 | 3.2 / 1 % |

  - As in Round 2, the terrain head on a blind actor did not help pit ascent. A larger weight lowered the pit curriculum further (3.2 at 0.1, 3.7 at 0.03, 4.6–4.8 without the head).
  - This holds for single seeds only. Across Rounds 2–4 there is no run in which the blind terrain head helped climbing.

- Large blind actor, `r4_blindL_D_s1` (`2026-12-18_00-53-32`): config D, `--runner.model-size large`, 5.25 M actor params (medium blind: 1.99 M). It took 87 min next to the large camera run and about 12 GB of GPU memory.
  - Nominal suite: overall 90 [86, 93], 1 % falls, steep 100 / 96, pit L2 / L3 88 / 0 (15 s: 88 / 38), speed ratio 0.88.
  - Curriculum: pit level 5.2 at the end, 33 % of pit time on the top two rows (medium blind D: 4.6–4.8, 16–24 %). The probe gives pit P(promote) 0.30 / 0.10 / 0.03 on L5 / L6 / L7, against 0.15 / 0.06 / 0.02 for `r4_blind_D_s1`.
  - So the large blind actor climbs a little better in training (the best blind pit curriculum so far), and its 17 cm pit ascent with 15 s (38 %) is at the top of the blind range (0–38 %). It is still below the medium camera actor (50–58 %), and this is one seed.

- Large camera actor, `r4_camL_D_s1` (`2026-12-18_01-02-35`): config D, `--runner.model-size large`, 10.68 M actor params. It took 134 min (87 of them next to the large blind run) and about 32 GB of GPU memory.
  - Nominal suite: overall 95 [92, 97], no falls, steep 100 / 100, pit L2 / L3 100 / 46 (15 s: 100 / 71, 17 of 24, median 6.4 s), speed ratio 0.88. This is the best 17 cm pit ascent so far; it also succeeds from diagonal headings, where `r4_cam_D_s1` only succeeds when facing a stair side.
  - Curriculum: pit level 5.1 at the end, 24 % on the top two rows. Its probe hit a Warp OOM next to the next camera job and is still missing.
  - Robustness (`robust/`, same protocol as above; success %, falls in brackets):

| Map condition | Pit L2 | Pit L3 | Steep L2 | Steep L3 |
| :--- | :--- | :--- | :--- | :--- |
| nominal | 100 | 46 (8) | 100 | 100 |
| camera off | 0 (38) | 0 (50) | 0 (79) | 0 (83) |
| map 8 cm too high | 62 (21) | 8 (8) | 71 (12) | 79 (12) |
| map 8 cm too low | 29 (4) | 0 | 100 | 100 |
| noisy map | 100 | 50 (4) | 100 | 100 |
| map shifted 6 cm forward | 100 | 50 (4) | 100 | 100 |

  - It is more dependent on the map than the medium camera actor. With the camera off it falls on most steep descents (79–83 %), where the medium camera actor still reached 62–100 %. A map 8 cm too high also costs it the 12 cm pit (62 %) and steep descent (71–79 %, with falls).
  - So the large camera actor exploits a good map best and is the least robust policy so far. Deploying it needs either a reliable map or the robustness training below.
- Second seed, `r4_camL_D_s2` (`2026-12-18_05-51-07`, `--env.seed 2`): 91 min to train, alone on the GPU.
  - Nominal suite: overall 94 [90, 96], 1 % falls, steep 100 / 100, pit L2 / L3 100 / 29 (15 s: 100 / 38, 9 of 24, plus 5 falls), speed ratio 0.85. Pit level at the end 5.1, top-two share 28 %.
  - Pooled over both seeds, the large camera actor climbs the 17 cm pit with 15 s in 26 / 48 trials (54 %), the same as the medium camera actor (26 / 48). The 71 % of seed 1 was a lucky seed. In these runs the large actor does not climb better than medium, and it is less robust (seed 1).
  - Robustness of seed 2 (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 46 (4), 100 / 100;
    - camera off 0 / 0, 0 / 0, no falls: it stands still;
    - map 8 cm high 100 / 4 (17), 96 (4) / 75 (17);
    - map 8 cm low 79 / 8 (4), 100 / 100;
    - noisy 100 / 38, 100 / 100;
    - shifted 6 cm forward 100 / 29 (8), 100 / 96.
  - Seed 2 handles a map 8 cm too low better than seed 1 (12 cm pit 79 % vs 29 %). With the camera off it stands still; seed 1 walked and fell. A map 8 cm too high makes both fall on 17 cm steps (17 % for seed 2). Both seeds need a working camera.

- Paper recipe on the camera actor, `r4_camGFT_D_s1` (`2026-12-17_21-39-03`): config D, gate (`--runner.actor-gated-fusion True`), per-episode map faults (`--runner.cam-fault-probs 0.3,0.1`), terrain head 0.1.
  - Nominal suite: overall 93 [89, 95], no falls, steep 100 / 96, pit L2 / L3 96 / 21 (15 s: 96 / 21), speed ratio 0.85.
  - Robustness (same protocol as above):

| Map condition | Pit L2 | Pit L3 | Steep L2 | Steep L3 |
| :--- | :--- | :--- | :--- | :--- |
| nominal | 92 | 21 | 100 | 100 |
| camera off | 0 | 0 | 0 | 0 |
| map 8 cm too high | 100 | 21 (8) | 96 | 92 |
| map 8 cm too low | 58 | 8 | 100 | 100 |
| noisy map | 96 | 29 (4) | 100 | 100 |
| map shifted 6 cm forward | 96 | 33 | 100 | 100 |

  - Training with map faults made the policy much less sensitive to a map that is too low (pit L2: 58 % vs 4 % for the plain camera actor).
  - It cost nominal 17 cm pit ascent (21 % vs 29–46 %).
  - With the camera off it does not walk at all: it stands still with no falls, even on steep descent. A blank map was never seen in training, and it reads as flat ground at body height. The dropout runs (`r4_camGFTdrop_D_s1`, `r4_camDrop_D_s1`) train with blank maps.
- Paper recipe + camera dropout, `r4_camGFTdrop_D_s1` (`2026-12-17_23-30-42`): as `r4_camGFT_D_s1` plus `--runner.cam-dropout-prob 0.2`.
  - Nominal suite: overall 92 [88, 94], no falls, steep 100 / 100, pit L2 / L3 100 / 0 (15 s: 100 / 33), speed ratio 0.86.
  - Robustness (pit L2 / L3; steep L2 / L3):
    - nominal 96 / 4, 100 / 100;
    - camera off 96 / 0, 92 / 62 (4 % falls);
    - map 8 cm high 100 / 12, 100 / 96;
    - map 8 cm low 96 / 0, 100 / 100;
    - noisy 96 / 12, 100 / 100;
    - shifted 6 cm forward 100 / 12, 100 / 100.
  - It is the first policy that keeps working in every map condition. With the camera off it falls back to blind-level performance: 12 cm pit 96 %, about what blind D does.
  - It has lost the camera's advantage on 17 cm pit steps: 0–12 % in 8 s, 33 % in 15 s, against 29–46 % / 50–58 % for the plain camera actor. Robustness and exploiting the map at 17 cm trade off in these runs.

- Camera dropout alone, `r4_camDrop_D_s1` (`2026-12-18_03-17-38`): plain camera actor with config D and `--runner.cam-dropout-prob 0.2`; no gate, no map faults, no terrain head. 39 min to train.
  - Nominal suite: overall 95 [92, 97], 1 % falls, steep 100 / 92, pit L2 / L3 96 / 50 (15 s: 100 / 46, median 9.5 s), speed ratio 0.88. It keeps the camera's 17 cm advantage, so dropout itself does not cost it; in `r4_camGFTdrop_D_s1` the gate, the map faults or the terrain head did.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 42, 100 / 92 (8);
    - camera off 88 / 0, 96 / 88 (8);
    - map 8 cm high 88 / 0, 100 / 92 (8);
    - map 8 cm low 21 / 0, 100 / 92 (4);
    - noisy 100 / 38, 100 / 96;
    - shifted 6 cm forward 100 / 33, 100 / 100.
  - With the camera off it falls back to blind-level performance (12 cm pit 88 %, steep descent 88–96 %), like `r4_camGFTdrop_D_s1`.
  - A map 8 cm too low still breaks the 12 cm pit (21 %), as for the plain camera actor (4–17 %). Dropout teaches "no map", not "wrong map"; the map-fault training is what fixed the low map in `r4_camGFT*` (58–96 %).
  - Next: `r4_camGFdrop_D_s1` = gate + map faults + dropout without the terrain head, which hurt the pit curriculum in every blind run. It replaced the queued `r4_camGFTdrop_D_s2` and `r4_camGF_D_s1`.

- Twice the training, `r4_cam_D_24k_s1` (`2026-12-18_03-57-16`): plain camera actor, config D, 24000 iters, same training seed as `r4_cam_D_s1`. 74 min to train.
  - Nominal suite: overall 91 [87, 94], no falls, steep 100 / 92, pit L2 / L3 83 / 21 (15 s: 96 / 50, median 8.6 s), speed ratio 0.81.
  - The curriculum stops moving at about 12000 iters. Pit level: 4.7 at 8000, 5.0 at 12000, 5.1 from 16000 to 24000. Pit top-two share: 21 % at 12000, 23–26 % after. Mean level: 5.7–5.8 from 12000 on.
  - Its eval is no better than the 12000-iter runs: 17 cm pit 21 % vs 29–46 % in 8 s, 50 % vs 50–58 % in 15 s. It also walks slower (speed ratio 0.81 vs 0.88–0.90), and 12 cm pit dropped to 83 % in 8 s, mostly timeouts.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 88 / 4, 100 / 92 (4);
    - camera off 0 / 0, 100 / 100;
    - map 8 cm high 100 / 29 (8), 83 (8) / 88 (8);
    - map 8 cm low 0 / 0, 96 (4) / 100;
    - noisy 83 / 21, 100 / 100;
    - shifted 6 cm forward 75 / 17, 100 / 100.
    - Same pattern as the 12000-iter plain camera actor: it cannot climb the pit with the camera off or with a map 8 cm too low.
  - With this setup, training past 12000 iters does not help. More budget should go to seeds, model size or the training distribution.

- Gate + map faults + dropout without the terrain head, `r4_camGFdrop_D_s1` (`2026-12-18_05-11-59`): as `r4_camGFTdrop_D_s1` minus `--runner.policy.terrain-pred-weight 0.1`. 39 min to train.
  - Nominal suite: overall 95 [92, 97], no falls, steep 100 / 100, pit L2 / L3 100 / 42 (15 s: 100 / 75, 18 of 24, median 7.0 s, 2 falls), speed ratio 0.87.
  - This is the best 17 cm pit ascent with 15 s so far, above the large camera actor (71 %). Removing the terrain head brought back the 17 cm ascent that `r4_camGFTdrop_D_s1` had lost (33 %). One seed.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):

| Map condition | Pit L2 | Pit L3 | Steep L2 | Steep L3 |
| :--- | :--- | :--- | :--- | :--- |
| nominal | 100 | 33 (17) | 100 | 96 (4) |
| camera off | 33 | 0 | 100 | 75 (17) |
| map 8 cm too high | 100 | 58 (8) | 100 | 100 |
| map 8 cm too low | 71 | 0 | 100 | 96 (4) |
| noisy map | 100 | 33 (4) | 100 | 100 |
| map shifted 6 cm forward | 100 | 33 | 100 | 100 |

  - It keeps walking with the camera off and does not stand still, but its blind fallback is weaker than with the head: 12 cm pit 33 % vs 96 % for `r4_camGFTdrop_D_s1` and 88 % for `r4_camDrop_D_s1`.
  - A map 8 cm too low costs less than for the plain camera actor (12 cm pit 71 % vs 4–17 %) but more than with the head (96 %).
  - So inside the camera actor the terrain head does help: it makes the GRU carry terrain information from proprioception, which carries the policy when the map is blank or wrong. The price is the 17 cm ascent with a good map. `r4_camGFT003drop_D_s1` (head weight 0.03) tests a middle point.
- Second seed, `r4_camGFdrop_D_s2` (`2026-12-18_07-22-26`, `--env.seed 2`): 38 min to train.
  - Nominal suite: overall 90 [86, 93], 2 % falls, steep 100 / 96, pit L2 / L3 96 / 0 (15 s: 100 / 58, 14 of 24, median 9.8 s, 4 falls), speed ratio 0.85.
  - It climbs the 17 cm pit, but slowly: none within 8 s and 58 % within 15 s. Seed 1 climbed 42 % within 8 s.
  - Pooled over both seeds, 17 cm pit with 15 s: 32 / 48 = 67 % [53, 78]. The plain camera actor gets 26 / 48 = 54 % [40, 68], and gate + faults + head + dropout gets 8 / 24 = 33 %. The gap to the plain camera actor is within the noise, so dropping the head recovers the plain actor's level on 17 cm but does not clearly beat it.
  - Robustness of seed 2 (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 8 (12), 100 / 96;
    - camera off 83 / 0 (25), 92 (4) / 75 (12);
    - map 8 cm high 100 / 4 (33), 100 / 83 (8);
    - map 8 cm low 100 / 0 (8), 100 / 100;
    - noisy 100 / 4 (8), 100 / 96 (4);
    - shifted 6 cm forward 96 (4) / 4 (4), 100 / 92 (8).
  - Seed 2 is more robust than seed 1. With the camera off it climbs the 12 cm pit in 83 % of trials (seed 1: 33 %), and with a map 8 cm too low in 100 % (seed 1: 71 %). Pooled: camera off 58 %, low map 86 %, against 96 % / 96 % for `r4_camGFTdrop_D_s1` and 0–17 % for the plain camera actor.
  - Its weak point is the 17 cm pit within 8 s, where it falls in 8–33 % of trials depending on the map; a map 8 cm too high gives the most falls.

- Smaller terrain head, `r4_camGFT003drop_D_s1` (`2026-12-18_08-00-32`): as `r4_camGFTdrop_D_s1` with `--runner.policy.terrain-pred-weight 0.03`. 37 min to train.
  - Nominal suite: overall 92 [89, 95], 1 % falls, steep 100 / 100, pit L2 / L3 100 / 8 (15 s: 100 / 46, 11 of 24, median 8.4 s), speed ratio 0.81.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 8 (4), 100 / 100;
    - camera off 71 / 0, 100 / 96;
    - map 8 cm high 100 / 0, 100 / 100;
    - map 8 cm low 96 / 4, 100 / 100;
    - noisy 100 / 25, 100 / 96 (4);
    - shifted 6 cm forward 96 / 8 (4), 100 / 100.
  - It sits between head weight 0.1 and no head on both axes. 17 cm pit with 15 s: 0.1 → 33 %, 0.03 → 46 %, none → 67 % (two seeds). Camera off, 12 cm pit: 0.1 → 96 %, 0.03 → 71 %, none → 58 % (two seeds). Map 8 cm low, 12 cm pit: 96 %, 96 %, 86 %.
  - It is the steadiest of the robust variants: no falls in any map condition except 4 % on the noisy and shifted maps. It is also the slowest (speed ratio 0.81).

- Curriculum probe of the Round 4 runs (pit column, P(promote) on L5 / L6 / L7 = 13 / 15 / 17 cm; about 192 episodes per cell). The probe always runs the task's default training commands (`vx ∈ (−1, 1)`, 20 % straight-forward segments) and mjlab's 0.5 demotion rule, not config D. Runs are compared under the same commands, but the numbers are not the config-D training rates. The forward-command column is the cleanest comparison.

| Run | All commands | Forward commands | Steep L7 P(promote) / falls |
| :--- | :--- | :--- | :--- |
| blind D s1 / s2 | 0.15 / 0.06 / 0.02, 0.29 / 0.17 / 0.05 | 0.41 / 0.21 / 0.00, 0.64 / 0.35 / 0.09 | 0.52 / 37 %, 0.49 / 40 % |
| blind B s1 | 0.15 / 0.06 / 0.01 | 0.32 / 0.08 / 0.00 | 0.59 / 36 % |
| blind DL1 s1 / s2, DL2 s1 | ≤ 0.13 / 0.04 / 0.01 | ≤ 0.21 / 0.02 / 0.02 | 0.46–0.65 / 37–40 % |
| blind tp003 / tp01 | 0.14 / 0.05 / 0.01, 0.12 / 0.01 / 0.02 | 0.24 / 0.04 / 0.00, 0.14 / 0.00 / 0.00 | 0.74 / 11 %, 0.49 / 48 % |
| blind large | 0.30 / 0.10 / 0.03 | 0.56 / 0.22 / 0.00 | 0.73 / 23 % |
| camera D s1 / s2 | 0.42 / 0.27 / 0.11, 0.40 / 0.22 / 0.07 | 0.69 / 0.39 / 0.18, 0.64 / 0.35 / 0.22 | 0.78 / 15 %, 0.82 / 12 % |
| camGFT | 0.38 / 0.21 / 0.05 | 0.63 / 0.42 / 0.05 | 0.71 / 12 % |
| camGFTdrop | 0.32 / 0.10 / 0.03 | 0.64 / 0.30 / 0.02 | 0.78 / 10 % |
| camera D large s1 / s2 | 0.59 / 0.38 / 0.19, 0.49 / 0.35 / 0.14 | 0.90 / 0.69 / 0.35, 0.86 / 0.62 / 0.27 | 0.73 / 22 %, 0.71 / 13 % |
| camera D 24k | 0.30 / 0.16 / 0.09 | 0.59 / 0.37 / 0.20 | 0.72 / 15 % |
| camDrop | 0.49 / 0.24 / 0.12 | 0.80 / 0.40 / 0.26 | 0.58 / 37 % |
| camGFdrop s1 / s2 | 0.22 / 0.18 / 0.06, 0.28 / 0.16 / 0.04 | 0.39 / 0.46 / 0.10, 0.60 / 0.29 / 0.06 | 0.72 / 23 %, 0.61 / 32 % |
| camGFT003drop | 0.22 / 0.17 / 0.05 | 0.52 / 0.30 / 0.07 | 0.59 / 26 % |

  - On 17 cm pit steps with forward commands, the actors without map faults promote most: large camera 0.27–0.35, camera dropout 0.26, plain camera 0.18–0.22. Every blind run and every run trained with map faults stays at ≤ 0.10.
  - The faulted runs still climb the 17 cm pit in the 15 s eval (camGFdrop 58–75 %), but slowly (median 7–10 s). The probe promotes only when an env covers 80 % of the commanded distance in its 20 s episode, so a slow climb seldom counts. The probe measures climbing speed under the training commands, not whether the robot gets up.
  - The probes of the last seven runs ran on an otherwise idle GPU at the end of the campaign (08:44–08:52).

#### Round 4 summary (2026-12-18 09:15)
- 20 runs, all on `SuperMimic-Quad-Stairs-Go2`. Pooled per recipe (eval seeds 0–2; 17 cm pit with 15 s is n = 24 per training seed; camera off / map 8 cm low are the 12 cm pit from `robust/`, 8 s):

| Recipe (training seeds) | Overall | 17 cm pit, 8 s | 17 cm pit, 15 s | 12 cm pit, camera off | 12 cm pit, map 8 cm low | Train time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| blind D, medium (2) | 89 [86, 91] | 1 / 48 | 17 % [9, 30] | – | – | 60–62 min* |
| blind D, large (1) | 90 [86, 93] | 0 / 24 | 38 % [21, 57] | – | – | 86 min* |
| camera D, medium (2) | 95 [93, 96] | 18 / 48 | 54 % [40, 67] | 0 / 48 | 5 / 48 | 38–39 min |
| camera D, large (2) | 95 [92, 96] | 18 / 48 | 54 % [40, 67] | 0 / 48 | 26 / 48 | 91 min alone |
| camera D, 24000 iters (1) | 91 [87, 94] | 5 / 24 | 50 % [31, 69] | 0 / 24 | 0 / 24 | 74 min |
| camera + dropout (1) | 95 [92, 97] | 12 / 24 | 46 % [28, 65] | 21 / 24 | 5 / 24 | 39 min |
| gate + faults + head 0.1 (1) | 93 [89, 95] | 5 / 24 | 21 % [9, 40] | 0 / 24 | 14 / 24 | 40 min |
| gate + faults + head 0.1 + dropout (1) | 92 [88, 94] | 0 / 24 | 33 % [18, 53] | 23 / 24 | 23 / 24 | 39 min |
| gate + faults + head 0.03 + dropout (1) | 92 [89, 95] | 2 / 24 | 46 % [28, 65] | 17 / 24 | 23 / 24 | 37 min |
| **gate + faults + dropout, no head (2)** | 93 [90, 95] | 10 / 48 | **67 % [53, 78]** | 28 / 48 | 41 / 48 | 38–39 min |

  \* trained next to other jobs (three blind medium runs at once, or the large blind run next to the large camera run). Camera jobs trained alone.
- Findings:
  1. The camera is what makes 17 cm pit ascent work. The curriculum and command changes (configs B and D) did not change blind 17 cm ascent compared with Round 3; the probe shows pit promotion collapsing above 11 cm for every blind run, so the limit is the blind gait, not the curriculum rule.
  2. Bigger and longer did not help the camera actor. Large climbs the 17 cm pit as often as medium (26 / 48 each) and needs the camera more. 24000 iters gave nothing over 12000; the curriculum is flat after about 12000.
  3. Robustness comes from two separate ingredients. Camera dropout teaches walking without a map. Map faults teach walking with a wrong map, especially one that is too low. The plain camera actor fails both tests (0–17 % on the 12 cm pit).
  4. The terrain head trades 17 cm ascent for a stronger blind fallback, monotonically in its weight (17 cm with 15 s: 33 / 46 / 67 % for 0.1 / 0.03 / 0; camera off: 96 / 71 / 58 %). On a blind actor it only hurt (Rounds 2–4).
  5. Negative results: stair-edge lookahead swing clearance, and the terrain head on blind actors.
  6. Seed variance is large (for example camGFdrop seed 1 vs 2: 17 cm with 8 s 42 % vs 0 %, camera off 33 % vs 83 %). Single-seed differences of 10–20 points are not reliable.
- Recommended Stairs-Go2 checkpoint for Orin Nano (medium, 3.50 M actor, ONNX inputs unchanged): `r4_camGFdrop_D_s1` (`2026-12-18_05-11-59`). Recipe: config D + `--runner.actor-gated-fusion True --runner.cam-fault-probs 0.3,0.1 --runner.cam-dropout-prob 0.2`, no terrain head. It has the best 17 cm ascent and survives a high, noisy or shifted map. Its own blind fallback is weak (camera off: 12 cm pit 33 %); seed 2 (`2026-12-18_07-22-26`) falls back better (83 %) but climbs 17 cm more slowly (0 % within 8 s). If the map is expected to fail often (camera blackouts, large height drift), use `r4_camGFTdrop_D_s1` (`2026-12-17_23-30-42`, head 0.1) or `r4_camGFT003drop_D_s1` (`2026-12-18_08-00-32`, head 0.03) instead, at the cost of 17 cm ascent.
  - Superseded by Round 5: same recipe, but the deployment checkpoint is now its seed 4, `2026-12-18_11-58-43`.
- Open issues and next steps:
  - Even the best recipe climbs the 17 cm pit in only about two thirds of trials with 15 s, and slowly (median 7–10 s); the 8 s budget is met in 0–42 %.
  - More training seeds for camGFdrop and camGFT003drop before choosing between them.
  - The fault model (±10 cm height offset, ±6 cm xy shift, 8 cm noise) is a guess. Calibrate it against the Orin Nano elevation map on the real Go2.
  - Measure TensorRT FP16 latency of the medium camera actor on the Orin Nano.
  - The curriculum probe runs the default commands, not config D (see above).
  - Not tried: raising the training step cap above 0.17 m (`--runner.train-env.max-step-height`, the dropped `r4_blind_E_s1`), on a camera actor.
  - The camera actor also roughly doubles pit promotion on 13–15 cm, yet its pit level at the end of training (4.7–4.8) is no higher than blind D. On 11 cm steps (L4) both are demoted in about 40 % of probe episodes, which holds envs below the rows where the camera helps. The large blind actor is demoted in only 22 % there, which fits its higher pit level (5.2).
  - Steep descent at 17 cm: blind runs fall in 23–48 % of probe episodes (backward descents included), camera runs in 10–15 %.

### 2026-12-18 — Round 5: more seeds for the robust camera recipes, 0.20 m training step cap (10:03–14:41)
- Why:
  - Round 4 left two candidate recipes. `camGFdrop` (gate + map faults + dropout, no head) has 2 seeds. `camGFT003drop` (the same plus terrain head 0.03) has 1 seed.
  - Their seeds differ by up to 40 points on single cells, so they cannot be ranked yet.
  - The 0.20 m training step cap (`--runner.train-env.max-step-height 0.20`) was never tried. With it, 17 cm is no longer the hardest training row.
- Queue (same server runner, restarted 10:03; camera jobs train alone, about 38 min each plus about 10 min of eval):
  1. `r5_camGFdropH20_D_s1`
  2. `r5_camGFdrop_D_s3`
  3. `r5_camGFT003drop_D_s2`
  4. `r5_camGFdropH20_D_s2`: dropped at 11:20 after the first H20 result (below) and replaced by `r5_camGFT003drop_D_s4`
  5. `r5_camGFdrop_D_s4`
  6. `r5_camGFT003drop_D_s3`
  7. `r5_camGFT003drop_D_s4`
- Each run gets:
  - the seeded suite, the 15 s pit test and the camera robustness eval (local);
  - its curriculum probe after the queue ends. A probe that runs next to a camera training job hits a Warp OOM.
- Decision rule:
  - Pool 17 cm pit ascent with 15 s and the 12 cm pit with the camera off or the map 8 cm low per recipe.
  - Recommend the recipe with the best 17 cm ascent whose pooled fallback stays at least about 80 % on the low map.
- 0.20 m step cap, `r5_camGFdropH20_D_s1` (`2026-12-18_10-04-13`): camGFdrop + `--runner.train-env.max-step-height 0.20`, seed 1. 37 min to train.
  - Nominal suite: overall 92 [89, 95], no falls, steep 100 / 100, pit L2 / L3 96 / 12 (15 s: 92 / 21, 5 of 24), speed ratio 0.81.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 83 / 4, 100 / 100;
    - camera off 88 / 0, 100 / 100;
    - map 8 cm high 83 / 29, 92 / 92 (4);
    - map 8 cm low 71 / 0, 100 / 100;
    - noisy 88 / 17, 100 / 100;
    - shifted 6 cm forward 83 / 21, 100 / 100.
  - Curriculum: the pit column ended at level 3.3 / 7 with no time on its top two rows (17.6 / 20 cm). With the 0.20 cap level 3.3 is a step of about 11 cm (`0.03 + 3.3/7 × 0.17`); camGFdrop without the cap ended at level 4.5–4.6, about 12 cm (`0.03 + 4.5/7 × 0.14`). The pit curriculum stops at the same step height either way, and the cap only spreads the rows thinner, so fewer pit episodes land on 13–17 cm steps. The steep-descent column did move up: level 5.8, 63 % of the time on its 17.6 / 20 cm rows.
  - 17 cm pit ascent with 15 s fell from 58–75 % (camGFdrop s1 / s2) to 21 %. The blind fallback looks good (camera off, 12 cm pit 88 %), but this is one seed. Given the stalled pit curriculum, the second H20 seed was dropped.
- Third camGFdrop seed, `r5_camGFdrop_D_s3` (`2026-12-18_10-41-54`, `--env.seed 3`): 38 min to train.
  - Nominal suite: overall 94 [90, 96], no falls, steep 96 / 100, pit L2 / L3 100 / 29 (15 s: 100 / 42, 10 of 24), speed ratio 0.83. Pit level at the end 4.7, top-two share 16 %.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 21, 96 (4) / 100;
    - camera off 46 / 0, 100 / 100;
    - map 8 cm high 88 / 25, **8 / 29**;
    - map 8 cm low 96 / 21, 100 / 100;
    - noisy 100 / 33, 96 (4) / 100;
    - shifted 6 cm forward 100 / 21, 100 / 100.
  - New failure mode: with the map 8 cm too high it stands still at the top of the steep descent (median progress 0.12 m, no falls). Seeds 1 and 2 descended with the high map (100 / 100 and 100 / 83).
  - Its blind fallback is between seeds 1 and 2 (camera off, 12 cm pit: 33 / 83 / 46 % for seeds 1 / 2 / 3).
- Second head-0.03 seed, `r5_camGFT003drop_D_s2` (`2026-12-18_11-20-03`, `--env.seed 2`): 38 min to train.
  - Nominal suite: overall 92 [89, 95], 1 % falls, steep 100 / 100, pit L2 / L3 100 / 12 (15 s: 100 / 33, 8 of 24), speed ratio 0.88. Pit level at the end 4.8, top-two share 16 %.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 12, 100 / 100;
    - camera off 71 / 0, 100 / 88 (8);
    - map 8 cm high 96 / 29, 75 (4) / 62 (17);
    - map 8 cm low 71 / 0 (4), 100 / 100;
    - noisy 100 / 12, 100 / 100;
    - shifted 6 cm forward 96 / 21, 100 / 100.
  - Its blind fallback matches seed 1 (camera off, 12 cm pit 71 % both), but the low map costs it more (71 % vs 96 %), and a map 8 cm too high makes it fall on 17 cm descents (17 %).
- Fourth camGFdrop seed, `r5_camGFdrop_D_s4` (`2026-12-18_11-58-43`, `--env.seed 4`): 38 min to train. **Best checkpoint so far by a wide margin.**
  - Nominal suite: overall 99 [98, 100], no falls, steep 100 / 100, pit L2 / L3 100 / 92 (median 6.0 s; 15 s: 100 / 100, median 6.5 s), speed ratio 0.76.
  - It is the first policy that climbs the 17 cm pit within 8 s in almost every trial (22 of 24; the best before was 42 %). The video shows a clean climb out of the pit. Its curriculum looks like the other seeds (pit level 4.5, top-two share 13 %), so the difference comes from the training seed, not from a different curriculum.
  - It walks slower than the other seeds on easy terrain (speed ratio 0.76 vs 0.83–0.87).
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 75, 100 / 100;
    - camera off 21 / 0, 100 / 100;
    - map 8 cm high 100 / 42 (8), 83 / 79 (8);
    - map 8 cm low 100 / 42, 100 / 100;
    - noisy 100 / 88, 100 / 100;
    - shifted 6 cm forward 100 / 96, 100 / 100.
  - It handles a low, noisy or shifted map well and still climbs 17 cm with them (42–96 %). Its blind fallback is the weakest of the four seeds (camera off, 12 cm pit 21 %), and a map 8 cm too high costs it 17 cm descents (79 %, 8 % falls).
  - Because it was picked out of several seeds on eval seeds 0–2, it (and the other camGFdrop / camGFT003drop seeds) is re-evaluated on held-out eval seeds 3–5 after the queue (`<run dir>/heldout/`).
- Third head-0.03 seed, `r5_camGFT003drop_D_s3` (`2026-12-18_12-37-21`, `--env.seed 3`): 38 min to train.
  - Nominal suite: overall 95 [92, 97], no falls, steep 100 / 100, pit L2 / L3 100 / 38 (15 s: 100 / 58, 14 of 24), speed ratio 0.89. Pit level at the end 4.7, top-two share 16 %.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 38 (4), 100 / 100;
    - camera off 33 (8) / 8 (4), 100 / 96 (4);
    - map 8 cm high 100 / 38 (4), 100 / 100;
    - map 8 cm low 100 / 21, 100 / 88 (8);
    - noisy 100 / 50 (4), 100 / 96 (4);
    - shifted 6 cm forward 96 / 42 (4), 100 / 100.
  - The best head-0.03 seed on 17 cm (58 % with 15 s) and on the high map, but its blind fallback is no better than camGFdrop's (camera off, 12 cm pit 33 %; seeds 1 / 2 had 71 %).
- Fourth head-0.03 seed, `r5_camGFT003drop_D_s4` (`2026-12-18_13-15-32`, `--env.seed 4`): 38 min to train.
  - Nominal suite: overall 92 [88, 95], 1 % falls, steep 100 / 92, pit L2 / L3 100 / 12 (15 s: 100 / 58, 14 of 24), speed ratio 0.91. Pit level at the end 4.9, top-two share 22 %.
  - Robustness (pit L2 / L3; steep L2 / L3; falls in brackets):
    - nominal 100 / 17, 100 / 92 (4);
    - camera off 79 / 0 (4), 100 / 79 (21);
    - map 8 cm high 100 / 29, 88 (4) / 75 (12);
    - map 8 cm low 92 / 4 (4), 100 / 100;
    - noisy 100 / 8, 100 / 96 (4);
    - shifted 6 cm forward 100 / 21, 100 / 100.
  - It climbs the 17 cm pit slowly (12 % within 8 s, 58 % within 15 s) and falls on 17 cm descents with the camera off (21 %) or the map too high (12 %).
- Held-out check: the queue ended at 14:00. All eight camGFdrop / camGFT003drop checkpoints were then re-run on eval seeds 3–5, which no checkpoint had been picked on. Each got the seeded suite and the 15 s pit test, in `<run dir>/heldout/`, 4 checkpoints at a time on the L40S, 14:07–14:41. Results, n = 24 per pit cell:

| Run | Overall | 17 cm pit, 8 s | 17 cm pit, 15 s (median time, falls) | Speed ratio |
| :--- | :--- | :--- | :--- | :--- |
| camGFdrop s1 (`05-11-59`) | 94 [91, 96] | 7 / 24 | 19 / 24 (7.8 s, 1) | 0.88 |
| camGFdrop s2 (`07-22-26`) | 92 [89, 95] | 2 / 24 | 15 / 24 (10.3 s, 3) | 0.85 |
| camGFdrop s3 (`10-41-54`) | 94 [91, 97] | 8 / 24 | 16 / 24 (9.2 s, 0) | 0.84 |
| **camGFdrop s4 (`11-58-43`)** | **98 [96, 99]** | **18 / 24** | **24 / 24 (6.2 s, 0)** | 0.77 |
| camGFT003drop s1 (`08-00-32`) | 92 [88, 95] | 3 / 24 | 12 / 24 (10.5 s, 1) | 0.81 |
| camGFT003drop s2 (`11-20-03`) | 92 [89, 95] | 3 / 24 | 10 / 24 (7.9 s, 0) | 0.89 |
| camGFT003drop s3 (`12-37-21`) | 94 [91, 96] | 8 / 24 | 13 / 24 (7.1 s, 2) | 0.90 |
| camGFT003drop s4 (`13-15-32`) | 92 [88, 94] | 1 / 24 | 16 / 24 (10.0 s, 1) | 0.92 |

- Curriculum probe of the Round 5 runs (pit P(promote) on L5 / L6 / L7 = 13 / 15 / 17 cm, all commands and forward commands; steep L7 P(promote) / falls; same caveats as the Round 4 probe table):

| Run | All commands | Forward commands | Steep L7 |
| :--- | :--- | :--- | :--- |
| camGFdropH20 s1 | 0.17 / 0.11 / 0.02 | 0.32 / 0.24 / 0.02 | 0.77 / 10 % |
| camGFdrop s3 | 0.27 / 0.14 / 0.03 | 0.53 / 0.36 / 0.02 | 0.74 / 27 % |
| camGFdrop s4 | 0.33 / 0.21 / 0.12 | 0.61 / 0.44 / 0.31 | 0.64 / 23 % |
| camGFT003drop s2 | 0.30 / 0.10 / 0.06 | 0.56 / 0.21 / 0.08 | 0.53 / 31 % |
| camGFT003drop s3 | 0.42 / 0.24 / 0.09 | 0.69 / 0.54 / 0.16 | 0.64 / 22 % |
| camGFT003drop s4 | 0.42 / 0.28 / 0.09 | 0.86 / 0.55 / 0.19 | 0.71 / 12 % |

  - camGFdrop s4 has the highest forward-command promotion on 17 cm of any run trained with map faults (0.31; the others 0.02–0.19).

#### Round 5 summary (2026-12-18 15:00)
- Six runs (one 0.20 m step-cap run and five more seeds of the two candidate recipes), plus held-out evals of all eight candidate checkpoints. Pooled per recipe over 4 training seeds each. Robustness columns are from `robust/` (eval seeds 0–2, n = 96 per cell).

| Recipe (training seeds) | Overall, eval seeds 0–2 / 3–5 | 17 cm pit within 8 s, 0–2 / 3–5 | 17 cm pit within 15 s, 0–2 / 3–5 | 12 cm pit, camera off | 12 cm pit, map 8 cm low | 17 cm descent, map 8 cm high |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **gate + faults + dropout, no head (4)** | 95 / 95 | 39 / 96, 35 / 96 | **69 % [59, 77] / 77 % [68, 84]** | 46 % | 92 % | 73 % |
| gate + faults + dropout + head 0.03 (4) | 93 / 93 | 17 / 96, 15 / 96 | 49 % [39, 59] / 53 % [43, 63] | 64 % | 90 % | 84 % |
| as no head + 0.20 m step cap (1) | 92 / – | 3 / 24 | 21 % / – | 88 % | 71 % | 92 % |

- Findings:
  1. By the decision rule above, the no-head recipe (camGFdrop) wins. It climbs the 17 cm pit best on both eval sets: 69 % / 77 % against 49 % / 53 %, and on the held-out seeds the confidence intervals do not overlap. Both recipes keep the 12 cm pit at 90 % or more with a map 8 cm too low.
  2. The terrain-head trade-off from Round 4 holds with 4 seeds per arm. Head 0.03 gives a better camera-off fallback (64 % vs 46 %), fewer failed descents with a high map (84 % vs 73 %), and faster walking (speed ratio 0.88 vs 0.83), at the cost of 17 cm ascent.
  3. Seed variance is larger than the difference between recipes. Within camGFdrop, the 17 cm pit within 8 s ranged from 2 to 18 of 24 on held-out seeds. Seed 4 is as good on held-out seeds 3–5 (18 / 24 within 8 s, 24 / 24 within 15 s) as on seeds 0–2 (22 / 24, 24 / 24), so its lead is not an artefact of picking on seeds 0–2. Training four seeds and picking one costs about 2.5 h on the L40S.
  4. The 0.20 m training step cap is a negative result. The pit curriculum stops at about 11–12 cm steps either way, so the cap only thins out the 13–17 cm rows.
- Recommended Stairs-Go2 policy for the Orin Nano: `r5_camGFdrop_D_s4` (`2026-12-18_11-58-43`, `policy_quad_deploy.onnx` in that run dir). (Superseded by Round 6: `r6_camGFT003drop_D_s7`, which also walks without the camera.)
  - Model: medium camera actor, 3.55 M parameters with the gate. ONNX inputs are unchanged (`proprio`, `cmd`, `cam_scan`, `h_in`).
  - Recipe: §4 "Train the Recommended Robust Camera Stair Policy" with `--env.seed 4`.
  - Eval seeds 0–5 (n = 48 per cell): overall 98–99 %, no falls, 17 cm steep descent 48 / 48. 17 cm pit ascent: 40 / 48 (83 %) within 8 s and 48 / 48 within 15 s, median about 6 s.
  - It also climbs the 17 cm pit with a noisy map (88 %) or a map shifted 6 cm (96 %).
  - Weak points (`robust/`):
    - Camera off: it climbs the 12 cm pit in only 21 % of trials. It still descends steep stairs (100 %).
    - Map 8 cm too high: 17 cm descent drops to 79 %, with 8 % falls.
    - Slower than the other seeds on easy terrain (speed ratio 0.77).
  - On the robot, gate stair climbing on map health: stop or slow down when the elevation map is missing or stale. Where camera blackouts are expected, the head-0.1 policy `r4_camGFTdrop_D_s1` (`2026-12-17_23-30-42`) is the fallback: 96 % on the 12 cm pit with the camera off, 33 % on the 17 cm pit.
- Next steps:
  - Measure TensorRT FP16 latency of this actor on the Orin Nano.
  - Calibrate the fault model against the real Go2 elevation map, then check the chosen policy against the measured faults.
  - To also get a strong blind fallback, train more seeds of the head-0.03 recipe or of camGFdrop and look for a seed that is good on both axes. No seed so far is: camGFdrop s4 is 21 % with the camera off, and the best fallback seeds climb 17 cm slowly.

### 2026-12-18 — Orin Nano TensorRT test (first on-device run)
- Device: Orin Nano 8GB Super dev kit, JetPack 6 (R36.5), TensorRT 10.3, MAXN_SUPER. Tables and commands: §4 "Deploy and Benchmark on the Jetson Orin Nano".
- First run: every camera actor gave wrong actions under TensorRT (step-0 error 0.5–2.5; FP16 and FP32 alike). Marking intermediate tensors as outputs located it: TensorRT fused the attention q / k / v split, a 5D `Reshape` followed by `Gather`, into a wrong result. Splitting along the channel axis builds correctly. The fix gives the same values in PyTorch and ONNX Runtime, so no retraining was needed; all camera ONNX files were re-exported.
- After the fix, the recommended medium camera actor runs one 50 Hz control step in 0.84 ms (median) / 1.07 ms (p99) from Python, of which 0.61 ms is GPU compute. Over a recorded 17 cm pit climb its FP16 actions stay within 8.8e-3 of FP32 ONNX Runtime with the GRU state fed back.
- Not done yet: closed-loop test on the robot, and checking the onboard elevation map against the training fault model.

### 2026-12-18 — Round 6: more seeds to find one policy that climbs 17 cm and also walks without the camera (15:09–21:18)
- Why: no Round 5 seed is good on both. camGFdrop s4 climbs the 17 cm pit (24 / 24 with 15 s) but manages the 12 cm pit with the camera off in only 21 %. The seeds with the best camera-off fallback (camGFdrop s2 83 %, camGFT003drop s4 79 %) climb 17 cm slowly. Seed-to-seed spread is larger than the recipe difference, so more seeds of both recipes are the cheapest way to look for one.
- Queue (started 15:09, same server runner, camera jobs alone, about 46 min per job including eval), interleaved: `r6_camGFdrop_D_s{5,6,7,8}` and `r6_camGFT003drop_D_s{5,6,7,8}`. Same arguments as the Round 5 runs except `--env.seed`.
- Each run gets the seeded suite, the 15 s pit test and the local camera robustness eval. Candidates then get held-out eval seeds 3–5 (suite, 15 s pit, and camera off).
- Target, on eval seeds 0–2: 17 cm pit with 15 s at least 16 / 24, 12 cm pit with the camera off at least 20 / 24, and with the map 8 cm low at least 20 / 24.
- 15:45: the server code was updated to the TensorRT-safe q / k / v split (§4 "Deploy and Benchmark on the Jetson Orin Nano"). The split gives the same values, so training is unaffected. `r6_camGFdrop_D_s5` was already running and exported the old graph; it was re-exported on the server at 15:56, with the other camera runs.
- Add-on (16:28), at the end of the queue: `r6_ft_s4_drop{04,06}`. Each fine-tunes the best 17 cm climber (camGFdrop s4, `2026-12-18_11-58-43`) for 6000 iters, with camera dropout raised to 0.4 / 0.6 to strengthen its blind fallback. The actor and the world model are warm-started (`--runner.warmstart-dir <s4 run> --runner.warmstart-actor True`); the critic and the curriculum start fresh.
- Results (eval seeds 0–2; robustness rows: pit L2 / L3, steep L2 / L3, falls in brackets):
  - `r6_camGFdrop_D_s5` (`2026-12-18_15-10-08`): overall 91 [87, 94], no falls, steep 100 / 100, pit L2 / L3 96 / 0 (15 s: 100 / 0), speed ratio 0.82. Camera off 75 / 0, 100 / 46 (12); map 8 cm low 71 / 0, 100 / 100; map 8 cm high 100 / 0 (4), 100 / 88 (4). It does not climb the 17 cm pit at all, even with 15 s.
  - `r6_camGFT003drop_D_s5` (`2026-12-18_15-47-53`): overall 90 [86, 93], no falls, steep 100 / 100, pit L2 / L3 83 / 0 (15 s: 83 / 0), speed ratio 0.88. Camera off 29 / 0 (4), 100 / 100; map 8 cm low 50 / 0, 100 / 100; map 8 cm high 100 / 0, 100 / 92 (4). Weak on both axes.
  - `r6_camGFdrop_D_s6` (`2026-12-18_16-30-07`): overall 93 [89, 95], 1 % falls, steep 100 / 100, pit L2 / L3 96 / 17 (15 s: 96 / 33), speed ratio 0.80. Pit level at the end 4.2, top-two share 7 %. Camera off 96 (4) / 0 (8), 100 / 88 (12); map 8 cm low 100 / 4 (8), 100 / 100; map 8 cm high 71 / 8 (4), 100 / 100. The best camera-off fallback of any camGFdrop seed (12 cm pit 96 %), but it climbs the 17 cm pit only slowly (33 % with 15 s).
  - `r6_camGFT003drop_D_s6` (`2026-12-18_17-10-19`): overall 93 [89, 95], 1 % falls, steep 100 / 83, pit L2 / L3 92 / 38 (15 s: 100 / 58), speed ratio 0.87. Camera off 54 / 0, 83 (4) / 17 (62); map 8 cm low 62 / 0, 100 / 71 (25); map 8 cm high 100 / 29 (12), 96 / 79 (4). Its 17 cm descents fall often with the camera off (62 %) or with a low map (25 %).
  - `r6_camGFdrop_D_s7` (`2026-12-18_17-48-57`): overall 91 [87, 94], 1 % falls, steep 100 / 96, pit L2 / L3 100 / 0 (15 s: 100 / 33), speed ratio 0.84. Camera off 83 / 0 (4), 100 / 79 (12); map 8 cm low 71 / 0 (8), 100 / 100; map 8 cm high 100 / 4 (21), 83 (17) / 71 (21). Slow on 17 cm and falls often with a high map.
  - **`r6_camGFT003drop_D_s7` (`2026-12-18_18-27-08`, `--env.seed 7`)**: overall 96 [93, 98], no falls, steep 100 / 100, pit L2 / L3 100 / 50 (median 6.6 s; 15 s: 100 / 100, median 8.2 s, no falls), speed ratio 0.86. Pit level at the end 5.0, top-two share 25 %. Camera off 88 / 8, 96 (4) / 88 (12); map 8 cm low 100 / 17, 100 / 100; map 8 cm high 100 / 42 (8), 100 / 100; noisy 100 / 33; shifted 6 cm forward 100 / 38. **First seed that meets the Round 6 target** (17 cm with 15 s 24 / 24, camera off 21 / 24, low map 24 / 24).
    - Held-out eval seeds 3–5 (local, `heldout/` and `heldout/robust/`):
      - overall 276 / 288 (96 %);
      - 17 cm pit 12 / 24 within 8 s, 22 / 24 within 15 s (1 fall);
      - camera off: 12 cm pit 21 / 24, 17 cm steep descent 21 / 24 (3 falls);
      - map 8 cm low: 12 cm pit 24 / 24.
      - The target holds on the held-out seeds.
    - The same held-out protocol for comparison:
      - camGFdrop s4: 17 cm with 15 s 24 / 24, but camera off 6 / 24;
      - camGFdrop s6: 17 cm 5 / 24, camera off 23 / 24.
    - Orin Nano, TensorRT FP16: 0.61 ms GPU compute, 0.85 / 1.32 ms per Python control step (median / p99). Largest action difference to ONNX Runtime over a 363-step recorded 17 cm climb: 9.4e-3.
  - `r6_camGFdrop_D_s8` (`2026-12-18_19-05-51`): overall 93 [89, 95], no falls, steep 100 / 96, pit L2 / L3 100 / 17 (15 s: 100 / 50), speed ratio 0.91. Camera off 88 / 0, 100 / 83 (12); map 8 cm low 100 / 0, 100 / 100; map 8 cm high 100 / 46, 100 / 88 (4). A near miss: fallback and low map pass (21 / 24, 24 / 24), but the 17 cm pit with 15 s is 12 / 24.
  - `r6_camGFT003drop_D_s8` (`2026-12-18_19-43-57`): overall 94 [91, 97], no falls, steep 100 / 100, pit L2 / L3 100 / 33 (15 s: 100 / 62), speed ratio 0.86. Camera off 96 / 4 (4), 100 / 75 (8); map 8 cm low 88 / 0, 100 / 100; map 8 cm high 100 / 4 (4), 92 / 75. A near miss on 17 cm (15 / 24 with 15 s); fallback 23 / 24 and low map 21 / 24 pass.
    - Held-out eval seeds 3–5: overall 269 / 288 (93 %), 17 cm pit 6 / 24 within 8 s and 12 / 24 within 15 s, camera off 12 cm pit 23 / 24, map 8 cm low 23 / 24. It misses the 17 cm target on held-out seeds as well.
- Queue bug with the warm-started jobs (fixed in `scripts/campaign_queue.sh`):
  - The queue took the first `logs/<task>/<ts>` it found in the training log. For a warm-started job that is the `Warm-started ... from <s4 run>` line.
  - So `r6_ft_s4_drop04` was evaluated in the s4 dir (`2026-12-18_11-58-43`) instead of its own dir `2026-12-18_20-22-39`, and `r6_ft_s4_drop06` went the same way.
  - The s4 dir's seeds 0–2 suite, 15 s pit, probe and video files are therefore re-runs of s4 from 20:42 and later: overall 100 %, 17 cm pit 23 / 24 within 8 s, 24 / 24 within 15 s. The numbers logged above are from the first run.
  - The queue now reads the run dir from the `Starting QuadSuperMimic loop ... -> logs/<task>/<ts>` line. The queue was stopped after the last job, and `campaign/r6_ft_eval.sh` evaluates the real fine-tune dirs.

- Fine-tunes of camGFdrop s4 with more camera dropout (warm start, 6000 iters, real run dirs; eval seeds 0–2):
  - `r6_ft_s4_drop04` (`2026-12-18_20-22-39`, dropout 0.4):
    - overall 93 [90, 96], 1 % falls, speed ratio 0.91;
    - 17 cm pit 6 / 24 within 8 s, 13 / 24 within 15 s;
    - camera off: 12 cm pit 24 / 24, 17 cm steep descent 24 / 24;
    - map 8 cm low: 12 cm pit 21 / 24.
    - It gained the blind fallback (s4: 5 / 24) but lost most of s4's 17 cm climbing (24 / 24 → 13 / 24).
  - `r6_ft_s4_drop06` (`2026-12-18_20-42-17`, dropout 0.6):
    - overall 92 [89, 95];
    - 17 cm pit 3 / 24 within 8 s and 0 / 24 within 15 s; in the nominal robustness run, 21 % of the 17 cm pit trials fell;
    - camera off 12 cm pit 18 / 24; map 8 cm low 16 / 24.
    - Worse on every axis.
  - More dropout on top of a good climber trades its climbing for fallback. It does not keep both.
- The curriculum probes of the Round 6 runs were skipped: the ones the queue ran next to a camera job hit the usual Warp OOM, and the probe does not help with picking seeds.

#### Round 6 summary (2026-12-18 21:30)
- 10 new runs: seeds 5–8 of both robust recipes and 2 fine-tunes. The table pools each recipe over its 8 training seeds (seeds 1–8, Rounds 4–6). Eval seeds 0–2; robustness from `robust/`; n = 192 per cell:

| Recipe (8 seeds) | Overall | 17 cm pit within 8 s | 17 cm pit within 15 s | 12 cm pit, camera off | 12 cm pit, map 8 cm low | 17 cm descent, map 8 cm high |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| gate + faults + dropout, no head | 93 [92, 94] | 47 / 192 | 49 % [42, 56] | 66 % | 89 % | 80 % |
| gate + faults + dropout + head 0.03 | 93 [92, 94] | 46 / 192 | 52 % [45, 59] | 65 % | 82 % | 85 % |

- Findings:
  1. With 8 seeds each, the two recipes are the same. Round 5's lead for the no-head recipe on 17 cm (69 % vs 49 % with 4 seeds) came mostly from one seed, camGFdrop s4.
  2. Training seed decides everything. Per seed, the 17 cm pit with 15 s ranged from 0 to 24 of 24, and the camera-off 12 cm pit from 5 to 23 of 24. Across the 16 seeds the two are uncorrelated (Spearman −0.03), so there is no built-in trade-off between climbing and the blind fallback. A seed good at both is simply rare.
  3. One seed meets all three targets: `r6_camGFT003drop_D_s7`. Two more were near misses (camGFdrop s8: 17 cm 12 / 24; camGFT003drop s8: 15 / 24). On held-out eval seeds 3–5, s7 still meets the targets, and camGFT003drop s8 does not (12 / 24).
  4. Fine-tuning the best climber with more dropout traded climbing for fallback (above).
- Recommended Stairs-Go2 policy for the Orin Nano: **`r6_camGFT003drop_D_s7` (`2026-12-18_18-27-08`)**. It is a medium camera actor (3.55 M parameters) with ONNX inputs `proprio`, `cmd`, `cam_scan`, `h_in`, and its ONNX already uses the TensorRT-safe graph.

| Eval seeds 0–5 (n = 48 per cell) | `r6_camGFT003drop_D_s7` | `r5_camGFdrop_D_s4` (Round 5 pick) |
| :--- | :--- | :--- |
| Overall (n = 576) | 552 / 576 (96 %), no falls | 568 / 576 (99 %), no falls |
| 17 cm pit within 8 s | 24 / 48 | 40 / 48 |
| 17 cm pit within 15 s | 46 / 48 (1 fall) | 48 / 48 |
| 12 cm pit, camera off | 42 / 48 | 11 / 48 |
| 17 cm steep descent, camera off | 42 / 48 (6 falls) | 46 / 48 (1 fall) |
| 12 cm pit, map 8 cm low | 48 / 48 | 48 / 48 |
| Speed ratio | 0.86 | 0.76 |

  - On the Orin Nano (TensorRT FP16): 0.61 ms GPU compute, 0.85 / 1.32 ms per control step (median / p99). The largest action difference to ONNX Runtime over a 363-step 17 cm climb is 9.4e-3.
  - Its weak point is speed on 17 cm steps: half of the climbs take more than 8 s (median about 8 s). s4 climbs faster (median about 6 s) but cannot climb the pit without the camera. Use s4 only where the map is known to be reliable.
- Next steps:
  - A closed-loop test on the Go2.
  - Calibrate the map fault model against the onboard elevation map.
  - If a faster climber with the same fallback is needed, screen more seeds against the targets: about 1 in 16 passed here.

### 2026-12-20 — Round 7 (running): seeds 9–16 of the deployment recipe
- Why: the Round 6 pick (`r6_camGFT003drop_D_s7`) meets all three targets but climbs the 17 cm pit slowly (24 / 48 within 8 s). About 1 seed in 16 met the targets, so more seeds are the most direct way to find a faster climber with the same blind fallback.
- Queue (started 18:40, same server runner, camera jobs alone, about 38 min of training per job): `r7_camGFT003drop_D_s{9..16}`, the Round 6 recipe with head 0.03 (§4 "Train the Recommended Robust Camera Stair Policy") and `--env.seed 9 … 16`. The two recipes came out equal over 8 seeds each, so Round 7 uses only the deployment recipe.
- The queue now runs the robustness eval on the server (`ROBUST_CONDS` = all six conditions, `<run dir>/robust/`) and skips the curriculum probe (`RUN_PROBE=0`).
- Screening: the Round 6 targets on eval seeds 0–2 (17 cm pit with 15 s ≥ 16 / 24, 12 cm pit with the camera off ≥ 20 / 24, with the map 8 cm low ≥ 20 / 24). Seeds that pass are ranked by the 17 cm pit within 8 s, then confirmed on held-out eval seeds 3–5.
- 19:28: the queue main loop was restarted with automatic screening and held-out eval (`HELDOUT_IF_PASS=1`). s9 and s10 were already running and keep the old job code, so they get no `screen.txt` and no automatic held-out eval.
- Baseline for the 16 earlier seeds of both robust recipes (`screen_seeds.py` on eval seeds 0–2): 3 / 16 reach the 17 cm target, 6 / 16 the camera-off target, 1 / 16 (seed 7) all three.
- Results (eval seeds 0–2, `screen_seeds.py`):
  - `r7_camGFT003drop_D_s9` (`2026-12-20_18-41-05`): **passes**. Overall 274 / 288; 17 cm pit 10 / 24 within 8 s, 18 / 24 within 15 s; camera off: 12 cm pit 22 / 24, 17 cm descent 23 / 24; map 8 cm low: 12 cm pit 23 / 24. A stronger blind fallback than seed 7 (21 / 24, 21 / 24) but slower on 17 cm (seed 7: 12 / 24 within 8 s, 24 / 24 within 15 s). Held-out eval (seeds 3–5) started by hand at 19:35, because s9 ran under the old job code (`campaign/heldout_one.sh`).
    - Held-out seeds 3–5: overall 272 / 288; 17 cm pit 8 / 24 within 8 s, 14 / 24 within 15 s (below the 16 / 24 target); camera off: 12 cm pit 23 / 24, 17 cm descent 18 / 24; map 8 cm low 23 / 24. Pooled over seeds 0–5 it climbs the 17 cm pit within 15 s in 32 / 48 (seed 7: 46 / 48), so it does not replace seed 7. Its blind fallback on the 12 cm pit is the best so far (45 / 48 over seeds 0–5).
  - `r7_camGFT003drop_D_s10` (`2026-12-20_19-19-26`): fails. Overall 243 / 288 (84 %, the lowest of the robust seeds); 17 cm pit 1 / 24 within 8 s, 7 / 24 within 15 s; camera off: 12 cm pit 20 / 24, 17 cm descent 18 / 24; map 8 cm low 21 / 24.
  - `r7_camGFT003drop_D_s11` (`2026-12-20_20-00-39`, first job with automatic screening): fails. Overall 268 / 288; 17 cm pit 4 / 24 within 8 s, 10 / 24 within 15 s; camera off: 12 cm pit 17 / 24, 17 cm descent 23 / 24; map 8 cm low 24 / 24.
  - `r7_camGFT003drop_D_s12` (`2026-12-20_20-40-23`): fails. Overall 264 / 288; 17 cm pit 1 / 24 within 8 s, 9 / 24 within 15 s; camera off: 12 cm pit 9 / 24, 17 cm descent 15 / 24; map 8 cm low 23 / 24.
- `r7_camGFT003drop_D_s13` (`2026-12-20_21-20-21`): **passes screening and the held-out check** (first job screened by the fixed queue code; finished by `campaign/finish_s13.sh` after the 22:17 restart incident).
  - Eval seeds 0–2: overall 282 / 288; 17 cm pit 18 / 24 within 8 s and 18 / 24 within 15 s; camera off: 12 cm pit 24 / 24, 17 cm descent 21 / 24; map 8 cm low 21 / 24.
  - Held-out seeds 3–5: overall 281 / 288; 17 cm pit 19 / 24 within 8 s and within 15 s; camera off: 12 cm pit 24 / 24, 17 cm descent 23 / 24; map 8 cm low 22 / 24.
  - Against seed 7 over seeds 0–5: overall 563 / 576 vs 552 / 576; 17 cm pit within 8 s 37 / 48 vs 24 / 48, but within 15 s 37 / 48 vs 46 / 48 (s13 either climbs quickly or not at all); camera off, 12 cm pit 48 / 48 vs 42 / 48.
  - It climbs faster and falls back better, but fails more 17 cm climbs given 15 s. Evaluated under all ten map and dynamics conditions (`robust2/`) before choosing between s7 and s13.
- `r7_camGFT003drop_D_s14` (`2026-12-20_22-00-02`): fails. Overall 261 / 288; 17 cm pit 6 / 24 within 8 s, 7 / 24 within 15 s; camera off: 12 cm pit 22 / 24, 17 cm descent 12 / 24 (6 falls); map 8 cm low 12 / 24. Its suite seeds 1–2 first hit a Warp OOM next to the extra baseline evals and were re-run (`campaign/fill_s14.sh`); the queue now retries an eval after an OOM (`run_eval`).
- `r7_camGFT003drop_D_s15` (`2026-12-20_22-43-42`): fails on 17 cm. Overall 264 / 288; 17 cm pit 1 / 24 within 8 s, 7 / 24 within 15 s; camera off: 12 cm pit 24 / 24, 17 cm descent 21 / 24; map 8 cm low 24 / 24.
- `r7_camGFT003drop_D_s16` (`2026-12-20_23-24-58`): passes on eval seeds 0–2 (overall 272 / 288; 17 cm pit 8 / 24 within 8 s, 19 / 24 within 15 s; camera off 23 / 24; map 8 cm low 21 / 24; camera off 17 cm descent 20 / 24), but misses on held-out seeds 3–5 by one trial: map 8 cm low 19 / 24 (target 20); 17 cm pit 7 / 24 within 8 s, 20 / 24 within 15 s; camera off 22 / 24; overall 268 / 288.

#### Round 7 summary (2026-12-21 00:30)
- 8 more seeds of the deployment recipe (s9–s16). 3 / 8 pass the screen on eval seeds 0–2 (s9, s13, s16); only s13 also passes on held-out seeds 3–5. Over all 24 seeds of the two robust recipes (Rounds 4–7), 2 pass screen and held-out check (s7 and s13).
- `r7_camGFT003drop_D_s13` (`2026-12-20_21-20-21`) is the strongest policy so far for deployment conditions. Over eval seeds 0–5 against s7:
  - overall 563 / 576 vs 552 / 576;
  - 17 cm pit within 8 s 37 / 48 vs 24 / 48 (within 15 s 37 / 48 vs 46 / 48: it climbs fast or not at all);
  - camera off, 12 cm pit 48 / 48 vs 42 / 48;
  - with 20 ms motor delay it still climbs the 17 cm pit within 8 s in 54 % (s7 4 %); with the camera off in 29 % (s7 4 %).
  - Weak, like s7, with 20 % lower PD gains (8 %) and with a map 8 cm too low (8 % on 17 cm).
- Its ONNX uses the TensorRT-safe graph (trained after the q/k/v fix) and has the same architecture as s7, but its TensorRT parity on the Orin was not checked that night (the Orin was offline); it was checked on 2026-12-21 (below).
- 20:57: the queue's screening verdict was always empty (an editing slip had stripped the quotes from its `awk` call), so the automatic held-out eval could not trigger. Fixed and the main loop restarted again; s11 failed screening anyway, and s12 keeps the old job code.

### 2026-12-20/21 — Round 8 (overnight, mixed plan): B2, dynamics randomization, Avoid, pit curriculum
- The user gave the server for 10–11 h (from 22:00) and asked for other terrain tasks, other perception weightings (Miki et al. 2022), and other robots (Go2-W, B2).
- Feasibility (22:00–22:20, smoke runs with 64 envs on the workstation RTX 3050 Ti):
  - B2 stairs with the robust camera recipe trains and exports: 3.55 M actor, `cam_scan` 2016-D (`[3, 24, 28]`), steps up to 22 cm.
  - Avoid-Go2 with gate + faults + dropout + head 0.03 trains.
  - The new dynamics randomization overrides (§4) train and are stored in `run_config.json`.
  - Go2-W is not possible yet: no Go2-W model exists on the workstation or server (only `unitree_sdk2` examples), and it needs wheel actions and rewards.
  - The Orin Nano (`dm@10.198.1.242`) was unreachable from the workstation (timeout) and the laptop, so no Jetson test ran that night.
- Perception weighting: in Miki et al. 2022 and in this repo (`--runner.actor-gated-fusion True`) the weight of the camera is a learned gate, `sigmoid(MLP(GRU output))` on the camera embedding. It is not a runtime knob. What can be set is the training mix (`cam-fault-probs`, `cam-dropout-prob`, `policy.terrain-pred-weight`); at runtime a blank map (camera off) is the only "weight 0" the policy was trained for. To see whether the gate does what the paper intends, eval now records the gate value; seed 7 and seed 4 were evaluated under all map and dynamics conditions into `<run dir>/robust2/` (`robust2.txt`).
- Queue (after Round 7 s14–s16; interleaved so every topic gets a result early; each job about 38–50 min):
  1. `b2_camGFT003drop_D_s1` — B2 stairs, config D + gate + faults + dropout + head 0.03.
  2. `r8_camGFT003drop_DR_s1` — deployment recipe + `actuator-delay-lag 0,4` (0–20 ms) + `pd-gain-scale 0.8,1.2` + `base-mass-add-kg -0.5,1.5`.
  3. `av_camGFT003drop_s1` — Avoid-Go2, 12000 iters, gate + faults + dropout + head 0.03.
  4. `r8_camGFT003drop_P_s9` — config P (demote-fraction 0.15, pit share 0.5).
  5. `b2_…_s2`, 6. `r8_…_DR_s2`, 7. `av_…_s2`, 8. `r8_…_P_s10`, 9. `r8_…_DR_s3`, 10. `r8_…_P_s11`, 11. `r8_…_P_s12`.
- 00:08: B2 at 2048 envs ran out of GPU memory at the first iteration (PyTorch held 41.7 GB of 44 GB; its 24 × 28 camera grid makes the spatial encoder's BPTT about 40 % larger than Go2's). The job was stopped before its retry, and both B2 jobs were requeued as `b2_camGFT003drop_D_n1024_s{1,2}` with 1024 envs × 20000 iters (20.5 M env steps, Go2 runs 24.5 M). `r8_camGFT003drop_DR_s1` started first in its slot.
- 00:51: B2 at 1024 envs ran out of memory the same way (41.8 GB at iteration 0): the memory is set by the policy BPTT batch (`policy.batch_size`, 2048 for medium; the large / xl presets already cap it at 512 / 384), not by `num_envs`. Requeued as `b2_camGFT003drop_D_pb1024_s{1,2}`: 2048 envs × 12000 iters with `--runner.policy.batch-size 1024`; it trains at about 37 GB.
- Results:
  - `r8_camGFT003drop_DR_s1` (`2026-12-21_00-09-41`, dynamics randomization): screen fails only on the camera-off fallback. Eval seeds 0–2: overall 282 / 288; 17 cm pit 18 / 24 within 8 s, **24 / 24 within 15 s**; camera off: 12 cm pit 15 / 24, 17 cm descent 24 / 24; map 8 cm low 22 / 24.
    - Robustness (pit 12 / 17 cm, 8 s; steep 13 / 17 cm): nominal 100 / 67 (4), 100 / 100; delay 10 ms 100 / 67, 100 / 100; delay 20 ms 96 (4) / 46 (4), 100 / 100; Kp, Kd ×0.8 100 / 17; ×1.2 100 / 79; camera off 62 / 0, 100 / 100; map 8 cm low 92 / 12; gate 0.51.
    - Against seed 7 (same protocol): 17 cm pit under 20 ms delay 46 % vs 4 %, 17 cm descent under 20 ms delay 100 % vs 75 % with 21 % falls, 17 cm pit with Kp ×0.8 17 % vs 0 %. One seed; s2 and s3 follow.
- 01:3x: Avoid-Go2 training holds about 45 GB of the 46 GB, so evals running next to it ran out of memory (B2's robustness evals). The B2 eval job was paused (`kill -STOP`, `campaign/pause_b2_eval.sh`) until Avoid finished training, and `run_eval` now waits up to 20 min for 1 GB of free GPU memory before each attempt and tries 4 times. Go2 stair training leaves 1–2 GB, enough for evals.
  - `r8_camGFT003drop_P_s10` (`2026-12-21_04-16-37`, pit curriculum): fails. Overall 264 / 288; 17 cm pit 1 / 24 within 8 s, 7 / 24 within 15 s; camera off 12 cm pit 16 / 24, 17 cm descent 18 / 24; map 8 cm low 23 / 24. Pit curriculum at the end: level 5.02, 23 % on the top two rows — as high as P s9, yet it barely climbs 17 cm, so a higher pit curriculum does not by itself make a seed climb.
  - `r8_camGFT003drop_P_s11` (`2026-12-21_05-40-29`, pit curriculum): fails. Overall 261 / 288; 17 cm pit 0 / 24 within 8 s, 3 / 24 within 15 s; camera off 12 cm pit 18 / 24, 17 cm descent 24 / 24; map 8 cm low 23 / 24. Pit curriculum at the end: level 5.09, 27 % on the top two rows.
  - `r8_camGFT003drop_P_s12` (`2026-12-21_06-20-14`, pit curriculum): fails. Overall 264 / 288; 17 cm pit 0 / 24 within 8 s, 8 / 24 within 15 s; camera off 12 cm pit 23 / 24, 17 cm descent 13 / 24; map 8 cm low 24 / 24.
  - Pit curriculum (config P) over 4 seeds: the pit level rises as intended (5.0–5.2 at the end, 23–31 % on the top two rows; config D about 4.7 and 15 %), but only 1 / 4 seeds reaches the 17 cm target (s9), the same rate as config D (6 / 24 over Rounds 4–7). The decision rule (≥ 2 / 4) is not met, so config P is not continued. Its one climber (s9) is the best nominal 17 cm climber but falls on steep descents.
  - `r8_camGFT003drop_DR_s2` (`2026-12-21_03-32-20`): passes on eval seeds 0–2, fails on held-out seeds 3–5 (camera off 12 cm pit 15 / 24). Seeds 0–5: overall 531 / 576; 17 cm pit 9 / 48 within 8 s, 35 / 48 within 15 s; camera off 37 / 48; map 8 cm low 45 / 48. A slow climber: 17 cm pit within 8 s 12 % nominal and 12 % with 20 ms delay (no further loss), 25 % with 10 ms, 4 % with Kp ×0.8, 46 % with Kp ×1.2; steep descents 83–96 % in every condition with at most 8 % falls.
  - `r8_camGFT003drop_DR_s3` (`2026-12-21_04-59-19`): fails. Overall 260 / 288; 17 cm pit 9 / 24 within 8 s, 19 / 24 within 15 s; camera off 12 cm pit 10 / 24, 17 cm descent 9 / 24; map 8 cm low 23 / 24. Robustness: 17 cm pit within 8 s 42 % nominal, 54 % with 10 ms delay, 38 % with 20 ms, 8 % with Kp ×0.8, 79 % with Kp ×1.2; steep 17 cm descent 67 % nominal (46 % with 20 ms, 17 % falls).
  - Dynamics randomization over 3 seeds: the 17 cm climb loses little to a 20 ms motor delay (67 → 46, 12 → 12, 42 → 38 %), whereas every policy trained without it loses most of it (s7 33 → 4, s4 79 → 29, P s9 92 → 12 %; s13 62 → 54 is the exception). PD gains 20 % low still break the 17 cm climb for every policy (4–25 %), DR included, although ×0.8 is inside the training range. None of the three DR seeds passes the camera-off fallback on held-out seeds, so no DR policy replaces s13 yet; the recipe is worth more seeds.
  - `b2_camGFT003drop_D_pb1024_s1` (`SuperMimic-Quad-Stairs-B2/2026-12-21_00-53-52`, 38 min): passes the screen on eval seeds 0–2. B2's steps are taller: eval L2 ≈ 16 cm, L3 = 22 cm (`0.03 + k/3 × 0.19`). Overall 285 / 288; 22 cm pit 21 / 24 within 8 s, 22 / 24 within 15 s; camera off: 16 cm pit 23 / 24, 22 cm descent 24 / 24; map 8 cm low 23 / 24. The B2 actor has 3.55 M parameters and a 2016-D camera input.
    - Its automatic held-out eval failed: `heldout_eval.sh` (and `eval_camera_robustness.sh`) had the Go2 task hard-coded, so the B2 weights did not load. Both now take the task from the run dir (`logs/<task>/<ts>`); `campaign/redo_b2_heldout.sh` re-runs the held-out eval when the job ends.
    - Held-out seeds 3–5 (redone): overall 285 / 288; 22 cm pit 21 / 24 within 8 s (19 / 24 in the separate 15 s test); camera off 16 cm pit 24 / 24, 22 cm descent 24 / 24; map 8 cm low 23 / 24 → **passes**. Over eval seeds 0–5: overall 570 / 576, 22 cm pit within 8 s 42 / 48, camera-off 16 cm pit 47 / 48. B2 handles its 22 cm steps better than Go2 its 17 cm steps (22 cm is 47 % of B2's 0.47 m stance height; 17 cm is 55 % of Go2's 0.31 m).
  - `b2_camGFT003drop_D_pb1024_s2` (`SuperMimic-Quad-Stairs-B2/2026-12-21_02-55-39`): fails. Overall 262 / 288; 22 cm pit 9 / 24 within 8 s, 8 / 24 within 15 s; camera off: 16 cm pit 17 / 24, 22 cm descent 12 / 24; map 8 cm low 23 / 24. Seed-to-seed spread on B2 is as large as on Go2.
  - `av_camGFT003drop_s1` (`SuperMimic-Quad-Avoid-Go2/2026-12-21_01-32-07`, Avoid with gate + faults + dropout + head 0.03, 12000 iters, 40 min): overall 227 / 240 (95 %; first batch: S 62, M 79, L 84, XL 90 %).
    - Per terrain (L2 / L3, n = 24 each): pillars 24 / 24; chicane 23 / 22 (1 collision); stairs with pillars (descent) 24 / 24; clean stairs (descent) 24 / 21 (3 falls); **pit ascent with pillars 22 / 19** (first batch at L3: M 0 %, L 4 %, XL 21 %); 15 s pit test 24 / 19.
    - Robustness (pit L2 / L3; pillars L2 / L3; falls f, collisions c): camera off 19 / 5, 24 (10 c) / 23 (15 c) — without the map it walks into pillars in 42–62 % of trials; map 8 cm low 24 / 13; map 8 cm high 23 / 16; noisy 24 / 18; delay 20 ms 21 (2 f) / 7 (3 f); Kp, Kd ×0.8 23 / 6.
  - `r8_camGFT003drop_P_s9` (`2026-12-21_02-13-29`, pit-focused curriculum): **passes screen and held-out**. Eval seeds 0–5: overall 544 / 576; 17 cm pit 34 / 48 within 8 s, 45 / 48 within 15 s; camera off 12 cm pit 46 / 48; map 8 cm low 48 / 48; camera-off 17 cm descent only 33 / 48. Pit curriculum at the end: level 5.07, 24 % on the top two rows (s13 with config D: 4.67, 15 %).
    - Robustness (pit 12 / 17 cm; steep 13 / 17 cm; falls in brackets): nominal 100 / 92, 88 (8) / 96 (4); camera off 100 / 25, 100 / 67 (21); map 8 cm high 96 / 4 (8), 83 (12) / 58 (17); map 8 cm low 100 / 88 (4), 100 / 96; delay 10 ms 96 / 54, 96 (4) / 83 (17); **delay 20 ms 75 (12) / 12 (8), 58 (29) / 54 (46)**; Kp, Kd ×0.8 96 / 4, 96 / 88 (8); ×1.2 100 / 54 (8), 96 / 83 (8).
    - The best nominal 17 cm climber so far (92 % within 8 s on this protocol), but it falls on steep descents (4–8 % nominal, up to 46 % with 20 ms delay) and loses the pit with a map 8 cm too high. More pit experience at the cost of the other columns' robustness; one seed.
- 04:14: `av_camGFT003drop_s2` ran out of memory at start because the previous job's evals held 1–2 GB (Avoid needs about 45 GB), and during its 300 s retry wait the loop started `r8_camGFT003drop_P_s10` on the freed GPU. It was stopped and requeued as `av_camGFT003drop_s2b` needing 43 GB free, so it starts only on an idle GPU (after P s10's evals). Avoid jobs need this setting.
- 04:56: `av_camGFT003drop_s2b` started in the moment between P s10's training and its evals, and ran out of memory again when an eval that was already running held 1 GB (pausing the eval job does not stop a running eval). The loop then started `r8_camGFT003drop_DR_s3`. Avoid s2 was requeued as `av_camGFT003drop_s2c` at the end of the queue, and the loop now starts a job needing ≥ 40 GB only when no `eval_quad.py` / `heldout_eval.sh` process runs (it waits for the previous job's evals to finish).
- Every job is now also evaluated under motor delay 10 / 20 ms and Kp, Kd ×0.8 / ×1.2 (`ROBUST_CONDS` adds `lag2 lag4 kp08 kp12`).
- Decision rules:
  - Dynamics randomization: compare against seed 7 under `lag2`/`lag4`/`kp08`/`kp12`; keep it if it holds the nominal results and degrades less.
  - Config P: at least 2 of 4 seeds reach the 17 cm target (baseline about 3 / 16) → train more P seeds.
  - B2 and Avoid: first results on the robust recipe, no target yet.
- Baselines under dynamics mismatch, with gate values (`robust2/`, eval seeds 0–2, pit + steep, success % with falls in brackets; `lag2` / `lag4` = 10 / 20 ms motor command delay, `kp08` / `kp12` = Kp and Kd ×0.8 / ×1.2):

| Condition | s7 pit 12 / 17 cm | s7 steep 13 / 17 cm | s4 pit 12 / 17 cm | s4 steep 13 / 17 cm |
| :--- | :--- | :--- | :--- | :--- |
| nominal | 100 / 33 | 100 / 100 | 100 / 79 | 100 / 100 |
| camera off | 83 / 4 | 96 (4) / 88 (12) | 17 / 0 | 100 / 96 |
| map 8 cm low | 100 / 12 | 100 / 100 | 100 / 29 | 100 / 100 |
| delay 10 ms | 96 / 38 (4) | 100 / 92 (8) | 100 / 92 | 100 / 100 |
| delay 20 ms | 92 (4) / 4 (8) | 96 (4) / 75 (21) | 100 / 29 (4) | 96 / 92 |
| Kp, Kd ×0.8 | 100 / 0 | 100 / 100 | 100 / 25 | 100 / 100 |
| Kp, Kd ×1.2 | 100 / 58 | 100 / 100 | 100 / 92 | 100 / 100 |

  - Seed 13 (`r7_camGFT003drop_D_s13`) under the same protocol (pit 12 / 17 cm; steep 13 / 17 cm): nominal 100 / 62 (4), 100 / 96; camera off 100 / 29, 92 (8) / 83 (8); map 8 cm high 100 / 33 (8), 92 / 79; map 8 cm low 83 / 8, 100 / 100; noisy 100 / 54; shifted 96 / 54; delay 10 ms 96 / 67, 100 / 96; delay 20 ms 100 / 54 (8), 100 / 88 (4); Kp, Kd ×0.8 100 / 8; ×1.2 100 / 42. Gate 0.505 everywhere.
    - Against seed 7 it climbs the 17 cm pit within 8 s far more often under 20 ms delay (54 % vs 4 %) and with the camera off (29 % vs 4 %), but it is as weak with 20 % lower PD gains (8 %) and with a map 8 cm too low (8 %).
  - The 17 cm climb is fragile to the motor model: with 20 % weaker PD gains seed 7 climbs 0 / 24 and seed 4 6 / 24; with 20 ms delay 1 / 24 and 7 / 24, and seed 7 then falls on 17 cm descents (21 %). 10 ms delay is harmless. This is the case for the dynamics randomization runs.
  - The same nominal cell gave s7 12 / 24 on the 17 cm pit in `robust/` (12-18) and 8 / 24 here: MuJoCo Warp is not deterministic, so single cells of 24 trials move by a few trials.
  - **The camera gate does nothing.** Its mean is 0.505 (s7) / 0.49 (s4) in every condition, camera off included; per trial it stays within 0.496–0.513. The gate's output layer is close to its initialization (largest weight 0.23, bias ±0.16), so each channel stays near 0.5. The reason is architectural: the camera embedding enters the GRU ungated, and the gate only scales a skip path from the camera embedding to the action decoder, which the GRU already covers. The robustness to wrong or missing maps comes from training with faults and dropout through the GRU, not from the gate. Making the camera weight a real, adjustable quantity would need the gate in front of the GRU input and a supervision signal (for example the known per-episode fault / dropout flags), as the paper's reconstruction loss gives it.
- 22:17 incident: the first restart of the queue loop also killed s13's job subshell (it was re-parented to PID 1 when the loop died, and the restart picked processes by "parent is PID 1"). Its held-out eval kept running as an orphan; `campaign/finish_s13.sh` waits for it and finishes the job (held-out screen, archive, `.done`). Fixed with `loop.pid` and a restart script that decides before killing.

- `av_camGFT003drop_s2c` (`SuperMimic-Quad-Avoid-Go2/2026-12-21_07-14-01`, third attempt of Avoid seed 2): overall 209 / 240 (87 %); pit ascent with pillars L2 / L3 23 / 10 (15 s: 24 / 15); chicane 21 / 19; clean stairs 24 / 20 (4 falls); pillars 23 / 22. Weaker than seed 1; Avoid has the same seed spread as the stair task.

#### Round 8 summary (2026-12-21 08:10)
- Overnight on the L40S (22:00–08:06): Round 7 s14–s16 and 11 Round 8 jobs (B2 needed two restarts for memory, Avoid seed 2 three). Seeds 7 and 4 and 13 were also evaluated under dynamics mismatch, with gate values.
- Picks:
  - **Go2 stairs: `r7_camGFT003drop_D_s13`** (`2026-12-20_21-20-21`), now the §4 deployment checkpoint; TensorRT parity on the Orin checked on 2026-12-21 (below).
  - **B2 stairs: `b2_camGFT003drop_D_pb1024_s1`** (`SuperMimic-Quad-Stairs-B2/2026-12-21_00-53-52`): eval seeds 0–5 overall 570 / 576, 22 cm pit within 8 s 42 / 48, camera-off 16 cm pit 47 / 48. Train B2 with `--runner.policy.batch-size 1024` (2048 needs more than 44 GB). 1 of 2 seeds passes.
  - **Go2 Avoid: `av_camGFT003drop_s1`** (`SuperMimic-Quad-Avoid-Go2/2026-12-21_01-32-07`): 95 % overall, 17 cm pit with pillars 19 / 24 at L3 (first batch XL 21 %). The robust recipe carries over to Avoid; seed 2 reached 87 %.
- Findings:
  1. The learned camera gate does nothing (≈ 0.5 in every condition): the camera weight is not adjustable, and robustness to bad maps comes from the GRU path trained with faults and dropout. A usable camera-weight knob needs the gate in front of the GRU and a supervision signal.
  2. The 17 cm climb is fragile to the motor model. Dynamics randomization (3 seeds) keeps most of the climb under a 20 ms delay; policies without it lose most of it (s13 is the exception). PD gains 20 % low break the climb for every policy, DR included. No DR seed passed the camera-off fallback on held-out seeds.
  3. The pit-focused curriculum (config P) raised the pit curriculum but not the share of seeds that climb 17 cm (1 / 4).
  4. Seed spread dominates on every task (B2 s1 vs s2, Avoid s1 vs s2, DR s1–s3).
- Not done: Go2-W (no model on the machines; needs the official model and wheel actions), Orin tests (offline that night; run on 2026-12-21, below).
- Next steps:
  1. Done on 2026-12-21 (below). Orin: `~/orin_bundle_r8` on the workstation holds the ONNX and recorded pit-climb inputs of go2_s13, go2_dr_s1, b2_s1 and avoid_s1 (ONNX / PyTorch parity ≤ 1.5e-6). Copy it to the device, run `bash bench_orin.sh ~/orin_bundle_r8` there, then `scripts/orin/compare_replay.py` per model.
  2. Dynamics randomization: 6–8 more seeds, screened against the same targets plus `lag4`; consider a lower PD gain range (for example 0.7–1.2).
  3. If a runtime camera weight is wanted: gate the GRU's camera input and supervise the gate with the per-episode fault / dropout flags.
  4. More B2 and Avoid seeds before deploying either.

### 2026-12-21 — Orin Nano: TensorRT check of the Round 7/8 picks
- The Orin Nano (`dm@10.198.1.242`) was reachable again, and the workstation is back on 10.198.1.x. `bash bench_orin.sh ~/orin_bundle_r8` ran on the device at 09:56–10:03 (JetPack R36.5, TensorRT 10.3, MAXN_SUPER, navcore running).
- All four FP16 engines built and match ONNX Runtime FP32 over their recorded climbs, with the GRU state fed back. The error does not grow along the replay: the last 50 steps match the first 50.

| Model | Replay steps | Max action diff (mean) | GPU compute median (ms) | Loop step median / p99 (ms) |
| :--- | :--- | :--- | :--- | :--- |
| Go2 stairs s13 (deployment) | 273 | 5.8e-3 (9.0e-4) | 0.61 | 0.84 / 1.33 |
| Go2 stairs DR s1 | 316 | 6.2e-3 (1.0e-3) | 0.61 | 0.84 / 1.05 |
| B2 stairs s1 | 338 | 8.4e-3 (9.5e-4) | 0.62 | 0.85 / 1.03 |
| Go2 Avoid s1 | 231 | 6.1e-3 (9.2e-4) | 0.61 | 0.84 / 1.03 |

- B2's larger camera input (2016-D) costs 0.01 ms. Every pick fits the 20 ms budget of the 50 Hz loop with a wide margin. A closed-loop test on the robot is still open.
- The one-page report (Claude Doc "SuperMimic 四足训练成果与 Jetson 实测报告") was brought up to date with s13, B2, Avoid and these results.

### Reference: Miki et al. 2022, "Learning robust perceptive locomotion for quadrupedal robots in the wild" (Science Robotics, arXiv 2201.08117)
The user pointed to this paper on 2026-12-17. ANYmal C in RaiSim; teacher–student training.
- What it does:
  - A belief encoder (2-layer GRU) fuses proprioception with 208 height samples on rings around each foot.
  - An attentional gate `b = g_b(b') + sigmoid(g_a(b')) ⊙ l_e` decides how much exteroception reaches the policy.
  - A decoder reconstructs the noiseless heights, with loss weight 0.5 next to behaviour cloning.
  - The student is trained with a mapping-failure noise model, drawn per episode: nominal 60 %, large offset / drift 30 %, large noise 10 %, plus per-step point and foot noise and outliers.
  - Box stairs up to 22 cm; adaptive terrain curriculum; a CPG with 0.2 m nominal swing height.
  - The proprioceptive baseline starts failing at 20 cm steps on ANYmal (front legs get stuck); the perceptive policy climbs 30.5 cm, and still climbs stairs with the sensors covered by recognising the riser on contact.
- How it maps onto this repo:
  - The terrain head (`policy.terrain_pred_weight`) plays the role of their decoder, but reconstructs from the GRU state of our actor.
  - The fault model is `runner.cam_fault_probs` (offset / noisy shares), with `cam_fault_z_m`, `cam_fault_xy_m` and `cam_fault_noise_m`. It shifts the camera map in world xy, offsets its heights, or adds noise and 5 % outliers, once per episode, in the real env and through imagination. `eval_quad.py --cam-fault z,x,y,noise` applies one fault to every trial.
  - `runner.actor_gated_fusion` gates the camera embedding before the action decoder with `sigmoid(MLP(GRU output))`.
  - `runner.cam_dropout_prob` blanks the map entirely; the paper did not train with dropout.
  - A Go2 step of 17 cm is relatively taller than 20 cm for ANYmal, so blind failure at 17 cm is consistent with the paper's baseline.
  - Not adopted: teacher–student distillation (the world model and critic already use the privileged map), the per-foot ring sampling, and the CPG action space.
