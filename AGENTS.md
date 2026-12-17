# AGENTS.md — SuperMimic Quadruped Perceptive Locomotion, Obstacle Avoidance & Multi-Size Orin Nano Guide

This repository extends [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) (built on `mjlab` / MuJoCo Warp) with a **WandB-free multi-backend training & evaluation stack** and a **Unitree Quadruped Perceptive World-Model Locomotion & Obstacle-Avoidance subsystem (`supermimic.quad`)** targeting **Unitree Go2, Go1, and B2** deployed on **NVIDIA Jetson Orin Nano 8GB** (over RJ45 Gigabit Ethernet `unitree_sdk2`).

---

## 1. Repository Layout & Added Modules

```text
supermimic/
├── AGENTS.md                              # Architecture, workflows, and Orin Nano / server guide
├── scripts/
│   ├── pull_logs.sh                       # Tar-over-SSH lightweight log/ONNX/MP4 pull + offline HTML builder
│   ├── run_local_nav_sim.sh               # Standalone local Go2 interactive 3D navigation simulator launcher
│   ├── run_large_avoid.sh                 # Large (10.7M) avoidance train (2500 iters) + pillar/stairs eval
│   ├── run_multisize_avoid_suite.sh       # End-to-end S/M/L/XL benchmark + avoidance training & eval suite
│   ├── run_stairs_blind_medium.sh         # Round 2: blind medium stair gait (+/- terrain head) train & seeded eval
│   ├── run_stairs_blind_round3.sh         # Round 3: 4 x 12k-iter blind medium runs ({no head, head@0.03} x 2 seeds, MAX_PARALLEL=3) + eval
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
│   │   ├── env_cfgs.py                    # MuJoCo Warp flat, continuous-stair, and obstacle-avoidance env factories
│   │   └── quad_runner.py                 # QuadSuperMimicRunner (--runner.model-size {small,medium,large,xl})
│   ├── scripts/
│   │   ├── train_quad.py                  # CLI trainer for all 9 quadruped tasks
│   │   ├── eval_quad.py                   # WandB-free evaluator: ONNX parity + ESDF clearance + EGL .mp4 rollout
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

Notes: dynamics sizes are from each run's `run_config.json`; latency is ONNX Runtime CUDA on the L40S, **not** Orin Nano (TensorRT FP16 on-device latency has not been measured yet). Eval columns come from the seeded suite in §4 (3 seeds × 80 trials, 95% Wilson interval in brackets); see §6 for the per-terrain breakdown. Training budgets differ (S/L 2500 iters, M/XL 4000), so L vs M is confounded. The earlier "Stairs+Pillars Speed Err / Falls" column came from the old single-tile eval and was dropped.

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
  4. The curriculum plateaued. Mean terrain level peaked at about 5.1 / 7 near iter 8000 and settled at about 4.5 by 12000. The pit level ended at 4.6–4.7 / 7 in all four runs, which is pit steps of about 12 cm (0.03 + 0.66 × 0.14 m), the same as play L2. Training never reaches 17 cm steps, and more iterations alone are unlikely to change that. The promotion rule (`terrain_levels_vel` in mjlab) demotes an env that walks less than half its commanded distance, and commands go up to 1.8 m/s forward, so slow but successful climbs may count as failures. This is a hypothesis; it has not been checked.
  5. The terrain head's fit got worse as the terrain got harder: R² 0.5–0.64 early, 0.18–0.21 at the end (MSE 3.1–3.7 in (0.1 m)² units, RMSE about 18–19 cm).
  6. Longer-trained policies walk slower: speed ratio 0.87–0.92 vs 0.95 in Round 2.
- 15 s pit re-test command (per run, seeds 0–2): `eval_quad.py SuperMimic-Quad-Stairs-Go2 --checkpoint-dir <run> --seed <s> --terrain-cols 2, --terrain-levels 2,3 --num-steps 750 --verify-onnx False`. Results and videos (`<run>_pit_L3_h0_15s.mp4`, seed 0 env 8 = L3 heading 0) are in `remote_logs/round3_pit15s/` (server: `/root/gpufree-data/round3_pit15s/`). The env count differs from the 8 s suite, so spawns differ too.
- Current best blind Stairs checkpoint: `2026-12-17_16-57-33` (notp_s2), the only one that climbs 17 cm steps. tp003_s2 (`2026-12-17_18-09-00`) is the most reliable up to 12 cm.

