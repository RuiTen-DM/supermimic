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
│   ├── run_multisize_avoid_suite.sh       # End-to-end S/M/L/XL benchmark + avoidance training & eval suite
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

| Model Size (`--runner.model-size`) | Deployed `SpatialPerceptiveActor` | Spatial Transformer + Cross-Attn | Stacked LayerNorm-GRU | Training `PerceptiveDynamics` (L40S only) | FP32 `.onnx` / FP16 TRT Size | ORT CUDA `batch=1` Median | Stairs+Pillars Speed Err / Falls |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`small`** | **`0.837 M`** | `1` spatial block (`D=64`), `2` queries | `1 × 256` (`256D`) | `3.39 M` | `3.23 MB` / `1.61 MB` | `0.641 ms` | `0.292 m/s` / `3` falls (`0` hits) |
| **`medium`** *(Recommended)* | **`3.501 M`** | `2` spatial blocks (`D=160`), `4` queries | `2 × 384` (`768D`) | `7.40 M` | `13.38 MB` / `6.69 MB` | `0.835 ms` | **`0.174 m/s` / `0` falls (`0` hits)** |
| **`large`** | **`10.677 M`** | `4` spatial blocks (`D=256`), `6` queries | `3 × 512` (`1536D`) | `13.46 M` | `40.74 MB` / `20.37 MB` | `1.359 ms` | **`0.078 m/s` / `0` falls (`0` hits)** |
| **`xl`** *(Teacher Ceiling)* | **`24.637 M`** | `5` spatial blocks (`D=384`), `8` queries | `3 × 704` (`2112D`) | `21.56 M` | `94.12 MB` / `47.06 MB` | `1.130 ms` | **`0.046 m/s` / `0` falls (`0` hits)** |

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

### Evaluate Checkpoint on Pillar Forest (`--terrain-col 0`) or Stairs+Pillars (`--terrain-col 2`)
```bash
MUJOCO_GL=egl uv run --no-sync src/supermimic/scripts/eval_quad.py \
  SuperMimic-Quad-Avoid-Go2 \
  --checkpoint-dir logs/SuperMimic-Quad-Avoid-Go2/<TIMESTAMP> \
  --terrain-col 2 --terrain-level 3 --cmd-vx 0.85 \
  --video-path logs/SuperMimic-Quad-Avoid-Go2/<TIMESTAMP>/eval_stairs_pillars.mp4
```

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
