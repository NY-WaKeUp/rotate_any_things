# rotate_any_things

English | [中文](README_zh.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/NY-WaKeUp/rotate_any_things/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

A simulated Shadow Hand repeatedly trades the positions of two objects in its palm. One **swap** is a 180° exchange measured in the palm frame. The project uses [mjlab](https://github.com/mujocolab/mjlab), MuJoCo Warp and PPO.

## One policy, six trained pairs

[Watch the shared policy on X (29.5 s)](https://x.com/yu_ning_philip/status/2138989713906426355) · [Watch the earlier separate policies (22 s)](https://x.com/yu_ning_philip/status/2138987295336476952)

We first trained a separate policy for each pair using the same reward, curriculum and budget. We then trained **one shared policy** on all six pairs using Regularized Online Adaptation (ROA). At evaluation time it infers an adaptation vector from recent joint positions, object poses and actions. It receives no explicit object dimensions or masses.

| Object pair | Mean swaps in 30 s | Trials lasting 30 s |
| --- | ---: | ---: |
| Baoding balls | 29.95 | 128 / 128 |
| Strawberries | 15.17 | 112 / 128 |
| Cylinder + cube | 8.12 | 101 / 128 |
| Cubes | 6.40 | 74 / 128 |
| Pears | 5.51 | 107 / 128 |
| Rubber ducks | 1.41 | 60 / 128 |

All six rows use the final checkpoint at epoch 48,000 from a single training run (seed 42). We averaged swaps over all 128 trials per pair, including those that ended early. The policy trained on every pair shown here. Performance on unseen objects and physical hardware remains untested.

The shared-policy video shows selected clips at normal speed. For each pair we recorded 32 eight-second simulations and chose the first by environment index that lasted eight seconds and completed at least one swap. The table uses a separate 30-second evaluation.

[Training environments](src/rotate_any_things/direct/multi_pair_env.py) · [Policy](src/rotate_any_things/rl/ppo.py) · [Evaluation](scripts/eval_baoding_30s.py)

---

## Demos

### Separately trained policies (15 s, side and top views)

| Baoding (15 swaps in 15 s) | StrawberryPair (11 swaps in 15 s) |
| :---: | :---: |
| <img src="docs/demos/baoding.gif" width="400" alt="Baoding Side+Top demo"> | <img src="docs/demos/strawberrypair.gif" width="400" alt="StrawberryPair Side+Top demo"> |

| PearPair (12 swaps in 15 s) | CylCubePair (`cylinder + cube`, 7 swaps in 15 s) |
| :---: | :---: |
| <img src="docs/demos/pearpair.gif" width="400" alt="PearPair Side+Top demo"> | <img src="docs/demos/cylcubepair.gif" width="400" alt="CylCubePair Side+Top demo"> |

| CubePair (7 swaps in 15 s) | DuckPair (`RAT_PAIR="duck,duck"`, 4 swaps in 15 s) |
| :---: | :---: |
| <img src="docs/demos/cubepair.gif" width="400" alt="CubePair Side+Top demo"> | <img src="docs/demos/duckpair.gif" width="400" alt="DuckPair Side+Top demo"> |

> [!NOTE]
> These GIFs use the separate policies from the benchmark below. For each pair we chose the checkpoint with the best strict 30 s evaluation across three training seeds. We rendered five rollouts (seeds `0/1/7/10/42`) with `scripts/render_demo_dual.py`, full `SO(3)` initial orientation and curriculum off, and show the one with the most swaps.

---

## Benchmark (Uniform Recipe & Budget)

The table below reports separately trained `rl_games` PPO policies. The training implementation, seed count and checkpoint selection differ from the shared-policy experiment above, so these results do not isolate the effect of ROA.

All pairs below are trained with the **exact same recipe and budget** (`num_envs=8192`, `minibatch_size=16384`, `max_epochs=8000`, 3 seeds: `42/43/44`) and evaluated under deterministic 30 s strict rollouts (`scripts/eval_baoding_30s.py --num-envs 128 --seconds 30.0`, `use_curriculum=False`, `0 NaN` across all runs). Each seed reports the best of its last 4 saved checkpoints.

| Object Pair | 3-Seed `phases_end_mean` (s42 / s43 / s44) | 30 s Survival (`survival_end`) |
|---|---|---|
| `Baoding` | `24.69` / `28.24` / `30.92` | `89.1%` / `95.3%` / `100.0%` |
| `StrawberryPair` | `18.38` / `15.25` / `16.23` | `96.9%` / `91.4%` / `92.2%` |
| `PearPair` | `17.58` / `14.91` / `15.41` | `89.8%` / `80.5%` / `85.9%` |
| `CylCubePair` (`cylinder + cube`) | `4.97` / `9.83` / `11.45` | `54.7%` / `82.8%` / `78.9%` |
| `CubePair` | `6.14` / `8.64` / `7.62` | `53.9%` / `66.4%` / `60.2%` |
| `DuckPair` (`RAT_PAIR="duck,duck"`) | `1.79` / `2.21` / `2.54` | `47.7%` / `49.2%` / `55.5%` |

---

## Key Highlights

- **Palm-Frame Cyclic Swap-and-Hold**: Progress is measured strictly in the current palm frame around the palm normal, eliminating wrist-roll reward hacking. Unwrapped counter-clockwise angle tracking prevents the $181^\circ$ `atan2` branch-cut deadlock, and a smooth pose-corridor weight (`center`, `stretch`, `axis_tilt`, `palm_drift`, `lf_behind`) gates dense spin shaping.
- **3-Stage Monotonic Curriculum**:
  1. **Full `SO(3)` Orientation Ramp**: Starts with $360^\circ$ yaw + mild tilt ($\le 20^\circ$) and ramps smoothly to exact Haar-uniform `SO(3)` initial orientations plus per-joint hand reset noise.
  2. **17-Stage Gate Tightening**: Progressively narrows swap angle, target vector chord, axis tilt, palm drift, and center drift tolerances with a 72% next-stage readiness check.
  3. **8-Group Physical ADR**: Adapts hand/object friction, mass/inertia/COM perturbations (`pseudo_inertia`), PD gains, encoder bias, substep control latency (`0–25 ms`), and mass-adaptive transient external force/torque impulses.
- **Automatic Arbitrary-Object Scaling**: Any STL asset in `assets/shadow_hand/objects/` (including `ycb_objects/`, `contactdb_objects/`, and the meshes fetched by `scripts/fetch_assets.py`) is automatically measured by AABB, geom-centered, scaled via $R_* = \sqrt{R_{\text{in}} R_{\text{circ}}}$, and seated onto the palm using rotated $L_1$/$L_2$ support radii.

---

## Installation

Requires Linux `x86_64` (or Apple Silicon macOS for CPU inspection) with Python `>=3.11,<3.14` and an NVIDIA GPU with CUDA 12 for MuJoCo Warp training.

```bash
git clone https://github.com/NY-WaKeUp/rotate_any_things.git
cd rotate_any_things
uv sync
uv run python scripts/fetch_assets.py   # pear / strawberry meshes (not redistributed here)
```

---

## Quick Start

### 1. Train & Evaluate

```bash
# Train Baoding (dual spheres, 8192 parallel envs on cuda:0)
uv run rotate-train --task RotateAnyThings-ShadowHand-Baoding-v0 --num-envs 8192

# Train a non-spherical object pair
uv run rotate-train --task RotateAnyThings-ShadowHand-CubePair-v0 --num-envs 8192

# Train an arbitrary custom pair from assets/shadow_hand/objects/
RAT_PAIR="duck,duck" uv run rotate-train --task RotateAnyThings-ShadowHand-PairCustom-v0 --num-envs 8192

# Resume the latest run of the same task & reward configuration
uv run rotate-train --task RotateAnyThings-ShadowHand-CubePair-v0 --resume

# Inspect task dims and per-term step rewards
uv run rotate-probe --task RotateAnyThings-ShadowHand-Baoding-v0 --device cuda:0

# Evaluate a trained checkpoint (records full-episode MP4 clips)
uv run rotate-play --task RotateAnyThings-ShadowHand-Baoding-v0 \
  --checkpoint runs/.../nn/....pth --num-envs 16 --play-games 1
```

Weights & Biases logging is **opt-in**:

```bash
uv run rotate-train --task RotateAnyThings-ShadowHand-Baoding-v0 \
  --wandb-activate --wandb-project rotate_any_things
```

### 2. Visualization, Rendering & Evaluation Scripts

- **Interactive Viser Viewer** ([scripts/play_viser.py](scripts/play_viser.py)):
  ```bash
  uv run python scripts/play_viser.py --checkpoint runs/.../nn/....pth --port 8080
  ```
- **Headless Dual-View Renderer** ([scripts/render_demo_dual.py](scripts/render_demo_dual.py)):
  ```bash
  MUJOCO_GL=egl uv run python scripts/render_demo_dual.py \
    --task RotateAnyThings-ShadowHand-Baoding-v0 --checkpoint runs/.../nn/....pth --out-prefix outputs/demo
  ```
- **30-Second Deterministic Stress Evaluation** ([scripts/eval_baoding_30s.py](scripts/eval_baoding_30s.py)):
  ```bash
  uv run python scripts/eval_baoding_30s.py --task RotateAnyThings-ShadowHand-Baoding-v0 \
    --checkpoints runs/.../nn/....pth --mass-scale 1.2 --friction-scale 0.8
  ```
- **Publication-Style RL Curve Plotter** ([scripts/plot_rl_curves.py](scripts/plot_rl_curves.py)):
  ```bash
  uv run python scripts/plot_rl_curves.py --exp "CubePair=runs/.../s42,runs/.../s43,runs/.../s44" --out-dir outputs/curves
  ```
- **Background Training via `systemd --user`** ([scripts/train_service.sh](scripts/train_service.sh)):
  ```bash
  ./scripts/train_service.sh start --gpu 0 --task RotateAnyThings-ShadowHand-Baoding-v0
  ./scripts/train_service.sh status
  ./scripts/train_service.sh logs
  ```

---

## Registered Tasks

| Task ID | Objects | Target Radius / Notes |
|---|---|---|
| `RotateAnyThings-ShadowHand-Baoding-v0` | Dual spheres (`baoding`) | `26.25 mm`, shared pair recipe |
| `RotateAnyThings-ShadowHand-CylinderPair-v0` | `cylinder + cylinder` | $R_* = 26.25\text{ mm}$ |
| `RotateAnyThings-ShadowHand-CubePair-v0` | `cube + cube` | $R_* = 26.25\text{ mm}$ |
| `RotateAnyThings-ShadowHand-BottlePair-v0` | `bottle + bottle` | Default `RAT_PAIR_R=0.020` |
| `RotateAnyThings-ShadowHand-CylCubePair-v0` | `cylinder + cube` | Heterogeneous pair |
| `RotateAnyThings-ShadowHand-StrawberryPair-v0` | `strawberry + strawberry` | Non-convex fruit mesh |
| `RotateAnyThings-ShadowHand-PearPair-v0` | `pear + pear` | Non-convex fruit mesh |
| `RotateAnyThings-ShadowHand-PyramidPair-v0` | `pyramid + pyramid` | Sharp-edge geometry |
| `RotateAnyThings-ShadowHand-PairCustom-v0` | Any `RAT_PAIR="obj1,obj2"` | Override scale/position via `RAT_PAIR_R`, `RAT_PAIR_CZ` |

---

## Environment & Training Architecture

- **Control**: 20 Hz (`timestep = 0.005 s`, `decimation = 10`), `episode_length_s = 10.0` (200 steps).
- **Asymmetric Observations** (3-frame stacked):
  - **Actor (187-dim)**: `joint_pos` (`3×24`), env-local `objects_pose` (`3×18`, pos + 6D rotation), `last_action` (`3×20`), `phase` (`1`).
  - **Critic (201-dim)**: Actor obs + `objects_lin_vel` (`6`) + `objects_ang_vel` (`6`) + `cycle_compensation` (`2`).
- **Action Space**: [RestOffsetEMAPositionAction](src/rotate_any_things/tasks/rotate_multi/mdp/actions.py) anchors `a = 0` at the palm rest grip, applies EMA smoothing (`alpha = 0.5`), optional per-joint physical half-range scaling, warmup hold, and substep latency ring buffer.
- **PPO (`rl_games`)**: Asymmetric `actor_critic` MLP `[512, 512, 256, 128]` (`elu`), `horizon_length = 8`, `minibatch_size = 16384` (CLI default), `gamma = 0.99`, `tau = 0.95`, `lr = 5e-4` (adaptive, `kl_threshold = 0.016`), `reward_shaper.scale_value = 0.01`, `torch_compile = False`.
- **Run Layout & Meta Guard**: Runs are saved to `runs/<task_slug>/<reward_version>/<timestamp>/<exp_name>/` with `meta.json` reward fingerprints. Resuming with mismatched reward definitions exits with code `3` unless `--ignore-meta` is explicitly passed.

---

## Project Structure

```text
rotate_any_things/
├── assets/
│   └── shadow_hand/        # Shadow Hand MJCF + meshes + object STLs (YCB, ContactDB; MultiGrasp meshes via fetch_assets.py)
├── docs/
│   └── demos/              # Curated dual-view demo GIFs
├── scripts/                # Viser viewer, dual-view EGL renderer, curve plotter, eval, systemd service
├── src/rotate_any_things/
│   ├── assets/             # Shadow Hand & object MjSpec builders + STL bbox measurement
│   ├── rl/                 # rl_games wrapper, run layout & meta fingerprint guard
│   ├── scripts/            # rotate-train, rotate-play, rotate-probe entrypoints
│   └── tasks/rotate_multi/ # env_cfg, rl_games_cfg, and mdp/ (actions, rewards, events, workspace_box, ...)
├── tests/                  # CPU unit tests + GPU sim buffer / NaN stability checks
└── pyproject.toml
```

---

## Testing

```bash
# Fast CPU unit tests (no GPU / MuJoCo Warp required)
for f in tests/test_envs.py tests/test_play_argv.py tests/test_run_layout.py \
         tests/test_ball_pair.py tests/test_palm_frame.py tests/test_workspace_box.py \
         tests/test_metrics.py tests/test_reward_terms.py tests/test_adr_dr.py; do
  uv run python "$f"
done

# GPU / MuJoCo Warp checks (or pass RAT_SKIP_ENV=1 for config-only checks)
uv run python tests/test_sim_caps.py
uv run python tests/test_nan_stability.py
```

---

## Roadmap

- Evaluate the shared policy on unseen pairs and across training seeds. Improve stability on `CylinderPair`, `BottlePair` and `PyramidPair`, and test transfer to hardware.

---

## License

The source code is released under the [MIT License](LICENSE). Bundled third-party assets (Shadow Hand model, YCB and ContactDB meshes) keep their own licenses, some of which are non-commercial. The MultiGrasp object meshes (for example `duck`, `pear`, `strawberry`) declare no license, so they are not redistributed here and must be downloaded with `scripts/fetch_assets.py`. See [NOTICE](NOTICE).
