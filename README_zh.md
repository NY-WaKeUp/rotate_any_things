# rotate_any_things

[English](README.md) | 中文

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/NY-WaKeUp/rotate_any_things/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

让仿真中的 Shadow Hand 在掌内连续交换两个物体的位置。每绕掌面法线交换 180° 计一次，角度在手掌坐标系下测量。项目基于 [mjlab](https://github.com/mujocolab/mjlab)、MuJoCo Warp 和 PPO。

## 一个策略，六组训练过的物体

[观看共享策略演示（X，29.5 秒）](https://x.com/yu_ning_philip/status/2138989713906426355) · [观看早期独立策略演示（X，22 秒）](https://x.com/yu_ning_philip/status/2138987295336476952)

第一轮实验用相同的奖励、课程和预算，为每组物体分别训练策略。第二轮用正则化在线适应（ROA）联合训练**一个共享策略**。评测时，策略根据近期关节位置、物体位姿和动作推断适应向量，无需显式输入物体尺寸和质量。

| 物体对 | 30 秒平均交换次数 | 完整持续 30 秒的试验 |
| --- | ---: | ---: |
| 保定球 | 29.95 | 128 / 128 |
| 草莓 | 15.17 | 112 / 128 |
| 圆柱＋立方体 | 8.12 | 101 / 128 |
| 立方体 | 6.40 | 74 / 128 |
| 梨 | 5.51 | 107 / 128 |
| 橡皮鸭 | 1.41 | 60 / 128 |

六组评测使用同一次训练（种子 42）第 48,000 轮的最终权重。每组 128 次试验，平均交换次数包含提前终止的试验。六组物体均参与过训练，尚未验证未见物体泛化或真机表现。

共享策略视频按原速播放精选片段。每组录制 32 条 8 秒仿真轨迹，按环境编号选取第一条持续满 8 秒且至少完成一次交换的轨迹。表格数据来自单独进行的 30 秒评测。

[训练环境](src/rotate_any_things/direct/multi_pair_env.py) · [策略实现](src/rotate_any_things/rl/ppo.py) · [评测脚本](scripts/eval_baoding_30s.py)

---

## 效果展示

### 分别训练的独立策略（侧视与俯视，15 秒）

| Baoding（15 秒完成 15 次交换） | StrawberryPair（15 秒完成 11 次交换） |
| :---: | :---: |
| <img src="docs/demos/baoding.gif" width="400" alt="Baoding Side+Top demo"> | <img src="docs/demos/strawberrypair.gif" width="400" alt="StrawberryPair Side+Top demo"> |

| PearPair（15 秒完成 12 次交换） | CylCubePair（`cylinder + cube`，15 秒完成 7 次交换） |
| :---: | :---: |
| <img src="docs/demos/pearpair.gif" width="400" alt="PearPair Side+Top demo"> | <img src="docs/demos/cylcubepair.gif" width="400" alt="CylCubePair Side+Top demo"> |

| CubePair（15 秒完成 7 次交换） | DuckPair（`RAT_PAIR="duck,duck"`，15 秒完成 4 次交换） |
| :---: | :---: |
| <img src="docs/demos/cubepair.gif" width="400" alt="CubePair Side+Top demo"> | <img src="docs/demos/duckpair.gif" width="400" alt="DuckPair Side+Top demo"> |

> [!NOTE]
> 这六张 GIF 使用下方基准表中的独立策略。每组在三个训练种子中选取 30 秒严格评测表现最好的模型，通过 `scripts/render_demo_dual.py` 渲染，使用完整 `SO(3)` 初始朝向，关闭课程。每组用五个固定种子（`0/1/7/10/42`）分别回放，展示交换次数最多的一次。

---

## 基准结果（统一配方与统一预算）

下表对应每组物体分别训练的 `rl_games` PPO 策略。训练实现、种子数量和模型选取方式与上方共享策略实验不同，两表的成绩差异不能单独归因于 ROA。

以下物体对均采用**完全相同的配方与训练预算**（`num_envs=8192`、`minibatch_size=16384`、`max_epochs=8000`、3 个随机种子 `42/43/44`），并在 30 秒确定性严格评测下测得（`scripts/eval_baoding_30s.py --num-envs 128 --seconds 30.0`，关闭课程，全部 `0 NaN`）。每个 seed 取其最后 4 个保存的 checkpoint 中最优者。

| 物体对 | 3-Seed `phases_end_mean`（s42 / s43 / s44） | 30 秒存活率（`survival_end`） |
|---|---|---|
| `Baoding` | `24.69` / `28.24` / `30.92` | `89.1%` / `95.3%` / `100.0%` |
| `StrawberryPair` | `18.38` / `15.25` / `16.23` | `96.9%` / `91.4%` / `92.2%` |
| `PearPair` | `17.58` / `14.91` / `15.41` | `89.8%` / `80.5%` / `85.9%` |
| `CylCubePair`（`cylinder + cube`） | `4.97` / `9.83` / `11.45` | `54.7%` / `82.8%` / `78.9%` |
| `CubePair` | `6.14` / `8.64` / `7.62` | `53.9%` / `66.4%` / `60.2%` |
| `DuckPair`（`RAT_PAIR="duck,duck"`） | `1.79` / `2.21` / `2.54` | `47.7%` / `49.2%` / `55.5%` |

---

## 核心特性

- **掌心坐标系周期性 Swap-and-Hold 任务**：旋转角度严格在当前手掌系下绕掌面法线度量，彻底封死“翻手腕刷分”通道；内建 $181^\circ$ `atan2` 支割线展开与单调峰值进度激励，并通过姿态走廊软权重（`center`、`stretch`、`axis_tilt`、`palm_drift`、`lf_behind`）门控稠密旋转引导。
- **三阶段单调课程**：
  1. **满 `SO(3)` 初始朝向爬坡**：从 $360^\circ$ 偏航 + 温和倾角（$\le 20^\circ$）起步，平滑过渡到精确 Haar 均匀 `SO(3)` 全空间随机朝向与关节复位噪声。
  2. **17 级门限自适应收窄**：配合 72% 下一阶就绪门控，逐级收窄交换角误差、目标向量距离、轴倾角、掌面漂移与中点漂移容差。
  3. **8 组物理域随机化（ADR）**：按课程等级同步放大手/物接触摩擦、质量/惯量/质心微扰（`pseudo_inertia`）、PD 增益、编码器零偏、子步控制延迟（`0–25 ms`）与质量自适应瞬态外力冲击。
- **任意物体自动缩放与贴面摆放**：支持 `assets/shadow_hand/objects/` 下任意 STL 资产（含 `ycb_objects/`、`contactdb_objects/`，以及 `scripts/fetch_assets.py` 下载的网格），自动读取包围盒、geom 原点归中、按几何平均等效半径 $R_* = \sqrt{R_{\text{in}} R_{\text{circ}}}$ 缩放，并基于旋转后 $L_1$/$L_2$ 支撑半径零穿透落位。

---

## 安装

需要 Linux `x86_64`（或用于 CPU 调试的 Apple Silicon macOS）、Python `>=3.11,<3.14`；完整训练需 NVIDIA GPU + CUDA 12 环境。

```bash
git clone https://github.com/NY-WaKeUp/rotate_any_things.git
cd rotate_any_things
uv sync
uv run python scripts/fetch_assets.py   # 下载 pear / strawberry 网格（本仓库不再分发）
```

---

## 快速开始

### 1. 训练与评估

```bash
# 训练 Baoding 双球任务（8192 并行环境）
uv run rotate-train --task RotateAnyThings-ShadowHand-Baoding-v0 --num-envs 8192

# 训练非球体物体对任务
uv run rotate-train --task RotateAnyThings-ShadowHand-CubePair-v0 --num-envs 8192

# 使用任意 STL 资产组合训练自定义物体对
RAT_PAIR="duck,duck" uv run rotate-train --task RotateAnyThings-ShadowHand-PairCustom-v0 --num-envs 8192

# 续训当前任务与奖励配置的最新 run
uv run rotate-train --task RotateAnyThings-ShadowHand-CubePair-v0 --resume

# 查看环境观测/动作维度与单步分项奖励
uv run rotate-probe --task RotateAnyThings-ShadowHand-Baoding-v0 --device cuda:0

# 加载 checkpoint 评估并录制完整 episode 视频
uv run rotate-play --task RotateAnyThings-ShadowHand-Baoding-v0 \
  --checkpoint runs/.../nn/....pth --num-envs 16 --play-games 1
```

Weights & Biases 日志默认关闭，按需开启：

```bash
uv run rotate-train --task RotateAnyThings-ShadowHand-Baoding-v0 \
  --wandb-activate --wandb-project rotate_any_things
```

### 2. 可视化、离线渲染与评测脚本

- **Viser 交互式 3D 回放**（[scripts/play_viser.py](scripts/play_viser.py)）：
  ```bash
  uv run python scripts/play_viser.py --checkpoint runs/.../nn/....pth --port 8080
  ```
- **无头 EGL 双视角（侧视+俯视）渲染**（[scripts/render_demo_dual.py](scripts/render_demo_dual.py)）：
  ```bash
  MUJOCO_GL=egl uv run python scripts/render_demo_dual.py \
    --task RotateAnyThings-ShadowHand-Baoding-v0 --checkpoint runs/.../nn/....pth --out-prefix outputs/demo
  ```
- **30 秒确定性长时程压测**（[scripts/eval_baoding_30s.py](scripts/eval_baoding_30s.py)）：
  ```bash
  uv run python scripts/eval_baoding_30s.py --task RotateAnyThings-ShadowHand-Baoding-v0 \
    --checkpoints runs/.../nn/....pth --mass-scale 1.2 --friction-scale 0.8
  ```
- **多种子训练曲线绘制**（[scripts/plot_rl_curves.py](scripts/plot_rl_curves.py)）：
  ```bash
  uv run python scripts/plot_rl_curves.py --exp "CubePair=runs/.../s42,runs/.../s43,runs/.../s44" --out-dir outputs/curves
  ```
- **后台守护训练（`systemd --user`）**（[scripts/train_service.sh](scripts/train_service.sh)）：
  ```bash
  ./scripts/train_service.sh start --gpu 0 --task RotateAnyThings-ShadowHand-Baoding-v0
  ./scripts/train_service.sh status
  ./scripts/train_service.sh logs
  ```

---

## 已注册任务

| 任务 ID | 物体组合 | 尺度与配置说明 |
|---|---|---|
| `RotateAnyThings-ShadowHand-Baoding-v0` | 双球 (`baoding`) | 球半径 `26.25 mm`，与 mesh pair 共用配方 |
| `RotateAnyThings-ShadowHand-CylinderPair-v0` | `cylinder + cylinder` | $R_* = 26.25\text{ mm}$ |
| `RotateAnyThings-ShadowHand-CubePair-v0` | `cube + cube` | $R_* = 26.25\text{ mm}$ |
| `RotateAnyThings-ShadowHand-BottlePair-v0` | `bottle + bottle` | 默认 `RAT_PAIR_R=0.020` |
| `RotateAnyThings-ShadowHand-CylCubePair-v0` | `cylinder + cube` | 异构物体对 |
| `RotateAnyThings-ShadowHand-StrawberryPair-v0` | `strawberry + strawberry` | 非凸水果网格 |
| `RotateAnyThings-ShadowHand-PearPair-v0` | `pear + pear` | 非凸水果网格 |
| `RotateAnyThings-ShadowHand-PyramidPair-v0` | `pyramid + pyramid` | 尖角几何体 |
| `RotateAnyThings-ShadowHand-PairCustom-v0` | 任意 `RAT_PAIR="obj1,obj2"` | 可用 `RAT_PAIR_R` / `RAT_PAIR_CZ` 覆盖尺寸与落点 |

---

## 环境与训练配置概览

- **控制频率**：20 Hz（`timestep = 0.005 s`，`decimation = 10`），`episode_length_s = 10.0`（200 步）。
- **非对称观测**（3 帧历史堆叠）：
  - **Actor（187 维）**：`joint_pos`（`3×24`）、环境局部系 `objects_pose`（`3×18`，位置 + 6D 旋转）、`last_action`（`3×20`）、`phase`（`1`）。
  - **Critic（201 维）**：Actor 观测 + `objects_lin_vel`（`6`）+ `objects_ang_vel`（`6`）+ `cycle_compensation`（`2`）。
- **动作空间**：[RestOffsetEMAPositionAction](src/rotate_any_things/tasks/rotate_multi/mdp/actions.py) 将 `a = 0` 锚定在掌心抓握 `rest` 位姿，支持 EMA 平滑、按关节物理半程缩放、开局保持与子步延迟环形缓冲。
- **PPO（`rl_games`）**：非对称 `actor_critic` MLP `[512, 512, 256, 128]`（`elu`）、`horizon_length = 8`、`minibatch_size = 16384`（CLI 默认）、`gamma = 0.99`、`tau = 0.95`、`lr = 5e-4`（adaptive，`kl_threshold = 0.016`）、`reward_shaper.scale_value = 0.01`、`torch_compile = False`。
- **目录与指纹校验**：每次训练落在 `runs/<task_slug>/<reward_version>/<timestamp>/<exp_name>/` 并写入 `meta.json` 奖励指纹；续训若奖励配置不一致则拒绝并退出码 `3`，需显式 `--ignore-meta` 才放行。

---

## 目录结构

```text
rotate_any_things/
├── assets/
│   └── shadow_hand/        # Shadow Hand MJCF 模型、网格与物体 STL（YCB、ContactDB；MultiGrasp 网格由 fetch_assets.py 下载）
├── docs/
│   └── demos/              # 精选双视角演示 GIF
├── scripts/                # Viser 回放、双视角 EGL 渲染、曲线绘制、30s 压测、systemd 脚本
├── src/rotate_any_things/
│   ├── assets/             # Shadow Hand / 物体 MjSpec 构建与 STL 包围盒测量
│   ├── rl/                 # rl_games 环境封装、run 目录与指纹校验
│   ├── scripts/            # rotate-train / rotate-play / rotate-probe 入口
│   └── tasks/rotate_multi/ # env_cfg、rl_games_cfg 与 mdp/（动作、奖励、事件、工作区盒等）
├── tests/                  # CPU 单元测试与 GPU 仿真缓冲 / NaN 稳定性校验
└── pyproject.toml
```

---

## 测试

```bash
# 快速 CPU 单元测试（无需 GPU / MuJoCo Warp）
for f in tests/test_envs.py tests/test_play_argv.py tests/test_run_layout.py \
         tests/test_ball_pair.py tests/test_palm_frame.py tests/test_workspace_box.py \
         tests/test_metrics.py tests/test_reward_terms.py tests/test_adr_dr.py; do
  uv run python "$f"
done

# GPU / MuJoCo Warp 检查（传 RAT_SKIP_ENV=1 可只做配置校验）
uv run python tests/test_sim_caps.py
uv run python tests/test_nan_stability.py
```

---

## Roadmap

- 测试共享策略在未见物体对上的表现和跨训练种子的稳定性。提升 `CylinderPair`、`BottlePair`、`PyramidPair` 的稳定性，验证仿真到真机的迁移。

---

## 开源协议

源代码基于 [MIT License](LICENSE) 开源。仓库内附带的第三方资产（Shadow Hand 模型、YCB 与 ContactDB 网格）沿用各自的许可证，其中部分仅限非商用。MultiGrasp 物体网格（如 `duck`、`pear`、`strawberry`）未声明许可证，因此本仓库不分发，需通过 `scripts/fetch_assets.py` 下载。详见 [NOTICE](NOTICE)。
