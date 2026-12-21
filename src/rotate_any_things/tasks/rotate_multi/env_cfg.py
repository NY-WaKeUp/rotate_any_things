"""Environment configurations for RotateAnyThings."""

from __future__ import annotations

import math
import os
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg, mdp as core_mdp
from mjlab.envs.mdp import terminations as mdp_term
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from rotate_any_things.assets import (
    SHADOW_HAND_JOINT_NAMES,
    get_object_cfg,
    get_shadow_hand_cfg,
)
from rotate_any_things.assets.objects import (
    stl_bbox,
    stl_support_vertices,
)
from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.tasks.rotate_multi import mdp as rotate_mdp
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    WorkspaceBox,
)

# Reward/task version. MUST be bumped when the `rewards` block below changes meaning:
# run directories, meta.json fingerprints and resume checks key off it.
REWARD_VERSION: str = "cyclic"

# Shared phase gates for every pair (baoding included). Restored cyclic recipe from
# the reference baoding run meta (tilt final=0.58 unified hard-object bar; no per-object geo_tilt).


def _pair_box(
    halves: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> WorkspaceBox:
    """按物件实测半尺寸缩放工作区盒（掌宽本身不变，只放大"允许跑到掌缘外"的余量）。

    默认盒的每一项都以球半径 R 为单位（成对轴、法向带宽、中点漂移、撑开上限），换成
    非球体后继续用 R 会出现两种错判：5.4 cm 圆柱的中点漂移上限只有 2.6 cm；更小的
    物件则反过来太宽松。这里把 R 换成 max 半尺寸 h，保持"一个物件尺度"的语义。
    """
    h: float = max(max(halves[0]), max(halves[1]))
    r_circ: float = max(
        math.sqrt(halves[0][0] ** 2 + halves[0][1] ** 2 + halves[0][2] ** 2),
        math.sqrt(halves[1][0] ** 2 + halves[1][1] ** 2 + halves[1][2] ** 2),
    )
    palm_edge: float = DEFAULTS.pair_hi - 0.5 * BAODING_BALL_RADIUS
    # Non-spherical corners (e.g. rotated cubes, r_circ = sqrt(3)*h = 34.6 mm) need
    # corner-to-corner separation ~2*r_circ (~69 mm) without tripping fall_pair_dist,
    # AND corner-rolling vertical lift (r_circ - h = +14.6 mm) without tripping fall_spin_high.
    # Never shrink workspace bounds below Baoding's R (26.25 mm) when volume-matched h < R
    # (CubePair h = 19.95 mm caused 82% false fall_spin_high drops on Phase 2).
    box_r: float = max(h, BAODING_BALL_RADIUS)
    spin_hi_bound: float = max(box_r, 0.85 * r_circ)
    max_dist: float = max(3.0 * h, 2.3 * r_circ, 3.0 * BAODING_BALL_RADIUS)
    return WorkspaceBox(
        pair_lo=-(palm_edge + 0.5 * box_r),
        pair_hi=palm_edge + 0.5 * box_r,
        spin_lo=-box_r,
        spin_hi=spin_hi_bound,
        center_tolerance=box_r,
        max_axial_separation=spin_hi_bound,
        max_pair_dist=max_dist,
    )


def make_rotate_multi_env_cfg(
    object_type: str = "baoding",
    scale_level: int = 1,
    play: bool = False,
    object_pair: tuple[str, str] | None = None,
    pair_scale_level: int = 2,
    pair_target_r: float = BAODING_BALL_RADIUS,
    # 0.080 = palm-distal (baoding). 0.060 pulls wrist-ward; round meshes roll in warmup.
    pair_center_z: float = 0.08,
) -> ManagerBasedRlEnvCfg:
    """Create the ManagerBasedRlEnvCfg in mjlab (proprioception + object state).

    ``object_pair`` 给出两个（可不同的）非 "baoding"/"block" 物件名时走物件对分支：
    包围盒实测 → geom 原点归中 → 按半尺寸摆放 → 工作区盒等比缩放。为 None 时维持
    原有 ``object_type`` 语义（球对 / primitive 方块对），一字不动。始终两件物体。
    """
    # Two objects only: the cycle (swap / hold / phase) is defined on the pair vector.
    object_names = ("object_1", "object_2")
    pair_extents: tuple[tuple[float, float, float], ...] | None = None
    pair_support_verts: tuple[tuple[tuple[float, float, float], ...], ...] | None = None
    pair_box: WorkspaceBox | None = None
    if object_pair is None:
        entities = {
            "robot": get_shadow_hand_cfg(),
            "object_1": get_object_cfg(
                object_type=object_type,
                init_pos=(0.024, -0.3725, 0.42),
                scale_level=scale_level,
                rgba=(0.2, 0.4, 0.8, 1.0),
            ),
            "object_2": get_object_cfg(
                object_type=object_type,
                init_pos=(-0.0325, -0.3725, 0.42),
                scale_level=scale_level,
                rgba=(0.8, 0.3, 0.2, 1.0),
            ),
        }
    else:
        raw: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            stl_bbox(object_pair[0], scale_level=pair_scale_level)[0],
            stl_bbox(object_pair[1], scale_level=pair_scale_level)[0],
        )

        # Unify size vs baoding via geometric mean of AABB in/circ radii:
        # R_in = min(hx,hy,hz), R_circ = sqrt(hx^2+hy^2+hz^2), R_* = sqrt(R_in * R_circ),
        # s = R_target / R_* (may be >1 if asset smaller). Pure in / circ both bad for
        # AABB vs sphere (cube edge 52.5 mm / 30.3 mm); geometric mean lands ~39.9 mm.
        def _r_star(h: tuple[float, float, float]) -> float:
            r_in: float = min(h[0], h[1], h[2])
            r_circ: float = math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
            return math.sqrt(r_in * r_circ)

        r_star: tuple[float, float] = (_r_star(raw[0]), _r_star(raw[1]))
        mesh_scales: tuple[float, float] = (
            pair_target_r / r_star[0],
            pair_target_r / r_star[1],
        )
        halves: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (
                raw[0][0] * mesh_scales[0],
                raw[0][1] * mesh_scales[0],
                raw[0][2] * mesh_scales[0],
            ),
            (
                raw[1][0] * mesh_scales[1],
                raw[1][1] * mesh_scales[1],
                raw[1][2] * mesh_scales[1],
            ),
        )
        # 质量随尺寸走（球直径 5.25 cm / 0.14 kg 为参考），否则 3 cm 方块会是
        # 5200 kg/m³ 的"铁疙瘩"，抓取手感明显不对。
        ball_diameter: float = 2.0 * BAODING_BALL_RADIUS
        pair_masses: tuple[float, float] = (
            max(0.03, 0.14 * (2.0 * max(halves[0]) / ball_diameter) ** 3),
            max(0.03, 0.14 * (2.0 * max(halves[1]) / ball_diameter) ** 3),
        )
        pair_box = _pair_box(halves)
        # (hx, hy, hz): pair-axis gap uses hx; palm-normal seat uses hz under identity
        # object quat (mesh z ≈ world/palm-normal after hand tilt). hy alone mis-seats
        # bottle (too low → penetrate) and pear (too high → drop-slam).
        pair_extents = (
            (halves[0][0], halves[0][1], halves[0][2]),
            (halves[1][0], halves[1][1], halves[1][2]),
        )
        raw_sv0: tuple[tuple[float, float, float], ...] = stl_support_vertices(
            object_pair[0], scale_level=pair_scale_level
        )
        raw_sv1: tuple[tuple[float, float, float], ...] = stl_support_vertices(
            object_pair[1], scale_level=pair_scale_level
        )
        pair_support_verts = (
            tuple(
                (vx * mesh_scales[0], vy * mesh_scales[0], vz * mesh_scales[0])
                for vx, vy, vz in raw_sv0
            ),
            tuple(
                (vx * mesh_scales[1], vy * mesh_scales[1], vz * mesh_scales[1])
                for vx, vy, vz in raw_sv1
            ),
        )
        entities = {
            "robot": get_shadow_hand_cfg(),
            "object_1": get_object_cfg(
                object_type=object_pair[0],
                init_pos=(halves[0][0] + 0.001, -0.3725, 0.42),
                scale_level=pair_scale_level,
                mesh_scale=mesh_scales[0],
                mass=pair_masses[0],
                rgba=(0.2, 0.4, 0.8, 1.0),
                center_origin=True,
            ),
            "object_2": get_object_cfg(
                object_type=object_pair[1],
                init_pos=(-(halves[1][0] + 0.001), -0.3725, 0.42),
                scale_level=pair_scale_level,
                mesh_scale=mesh_scales[1],
                mass=pair_masses[1],
                rgba=(0.8, 0.3, 0.2, 1.0),
                center_origin=True,
            ),
        }

    actor_terms = {
        "joint_pos": ObservationTermCfg(
            func=core_mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            history_length=3,
            flatten_history_dim=True,
        ),
        "objects_pose": ObservationTermCfg(
            func=rotate_mdp.objects_pose,
            params={"object_names": object_names},
            noise=Unoise(n_min=-0.002, n_max=0.002),
            history_length=3,
            flatten_history_dim=True,
        ),
        "last_action": ObservationTermCfg(
            func=core_mdp.last_action,
            history_length=3,
            flatten_history_dim=True,
        ),
        "phase": ObservationTermCfg(func=rotate_mdp.phase, params={}),
    }

    critic_terms = {
        **actor_terms,
        "objects_lin_vel": ObservationTermCfg(
            func=rotate_mdp.objects_lin_vel,
            params={"object_names": object_names},
        ),
        "objects_ang_vel": ObservationTermCfg(
            func=rotate_mdp.objects_ang_vel,
            params={"object_names": object_names},
        ),
        "cycle_compensation": ObservationTermCfg(
            func=rotate_mdp.cycle_compensation_obs,
        ),
    }

    observations = {
        # nan_policy="sanitize": 物理状态出 NaN 时（mjlab FAQ 记录的 mujoco_warp 问题），
        # 观测先 nan_to_num，NaN 进不了策略的 exp(logstd)，避免
        # "normal expects all elements of std >= 0" 的 device-side assert。
        "actor": ObservationGroupCfg(
            actor_terms, enable_corruption=not play, nan_policy="sanitize"
        ),
        "critic": ObservationGroupCfg(
            critic_terms, enable_corruption=False, nan_policy="sanitize"
        ),
    }

    actions: dict[str, ActionTermCfg] = {
        # Rest-anchored absolute position targets:
        # action=0 -> rest pose (default_joint_pos), not the range midpoint; the first
        # 0.4 s are held at rest, and targets are EMA-smoothed. See mdp/actions.py.
        "joint_pos": rotate_mdp.RestOffsetEMAPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            action_scale=0.5,
            ema_alpha=0.5,
            warmup_time_s=0.4,
        )
    }

    events: dict[str, EventTermCfg] = {
        # Must run before reset_hand_joints (which also rewrites the joint state), and must
        # exist at all: fixed-base robots are mocap bodies that mjlab does not offset per
        # env, so without this the hand stays at the world origin while the balls land at
        # env_origins -> a ~1.5 m gap in a 512-env grid.
        "reset_base": EventTermCfg(
            func=rotate_mdp.reset_robot_base_to_env_origins,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "reset_hand_joints": EventTermCfg(
            func=rotate_mdp.reset_joints_rest_noise,
            mode="reset",
            params={
                # 屈曲角单侧往张开方向扰动 U(-0.15, 0)；外展/拇指/腕部保持 rest。
                # 结构化 rest 复位噪声（见 mdp/events.py）。
                "extension_noise": 0.15,
                # Actuated joints only: perturbing coupled passive joints (FFJ0/MFJ0/RFJ0/
                # LFJ0) just fights the equality constraints.
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=SHADOW_HAND_JOINT_NAMES
                ),
            },
        ),
    }
    # Two-object cycle: dynamic snug placement on the current palm face (after the hand
    # reset), both objects shifted root_shift toward the wrist; noise only in-plane.
    # contact_radius: baoding sphere radius, block half-extent; STL objects use 0.025 approx.
    events["reset_objects_on_palm"] = EventTermCfg(
        func=rotate_mdp.reset_objects_on_palm,
        mode="reset",
        params={
            "object_names": object_names,
            "clearance": 0.001,  # 1 mm above the palm collision face
            # Rest layout in the palm frame (measured against the hand body): pair axis =
            # palm local x, center at the distal palm face, surfaces 2 mm apart. See
            # mdp/events.py for why the old world-space projection collapsed the pair to
            # 4.48 cm at reset.
            "center_x": 0.0,
            # RAT_BALL_CENTER_Z 仅用于落位探针/可视化调参，默认 0.080 维持历史行为。
            "center_z": float(os.environ.get("RAT_BALL_CENTER_Z", "0.080")),
            "pair_gap": 0.002,
            "pair_axis_noise": 0.001,
            "plane_noise": 0.00375,
            "contact_radius": 0.02625 if object_type == "baoding" else 0.025,
            # 物件对分支在这里补 extents（见下方 pair 布局覆写）。
        },
    )

    rewards: dict[str, RewardTermCfg] = {
        # spin_angle reads swap_cycle.directed_progress in the same step; the reward
        # manager evaluates terms in dict order, so swap_cycle must run first.
        "swap_cycle": RewardTermCfg(
            func=rotate_mdp.CycleSwapHoldReward,
            weight=1.0,
            params={
                "object_names": object_names,
                # cyclic finals = eval bar; inits match the reference baoding run meta.
                "swap_angle_tolerance": 0.15,
                "init_swap_angle_tolerance": 0.35,
                "target_distance_tolerance": 0.015,
                "init_target_distance_tolerance": 0.032,
                "axis_tilt_tolerance": 0.58,
                "init_axis_tilt_tolerance": 0.70,
                "palm_drift_tolerance": 0.48,
                "init_palm_drift_tolerance": 0.55,
                "center_drift_tolerance": 0.030,
                "init_center_drift_tolerance": 0.030,
                "lf_behind_tolerance": 0.03,
                "use_curriculum": True,
                "curriculum_stages": 17,
                "curriculum_advance_phases": 0.80,
                "curriculum_min_steps": 200,
                "hold_duration_frames": 5,
                "phases_per_period": 2,
                "phase_bonus": 25.0,
                "period_bonus": 750.0,
                "hold_progress_weight": 100.0,
                "gamma": 0.99,
                "max_phase_scale": 0.0,
            },
        ),
        "spin_angle": RewardTermCfg(
            func=rotate_mdp.SpinAngleReward,
            weight=1.0,
            params={
                "object_names": object_names,
                "spin_axis": (0.0, 0.0, 1.0),
                "phase0_reward_per_rad": 50.0 / math.pi,
                "continuation_reward_per_rad": 180.0 / math.pi,
            },
        ),
        "fall_penalty": RewardTermCfg(
            func=rotate_mdp.fall_penalty_reward,
            weight=-2.0,
            params={"object_names": object_names},
        ),
        "action_rate_l2": RewardTermCfg(
            func=core_mdp.action_rate_l2,
            weight=-0.003,
        ),
        "joint_vel_l2": RewardTermCfg(
            func=core_mdp.joint_vel_l2,
            weight=-0.001,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=SHADOW_HAND_JOINT_NAMES
                )
            },
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=core_mdp.time_out, time_out=True),
        # 物理状态 NaN/Inf 的 env 当作 done 立刻 reset，而不是让 NaN 在 rollout 里扩散。
        # 占比以 Episode/Metrics/termination_nan 上报，是根因排查的主要信号。
        "nan_term": TerminationTermCfg(func=mdp_term.nan_detection),
        "objects_fell": TerminationTermCfg(
            func=rotate_mdp.objects_out_of_bounds,
            params={"object_names": object_names},
        ),
    }

    # 训练诊断（不参与优化）。奖励/惩罚项由奖励管理器以 Episode_Reward/* 上报；这里补
    # 阶段进度、阶段完成数（含移动窗口）和终止/掉落原因。所有 0/1 标志用 reduce="last"：
    # reset 批次上取平均即"以该原因结束的 episode 占比"。
    metrics = {
        "phase_index": MetricsTermCfg(func=rotate_mdp.phase_index, reduce="mean"),
        "gate_curriculum_level": MetricsTermCfg(
            func=rotate_mdp.gate_curriculum_level, reduce="mean"
        ),
        "phase_progress": MetricsTermCfg(func=rotate_mdp.phase_progress, reduce="mean"),
        "phases_completed": MetricsTermCfg(
            func=rotate_mdp.phases_completed, reduce="last"
        ),
        # 最近 100 个控制步（5 s @ 20 Hz）内完成的阶段数。
        "phases_last_window": MetricsTermCfg(
            func=rotate_mdp.PhasesCompletedWindow,
            params={"window_steps": 100},
            reduce="mean",
        ),
        "termination_time_out": MetricsTermCfg(
            func=rotate_mdp.time_out_flag, reduce="last"
        ),
        "termination_nan": MetricsTermCfg(func=rotate_mdp.nan_flag, reduce="last"),
        "fall_any": MetricsTermCfg(func=rotate_mdp.fall_any, reduce="last"),
        # 自旋轴（掌面法线）方向的两端：low = 掉落（球朝掌心平面靠拢），
        # high = 被抬离手掌。两个球的所有坐标都在这条窄带上。
        "fall_spin_low": MetricsTermCfg(func=rotate_mdp.fall_spin_low, reduce="last"),
        "fall_spin_high": MetricsTermCfg(func=rotate_mdp.fall_spin_high, reduce="last"),
        "fall_x": MetricsTermCfg(func=rotate_mdp.fall_x, reduce="last"),
        "fall_pair_dist": MetricsTermCfg(func=rotate_mdp.fall_pair_dist, reduce="last"),
        "fall_z_diff": MetricsTermCfg(func=rotate_mdp.fall_z_diff, reduce="last"),
        # 之前的三块盲区：y_low / y_high / center_drift 参与 any_out，
        # 但从没上报过，于是"球对沿掌心长轴整体滑走"这条失败模式在 TB 上不存在。
        "fall_y_low": MetricsTermCfg(func=rotate_mdp.fall_y_low, reduce="last"),
        "fall_y_high": MetricsTermCfg(func=rotate_mdp.fall_y_high, reduce="last"),
        "center_drift": MetricsTermCfg(func=rotate_mdp.center_drift, reduce="mean"),
        # 中点漂出 center_tolerance 的占比 + 沿手指轴的漂移：fall_any 里
        # 没有分项解释的终止全部来自前者，而后者的方向此前完全不可见。
        "fall_center": MetricsTermCfg(func=rotate_mdp.fall_center, reduce="last"),
        "center_drift_finger": MetricsTermCfg(
            func=rotate_mdp.center_drift_finger, reduce="mean"
        ),
        "center_drift_finger_abs": MetricsTermCfg(
            func=rotate_mdp.center_drift_finger_abs, reduce="mean"
        ),
        # 第 6 道门限的实际读数（本 phase 内峰值，与 swapped 判定同源）。
        "center_drift_phase_max": MetricsTermCfg(
            func=rotate_mdp.center_drift_phase_max, reduce="last"
        ),
        # 旋转轴：倾斜（sin 角）、本 phase 倾斜峰值、掌面法线漂移。
        "axis_tilt": MetricsTermCfg(func=rotate_mdp.axis_tilt, reduce="mean"),
        "axis_tilt_phase_max": MetricsTermCfg(
            func=rotate_mdp.axis_tilt_phase_max, reduce="last"
        ),
        "palm_axis_drift": MetricsTermCfg(
            func=rotate_mdp.palm_axis_drift, reduce="mean"
        ),
        # 小指背面逃逸的穿透深度（米）；0 = 没发生。它是"跑到小指后面"唯一的直接读数。
        "ball_behind_lf": MetricsTermCfg(func=rotate_mdp.ball_behind_lf, reduce="mean"),
        "adr_level": MetricsTermCfg(func=rotate_mdp.adr_level, reduce="mean"),
    }

    # 控制频率 20 Hz：timestep 0.005 s + decimation 10 = 0.05 s control period。
    # Horizon 10 s = 200 steps：5 s @ 60 Hz（300 步）对两个 phase 加每段 5 步保持太紧；
    # 20 Hz 下那只有 100 步。10 s 可容纳四个 phase，且 max_phase_scale 由 horizon 导出，
    # 折扣补偿上限 0.99**-200 = 7.4x，而不是 415x。
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities=entities,
            sensors=(),
            # Only the registered default, for readers of the bare cfg (``env_cfg_for``/
            # ``load_env_cfg``). Every build path overwrites it: ``train.py`` from
            # ``--num-envs`` (8192 train / 1 play), ``envs.make_env`` from its argument.
            num_envs=1024,
            env_spacing=0.75,
        ),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        scale_rewards_by_dt=False,
        viewer=ViewerConfig(
            # 录制视角（IsaacGym `task.multi_camera` 口径）：
            #   pos (0, -0.39, 0.7) -> target (0, -0.4, 0.5)
            # 即手正上方偏 1 cm、距目标 20 cm 的近俯视；IsaacGym 的 90° fov 才能装下
            # 整只手（MuJoCo 默认 45° 只拍到掌心）。lookat 是 env 局部坐标，渲染时
            # 由 rl_games wrapper 加上 env 0 的世界原点（mjlab 的 WORLD 是绝对坐标）。
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(0.0, -0.37, 0.46),
            distance=0.15,
            elevation=-87.13,
            azimuth=270.0,
            fovy=60.0,
            width=600,
            height=600,
            # 每个相机只看自己的 env；mjlab 默认还会画 2 个邻居。
            max_extra_envs=0,
        ),
        sim=SimulationCfg(
            # njmax 按实测收紧到 256：1024 envs × 600 步随机动作下 nefc 峰值 83、
            # 均值 77；njmax 每行只值约 200 B/env，600→256 在 16384 envs 上省 1.1 GB。
            #
            # nconmax **不能**按随机动作探针收紧（撤回了此前的 64 设定）：真实策略会把
            # 接触压过 64，而此时 mujoco_warp 不打印 `narrowphase overflow`，直接 device-side
            # assert（同步点落在 mdp/ball_pair.py 的 `invalid.any()`）。接触槽每多一个约
            # 10.6 KB/env，是显存的真大头：12288 envs 在 120 下占 17.6 GB，16384 要约 23 GB。
            nconmax=120,
            njmax=256,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=20,
                ls_iterations=20,
                impratio=10,
                cone="elliptic",
            ),
        ),
        decimation=10,
        episode_length_s=10.0,
    )

    # 物件类别标签：训练侧写进 meta.json 与 W&B config，并作为默认 group，这样
    # "同一物件的多 seed" 天然落在一个 group 里，跨物件对比只需换 group。
    cfg.object_label = (
        object_type
        if object_pair is None
        else (
            object_pair[0]
            if object_pair[0] == object_pair[1]
            else "%s+%s" % (object_pair[0], object_pair[1])
        )
    )
    cfg.object_pair = None if object_pair is None else (object_pair[0], object_pair[1])

    if pair_extents is not None and pair_box is not None:
        # 物件对：摆放按实测半尺寸，终止/诊断盒按物件尺度缩放。metrics 的 fall_* 从
        # objects_fell 的参数里取同一个盒（metrics._report），所以只需改这一处。
        cfg.events["reset_objects_on_palm"].params["extents"] = pair_extents
        if pair_support_verts is not None:
            cfg.events["reset_objects_on_palm"].params[
                "support_vertices"
            ] = pair_support_verts
        # pair 沿掌长方向的落点：0.080 = 掌远端（与球对一致）。
        cfg.events["reset_objects_on_palm"].params["center_z"] = pair_center_z
        cfg.terminations["objects_fell"].params["box"] = pair_box
        for term in cfg.rewards.values():
            if getattr(term.func, "__name__", "") == "fall_penalty_reward":
                term.params = {**(term.params or {}), "box": pair_box}
    if play:
        # No 1e6 step override: play is the checkpoint-video path here, and a training-length
        # episode (30 s) is exactly what should be inspected. Corruption still off.
        cfg.observations["actor"].enable_corruption = False

    return cfg


def _configure_adr(
    cfg: ManagerBasedRlEnvCfg,
    *,
    play: bool,
    min_gate_level: int,
    advance_phases: float,
    retreat_phases: float,
    interval_s: float,
    max_delay_substeps: int,
    push_accel_xy: float,
    push_accel_z: float,
    min_init_rand_level: float,
) -> ManagerBasedRlEnvCfg:
    """Attach 8-group physical ADR (friction, mass/COM inertia, PD gains, encoder bias, delay, impulses)."""
    if not play:
        act_cfg: ActionTermCfg = cfg.actions["joint_pos"]
        if hasattr(act_cfg, "max_delay_substeps"):
            act_cfg.max_delay_substeps = int(max_delay_substeps)
        cfg.events["baoding_adr"] = EventTermCfg(
            func=rotate_mdp.baoding_adr_step,
            mode="reset",
            params={
                "min_gate_level": int(min_gate_level),
                "advance_phases": float(advance_phases),
                "retreat_phases": float(retreat_phases),
                "step_delta": 0.05,
                "max_level": 1.0,
                "max_delay_substeps": int(max_delay_substeps),
                "adr_update_interval_steps": int(round(float(interval_s) / 0.05)),
                "min_init_rand_level": float(min_init_rand_level),
            },
        )
        cfg.events["object_impulse_adr"] = EventTermCfg(
            func=rotate_mdp.RandomObjectImpulseADR,
            mode="step",
            params={
                "object_names": ("object_1", "object_2"),
                "accel_xy": float(push_accel_xy),
                "accel_z": float(push_accel_z),
                "duration_s": (0.05, 0.12),
                "cooldown_s": (2.2, 4.0),
                "lever_arm_m": 0.005,
            },
        )
    return cfg


def _apply_shared_pair_recipe(
    cfg: ManagerBasedRlEnvCfg, *, play: bool
) -> ManagerBasedRlEnvCfg:
    """cyclic pair recipe shared by mesh pairs and the baoding sphere pair."""
    cfg.reward_version = REWARD_VERSION
    act_cfg: ActionTermCfg = cfg.actions["joint_pos"]
    if hasattr(act_cfg, "action_scale"):
        act_cfg.action_scale = 0.85
    if hasattr(act_cfg, "use_joint_range_scale"):
        act_cfg.use_joint_range_scale = True
    if hasattr(act_cfg, "ema_alpha"):
        act_cfg.ema_alpha = 0.5
    if hasattr(act_cfg, "warmup_time_s"):
        act_cfg.warmup_time_s = 0.05
    if hasattr(act_cfg, "hold_reset_pose_in_warmup"):
        act_cfg.hold_reset_pose_in_warmup = True

    _configure_adr(
        cfg,
        play=play,
        min_gate_level=12,
        advance_phases=3.0,
        retreat_phases=1.5,
        interval_s=15.0,
        max_delay_substeps=5,
        push_accel_xy=0.8,
        push_accel_z=0.4,
        min_init_rand_level=1.0,
    )

    object_names: tuple[str, str] = ("object_1", "object_2")
    # Phase-0 drop stays gentle (-2.2) for fearless takeoff, while Phase-1+ drop pays 10x (-22.0)
    # so policies cannot profit from dumping objects after Phase 1 to dodge stall_penalty.
    cfg.rewards["fall_penalty"].weight = -2.2
    cfg.rewards["fall_penalty"].params["post_phase_multiplier"] = 10.0
    cfg.rewards["pos_error"] = RewardTermCfg(
        func=rotate_mdp.CenterPosErrorPenalty,
        weight=-0.5,
        params={"object_names": object_names},
    )
    cfg.rewards["virtual_tactile_distance"] = RewardTermCfg(
        func=rotate_mdp.VirtualTactileDistanceReward,
        weight=0.02,
        params={"object_names": object_names},
    )
    cfg.rewards["stall_penalty"] = RewardTermCfg(
        func=rotate_mdp.PhaseStallPenalty,
        weight=-0.07,
        params={
            "grace_time_s": 1.5,
            "min_progress_rad": 0.05,
            "min_phase_num": 0,
        },
    )
    cfg.rewards["spin_angle"].params["continue_all_phases"] = True
    cfg.rewards["spin_angle"].params["phase0_reward_per_rad"] = 30.0 / math.pi
    cfg.rewards["spin_angle"].params["continuation_reward_per_rad"] = 150.0 / math.pi

    swap_p: dict[str, Any] = cfg.rewards["swap_cycle"].params
    swap_p["curriculum_anchor_frac"] = 0.0 if play else 0.20
    swap_p["curriculum_min_init_rand_level"] = 1.0
    swap_p["curriculum_advance_phases"] = 0.80
    swap_p["curriculum_min_steps"] = 200
    swap_p["corridor_center_tol"] = 0.022
    # center init==final (no center curriculum span).

    cfg.metrics["init_rand_level"] = MetricsTermCfg(
        func=rotate_mdp.init_rand_level, reduce="mean"
    )
    if not play:
        init_curr_term: EventTermCfg = EventTermCfg(
            func=rotate_mdp.init_rand_curriculum_step,
            mode="reset",
            params={
                "min_gate_level": 0,
                "advance_phases": 0.85,
                "retreat_phases": 0.30,
                "max_fall_rate": 0.85,
                "step_delta": 0.05,
                "max_level": 1.0,
                "update_interval_steps": 80,
                "anchor_advance_phases": 1.15,
                "anchor_min_gate_level": 0,
                "anchor_min_all_phases": 0.55,
            },
        )
        cfg.events = {"init_rand_curriculum": init_curr_term, **cfg.events}
    if "reset_hand_joints" in cfg.events:
        hj_params: dict[str, object] = cfg.events["reset_hand_joints"].params
        hj_params["flexion_noise"] = 0.25
        hj_params["abduction_noise"] = 0.15
        hj_params["thumb_noise"] = 0.20
        hj_params["scale_by_init_rand_level"] = True
        hj_params["canonical_anchor_frac"] = 0.0 if play else 0.20
    if "reset_objects_on_palm" in cfg.events:
        obj_params: dict[str, object] = cfg.events["reset_objects_on_palm"].params
        obj_params["random_orientation"] = True
        obj_params["scale_by_init_rand_level"] = True
        obj_params["orient_scale_by_init_rand_level"] = True
        obj_params["yaw_tilt_curriculum"] = True
        obj_params["min_tilt_cap_frac"] = 0.03
        obj_params["default_orient_level"] = 1.0 if play else 0.0
        obj_params["canonical_anchor_frac"] = 0.0 if play else 0.20
        obj_params["pair_center_x_noise"] = 0.008
        obj_params["pair_center_z_noise"] = 0.005
    return cfg


def shadow_hand_baoding_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Baoding sphere pair on the same cyclic recipe as mesh pairs."""
    cfg: ManagerBasedRlEnvCfg = make_rotate_multi_env_cfg(
        object_type="baoding", play=play
    )
    cfg.object_label = "baoding"
    return _apply_shared_pair_recipe(cfg, play=play)


def shadow_hand_pair_env_cfg(
    object_pair: tuple[str, str] = ("cylinder", "cylinder"),
    play: bool = False,
    pair_target_r: float = BAODING_BALL_RADIUS,
    pair_center_z: float = 0.08,
) -> ManagerBasedRlEnvCfg:
    """Dual arbitrary-object rotation configuration (cyclic) with SO(3) + gate + ADR curricula."""
    cfg: ManagerBasedRlEnvCfg = make_rotate_multi_env_cfg(
        object_pair=object_pair,
        play=play,
        pair_target_r=pair_target_r,
        pair_center_z=pair_center_z,
    )
    return _apply_shared_pair_recipe(cfg, play=play)
