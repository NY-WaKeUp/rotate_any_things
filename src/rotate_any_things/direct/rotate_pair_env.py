"""ManiSkill-style DirectEnv implementation for Shadow Hand dual-object rotation."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import torch
import warp as wp

from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
from mjlab.entity import Entity, EntityCfg
from mjlab.envs.mdp import terminations as mdp_term
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_conjugate, quat_mul
from mjlab.viewer import ViewerConfig

from rotate_any_things.assets import (
    SHADOW_HAND_JOINT_NAMES,
    get_object_cfg,
    get_shadow_hand_cfg,
)
from rotate_any_things.assets.objects import stl_bbox, stl_support_vertices
from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.direct.base_env import DirectEnv, DirectEnvCfg
from rotate_any_things.tasks.rotate_multi.env_cfg import _pair_box
from rotate_any_things.tasks.rotate_multi.mdp.actions import _warmup_steps
from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import quat_apply_wxyz
from rotate_any_things.tasks.rotate_multi.mdp.events import (
    PALM_FACE_LOCAL_Y,
    RandomObjectImpulseADR,
    _canonical_anchor_mask,
    _sample_haar_so3_quat,
    _sample_scaled_so3_quat,
    _sample_yaw_tilt_so3_quat,
    baoding_adr_step,
    init_rand_curriculum_step,
    reset_joints_rest_noise,
    reset_objects_on_palm,
    reset_robot_base_to_env_origins,
)
from rotate_any_things.tasks.rotate_multi.mdp.rewards import (
    CenterPosErrorPenalty,
    CycleSwapHoldReward,
    PhaseStallPenalty,
    SpinAngleReward,
    VirtualTactileDistanceReward,
)
from rotate_any_things.tasks.rotate_multi.mdp.utils import to_env_frame
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    BoxReport,
    WorkspaceBox,
    evaluate_task_box,
    task_frame_state,
)

_HISTORY_LEN: int = 3
_ADR_MODEL_FIELDS: tuple[str, ...] = (
    "geom_friction",
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "actuator_gainprm",
    "actuator_biasprm",
)


@wp.kernel
def _substep_delay_apply_kernel(
    processed_actions: wp.array2d(dtype=wp.float32),
    delay_buf: wp.array3d(dtype=wp.float32),
    delay_substeps: wp.array(dtype=wp.int64),
    episode_lengths: wp.array(dtype=wp.int64),
    hold_pose: wp.array2d(dtype=wp.float32),
    encoder_bias: wp.array2d(dtype=wp.float32),
    ctrl_action_cols: wp.array(dtype=wp.int32),
    ctrl_target_joint_ids: wp.array(dtype=wp.int32),
    sim_ctrl: wp.array2d(dtype=wp.float32),
    delay_head: int,
    delay_capacity: int,
    effective_warmup: int,
) -> None:
    """Fuse latency ring-buffer update, warmup hold, encoder bias, and ctrl write.

    `_actuated_joint_ids` is sorted by joint ID while `sim.data.ctrl` is ordered
    by `actuator_trnid` (joints 4/6/8/12/17 are permuted). `ctrl_action_cols` and
    `ctrl_target_joint_ids` map each `ctrl_id` to its exact action column and joint.
    """
    env_id, ctrl_id = wp.tid()
    action_col = ctrl_action_cols[ctrl_id]
    joint_id = ctrl_target_joint_ids[ctrl_id]
    delay_buf[env_id, delay_head, action_col] = processed_actions[env_id, action_col]
    delay_steps = int(delay_substeps[env_id])
    read_idx = delay_head - delay_steps
    if read_idx < 0:
        read_idx += delay_capacity
    cmd = delay_buf[env_id, read_idx, action_col]
    if effective_warmup > 0 and int(episode_lengths[env_id]) < effective_warmup:
        cmd = hold_pose[env_id, action_col]
    sim_ctrl[env_id, ctrl_id] = cmd - encoder_bias[env_id, joint_id]


@dataclass(frozen=True)
class _TermCfgShim:
    """Minimal cfg shim for stateful reward callables imported from ``mdp/rewards.py``."""

    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _RewardTermShim:
    """Minimal reward term shim exposing ``func`` for shared curriculum events."""

    func: Any


class _RewardManagerShim:
    """Minimal shim so ``mdp/events.py`` can read the ``swap_cycle`` controller."""

    def __init__(self, env: "RotatePairDirectEnv") -> None:
        self._env: RotatePairDirectEnv = env

    def get_term_cfg(self, name: str) -> _RewardTermShim:
        if name == "swap_cycle":
            return _RewardTermShim(self._env._swap_cycle)
        raise KeyError(name)


class _ActionTermShim:
    """Minimal action term shim exposing delay bounds and warmup steps to ADR events."""

    def __init__(self, env: "RotatePairDirectEnv") -> None:
        self._env: RotatePairDirectEnv = env

    def set_delay_range(
        self, min_substeps: int, max_substeps: int, resample: bool = True
    ) -> None:
        self._env.set_delay_range(min_substeps, max_substeps, resample=resample)

    @property
    def _warmup_steps(self) -> int:
        return self._env._warmup_steps


class _ActionManagerShim:
    """Minimal shim so ``mdp/events.py`` can access the ``joint_pos`` action term."""

    def __init__(self, env: "RotatePairDirectEnv") -> None:
        self._term: _ActionTermShim = _ActionTermShim(env)

    def get_term(self, name: str) -> _ActionTermShim:
        if name == "joint_pos":
            return self._term
        raise KeyError(name)


class _TerminationShim:
    """Minimal shim so ``mdp/metrics._report`` uses ``_fall_box_report`` cache safely."""

    def __init__(self, env: "RotatePairDirectEnv") -> None:
        self._env: RotatePairDirectEnv = env

    def get_term(self, name: str) -> torch.Tensor:
        if name == "objects_fell":
            return self._env.objects_fell_buf
        raise KeyError(name)


@dataclass(kw_only=True)
class RotatePairDirectEnvCfg(DirectEnvCfg):
    """Configuration for :class:`RotatePairDirectEnv`."""

    object_type: str = "baoding"
    scale_level: int = 1
    object_pair: tuple[str, str] | None = None
    pair_scale_level: int = 2
    pair_target_r: float = BAODING_BALL_RADIUS
    pair_center_z: float = 0.08
    play: bool = False
    enable_corruption: bool = True
    object_names: tuple[str, str] = ("object_1", "object_2")
    # Action settings
    action_scale: float = 0.5
    use_joint_range_scale: bool = False
    ema_alpha: float = 0.5
    warmup_time_s: float = 0.4
    hold_reset_pose_in_warmup: bool = False
    # Observation noise settings
    joint_pos_noise: float = 0.01
    objects_pose_noise: float = 0.002
    # Reset settings
    flexion_noise: float = 0.0
    abduction_noise: float = 0.0
    thumb_noise: float = 0.0
    extension_noise: float = 0.15
    scale_reset_by_init_rand_level: bool = False
    canonical_anchor_frac: float = 0.0
    random_orientation: bool = False
    yaw_tilt_curriculum: bool = False
    min_tilt_cap_frac: float = 0.03
    default_orient_level: float = 0.0
    pair_center_x_noise: float = 0.0
    pair_center_z_noise: float = 0.0
    # Workspace & reward weights (0.0 disables optional shaping/penalty terms)
    workspace_box: WorkspaceBox = DEFAULTS
    pair_extents: tuple[tuple[float, float, float], ...] | None = None
    pair_support_verts: tuple[tuple[tuple[float, float, float], ...], ...] | None = None
    swap_params: dict[str, Any] = field(default_factory=dict)
    phase0_reward_per_rad: float = 20.0 / math.pi
    continuation_reward_per_rad: float = 150.0 / math.pi
    continue_all_phases: bool = False
    pos_error_weight: float = -0.1
    action_l2_weight: float = -0.0002
    action_rate_l2_weight: float = 0.0
    joint_vel_l2_weight: float = 0.0
    fall_penalty_weight: float = -2.0
    post_phase_fall_multiplier: float = 1.0
    virtual_tactile_weight: float = 0.02
    stall_penalty_weight: float = 0.0
    stall_grace_time_s: float = 1.5
    stall_min_progress_rad: float = 0.05
    stall_min_phase_num: int = 0
    # 3-stage init-rand (SO(3)) curriculum matching env_cfg.py
    enable_init_rand_curriculum: bool = True
    init_curr_min_gate_level: int = 0
    init_curr_advance_phases: float = 0.85
    init_curr_retreat_phases: float = 0.30
    init_curr_max_fall_rate: float = 0.85
    init_curr_step_delta: float = 0.05
    init_curr_max_level: float = 1.0
    init_curr_update_interval_steps: int = 80
    init_curr_anchor_advance_phases: float = 1.15
    init_curr_anchor_min_gate_level: int = 0
    init_curr_anchor_min_all_phases: float = 0.55
    # 8-group physical ADR matching _configure_adr in env_cfg.py
    enable_adr: bool = True
    adr_min_gate_level: int = 12
    adr_advance_phases: float = 3.0
    adr_retreat_phases: float = 1.5
    adr_step_delta: float = 0.05
    adr_max_level: float = 1.0
    adr_update_interval_steps: int = 300
    adr_min_init_rand_level: float = 1.0
    max_delay_substeps: int = 5
    impulse_accel_xy: float = 0.8
    impulse_accel_z: float = 0.4
    impulse_duration_s: tuple[float, float] = (0.05, 0.12)
    impulse_cooldown_s: tuple[float, float] = (2.2, 4.0)
    impulse_lever_arm_m: float = 0.005
    object_label: str = "baoding"


def make_rotate_pair_direct_cfg(
    *,
    object_type: str = "baoding",
    scale_level: int = 1,
    object_pair: tuple[str, str] | None = None,
    pair_scale_level: int = 2,
    pair_target_r: float = BAODING_BALL_RADIUS,
    pair_center_z: float = 0.08,
    num_envs: int = 8192,
    play: bool = False,
    seed: int | None = None,
) -> RotatePairDirectEnvCfg:
    """Build a :class:`RotatePairDirectEnvCfg` aligned with ``env_cfg.py``."""
    object_names: tuple[str, str] = ("object_1", "object_2")
    pair_extents: tuple[tuple[float, float, float], ...] | None = None
    pair_support_verts: tuple[tuple[tuple[float, float, float], ...], ...] | None = None
    pair_box: WorkspaceBox = DEFAULTS
    entities: dict[str, EntityCfg]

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
        ball_diameter: float = 2.0 * BAODING_BALL_RADIUS
        pair_masses: tuple[float, float] = (
            max(0.03, 0.14 * (2.0 * max(halves[0]) / ball_diameter) ** 3),
            max(0.03, 0.14 * (2.0 * max(halves[1]) / ball_diameter) ** 3),
        )
        pair_box = _pair_box(halves)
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

    swap_params: dict[str, Any] = {
        "object_names": object_names,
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
        "curriculum_anchor_frac": 0.0 if play else 0.20,
        "curriculum_min_init_rand_level": 1.0,
        "corridor_center_tol": 0.022,
    }

    object_label: str = (
        object_type
        if object_pair is None
        else (
            object_pair[0]
            if object_pair[0] == object_pair[1]
            else f"{object_pair[0]}+{object_pair[1]}"
        )
    )

    return RotatePairDirectEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities=entities,
            sensors=(),
            num_envs=num_envs,
            env_spacing=0.75,
        ),
        sim=SimulationCfg(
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
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(0.0, -0.37, 0.46),
            distance=0.15,
            elevation=-87.13,
            azimuth=270.0,
            fovy=60.0,
            width=600,
            height=600,
            max_extra_envs=0,
        ),
        decimation=10,
        episode_length_s=10.0,
        seed=seed,
        object_type=object_type,
        scale_level=scale_level,
        object_pair=object_pair,
        pair_scale_level=pair_scale_level,
        pair_target_r=pair_target_r,
        pair_center_z=pair_center_z,
        play=play,
        enable_corruption=not play,
        object_names=object_names,
        action_scale=0.85,
        use_joint_range_scale=True,
        ema_alpha=0.5,
        warmup_time_s=0.05,
        hold_reset_pose_in_warmup=True,
        flexion_noise=0.25,
        abduction_noise=0.15,
        thumb_noise=0.20,
        extension_noise=0.15,
        scale_reset_by_init_rand_level=True,
        canonical_anchor_frac=0.0 if play else 0.20,
        random_orientation=True,
        yaw_tilt_curriculum=True,
        min_tilt_cap_frac=0.03,
        default_orient_level=1.0 if play else 0.0,
        pair_center_x_noise=0.008,
        pair_center_z_noise=0.005,
        workspace_box=pair_box,
        pair_extents=pair_extents,
        pair_support_verts=pair_support_verts,
        swap_params=swap_params,
        phase0_reward_per_rad=30.0 / math.pi,
        continuation_reward_per_rad=150.0 / math.pi,
        continue_all_phases=True,
        pos_error_weight=-0.5,
        action_l2_weight=0.0,
        action_rate_l2_weight=-0.003,
        joint_vel_l2_weight=-0.001,
        fall_penalty_weight=-2.2,
        post_phase_fall_multiplier=10.0,
        virtual_tactile_weight=0.02,
        stall_penalty_weight=-0.07,
        stall_grace_time_s=1.5,
        stall_min_progress_rad=0.05,
        stall_min_phase_num=0,
        enable_init_rand_curriculum=not play,
        enable_adr=not play,
        max_delay_substeps=0 if play else 5,
        object_label=object_label,
    )


class RotatePairDirectEnv(DirectEnv):
    """Direct (ManiSkill-style) environment for Shadow Hand dual-object rotation."""

    cfg: RotatePairDirectEnvCfg

    def _domain_randomization_fields(self) -> tuple[str, ...]:
        if not self.cfg.play and self.cfg.enable_adr:
            return _ADR_MODEL_FIELDS
        return ()

    def _setup_task(self) -> None:
        self._robot: Entity = self.scene["robot"]
        self._obj1: Entity = self.scene[self.cfg.object_names[0]]
        self._obj2: Entity = self.scene[self.cfg.object_names[1]]
        self._object_names: tuple[str, str] = self.cfg.object_names
        self._enable_corruption: bool = (not self.cfg.play) and bool(
            self.cfg.enable_corruption
        )
        if not self.cfg.play:
            self._init_rand_level: float = 0.0
        self._baoding_adr_level: float = 0.0

        # Resolve actuated joints in exact actuator order (20 DOFs), matching BaseAction.
        act_ids_list: list[int]
        act_names_list: list[str]
        act_ids_list, act_names_list = self._robot.find_joints_by_actuator_names((".*",))
        self._actuated_joint_names: list[str] = act_names_list
        self._actuated_joint_ids: torch.Tensor = torch.tensor(
            act_ids_list, device=self.device, dtype=torch.long
        )
        self._num_actions: int = len(act_ids_list)
        self._num_joints: int = int(self._robot.data.joint_pos.shape[1])

        # Resolve reset/joint-vel joint config once to skip regex matching on step/reset.
        self._reset_robot_cfg: SceneEntityCfg = SceneEntityCfg(
            "robot", joint_names=SHADOW_HAND_JOINT_NAMES
        )
        self._reset_robot_cfg.resolve(self.scene)
        self._vel_joint_ids: Any = self._reset_robot_cfg.joint_ids

        # Action state (Rest-anchored + EMA + warmup hold).
        self._default_joint_pos_all: torch.Tensor = self._robot.data.default_joint_pos
        self._default_actuated_pos: torch.Tensor = (
            self._default_joint_pos_all[:, self._actuated_joint_ids].clone()
        )
        soft_limits: torch.Tensor = self._robot.data.soft_joint_pos_limits[
            :, self._actuated_joint_ids
        ]
        self._lower_limits: torch.Tensor = soft_limits[..., 0]
        self._upper_limits: torch.Tensor = soft_limits[..., 1]
        self._action_scale: float = float(self.cfg.action_scale)
        self._joint_scale: torch.Tensor | float = (
            0.5 * (self._upper_limits - self._lower_limits) * self._action_scale
            if self.cfg.use_joint_range_scale
            else self._action_scale
        )
        self._ema_alpha: float = float(self.cfg.ema_alpha)
        self._warmup_steps: int = _warmup_steps(self.cfg.warmup_time_s, self.step_dt)
        self._hold_reset_pose_in_warmup: bool = bool(
            self.cfg.hold_reset_pose_in_warmup
        )
        self._warmup_hold_pos: torch.Tensor = self._default_actuated_pos.clone()
        self._prev_target: torch.Tensor = self._default_actuated_pos.clone()
        self._raw_actions: torch.Tensor = torch.zeros(
            (self.num_envs, self._num_actions), device=self.device, dtype=torch.float32
        )
        self._prev_raw_actions: torch.Tensor = torch.zeros_like(self._raw_actions)

        # Substep-granular control latency ring buffer (matches RestOffsetEMAPositionAction).
        self._max_delay_substeps: int = (
            0 if self.cfg.play else max(0, int(self.cfg.max_delay_substeps))
        )
        self._delay_cap: int = self._max_delay_substeps + 1
        self._cur_min_delay: int = 0
        self._cur_max_delay: int = 0
        self._delay_head: int = 0
        self._env_arange: torch.Tensor = torch.arange(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._delay_substeps: torch.Tensor = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._delay_buf: torch.Tensor = (
            self._default_actuated_pos.unsqueeze(1)
            .expand(self.num_envs, self._delay_cap, self._num_actions)
            .clone()
        )
        self._processed_actions: torch.Tensor = self._default_actuated_pos.clone()
        self._has_substep_hook: bool = self._max_delay_substeps > 0
        self.action_manager: _ActionManagerShim = _ActionManagerShim(self)

        # Verify exact 1-to-1 BuiltinPositionActuator ctrl mapping for Warp substep kernel.
        self._use_warp_substep: bool = False
        self._ctrl_action_cols: torch.Tensor | None = None
        self._ctrl_target_joint_ids: torch.Tensor | None = None
        if (
            self._has_substep_hook
            and len(self._robot.actuators) > 0
            and len(self._robot._custom_actuators) == 0
            and all(
                isinstance(act, BuiltinPositionActuator) for act in self._robot.actuators
            )
            and len(self._robot._builtin_group._delayed_groups) == 0
        ):
            joint_to_col: dict[int, int] = {
                int(j_id): col for col, j_id in enumerate(act_ids_list)
            }
            ctrl_to_joint: dict[int, int] = {}
            for act in self._robot.actuators:
                ctrl_ids_for_actuator: list[int] = act.global_ctrl_ids.tolist()
                target_joint_ids_for_actuator: list[int] = act.target_ids.tolist()
                for ctrl_id, joint_id in zip(
                    ctrl_ids_for_actuator, target_joint_ids_for_actuator
                ):
                    ctrl_to_joint[int(ctrl_id)] = int(joint_id)
            if (
                len(ctrl_to_joint) == self._num_actions
                and set(ctrl_to_joint.keys()) == set(range(self._num_actions))
                and all(j in joint_to_col for j in ctrl_to_joint.values())
                and int(self.sim.data.ctrl.shape[1]) == self._num_actions
            ):
                # Map actuator-ordered ctrl indices back to joint-sorted action columns.
                ctrl_action_col_list: list[int] = [
                    joint_to_col[ctrl_to_joint[c]] for c in range(self._num_actions)
                ]
                ctrl_joint_id_list: list[int] = [
                    ctrl_to_joint[c] for c in range(self._num_actions)
                ]
                self._ctrl_action_cols = torch.tensor(
                    ctrl_action_col_list, device=self.device, dtype=torch.int32
                )
                self._ctrl_target_joint_ids = torch.tensor(
                    ctrl_joint_id_list, device=self.device, dtype=torch.int32
                )
                self._wp_processed_actions: Any = wp.from_torch(self._processed_actions)
                self._wp_delay_buf: Any = wp.from_torch(self._delay_buf)
                self._wp_delay_substeps: Any = wp.from_torch(self._delay_substeps)
                self._wp_ep_len: Any = wp.from_torch(self.episode_length_buf)
                self._wp_warmup_hold_pos: Any = wp.from_torch(self._warmup_hold_pos)
                self._wp_default_actuated_pos: Any = wp.from_torch(
                    self._default_actuated_pos
                )
                self._wp_encoder_bias: Any = wp.from_torch(self._robot.data.encoder_bias)
                self._wp_ctrl_action_cols: Any = wp.from_torch(self._ctrl_action_cols)
                self._wp_ctrl_target_joint_ids: Any = wp.from_torch(
                    self._ctrl_target_joint_ids
                )
                self._wp_sim_ctrl: Any = wp.from_torch(self.sim.data.ctrl)
                self._use_warp_substep = True
                self._substep_writes_sim_directly = True

        # Pre-cache palm body index and per-env rest pose: wrist joints are not
        # perturbed by reset_joints_rest_noise, so caching avoids redundant full
        # sim.forward() calls and prevents float32 LSB drift on mesh contacts.
        palm_ids: list[int]
        palm_ids, _ = self._robot.find_bodies(".*palm")
        if len(palm_ids) != 1:
            raise ValueError(
                f"RotatePairDirectEnv: expected one robot0:palm body, got {palm_ids}"
            )
        self._palm_body_id: int = int(palm_ids[0])
        self._palm_rest_cached: bool = False
        self._palm_rest_pos_w: torch.Tensor = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=torch.float32
        )
        self._palm_rest_quat_w: torch.Tensor = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=torch.float32
        )
        self._support_verts_tensors: list[torch.Tensor] | None = (
            [
                torch.tensor(verts, device=self.device, dtype=torch.float32)
                for verts in self.cfg.pair_support_verts
            ]
            if self.cfg.pair_support_verts is not None
            else None
        )
        self._extents_tensors: list[torch.Tensor] | None = (
            [
                torch.tensor(
                    [
                        float(ext[0]),
                        float(ext[1]),
                        float(ext[2]) if len(ext) >= 3 else float(ext[1]),
                    ],
                    device=self.device,
                    dtype=torch.float32,
                )
                for ext in self.cfg.pair_extents
            ]
            if self.cfg.pair_extents is not None
            else None
        )

        # Pre-resolve ADR entity IDs and default slices once to skip regex
        # matching, 4x4 Cholesky/eigh, and global mjwarp.set_const on every reset.
        self._adr_closed_form_ready: bool = False
        if not self.cfg.play and self.cfg.enable_adr:
            hand_cfg: SceneEntityCfg = SceneEntityCfg(
                "robot", geom_names=("robot0:C_.*",)
            )
            hand_cfg.resolve(self.scene)
            hand_local_geom_ids: list[int] = (
                list(range(self._robot.num_geoms))
                if isinstance(hand_cfg.geom_ids, slice)
                else list(hand_cfg.geom_ids)
            )
            self._adr_hand_geom_ids: torch.Tensor = self._robot.indexing.geom_ids[
                torch.tensor(hand_local_geom_ids, device=self.device, dtype=torch.long)
            ]

            obj_geom_ids_list: list[torch.Tensor] = []
            obj_body_ids_list: list[int] = []
            obj_free_dof_starts: list[int] = []
            obj_default_friction_list: list[torch.Tensor] = []
            obj_default_mass_list: list[torch.Tensor] = []
            obj_default_ipos_list: list[torch.Tensor] = []
            obj_default_inertia_list: list[torch.Tensor] = []
            obj_default_iquat_list: list[torch.Tensor] = []
            obj_default_iquat_conj_list: list[torch.Tensor] = []
            def_fric_all: torch.Tensor = self.sim.get_default_field("geom_friction")
            def_mass_all: torch.Tensor = self.sim.get_default_field("body_mass")
            def_ipos_all: torch.Tensor = self.sim.get_default_field("body_ipos")
            def_inertia_all: torch.Tensor = self.sim.get_default_field("body_inertia")
            def_iquat_all: torch.Tensor = self.sim.get_default_field("body_iquat")
            def_gain_all: torch.Tensor = self.sim.get_default_field("actuator_gainprm")
            def_bias_all: torch.Tensor = self.sim.get_default_field("actuator_biasprm")
            self._adr_def_hand_fric: torch.Tensor = def_fric_all[
                self._adr_hand_geom_ids
            ].clone()

            all_free_single: bool = True
            for obj_name in self._object_names:
                obj_ent: Entity = self.scene[obj_name]
                obj_geom_cfg: SceneEntityCfg = SceneEntityCfg(
                    obj_name, geom_names=("object_geom",)
                )
                obj_geom_cfg.resolve(self.scene)
                obj_local_geom_ids: list[int] = (
                    list(range(obj_ent.num_geoms))
                    if isinstance(obj_geom_cfg.geom_ids, slice)
                    else list(obj_geom_cfg.geom_ids)
                )
                obj_global_geom_ids: torch.Tensor = obj_ent.indexing.geom_ids[
                    torch.tensor(obj_local_geom_ids, device=self.device, dtype=torch.long)
                ]
                obj_body_cfg: SceneEntityCfg = SceneEntityCfg(
                    obj_name, body_names=("object",)
                )
                obj_body_cfg.resolve(self.scene)
                obj_local_body_ids: list[int] = (
                    list(range(obj_ent.num_bodies))
                    if isinstance(obj_body_cfg.body_ids, slice)
                    else list(obj_body_cfg.body_ids)
                )
                if (
                    len(obj_local_body_ids) != 1
                    or int(obj_ent.indexing.free_joint_v_adr.numel()) != 6
                ):
                    all_free_single = False
                    break
                body_id: int = int(obj_ent.indexing.body_ids[obj_local_body_ids[0]].item())
                free_dof_start: int = int(obj_ent.indexing.free_joint_v_adr[0].item())
                default_iquat: torch.Tensor = def_iquat_all[body_id].clone()
                obj_geom_ids_list.append(obj_global_geom_ids)
                obj_body_ids_list.append(body_id)
                obj_free_dof_starts.append(free_dof_start)
                obj_default_friction_list.append(def_fric_all[obj_global_geom_ids].clone())
                obj_default_mass_list.append(def_mass_all[body_id].clone())
                obj_default_ipos_list.append(def_ipos_all[body_id].clone())
                obj_default_inertia_list.append(def_inertia_all[body_id].clone())
                obj_default_iquat_list.append(default_iquat)
                obj_default_iquat_conj_list.append(
                    quat_conjugate(default_iquat.unsqueeze(0)).squeeze(0)
                )

            all_builtin_pos: bool = all(
                isinstance(act, BuiltinPositionActuator) for act in self._robot.actuators
            )
            has_expanded_const: bool = (
                int(self.sim.model.body_subtreemass.shape[0]) == self.num_envs
                and int(self.sim.model.body_subtreemass.stride(0)) > 0
                and int(self.sim.model.body_invweight0.shape[0]) == self.num_envs
                and int(self.sim.model.body_invweight0.stride(0)) > 0
                and int(self.sim.model.dof_invweight0.shape[0]) == self.num_envs
                and int(self.sim.model.dof_invweight0.stride(0)) > 0
            )
            if all_free_single and all_builtin_pos and has_expanded_const:
                ctrl_ids_list: list[int] = []
                for act in self._robot.actuators:
                    ctrl_ids_list.extend(int(c) for c in act.global_ctrl_ids.tolist())
                self._adr_act_ctrl_ids: torch.Tensor = torch.tensor(
                    ctrl_ids_list, device=self.device, dtype=torch.long
                )
                self._adr_def_gain0: torch.Tensor = def_gain_all[
                    self._adr_act_ctrl_ids, 0
                ].clone()
                self._adr_def_bias1: torch.Tensor = def_bias_all[
                    self._adr_act_ctrl_ids, 1
                ].clone()
                self._adr_def_bias2: torch.Tensor = def_bias_all[
                    self._adr_act_ctrl_ids, 2
                ].clone()
                jnt_local: list[int] = (
                    list(range(self._robot.num_joints))
                    if isinstance(self._reset_robot_cfg.joint_ids, slice)
                    else list(self._reset_robot_cfg.joint_ids)
                )
                self._adr_jnt_ids: torch.Tensor = torch.tensor(
                    jnt_local, device=self.device, dtype=torch.long
                )
                self._adr_obj_geom_ids: list[torch.Tensor] = obj_geom_ids_list
                self._adr_obj_body_ids: list[int] = obj_body_ids_list
                self._adr_obj_free_dof_starts: list[int] = obj_free_dof_starts
                self._adr_def_obj_fric: list[torch.Tensor] = obj_default_friction_list
                self._adr_def_obj_mass: list[torch.Tensor] = obj_default_mass_list
                self._adr_def_obj_ipos: list[torch.Tensor] = obj_default_ipos_list
                self._adr_def_obj_inertia: list[torch.Tensor] = obj_default_inertia_list
                self._adr_def_obj_iquat: list[torch.Tensor] = obj_default_iquat_list
                self._adr_def_obj_iquat_conj: list[torch.Tensor] = (
                    obj_default_iquat_conj_list
                )
                self._adr_closed_form_ready = True

        # Unified 3-frame observation history buffers [B, 3, D] (oldest -> newest).
        self._hist_initialized: bool = False
        self._pending_hist_reset_ids: torch.Tensor | None = None
        self._hist_joint_clean: torch.Tensor = torch.zeros(
            (self.num_envs, _HISTORY_LEN, self._num_joints),
            device=self.device,
            dtype=torch.float32,
        )
        self._hist_obj_clean: torch.Tensor = torch.zeros(
            (self.num_envs, _HISTORY_LEN, 18),
            device=self.device,
            dtype=torch.float32,
        )
        self._hist_last_action: torch.Tensor = torch.zeros(
            (self.num_envs, _HISTORY_LEN, self._num_actions),
            device=self.device,
            dtype=torch.float32,
        )
        if self._enable_corruption:
            self._hist_joint_noisy: torch.Tensor = torch.zeros_like(self._hist_joint_clean)
            self._hist_obj_noisy: torch.Tensor = torch.zeros_like(self._hist_obj_clean)
        else:
            self._hist_joint_noisy = self._hist_joint_clean
            self._hist_obj_noisy = self._hist_obj_clean

        # Pre-allocated flat observation buffers.
        self._critic_obs_buf: torch.Tensor = torch.zeros(
            (self.num_envs, 201), device=self.device, dtype=torch.float32
        )
        self._actor_obs_buf: torch.Tensor = (
            torch.zeros((self.num_envs, 187), device=self.device, dtype=torch.float32)
            if self._enable_corruption
            else self._critic_obs_buf[:, :187]
        )

        # Termination / box report shim so CycleSwapHoldReward shares the single box report.
        self.objects_fell_buf: torch.Tensor = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.termination_manager: _TerminationShim = _TerminationShim(self)

        # Stateful reward components (reusing verified geometry/curriculum logic).
        self._swap_cycle: CycleSwapHoldReward = CycleSwapHoldReward(
            _TermCfgShim(self.cfg.swap_params), self  # type: ignore[arg-type]
        )
        self.reward_manager: _RewardManagerShim = _RewardManagerShim(self)
        self._impulse_adr: RandomObjectImpulseADR | None = (
            RandomObjectImpulseADR(
                _TermCfgShim(
                    {
                        "object_names": self._object_names,
                        "cooldown_s": self.cfg.impulse_cooldown_s,
                    }
                ),
                self,  # type: ignore[arg-type]
            )
            if (not self.cfg.play and self.cfg.enable_adr)
            else None
        )
        self._spin_angle: SpinAngleReward = SpinAngleReward(
            _TermCfgShim(), self  # type: ignore[arg-type]
        )
        self._spin_angle._cycle = self._swap_cycle
        self._pos_error: CenterPosErrorPenalty | None = (
            CenterPosErrorPenalty(_TermCfgShim(), self)  # type: ignore[arg-type]
            if self.cfg.pos_error_weight != 0.0
            else None
        )
        self._virtual_tactile: VirtualTactileDistanceReward | None = (
            VirtualTactileDistanceReward(_TermCfgShim(), self)  # type: ignore[arg-type]
            if self.cfg.virtual_tactile_weight != 0.0
            else None
        )
        self._stall_penalty: PhaseStallPenalty | None = None
        if self.cfg.stall_penalty_weight != 0.0:
            self._stall_penalty = PhaseStallPenalty(
                _TermCfgShim(), self  # type: ignore[arg-type]
            )
            self._stall_penalty._cycle = self._swap_cycle

        # Reset placement constants matching env_cfg.py.
        self._reset_center_z: float = (
            self.cfg.pair_center_z
            if self.cfg.pair_extents is not None
            else float(os.environ.get("RAT_BALL_CENTER_Z", "0.080"))
        )
        self._reset_contact_radius: float = (
            0.02625 if self.cfg.object_type == "baoding" else 0.025
        )

    def _observation_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"actor": (187,), "critic": (201,)}

    def _action_dim(self) -> int:
        return self._num_actions

    def set_delay_range(
        self, min_substeps: int, max_substeps: int, resample: bool = True
    ) -> None:
        """Update active substep delay bounds (called by ADR)."""
        lo: int = max(0, min(int(min_substeps), self._max_delay_substeps))
        hi: int = max(lo, min(int(max_substeps), self._max_delay_substeps))
        self._cur_min_delay = lo
        self._cur_max_delay = hi
        if resample:
            self._sample_delays(slice(None))

    def _sample_delays(self, env_ids: torch.Tensor | slice | None) -> None:
        if self._max_delay_substeps <= 0 or self._cur_max_delay <= 0:
            if env_ids is None:
                self._delay_substeps.zero_()
            else:
                self._delay_substeps[env_ids] = 0
            return
        idx: torch.Tensor | slice = slice(None) if env_ids is None else env_ids
        n: int = self.num_envs if isinstance(idx, slice) else int(len(idx))
        if n == 0:
            return
        sampled: torch.Tensor = torch.randint(
            self._cur_min_delay,
            self._cur_max_delay + 1,
            (n,),
            device=self.device,
            dtype=torch.long,
        )
        self._delay_substeps[idx] = sampled

    def _reset_objects_on_palm(self, env_ids: torch.Tensor) -> None:
        """Place both objects using the cached rest palm pose without calling ``sim.forward()``."""
        n: int = int(len(env_ids))
        if n == 0:
            return
        palm_p: torch.Tensor = self._palm_rest_pos_w[env_ids]
        palm_q: torch.Tensor = self._palm_rest_quat_w[env_ids]

        clearance: float = 0.001
        center_x: float = 0.0
        center_z: float = self._reset_center_z
        pair_gap: float = 0.002
        pair_axis_noise: float = 0.001
        plane_noise: float = 0.00375
        contact_radius: float = self._reset_contact_radius
        random_orientation: bool = bool(self.cfg.random_orientation)
        scale_orient: bool = bool(self.cfg.scale_reset_by_init_rand_level)
        yaw_tilt_curriculum: bool = bool(self.cfg.yaw_tilt_curriculum)
        min_tilt_cap_frac: float = float(self.cfg.min_tilt_cap_frac)
        default_orient_level: float = float(self.cfg.default_orient_level)
        canonical_anchor_frac: float = float(self.cfg.canonical_anchor_frac)
        pair_center_x_noise: float = float(self.cfg.pair_center_x_noise)
        pair_center_z_noise: float = float(self.cfg.pair_center_z_noise)

        base: torch.Tensor = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        base[:, 0] = center_x
        base[:, 1] = PALM_FACE_LOCAL_Y - (contact_radius + clearance)
        base[:, 2] = center_z

        center_scale: float = (
            max(0.0, min(1.0, float(getattr(self, "_init_rand_level", 0.0))))
            if scale_orient
            else 1.0
        )
        anchor_center: torch.Tensor = (
            _canonical_anchor_mask(env_ids, canonical_anchor_frac)
            if (
                scale_orient
                and canonical_anchor_frac > 0.0
                and 0.0 < center_scale < 1.0
            )
            else torch.zeros(n, dtype=torch.bool, device=self.device)
        )
        if center_scale > 0.0 and pair_center_x_noise > 0.0:
            dx_pair: torch.Tensor = (
                (torch.rand(n, device=self.device) * 2.0 - 1.0)
                * pair_center_x_noise
                * center_scale
            )
            base[:, 0] = base[:, 0] + torch.where(
                anchor_center, torch.zeros_like(dx_pair), dx_pair
            )
        if center_scale > 0.0 and pair_center_z_noise > 0.0:
            dz_pair: torch.Tensor = (
                (torch.rand(n, device=self.device) * 2.0 - 1.0)
                * pair_center_z_noise
                * center_scale
            )
            base[:, 2] = base[:, 2] + torch.where(
                anchor_center, torch.zeros_like(dz_pair), dz_pair
            )
        half_pair: float = contact_radius + 0.5 * pair_gap

        locs: list[torch.Tensor] = []
        objs: tuple[Entity, Entity] = (self._obj1, self._obj2)
        for index, obj in enumerate(objs):
            state: torch.Tensor = obj.data.default_root_state[env_ids].clone()
            loc: torch.Tensor = base.clone()
            if random_orientation:
                if scale_orient:
                    orient_level: float = max(
                        0.0,
                        min(
                            1.0,
                            float(getattr(self, "_init_rand_level", default_orient_level)),
                        ),
                    )
                    if yaw_tilt_curriculum:
                        q_upright_local: torch.Tensor = quat_mul(
                            quat_conjugate(palm_q), state[:, 3:7]
                        )
                        q_delta_local: torch.Tensor = _sample_yaw_tilt_so3_quat(
                            n,
                            orient_level,
                            self.device,
                            state.dtype,
                            min_cap_frac=min_tilt_cap_frac,
                        )
                        if canonical_anchor_frac > 0.0 and 0.0 < orient_level < 1.0:
                            anchor_yt: torch.Tensor = _canonical_anchor_mask(
                                env_ids, canonical_anchor_frac
                            ).unsqueeze(-1)
                            q_anchor_local: torch.Tensor = _sample_yaw_tilt_so3_quat(
                                n,
                                0.0,
                                self.device,
                                state.dtype,
                                min_cap_frac=min_tilt_cap_frac,
                            )
                            q_delta_local = torch.where(
                                anchor_yt, q_anchor_local, q_delta_local
                            )
                        q_local: torch.Tensor = quat_mul(q_delta_local, q_upright_local)
                        q_world: torch.Tensor = quat_mul(palm_q, q_local)
                    else:
                        q_delta: torch.Tensor = _sample_scaled_so3_quat(
                            n, orient_level, self.device, state.dtype
                        )
                        if canonical_anchor_frac > 0.0 and orient_level > 0.0:
                            anchor_m: torch.Tensor = _canonical_anchor_mask(
                                env_ids, canonical_anchor_frac
                            ).unsqueeze(-1)
                            q_id_anchor: torch.Tensor = torch.zeros_like(q_delta)
                            q_id_anchor[:, 0] = 1.0
                            q_delta = torch.where(anchor_m, q_id_anchor, q_delta)
                        q_world = quat_mul(q_delta, state[:, 3:7])
                        q_local = quat_mul(quat_conjugate(palm_q), q_world)
                else:
                    q_local = _sample_haar_so3_quat(n, self.device, state.dtype)
                    q_world = quat_mul(palm_q, q_local)

                rot_local: torch.Tensor = matrix_from_quat(q_local)
                if self._support_verts_tensors is not None:
                    sv: torch.Tensor = self._support_verts_tensors[index]
                    half_norm_t: torch.Tensor = (
                        (rot_local[:, 1, :] @ sv.T).max(dim=-1).values.clamp(min=0.0)
                    )
                    loc[:, 1] = PALM_FACE_LOCAL_Y - (half_norm_t + clearance)
                    sign_r: float = -1.0 if index == 0 else 1.0
                    inward_dir: torch.Tensor = -sign_r * rot_local[:, 0, :]
                    half_pair_t: torch.Tensor = (
                        (inward_dir @ sv.T).max(dim=-1).values.clamp(min=0.0)
                    )
                    loc[:, 0] += sign_r * (half_pair_t + 0.5 * pair_gap)
                elif self._extents_tensors is not None:
                    ext_vec: torch.Tensor = self._extents_tensors[index]
                    sq_ext: torch.Tensor = ext_vec * ext_vec
                    l2_pair_t: torch.Tensor = torch.sqrt(
                        (rot_local[:, 0, :] ** 2 * sq_ext).sum(dim=-1)
                    )
                    l1_pair_t: torch.Tensor = (
                        rot_local[:, 0, :].abs() * ext_vec
                    ).sum(dim=-1)
                    half_pair_t = torch.maximum(l2_pair_t, 0.90 * l1_pair_t)
                    l2_norm_t: torch.Tensor = torch.sqrt(
                        (rot_local[:, 1, :] ** 2 * sq_ext).sum(dim=-1)
                    )
                    l1_norm_t: torch.Tensor = (
                        rot_local[:, 1, :].abs() * ext_vec
                    ).sum(dim=-1)
                    if scale_orient and (not yaw_tilt_curriculum):
                        blended_norm_t: torch.Tensor = l2_norm_t + center_scale * (
                            l1_norm_t - l2_norm_t
                        )
                        half_norm_t = torch.where(
                            anchor_center, l2_norm_t, blended_norm_t
                        )
                    else:
                        half_norm_t = l1_norm_t
                    loc[:, 1] = PALM_FACE_LOCAL_Y - (half_norm_t + clearance)
                    sign_r = -1.0 if index == 0 else 1.0
                    loc[:, 0] += sign_r * (half_pair_t + 0.5 * pair_gap)
                else:
                    sign_r = -1.0 if index == 0 else 1.0
                    loc[:, 0] += sign_r * half_pair
                state[:, 3:7] = q_world
            elif self._extents_tensors is not None:
                ext_vec = self._extents_tensors[index]
                loc[:, 1] = PALM_FACE_LOCAL_Y - (float(ext_vec[2].item()) + clearance)
                sign: float = -1.0 if index == 0 else 1.0
                loc[:, 0] += sign * (float(ext_vec[0].item()) + 0.5 * pair_gap)
            else:
                sign = -1.0 if index == 0 else 1.0
                loc[:, 0] += sign * half_pair

            if pair_axis_noise > 0.0:
                loc[:, 0] += (
                    torch.rand(n, device=self.device) * 2.0 - 1.0
                ) * pair_axis_noise
            if plane_noise > 0.0:
                loc[:, 2] += (
                    torch.rand(n, device=self.device) * 2.0 - 1.0
                ) * plane_noise
            state[:, :3] = palm_p + quat_apply_wxyz(palm_q, loc)
            state[:, 7:] = 0.0
            obj.write_root_state_to_sim(state, env_ids=env_ids)
            locs.append(loc)

        # Compute task frame directly from placed palm-frame positions so we skip
        # the redundant full-batch sim.forward() that capture_task_frame() triggers.
        loc0: torch.Tensor = locs[0]
        loc1: torch.Tensor = locs[1]
        pair_center: torch.Tensor = 0.5 * (loc0 + loc1)
        pair_vector: torch.Tensor = loc1 - loc0
        pair_axis: torch.Tensor = pair_vector / torch.linalg.norm(
            pair_vector, dim=-1, keepdim=True
        ).clamp(min=1e-9)
        frame_state: Any = task_frame_state(self)
        frame_state.center[env_ids] = pair_center
        frame_state.pair_axis[env_ids] = pair_axis
        frame_state.armed[env_ids] = False

    def _apply_adr(self, env_ids: torch.Tensor) -> None:
        """Apply 8-group ADR using exact closed-form inertia and per-world constants.

        Because ADR sets stretch/shear parameters (`d`, `s`) to zero, Rucker & Wensing
        pseudo-inertia reduces exactly to `m' = e^(2*alpha)*m`, `I' = e^(2*alpha)*I`,
        `ipos' = ipos + t`, `iquat' = iquat`. We also update expanded free-body
        constants directly using MuJoCo's parallel-axis diagonal at the body origin
        (matching float64 `mj_setConst` while avoiding `mjwarp.set_const` broadcasting
        world 0 across all environments).
        """
        n: int = int(len(env_ids))
        if n == 0:
            return
        cur_step: int = int(self.common_step_counter)
        upd_interval: int = int(self.cfg.adr_update_interval_steps)
        last_upd_step: int = int(getattr(self, "_baoding_adr_last_step", -upd_interval))
        cur_level: float = float(self._baoding_adr_level)

        if cur_step - last_upd_step >= upd_interval:
            self._baoding_adr_last_step = cur_step
            gate_level: int = int(self._swap_cycle.curriculum_level)
            ema_phases: float = float(self._swap_cycle.ema_phases)
            live_mean: float = float(self._swap_cycle.phase_total.float().mean().item())
            live_phases: float = max(ema_phases, live_mean)
            init_rand_lvl: float = float(getattr(self, "_init_rand_level", 0.0))
            min_init_lvl: float = float(self.cfg.adr_min_init_rand_level)
            init_rand_ready: bool = (
                min_init_lvl <= 0.0 or init_rand_lvl >= min_init_lvl - 1e-6
            )
            if (
                gate_level >= int(self.cfg.adr_min_gate_level)
                and live_phases >= float(self.cfg.adr_advance_phases)
                and init_rand_ready
            ):
                cur_level = min(
                    float(self.cfg.adr_max_level), cur_level + float(self.cfg.adr_step_delta)
                )
            elif cur_level > 0.0 and live_phases < float(self.cfg.adr_retreat_phases):
                cur_level = max(0.0, cur_level - float(self.cfg.adr_step_delta))
            self._baoding_adr_level = cur_level
            hi_delay: int = int(round(max(0, self._max_delay_substeps) * cur_level))
            self.set_delay_range(0, hi_delay, resample=False)

        if cur_level <= 0.0:
            return

        env_row_ids: torch.Tensor = env_ids[:, None]
        fric_lo: float = 1.0 - 0.28 * cur_level
        fric_span: float = (1.0 + 0.25 * cur_level) - fric_lo
        alpha_lo: float = -0.112 * cur_level
        alpha_span: float = (0.150 * cur_level) - alpha_lo
        com_lo: float = -0.0015 * cur_level
        com_span: float = (0.0015 * cur_level) - com_lo
        kp_lo: float = 1.0 - 0.10 * cur_level
        kp_span: float = (1.0 + 0.10 * cur_level) - kp_lo
        kd_lo: float = 1.0 - 0.12 * cur_level
        kd_span: float = (1.0 + 0.15 * cur_level) - kd_lo
        bias_lo: float = -0.012 * cur_level
        bias_span: float = (0.012 * cur_level) - bias_lo

        # 1. Hand geom friction (axes 0, 1, 2).
        hand_geom_ids: torch.Tensor = self._adr_hand_geom_ids
        hand_scale: torch.Tensor = fric_lo + fric_span * torch.rand(
            (n, int(hand_geom_ids.numel()), 3), device=self.device, dtype=torch.float32
        )
        self.sim.model.geom_friction[env_row_ids, hand_geom_ids] = (
            self._adr_def_hand_fric.unsqueeze(0) * hand_scale
        )

        # 2. Both objects: geom friction, closed-form inertia, and per-world constants.
        has_expanded_subtreemass: bool = (
            int(self.sim.model.body_subtreemass.shape[0]) == self.num_envs
        )
        has_expanded_body_invweight0: bool = (
            int(self.sim.model.body_invweight0.shape[0]) == self.num_envs
        )
        has_expanded_dof_invweight0: bool = (
            int(self.sim.model.dof_invweight0.shape[0]) == self.num_envs
        )
        for idx in range(2):
            obj_geom_ids: torch.Tensor = self._adr_obj_geom_ids[idx]
            obj_scale: torch.Tensor = fric_lo + fric_span * torch.rand(
                (n, int(obj_geom_ids.numel()), 3), device=self.device, dtype=torch.float32
            )
            self.sim.model.geom_friction[env_row_ids, obj_geom_ids] = (
                self._adr_def_obj_fric[idx].unsqueeze(0) * obj_scale
            )

            body_id: int = self._adr_obj_body_ids[idx]
            dof_start: int = self._adr_obj_free_dof_starts[idx]
            alpha: torch.Tensor = alpha_lo + alpha_span * torch.rand(
                (n,), device=self.device, dtype=torch.float32
            )
            mass_scale: torch.Tensor = torch.exp(2.0 * alpha)
            t_shift: torch.Tensor = com_lo + com_span * torch.rand(
                (n, 3), device=self.device, dtype=torch.float32
            )
            new_mass: torch.Tensor = self._adr_def_obj_mass[idx] * mass_scale
            new_inertia: torch.Tensor = (
                self._adr_def_obj_inertia[idx].unsqueeze(0) * mass_scale.unsqueeze(-1)
            )
            new_ipos: torch.Tensor = self._adr_def_obj_ipos[idx].unsqueeze(0) + t_shift
            def_iquat: torch.Tensor = (
                self._adr_def_obj_iquat[idx].unsqueeze(0).expand(n, 4)
            )

            self.sim.model.body_mass[env_ids, body_id] = new_mass
            self.sim.model.body_inertia[env_ids, body_id] = new_inertia
            self.sim.model.body_ipos[env_ids, body_id] = new_ipos
            self.sim.model.body_iquat[env_ids, body_id] = def_iquat

            if has_expanded_subtreemass:
                self.sim.model.body_subtreemass[env_ids, body_id] = new_mass
            if has_expanded_body_invweight0 or has_expanded_dof_invweight0:
                inv_mass: torch.Tensor = 1.0 / new_mass
                iquat_conj: torch.Tensor = (
                    self._adr_def_obj_iquat_conj[idx].unsqueeze(0).expand(n, 4)
                )
                ipos_in_inertia_frame: torch.Tensor = quat_apply_wxyz(
                    iquat_conj, new_ipos
                )
                tx2: torch.Tensor = (
                    ipos_in_inertia_frame[:, 0] * ipos_in_inertia_frame[:, 0]
                )
                ty2: torch.Tensor = (
                    ipos_in_inertia_frame[:, 1] * ipos_in_inertia_frame[:, 1]
                )
                tz2: torch.Tensor = (
                    ipos_in_inertia_frame[:, 2] * ipos_in_inertia_frame[:, 2]
                )
                offset_sq_yz: torch.Tensor = ty2 + tz2
                offset_sq_xz: torch.Tensor = tx2 + tz2
                offset_sq_xy: torch.Tensor = tx2 + ty2
                origin_inertia_x: torch.Tensor = new_inertia[:, 0] + new_mass * offset_sq_yz
                origin_inertia_y: torch.Tensor = new_inertia[:, 1] + new_mass * offset_sq_xz
                origin_inertia_z: torch.Tensor = new_inertia[:, 2] + new_mass * offset_sq_xy
                inv_origin_inertia_x: torch.Tensor = 1.0 / origin_inertia_x
                inv_origin_inertia_y: torch.Tensor = 1.0 / origin_inertia_y
                inv_origin_inertia_z: torch.Tensor = 1.0 / origin_inertia_z
                mean_rot_invweight: torch.Tensor = (
                    inv_origin_inertia_x + inv_origin_inertia_y + inv_origin_inertia_z
                ) * (1.0 / 3.0)
                if has_expanded_body_invweight0:
                    rotational_trans_coupling: torch.Tensor = (
                        offset_sq_yz * inv_origin_inertia_x
                        + offset_sq_xz * inv_origin_inertia_y
                        + offset_sq_xy * inv_origin_inertia_z
                    ) * (1.0 / 3.0)
                    self.sim.model.body_invweight0[env_ids, body_id, 0] = (
                        inv_mass + rotational_trans_coupling
                    )
                    self.sim.model.body_invweight0[env_ids, body_id, 1] = (
                        mean_rot_invweight
                    )
                if has_expanded_dof_invweight0:
                    self.sim.model.dof_invweight0[
                        env_ids, dof_start : dof_start + 3
                    ] = inv_mass.unsqueeze(-1)
                    self.sim.model.dof_invweight0[
                        env_ids, dof_start + 3 : dof_start + 6
                    ] = mean_rot_invweight.unsqueeze(-1)

        # 3. BuiltinPositionActuator PD gains.
        ctrl_ids: torch.Tensor = self._adr_act_ctrl_ids
        n_ctrl: int = int(ctrl_ids.numel())
        kp_scales: torch.Tensor = kp_lo + kp_span * torch.rand(
            (n, n_ctrl), device=self.device, dtype=torch.float32
        )
        kd_scales: torch.Tensor = kd_lo + kd_span * torch.rand(
            (n, n_ctrl), device=self.device, dtype=torch.float32
        )
        self.sim.model.actuator_gainprm[env_row_ids, ctrl_ids, 0] = (
            self._adr_def_gain0.unsqueeze(0) * kp_scales
        )
        self.sim.model.actuator_biasprm[env_row_ids, ctrl_ids, 1] = (
            self._adr_def_bias1.unsqueeze(0) * kp_scales
        )
        self.sim.model.actuator_biasprm[env_row_ids, ctrl_ids, 2] = (
            self._adr_def_bias2.unsqueeze(0) * kd_scales
        )

        # 4. Encoder bias.
        jnt_ids: torch.Tensor = self._adr_jnt_ids
        encoder_biases: torch.Tensor = bias_lo + bias_span * torch.rand(
            (n, int(jnt_ids.numel())), device=self.device, dtype=torch.float32
        )
        self._robot.data.encoder_bias[env_row_ids, jnt_ids] = encoder_biases

    def _initialize_episode(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        if not self.cfg.play and self.cfg.enable_init_rand_curriculum:
            init_rand_curriculum_step(
                self,  # type: ignore[arg-type]
                env_ids,
                min_gate_level=self.cfg.init_curr_min_gate_level,
                advance_phases=self.cfg.init_curr_advance_phases,
                retreat_phases=self.cfg.init_curr_retreat_phases,
                max_fall_rate=self.cfg.init_curr_max_fall_rate,
                step_delta=self.cfg.init_curr_step_delta,
                max_level=self.cfg.init_curr_max_level,
                update_interval_steps=self.cfg.init_curr_update_interval_steps,
                anchor_advance_phases=self.cfg.init_curr_anchor_advance_phases,
                anchor_min_gate_level=self.cfg.init_curr_anchor_min_gate_level,
                anchor_min_all_phases=self.cfg.init_curr_anchor_min_all_phases,
            )
        reset_robot_base_to_env_origins(self, env_ids, asset_cfg=self._reset_robot_cfg)  # type: ignore[arg-type]
        reset_joints_rest_noise(
            self,  # type: ignore[arg-type]
            env_ids,
            flexion_noise=self.cfg.flexion_noise,
            abduction_noise=self.cfg.abduction_noise,
            thumb_noise=self.cfg.thumb_noise,
            extension_noise=self.cfg.extension_noise,
            scale_by_init_rand_level=self.cfg.scale_reset_by_init_rand_level,
            canonical_anchor_frac=self.cfg.canonical_anchor_frac,
            asset_cfg=self._reset_robot_cfg,
        )
        if not self._palm_rest_cached:
            self.scene.write_data_to_sim()
            self.sim.forward()
            if len(env_ids) == self.num_envs:
                self._palm_rest_pos_w.copy_(
                    self._robot.data.body_link_pos_w[:, self._palm_body_id]
                )
                self._palm_rest_quat_w.copy_(
                    self._robot.data.body_link_quat_w[:, self._palm_body_id]
                )
            else:
                ref_id: torch.Tensor = env_ids[0]
                rel_p: torch.Tensor = (
                    self._robot.data.body_link_pos_w[ref_id, self._palm_body_id]
                    - self.scene.env_origins[ref_id]
                )
                ref_q: torch.Tensor = self._robot.data.body_link_quat_w[
                    ref_id, self._palm_body_id
                ]
                self._palm_rest_pos_w.copy_(
                    self.scene.env_origins + rel_p.unsqueeze(0)
                )
                self._palm_rest_quat_w.copy_(ref_q.unsqueeze(0).expand(self.num_envs, 4))
                self._palm_rest_pos_w[env_ids] = self._robot.data.body_link_pos_w[
                    env_ids, self._palm_body_id
                ]
                self._palm_rest_quat_w[env_ids] = self._robot.data.body_link_quat_w[
                    env_ids, self._palm_body_id
                ]
            self._palm_rest_cached = True
        if self._palm_rest_cached:
            self._reset_objects_on_palm(env_ids)
        else:
            reset_objects_on_palm(
                self,  # type: ignore[arg-type]
                env_ids,
                object_names=self._object_names,
                clearance=0.001,
                center_x=0.0,
                center_z=self._reset_center_z,
                pair_gap=0.002,
                pair_axis_noise=0.001,
                plane_noise=0.00375,
                contact_radius=self._reset_contact_radius,
                extents=self.cfg.pair_extents,
                support_vertices=self.cfg.pair_support_verts,
                random_orientation=self.cfg.random_orientation,
                scale_by_init_rand_level=self.cfg.scale_reset_by_init_rand_level,
                orient_scale_by_init_rand_level=self.cfg.scale_reset_by_init_rand_level,
                yaw_tilt_curriculum=self.cfg.yaw_tilt_curriculum,
                min_tilt_cap_frac=self.cfg.min_tilt_cap_frac,
                default_orient_level=self.cfg.default_orient_level,
                canonical_anchor_frac=self.cfg.canonical_anchor_frac,
                pair_center_x_noise=self.cfg.pair_center_x_noise,
                pair_center_z_noise=self.cfg.pair_center_z_noise,
            )
        if not self.cfg.play and self.cfg.enable_adr:
            if self._adr_closed_form_ready:
                self._apply_adr(env_ids)
            else:
                baoding_adr_step(
                    self,  # type: ignore[arg-type]
                    env_ids,
                    min_gate_level=self.cfg.adr_min_gate_level,
                    advance_phases=self.cfg.adr_advance_phases,
                    retreat_phases=self.cfg.adr_retreat_phases,
                    step_delta=self.cfg.adr_step_delta,
                    max_level=self.cfg.adr_max_level,
                    max_delay_substeps=self._max_delay_substeps,
                    adr_update_interval_steps=self.cfg.adr_update_interval_steps,
                    min_init_rand_level=self.cfg.adr_min_init_rand_level,
                )
        if self._impulse_adr is not None:
            self._impulse_adr.reset(env_ids)

        self._raw_actions[env_ids] = 0.0
        self._prev_raw_actions[env_ids] = 0.0
        self._warmup_hold_pos[env_ids] = self._default_actuated_pos[env_ids]
        self._prev_target[env_ids] = self._default_actuated_pos[env_ids]
        self._processed_actions[env_ids] = self._default_actuated_pos[env_ids]
        self._delay_buf[env_ids] = self._default_actuated_pos[env_ids].unsqueeze(1)
        self._sample_delays(env_ids)

        self._swap_cycle.reset(env_ids)
        self._spin_angle.reset(env_ids)
        if self._pos_error is not None:
            self._pos_error.reset(env_ids)
        if self._stall_penalty is not None:
            self._stall_penalty.reset(env_ids)
        self._pending_hist_reset_ids = env_ids

    def _effective_warmup_steps(self) -> int:
        if not self._hold_reset_pose_in_warmup or self._warmup_steps <= 1:
            return self._warmup_steps
        lvl: float = max(0.0, min(1.0, float(getattr(self, "_init_rand_level", 0.0))))
        if lvl <= 0.0:
            return self._warmup_steps
        frac: float = max(0.0, 1.0 - 5.0 * lvl)
        return max(1, int(round(float(self._warmup_steps) * frac)))

    def _apply_action(self, actions: torch.Tensor) -> None:
        self._prev_raw_actions.copy_(self._raw_actions)
        self._raw_actions.copy_(actions)

        if self._hold_reset_pose_in_warmup:
            # Always run torch.where(..., out=...) on GPU: removes the per-step
            # `.any()` host sync and preserves buffer pointers cached by Warp.
            at_start: torch.Tensor = (self.episode_length_buf == 0).unsqueeze(-1)
            cur_q: torch.Tensor = torch.clamp(
                self._robot.data.joint_pos[:, self._actuated_joint_ids],
                self._lower_limits,
                self._upper_limits,
            )
            torch.where(at_start, cur_q, self._warmup_hold_pos, out=self._warmup_hold_pos)
            torch.where(at_start, cur_q, self._prev_target, out=self._prev_target)

        clamped: torch.Tensor = torch.clamp(actions, -1.0, 1.0)
        raw_target: torch.Tensor = torch.clamp(
            self._default_actuated_pos + clamped * self._joint_scale,
            self._lower_limits,
            self._upper_limits,
        )
        smoothed: torch.Tensor = (
            self._ema_alpha * raw_target + (1.0 - self._ema_alpha) * self._prev_target
        )
        eff_wu: int = self._effective_warmup_steps()
        if eff_wu > 0:
            in_warmup: torch.Tensor = (self.episode_length_buf < eff_wu).unsqueeze(-1)
            hold_pose: torch.Tensor = (
                self._warmup_hold_pos
                if self._hold_reset_pose_in_warmup
                else self._default_actuated_pos
            )
            target: torch.Tensor = torch.where(in_warmup, hold_pose, smoothed)
        else:
            target = smoothed
        self._processed_actions.copy_(target)
        self._prev_target.copy_(target)
        if self._max_delay_substeps <= 0:
            self._robot.set_joint_position_target(
                target, joint_ids=self._actuated_joint_ids
            )

    def _substep_hook(self, substep: int) -> None:
        del substep
        self._delay_head = (self._delay_head + 1) % self._delay_cap
        effective_warmup: int = self._effective_warmup_steps()
        if self._use_warp_substep:
            wp_hold: Any = (
                self._wp_warmup_hold_pos
                if self._hold_reset_pose_in_warmup
                else self._wp_default_actuated_pos
            )
            wp.launch(
                _substep_delay_apply_kernel,
                dim=(self.num_envs, self._num_actions),
                inputs=[
                    self._wp_processed_actions,
                    self._wp_delay_buf,
                    self._wp_delay_substeps,
                    self._wp_ep_len,
                    wp_hold,
                    self._wp_encoder_bias,
                    self._wp_ctrl_action_cols,
                    self._wp_ctrl_target_joint_ids,
                    self._wp_sim_ctrl,
                    int(self._delay_head),
                    int(self._delay_cap),
                    int(effective_warmup),
                ],
                device=self.device,
                stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)),
            )
            return
        self._delay_buf[:, self._delay_head, :] = self._processed_actions
        read_idx: torch.Tensor = (
            self._delay_head - self._delay_substeps
        ) % self._delay_cap
        delayed_target: torch.Tensor = self._delay_buf[self._env_arange, read_idx, :]
        cmd_target: torch.Tensor
        if effective_warmup > 0:
            in_warmup: torch.Tensor = (
                self.episode_length_buf < effective_warmup
            ).unsqueeze(-1)
            hold_pose: torch.Tensor = (
                self._warmup_hold_pos
                if self._hold_reset_pose_in_warmup
                else self._default_actuated_pos
            )
            cmd_target = torch.where(in_warmup, hold_pose, delayed_target)
        else:
            cmd_target = delayed_target
        encoder_bias: torch.Tensor = self._robot.data.encoder_bias[
            :, self._actuated_joint_ids
        ]
        self._robot.set_joint_position_target(
            cmd_target - encoder_bias, joint_ids=self._actuated_joint_ids
        )

    def _post_step_events(self, info: dict[str, Any]) -> None:
        del info
        if self._impulse_adr is not None:
            self._impulse_adr(
                self,  # type: ignore[arg-type]
                None,
                object_names=self._object_names,
                accel_xy=self.cfg.impulse_accel_xy,
                accel_z=self.cfg.impulse_accel_z,
                duration_s=self.cfg.impulse_duration_s,
                cooldown_s=self.cfg.impulse_cooldown_s,
                lever_arm_m=self.cfg.impulse_lever_arm_m,
            )

    def evaluate(self) -> dict[str, Any]:
        time_out: torch.Tensor = self.episode_length_buf >= self.max_episode_length
        nan_term: torch.Tensor = mdp_term.nan_detection(self)  # type: ignore[arg-type]
        box_report: BoxReport = evaluate_task_box(
            self, self._object_names, self.cfg.workspace_box
        )
        self._fall_box_report: tuple[int, BoxReport] = (
            int(self.common_step_counter),
            box_report,
        )
        objects_fell: torch.Tensor = box_report.any_out
        self.objects_fell_buf = objects_fell
        terminated: torch.Tensor = nan_term | objects_fell
        return {
            "terminated": terminated,
            "time_out": time_out,
            "nan_term": nan_term,
            "objects_fell": objects_fell,
            "box_report": box_report,
        }

    def compute_dense_reward(
        self, actions: torch.Tensor, info: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del actions
        swap_params: dict[str, Any] = self.cfg.swap_params
        r_swap: torch.Tensor = self._swap_cycle(
            self,  # type: ignore[arg-type]
            object_names=self._object_names,
            swap_angle_tolerance=float(swap_params.get("swap_angle_tolerance", 0.1)),
            target_distance_tolerance=float(
                swap_params.get("target_distance_tolerance", 0.01)
            ),
            axis_tilt_tolerance=float(swap_params.get("axis_tilt_tolerance", 0.28)),
            init_axis_tilt_tolerance=float(
                swap_params.get("init_axis_tilt_tolerance", 0.55)
            ),
            palm_drift_tolerance=float(swap_params.get("palm_drift_tolerance", 0.35)),
            init_palm_drift_tolerance=float(
                swap_params.get("init_palm_drift_tolerance", 0.42)
            ),
            lf_behind_tolerance=float(swap_params.get("lf_behind_tolerance", 0.02)),
            center_drift_tolerance=float(
                swap_params.get("center_drift_tolerance", 0.021)
            ),
            init_center_drift_tolerance=float(
                swap_params.get("init_center_drift_tolerance", 0.025)
            ),
            hold_duration_frames=int(swap_params.get("hold_duration_frames", 5)),
            phases_per_period=int(swap_params.get("phases_per_period", 2)),
            phase_bonus=float(swap_params.get("phase_bonus", 25.0)),
            period_bonus=float(swap_params.get("period_bonus", 750.0)),
            hold_progress_weight=float(swap_params.get("hold_progress_weight", 100.0)),
            gamma=float(swap_params.get("gamma", 0.99)),
            max_phase_scale=float(swap_params.get("max_phase_scale", 0.0)),
            use_curriculum=bool(swap_params.get("use_curriculum", True)),
            init_swap_angle_tolerance=float(
                swap_params.get("init_swap_angle_tolerance", 0.25)
            ),
            init_target_distance_tolerance=float(
                swap_params.get("init_target_distance_tolerance", 0.022)
            ),
            curriculum_stages=int(swap_params.get("curriculum_stages", 17)),
            curriculum_advance_phases=float(
                swap_params.get("curriculum_advance_phases", 1.25)
            ),
            curriculum_min_steps=int(swap_params.get("curriculum_min_steps", 400)),
            curriculum_anchor_frac=float(swap_params.get("curriculum_anchor_frac", 0.0)),
            curriculum_min_init_rand_level=float(
                swap_params.get("curriculum_min_init_rand_level", 0.0)
            ),
            corridor_center_tol=swap_params.get("corridor_center_tol", None),
        )
        r_spin: torch.Tensor = self._spin_angle(
            self,  # type: ignore[arg-type]
            object_names=self._object_names,
            phase0_reward_per_rad=float(self.cfg.phase0_reward_per_rad),
            continuation_reward_per_rad=float(self.cfg.continuation_reward_per_rad),
            continue_all_phases=bool(self.cfg.continue_all_phases),
        )

        total: torch.Tensor = r_swap + r_spin
        terms: dict[str, torch.Tensor] = {
            "swap_cycle": r_swap,
            "spin_angle": r_spin,
        }

        if self.cfg.fall_penalty_weight != 0.0:
            box_report: BoxReport = info["box_report"]
            r_fall_raw: torch.Tensor = box_report.fell
            if float(self.cfg.post_phase_fall_multiplier) > 1.0:
                mult: torch.Tensor = torch.where(
                    self._swap_cycle.phase_num >= 1,
                    torch.full_like(r_fall_raw, float(self.cfg.post_phase_fall_multiplier)),
                    torch.ones_like(r_fall_raw),
                )
                r_fall_raw = r_fall_raw * mult
            r_fall: torch.Tensor = float(self.cfg.fall_penalty_weight) * r_fall_raw
            total = total + r_fall
            terms["fall_penalty"] = r_fall

        if self._pos_error is not None:
            r_pos: torch.Tensor = float(self.cfg.pos_error_weight) * self._pos_error(
                self, object_names=self._object_names  # type: ignore[arg-type]
            )
            total = total + r_pos
            terms["pos_error"] = r_pos

        if self.cfg.action_l2_weight != 0.0:
            r_act: torch.Tensor = float(self.cfg.action_l2_weight) * torch.sum(
                self._raw_actions * self._raw_actions, dim=-1
            )
            total = total + r_act
            terms["action_l2"] = r_act

        if self.cfg.action_rate_l2_weight != 0.0:
            diff_act: torch.Tensor = self._raw_actions - self._prev_raw_actions
            r_rate: torch.Tensor = float(self.cfg.action_rate_l2_weight) * torch.sum(
                diff_act * diff_act, dim=-1
            )
            total = total + r_rate
            terms["action_rate_l2"] = r_rate

        if self.cfg.joint_vel_l2_weight != 0.0:
            qvel: torch.Tensor = self._robot.data.joint_vel[:, self._vel_joint_ids]
            r_jvel: torch.Tensor = float(self.cfg.joint_vel_l2_weight) * torch.sum(
                qvel * qvel, dim=-1
            )
            total = total + r_jvel
            terms["joint_vel_l2"] = r_jvel

        if self._virtual_tactile is not None:
            r_tac: torch.Tensor = float(
                self.cfg.virtual_tactile_weight
            ) * self._virtual_tactile(
                self, object_names=self._object_names  # type: ignore[arg-type]
            )
            total = total + r_tac
            terms["virtual_tactile_distance"] = r_tac

        if self._stall_penalty is not None:
            r_stall: torch.Tensor = float(
                self.cfg.stall_penalty_weight
            ) * self._stall_penalty(
                self,  # type: ignore[arg-type]
                grace_time_s=float(self.cfg.stall_grace_time_s),
                min_progress_rad=float(self.cfg.stall_min_progress_rad),
                min_phase_num=int(self.cfg.stall_min_phase_num),
            )
            total = total + r_stall
            terms["stall_penalty"] = r_stall

        return total, terms

    @staticmethod
    def _push_history(
        buf: torch.Tensor,
        frame: torch.Tensor,
        *,
        initialized: bool,
        reset_ids: torch.Tensor | None,
        partial_reset_only: bool,
    ) -> None:
        """Update [B, 3, D] history matching CircularBuffer chronological order."""
        if not initialized:
            buf.copy_(frame.unsqueeze(1))
            return
        if partial_reset_only:
            if reset_ids is not None and len(reset_ids) > 0:
                buf[reset_ids] = frame[reset_ids].unsqueeze(1)
            return
        buf[:, :-1].copy_(buf[:, 1:].clone())
        buf[:, -1].copy_(frame)
        if reset_ids is not None and len(reset_ids) > 0:
            buf[reset_ids] = frame[reset_ids].unsqueeze(1)

    def _compute_objects_pose_local(self) -> torch.Tensor:
        """Compute [B, 18] env-local pos + 6D rotation for both objects in one batch."""
        p1: torch.Tensor = to_env_frame(self, self._obj1.data.root_link_pos_w)
        p2: torch.Tensor = to_env_frame(self, self._obj2.data.root_link_pos_w)
        q1: torch.Tensor = self._obj1.data.root_link_quat_w
        q2: torch.Tensor = self._obj2.data.root_link_quat_w
        r1: torch.Tensor = matrix_from_quat(q1)[:, :, :2].reshape(self.num_envs, 6)
        r2: torch.Tensor = matrix_from_quat(q2)[:, :, :2].reshape(self.num_envs, 6)
        return torch.cat([p1, r1, p2, r2], dim=-1)

    def _get_obs(
        self,
        info: dict[str, Any],
        *,
        update_history: bool = True,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del info
        b: int = self.num_envs

        joint_rel_clean: torch.Tensor = (
            self._robot.data.joint_pos - self._default_joint_pos_all
        )
        obj_pose_clean: torch.Tensor = self._compute_objects_pose_local()
        last_act: torch.Tensor = self._raw_actions

        if update_history:
            partial_only: bool = env_ids is not None
            r_ids: torch.Tensor | None = (
                env_ids if partial_only else self._pending_hist_reset_ids
            )
            init_flag: bool = self._hist_initialized

            self._push_history(
                self._hist_joint_clean,
                joint_rel_clean,
                initialized=init_flag,
                reset_ids=r_ids,
                partial_reset_only=partial_only,
            )
            self._push_history(
                self._hist_obj_clean,
                obj_pose_clean,
                initialized=init_flag,
                reset_ids=r_ids,
                partial_reset_only=partial_only,
            )
            self._push_history(
                self._hist_last_action,
                last_act,
                initialized=init_flag,
                reset_ids=r_ids,
                partial_reset_only=partial_only,
            )

            if self._enable_corruption:
                j_eps: torch.Tensor = (
                    torch.rand_like(joint_rel_clean) * 2.0 - 1.0
                ) * float(self.cfg.joint_pos_noise)
                o_eps: torch.Tensor = (
                    torch.rand_like(obj_pose_clean) * 2.0 - 1.0
                ) * float(self.cfg.objects_pose_noise)
                self._push_history(
                    self._hist_joint_noisy,
                    joint_rel_clean + j_eps,
                    initialized=init_flag,
                    reset_ids=r_ids,
                    partial_reset_only=partial_only,
                )
                self._push_history(
                    self._hist_obj_noisy,
                    obj_pose_clean + o_eps,
                    initialized=init_flag,
                    reset_ids=r_ids,
                    partial_reset_only=partial_only,
                )

            self._hist_initialized = True
            self._pending_hist_reset_ids = None

        phase_obs: torch.Tensor = (
            self._swap_cycle.phase_idx.to(torch.float32).unsqueeze(-1)
        )
        lin_vel: torch.Tensor = torch.cat(
            [self._obj1.data.root_link_lin_vel_w, self._obj2.data.root_link_lin_vel_w],
            dim=-1,
        )
        ang_vel: torch.Tensor = torch.cat(
            [self._obj1.data.root_link_ang_vel_w, self._obj2.data.root_link_ang_vel_w],
            dim=-1,
        )
        steps: int = max(int(self.max_episode_length), 1)
        elapsed: torch.Tensor = torch.clamp(
            self.episode_length_buf.to(torch.float32) / float(steps), 0.0, 1.0
        )
        log_cap: float = math.log(max(float(self._swap_cycle.state.max_scale), 1.0))
        comp_scale: torch.Tensor
        if log_cap > 0.0:
            comp_scale = torch.clamp(
                torch.log(self._swap_cycle.state.scale.clamp(min=1.0)) / log_cap,
                0.0,
                1.0,
            )
        else:
            comp_scale = torch.zeros_like(self._swap_cycle.state.scale)

        c: torch.Tensor = self._critic_obs_buf
        c[:, 0:72].copy_(self._hist_joint_clean.reshape(b, 72))
        c[:, 72:126].copy_(self._hist_obj_clean.reshape(b, 54))
        c[:, 126:186].copy_(self._hist_last_action.reshape(b, 60))
        c[:, 186:187].copy_(phase_obs)
        c[:, 187:193].copy_(lin_vel)
        c[:, 193:199].copy_(ang_vel)
        c[:, 199].copy_(elapsed)
        c[:, 200].copy_(comp_scale)

        torch.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0, out=c)

        if self._enable_corruption:
            a: torch.Tensor = self._actor_obs_buf
            a[:, 0:72].copy_(self._hist_joint_noisy.reshape(b, 72))
            a[:, 72:126].copy_(self._hist_obj_noisy.reshape(b, 54))
            a[:, 126:186].copy_(c[:, 126:186])
            a[:, 186:187].copy_(c[:, 186:187])
            torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0, out=a)

        return {"actor": self._actor_obs_buf, "critic": self._critic_obs_buf}


def make_direct_env(
    object_type: str = "baoding",
    *,
    object_pair: tuple[str, str] | None = None,
    num_envs: int = 8192,
    device: str = "cuda:0",
    seed: int | None = None,
    play: bool = False,
    render_mode: str | None = None,
) -> RotatePairDirectEnv:
    """Build a :class:`RotatePairDirectEnv` ready for ``env.reset()``."""
    cfg: RotatePairDirectEnvCfg = make_rotate_pair_direct_cfg(
        object_type=object_type,
        object_pair=object_pair,
        num_envs=num_envs,
        play=play,
        seed=seed,
    )
    return RotatePairDirectEnv(cfg=cfg, device=device, render_mode=render_mode)
