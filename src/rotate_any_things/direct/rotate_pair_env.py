"""ManiSkill-style DirectEnv implementation for Shadow Hand dual-object rotation."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import torch

from mjlab.entity import Entity, EntityCfg
from mjlab.envs.mdp import terminations as mdp_term
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat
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
from rotate_any_things.tasks.rotate_multi.mdp.events import (
    RandomObjectImpulseADR,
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
)

_HISTORY_LEN: int = 3
_ADR_MODEL_FIELDS: tuple[str, ...] = (
    "geom_friction",
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    "actuator_gainprm",
    "actuator_biasprm",
)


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
            at_start: torch.Tensor = (self.episode_length_buf == 0).unsqueeze(-1)
            if bool(at_start.any()):
                cur_q: torch.Tensor = torch.clamp(
                    self._robot.data.joint_pos[:, self._actuated_joint_ids],
                    self._lower_limits,
                    self._upper_limits,
                )
                self._warmup_hold_pos = torch.where(
                    at_start, cur_q, self._warmup_hold_pos
                )
                self._prev_target = torch.where(at_start, cur_q, self._prev_target)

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
        self._delay_buf[:, self._delay_head, :] = self._processed_actions
        read_idx: torch.Tensor = (
            self._delay_head - self._delay_substeps
        ) % self._delay_cap
        delayed_target: torch.Tensor = self._delay_buf[self._env_arange, read_idx, :]
        eff_wu: int = self._effective_warmup_steps()
        cmd_target: torch.Tensor
        if eff_wu > 0:
            in_warmup: torch.Tensor = (self.episode_length_buf < eff_wu).unsqueeze(-1)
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
