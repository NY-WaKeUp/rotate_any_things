"""Rest-anchored joint position action with warmup hold and EMA smoothing.

与 mjlab 默认 ``JointPositionAction`` 的区别：

- **零点锚在 rest 位姿**：动作目标 = ``default_joint_pos + action_scale · a``，
  ``a = 0`` 即开局 rest（``init_state.joint_pos``），而不是关节范围中点。
  这样零动作保持时关节不会朝中点漂移。
- **Warmup 保持**：开局前 ``warmup_time_s`` 秒内强制目标 = rest，策略动作被忽略，
  先把手稳住。
- **EMA 平滑**：目标角逐帧一阶低通，避免指令跳变。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _warmup_steps(warmup_time_s: float, step_dt: float) -> int:
    """Control steps held at the default pose, as an exact integer count."""
    if step_dt <= 0.0:
        raise ValueError(f"step_dt must be positive, got {step_dt}")
    return max(0, math.ceil(warmup_time_s / step_dt - 1e-9))


@dataclass(kw_only=True)
class RestOffsetEMAPositionActionCfg(JointPositionActionCfg):
    """Configuration for rest-anchored position action with EMA + warmup."""

    action_scale: float = 0.5
    """Radial target excursion per unit action (rad), or multiplier on half-range when ``use_joint_range_scale=True``."""

    use_joint_range_scale: bool = False
    """If True, scale each joint by ``action_scale * 0.5 * (upper - lower)`` to match full physical range without overdriving narrow joints (wrist/abduction)."""

    ema_alpha: float = 0.5
    """EMA weight on the new target; (1 - alpha) on the previous target."""

    warmup_time_s: float = 0.4
    """Seconds at episode start during which the target is held at rest."""

    hold_reset_pose_in_warmup: bool = False
    """If True, hold each env's actual reset joint pose during warmup instead of canonical rest."""

    max_delay_substeps: int = 0
    """Maximum physics-substep action latency (0 = disabled; e.g. 10 = 50 ms at 5 ms dt)."""

    def build(self, env: "ManagerBasedRlEnv") -> "RestOffsetEMAPositionAction":
        return RestOffsetEMAPositionAction(self, env)


class RestOffsetEMAPositionAction(JointPositionAction):
    """Position targets anchored to the rest pose, with warmup, EMA, and optional latency."""

    cfg: RestOffsetEMAPositionActionCfg

    def __init__(self, cfg: RestOffsetEMAPositionActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg=cfg, env=env)

        self._default_joint_pos: torch.Tensor = (
            self._entity.data.default_joint_pos[:, self._target_ids].clone()
        )
        # 动作零点锚到 rest，覆盖基类按 cfg.offset（范围中点）写入的 _offset。
        self._offset = self._default_joint_pos.clone()

        self._action_scale: float = float(cfg.action_scale)
        self._ema_alpha: float = float(cfg.ema_alpha)
        self._warmup_steps: int = _warmup_steps(cfg.warmup_time_s, env.step_dt)
        self._hold_reset_pose_in_warmup: bool = bool(cfg.hold_reset_pose_in_warmup)

        soft_limits: torch.Tensor = (
            self._entity.data.soft_joint_pos_limits[:, self._target_ids]
        )
        self._lower_limits: torch.Tensor = soft_limits[..., 0]
        self._upper_limits: torch.Tensor = soft_limits[..., 1]
        self._joint_scale: torch.Tensor | float = (
            0.5 * (self._upper_limits - self._lower_limits) * self._action_scale
            if cfg.use_joint_range_scale
            else self._action_scale
        )

        self._warmup_hold_pos: torch.Tensor = self._default_joint_pos.clone()
        self._prev_target: torch.Tensor = self._default_joint_pos.clone()
        self._processed_actions.copy_(self._default_joint_pos)

        # Substep-granular control latency ring buffer (5 ms physics substep resolution).
        self._max_delay_substeps: int = max(0, int(cfg.max_delay_substeps))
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
            self._default_joint_pos.unsqueeze(1)
            .expand(self.num_envs, self._delay_cap, self.action_dim)
            .clone()
        )

    def set_delay_range(
        self, min_substeps: int, max_substeps: int, resample: bool = True
    ) -> None:
        """Update active substep delay bounds (called by ADR or stress evaluation)."""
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

    def _effective_warmup_steps(self) -> int:
        """Return active warmup step count; drops from warmup_steps (L=0) to 1 by L>=0.20."""
        if not self._hold_reset_pose_in_warmup or self._warmup_steps <= 1:
            return self._warmup_steps
        lvl: float = max(0.0, min(1.0, float(getattr(self._env, "_init_rand_level", 0.0))))
        if lvl <= 0.0:
            return self._warmup_steps
        frac: float = max(0.0, 1.0 - 5.0 * lvl)
        return max(1, int(round(float(self._warmup_steps) * frac)))

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        if self._hold_reset_pose_in_warmup:
            at_start: torch.Tensor = (self._env.episode_length_buf == 0).unsqueeze(-1)
            if bool(at_start.any()):
                cur_q: torch.Tensor = torch.clamp(
                    self._entity.data.joint_pos[:, self._target_ids],
                    self._lower_limits,
                    self._upper_limits,
                )
                self._warmup_hold_pos = torch.where(at_start, cur_q, self._warmup_hold_pos)
                self._prev_target = torch.where(at_start, cur_q, self._prev_target)

        clamped: torch.Tensor = torch.clamp(actions, -1.0, 1.0)

        raw_target: torch.Tensor = (
            self._default_joint_pos + clamped * self._joint_scale
        )
        raw_target = torch.clamp(raw_target, self._lower_limits, self._upper_limits)

        smoothed: torch.Tensor = (
            self._ema_alpha * raw_target
            + (1.0 - self._ema_alpha) * self._prev_target
        )

        eff_wu: int = self._effective_warmup_steps()
        in_warmup: torch.Tensor = (
            self._env.episode_length_buf < eff_wu
        ).unsqueeze(-1)
        hold_pose: torch.Tensor = (
            self._warmup_hold_pos
            if self._hold_reset_pose_in_warmup
            else self._default_joint_pos
        )
        self._processed_actions = torch.where(in_warmup, hold_pose, smoothed)
        self._prev_target = self._processed_actions.clone()

    def apply_actions(self) -> None:
        if self._max_delay_substeps <= 0:
            super().apply_actions()
            return
        self._delay_head = (self._delay_head + 1) % self._delay_cap
        self._delay_buf[:, self._delay_head, :] = self._processed_actions
        read_idx: torch.Tensor = (
            self._delay_head - self._delay_substeps
        ) % self._delay_cap
        delayed_target: torch.Tensor = self._delay_buf[self._env_arange, read_idx, :]
        eff_wu: int = self._effective_warmup_steps()
        in_warmup: torch.Tensor = (
            self._env.episode_length_buf < eff_wu
        ).unsqueeze(-1)
        hold_pose: torch.Tensor = (
            self._warmup_hold_pos
            if self._hold_reset_pose_in_warmup
            else self._default_joint_pos
        )
        cmd_target: torch.Tensor = torch.where(in_warmup, hold_pose, delayed_target)
        encoder_bias: torch.Tensor = self._entity.data.encoder_bias[:, self._target_ids]
        self._entity.set_joint_position_target(
            cmd_target - encoder_bias, joint_ids=self._target_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        idx: torch.Tensor | slice = slice(None) if env_ids is None else env_ids
        self._warmup_hold_pos[idx] = self._default_joint_pos[idx]
        self._prev_target[idx] = self._default_joint_pos[idx]
        self._processed_actions[idx] = self._default_joint_pos[idx]
        self._delay_buf[idx] = self._default_joint_pos[idx].unsqueeze(1)
        self._sample_delays(idx)
