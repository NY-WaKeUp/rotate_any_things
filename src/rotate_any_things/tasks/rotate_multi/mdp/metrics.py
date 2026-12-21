"""训练期诊断指标（mjlab ``MetricsManager`` 的项）。

这些量不是奖励，也不参与策略优化；它们回答“现在到底在发生什么”：

- 各项奖励/惩罚由奖励管理器自己上报（``Episode_Reward/*``），这里不重复；
- 阶段：当前 period 内的 phase 索引、当前 phase 的转角进度、本 episode 完成的阶段数；
- 完成阶段数（移动窗口）：最近 ``window_steps`` 个控制步内完成的阶段数，逐 env 计算，
  不随 episode 边界归零（窗口内跨 episode 也照常计数），是学习速度的直接读数；
- 掉落原因：工作区盒的逐条件判定（沿自旋轴低于/高于界、pair 轴越界、两球间距、
  两球沿自旋轴错开），
  以及 timeout / NaN 终止标志。

``MetricsManager`` 在没有环境 reset 的步不产生输出，rl_games 的 ``IsaacAlgoObserver``
只在有 ``infos["episode"]`` 时记录；wrapper 负责把最近一次的值缓存并每步带上，见
``rl/rl_games_wrapper.py``。

指标用 ``reduce`` 决定如何把逐 step 值折成 episode 值（见 ``MetricsTermCfg``）：

- ``reduce="last"``：该 episode 最后一步的值。对 0/1 标志，它在 reset 批次上取平均就是
  “以这个原因结束的 episode 占比”（这正是掉落原因的读法）。
- ``reduce="mean"``：整个 episode 的逐 step 均值（阶段进度、窗口完成数）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rotate_any_things.tasks.rotate_multi.mdp.cycle_compensation import (
    cycle_reward_state,
)
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    evaluate_task_box,
    lf_behind_depth,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ---------------------------------------------------------------- 周期阶段


def _cycle(env: ManagerBasedRlEnv):
    """``CycleSwapHoldReward`` 实例：所有阶段记账的唯一所有者。"""
    return env.reward_manager.get_term_cfg("swap_cycle").func


def phase_index(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前 period 内的 phase 索引（2 阶段周期下为 0/1），[B]。"""
    return cycle_reward_state(env).phase_idx.to(torch.float32)


def phase_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前 phase 相对 ``v_ref`` 转过的角度（``abs``，[0, pi]），[B]。"""
    return _cycle(env).phase_progress.abs()


def phases_completed(env: ManagerBasedRlEnv) -> torch.Tensor:
    """本 episode 累计完成的阶段数，[B]（``reduce="last"`` 即每 episode 的总数）。"""
    return _cycle(env).phase_total.to(torch.float32)


class PhasesCompletedWindow:
    """最近 ``window_steps`` 个控制步内完成的阶段数，[B]。

    逐 env 环形缓冲；完成事件取自 ``CycleSwapHoldReward.phase_total`` 的增量（奖励项
    已经是唯一记账处，这里不重新判断 swap/hold）。episode 重置时该 env 的窗口清零，
    所以新 episode 的窗口从 0 开始爬升；窗口未满时报的是真实累计次数，
    ``reduce="mean"`` 对短 episode 不会偏小。
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.window_steps = int(cfg.params.get("window_steps", 100))
        if self.window_steps < 1:
            raise ValueError("window_steps must be >= 1")
        self._buf = torch.zeros(
            env.num_envs, self.window_steps, dtype=torch.float32, device=env.device
        )
        self._ptr = 0
        # 上一 step 的累计完成数；增量被 clamp 到 [0, 1]。reset 后 phase_total 回到 0，
        # 负增量会被 clamp 掉，所以这里不需要额外的 reset 逻辑（窗口本身仍要清零）。
        self._prev_total = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self._buf.zero_()
            self._prev_total.zero_()
            self._ptr = 0
        else:
            self._buf[env_ids] = 0.0
            self._prev_total[env_ids] = 0

    def __call__(
        self, env: ManagerBasedRlEnv, window_steps: int | None = None
    ) -> torch.Tensor:
        # 管理器把 params 原样传给 __call__；窗口宽度在 __init__ 里已经从同一份 cfg 取过，
        # 这里不需要第二次。
        del window_steps
        total = _cycle(env).phase_total
        completed = torch.clamp(total - self._prev_total, 0, 1).to(torch.float32)
        self._prev_total = total.clone()
        self._buf[:, self._ptr] = completed
        self._ptr = (self._ptr + 1) % self.window_steps
        return self._buf.sum(dim=-1)


# ---------------------------------------------------------------- 掉落原因


def _report(env: ManagerBasedRlEnv):
    """本 step 的工作区盒判定（同一 step 内多个指标项共享一次计算）。

    盒子阈值从 ``objects_fell`` 终止项的参数里取，而不是在这里再抄一份默认值：
    终止与诊断必须描述同一个盒子。
    """
    cache = getattr(env, "_fall_box_report", None)
    step = int(env.common_step_counter)
    if cache is not None and cache[0] == step:
        return cache[1]

    params = env.termination_manager.get_term_cfg("objects_fell").params
    box = params.get("box", DEFAULTS)
    object_names = tuple(params.get("object_names", ("object_1", "object_2")))
    report = evaluate_task_box(env, object_names, box)
    env._fall_box_report = (step, report)
    return report


def fall_any(env: ManagerBasedRlEnv) -> torch.Tensor:
    """有物体在盒外（硬终止条件），[B]。"""
    return _report(env).any_out.to(torch.float32)


def fall_spin_low(env: ManagerBasedRlEnv) -> torch.Tensor:
    """有物体沿自旋轴低于下界，[B]。

    掌面朝上，球失去握持后沿重力方向掉，在 palm 系里就是朝掌心平面靠拢、
    ``spin_pos`` 变小 —— 所以这一项就是"掉落"。
    """
    return _report(env).spin_low.to(torch.float32)


def fall_spin_high(env: ManagerBasedRlEnv) -> torch.Tensor:
    """有物体沿自旋轴高于上界（被抬离手掌），[B]。"""
    return _report(env).spin_high.to(torch.float32)


def fall_x(env: ManagerBasedRlEnv) -> torch.Tensor:
    """有物体越出 pair 轴界（掌宽方向），[B]。"""
    return _report(env).x.to(torch.float32)


def fall_pair_dist(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球间距超过 ``max_pair_dist``（被撑开），[B]。"""
    return _report(env).pair_dist.to(torch.float32)


def fall_z_diff(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球沿自旋轴的错开超过 ``max_axial_separation``（叠球），[B]。"""
    return _report(env).z_diff.to(torch.float32)


def fall_y_low(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球中点朝**手根侧**（pair 轴负向）漂出 ``center_tolerance``，[B]。"""
    return _report(env).y_low.to(torch.float32)


def fall_y_high(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球中点朝**指尖侧**（pair 轴正向）漂出 ``center_tolerance``，[B]。"""
    return _report(env).y_high.to(torch.float32)


def center_drift(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球中点垂直于自旋轴的漂移距离（米），[B]。

    ``fall_y_low`` / ``fall_y_high`` / ``center_drift`` 是之前的三块盲区：
    ``fall_any`` 里约一半的终止来自它们，但 TB 上没有任何一条曲线，于是"球对沿掌心长轴
    整体滑走"这条失败模式完全不可见。
    """
    return _report(env).center_drift


def fall_center(env: ManagerBasedRlEnv) -> torch.Tensor:
    """中点漂出 ``center_tolerance``（``fall_any`` 里没有分项解释的那一部分），[B]。"""
    return _report(env).center_fall.to(torch.float32)


def center_drift_finger(env: ManagerBasedRlEnv) -> torch.Tensor:
    """中点沿**手指轴**（+z 指尖 / -z 手根）的有符号漂移，米，[B]。

    ``fall_y_low`` / ``fall_y_high`` 只投影到 pair 轴（掌宽），这一项补上另一半。
    """
    return _report(env).center_finger


def center_drift_finger_abs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """``center_drift_finger`` 的绝对值（只看漂多远，不看方向），米，[B]。"""
    return _report(env).center_finger.abs()


def center_drift_phase_max(env: ManagerBasedRlEnv) -> torch.Tensor:
    """本 phase 内球对中点漂移的峰值（米），[B]，纯诊断。

    第 6 道门限在此前改成读**完成瞬间**的 ``center_drift``，这里不再参与奖励。
    """
    return _cycle(env).center_drift_phase_max


def time_out_flag(env: ManagerBasedRlEnv) -> torch.Tensor:
    """本步由 600 步时限截断（不是掉落），[B]。"""
    return env.termination_manager.get_term("time_out").to(torch.float32)


def nan_flag(env: ManagerBasedRlEnv) -> torch.Tensor:
    """本步由物理状态 NaN/Inf 终止，[B]。"""
    return env.termination_manager.get_term("nan_term").to(torch.float32)

def gate_curriculum_level(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前窄门课程等级（0 = 最宽门，curriculum_stages-1 = 最终严格门限）。"""
    c = _cycle(env)
    return torch.full(
        (env.num_envs,),
        float(getattr(c, "curriculum_level", 0)),
        dtype=torch.float32,
        device=env.device,
    )


# ---------------------------------------------------------------- 旋转轴


def axis_tilt(env: ManagerBasedRlEnv) -> torch.Tensor:
    """pair 向量偏离旋转平面的程度 ``|v·A|/‖v‖``（= sin 倾斜角），[B]。

    ``A`` 是手掌系里的掌面法线（``workspace_box.SPIN_AXIS``），所以这个量就是"两球
    有没有一个被抬离掌面、叠起来滚过去"。
    """
    return _cycle(env).axis_tilt


def axis_tilt_phase_max(env: ManagerBasedRlEnv) -> torch.Tensor:
    """本 phase 内 ``axis_tilt`` 的最大值，[B]（完成门限读的就是它）。"""
    return _cycle(env).axis_tilt_phase_max


def palm_axis_drift(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前掌面法线与 reset 时法线的夹角（弧度），[B]。"""
    return _cycle(env).palm_drift


def ball_behind_lf(env: ManagerBasedRlEnv) -> torch.Tensor:
    """两球挤到小指近端指节背面的穿透深度（米，0 = 没跑到后面），[B]。"""
    return lf_behind_depth(env, ("object_1", "object_2"))


def adr_level(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前自适应课程域随机化（ADR）强度，0.0 = 标称物理，1.0 = 满量 wuji-mjlab DR，[B]。"""
    level_val: float = float(getattr(env, "_baoding_adr_level", 0.0))
    return torch.full(
        (env.num_envs,),
        level_val,
        dtype=torch.float32,
        device=env.device,
    )


def init_rand_level(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前渐进式初始化随机化课程强度，0.0 = 规范初态，1.0 = 满量 SO(3)+全手姿态噪声，[B]。"""
    level_val: float = float(getattr(env, "_init_rand_level", 0.0))
    return torch.full(
        (env.num_envs,),
        level_val,
        dtype=torch.float32,
        device=env.device,
    )
