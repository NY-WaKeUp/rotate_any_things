"""本任务奖励函数。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import (
    axis_of,
    pair_vector,
    quat_apply_wxyz,
)

from rotate_any_things.tasks.rotate_multi.mdp.cycle_compensation import (
    cycle_reward_state,
)

from rotate_any_things.tasks.rotate_multi.mdp.utils import object_positions, to_env_frame
from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    SPIN_AXIS,
    BoxReport,
    WorkspaceBox,
    evaluate_task_box,
    lf_behind_depth,
    palm_frame_positions,
    task_frame_state,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _get_objects_pos(
    env: ManagerBasedRlEnv, object_names: tuple[str, ...]
) -> torch.Tensor:
    """环境局部系中的物体位置（原因见 mdp/utils.py）。"""
    return object_positions(env, object_names)


def _palm_body_index(env: ManagerBasedRlEnv) -> int | None:
    """``robot0:palm`` 的 body 索引；没有机器人（合成测试）时返回 None。"""
    try:
        robot = env.scene["robot"]
    except (KeyError, TypeError):
        return None
    ids, _ = robot.find_bodies(".*palm")
    return int(ids[0]) if len(ids) == 1 else None


def _reject_axis(vec: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """把 ``vec`` 投影到垂直于 ``axis`` 的平面并归一化。

    算"绕轴转过的角度"专用：投影掉轴向分量后，倾斜（把球对立起来）不再改变角度读数，
    角度只反映平面内的旋转。
    """
    flat: torch.Tensor = vec - (vec * axis).sum(dim=-1, keepdim=True) * axis
    return flat / torch.linalg.norm(flat, dim=-1, keepdim=True).clamp(min=1e-9)


def _tolerance_lerp(start: float, final: float, frac: float) -> float:
    """课程门限：从 ``start`` 线性收到 ``final``；``final <= 0`` 表示该项不设门限。"""
    if final <= 0.0:
        return float("inf")
    hi: float = max(start, final)
    return hi + frac * (final - hi)


def _palm_normal(env: ManagerBasedRlEnv, idx: int) -> torch.Tensor:
    """当前手掌外法线，[B, 3]（palm body 的 local -y 在环境系中的方向）。

    MJCF 里手掌在 y 方向最薄，palm body 的 **-y** 是朝外（朝球）的法线；实测 reset
    时它指向环境 +z（叠加 15° 下俯和腕关节）。它随腕关节每一步变化，所以逐 step 读取。
    """
    q = env.scene["robot"].data.body_link_quat_w[:, idx]  # [B, 4] wxyz
    local = torch.zeros(q.shape[0], 3, device=q.device, dtype=q.dtype)
    local[:, 1] = -1.0
    return quat_apply_wxyz(q, local)


class SpinAngleReward:
    """两球任务进度：到本阶段目标角距离的**减少量**（有符号角度进度增量）。

    ``phase_progress`` 由 ``CycleSwapHoldReward`` 每步发布（当前 phase 相对 ``v_ref`` 的
    有符号夹角，[-pi, pi]）。到目标（``|progress| = pi``）的角距离是 ``pi - |progress|``，
    所以本步支付 ``|progress_curr| - |progress_prev|``：靠近目标为正、**退回去为负**。

    这里刻意**不**把大的负增量清零。旧实现 ``torch.where(d < -pi/2, 0, d)`` 让"从接近
    pi 退回 0"变成免费，于是策略可以反复从 0 甩到 pi（每次 +3.1）再免费退回；实测
    ep_2200 的策略 200 步内净转 2.88 rad 却刷到 16.3 的 spin_angle、phase 完成数为 0。

    唯一需要忽略的跳变是阶段完成时的 ``v_ref`` 重设（``|progress|`` 从 ~pi 掉到 ~0）。
    它用 ``phase_num`` 的增量识别，并在完成步把基线**重置为 0**（新阶段从 0 起算），
    而不是把这一步的负增量当作"退步"再付一次负分。
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        del cfg
        self.num_envs = env.num_envs
        self.device = env.device
        self.prev_progress = torch.zeros(env.num_envs, device=env.device)
        self.prev_phase_num = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        # 本阶段已达过的最大 **directed_progress**：奖励只付"新峰值"，退步付 0
        # （用户要求），且同一段角度不可重刷。
        self.peak_progress = torch.zeros(env.num_envs, device=env.device)
        self.pending_continuation: torch.Tensor = torch.zeros(
            env.num_envs, device=env.device
        )
        self._cycle = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self.prev_progress.zero_()
            self.prev_phase_num.zero_()
            self.peak_progress.zero_()
            self.pending_continuation.zero_()
        elif len(env_ids) > 0:
            self.prev_progress[env_ids] = 0.0
            self.prev_phase_num[env_ids] = 0
            self.peak_progress[env_ids] = 0.0
            self.pending_continuation[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        object_names: tuple[str, ...] = ("object_1", "object_2"),
        spin_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        phase0_reward_per_rad: float = 0.0,
        continuation_reward_per_rad: float = 0.0,
        continue_all_phases: bool = False,
    ) -> torch.Tensor:
        del spin_axis
        assert len(object_names) >= 2, "spin_angle requires a pair (>=2 objects)"
        if self._cycle is None:
            self._cycle = env.reward_manager.get_term_cfg("swap_cycle").func
        # 用**有符号**的 phase_progress，而不是它的绝对值。绝对值下正向摆 0.5、
        # 反向摆 0.5 都能让 |progress| 涨到 π，于是策略可以来回摆动凑满一个 phase
        # （实测 ep_1500：每 400 步 99 次方向反转，path/phases*pi = 5.3）。
        # 同样累计有符号的 spin_angle（directed cumulative spin angle）。
        progress = self._cycle.directed_progress
        # 两个基线重置点，都必须在同一处处理，否则会把"清零后的第一段增量"重复付钱：
        #   1) episode reset：``swap_cycle.reset`` 把 ``v_ref`` 置为 NaN，本步的
        #      ``phase_progress`` 因参考向量就是当前向量而归零；
        #   2) phase 完成：``phase_num`` 增加，``v_ref`` 重设到完成姿态。
        # 之前只处理了 (2)，于是每次 terminate 后的第一段旋转都被当成新进度
        # （实测零动作 rollout：0 个 phase 却付了 21.6 分）。
        flag = self._cycle.state.reset_flag
        reset = (
            flag
            if flag is not None
            else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        )
        completed = self._cycle.phase_num > self.prev_phase_num
        rebase = reset | completed
        # --- 进度奖励：只奖励新峰值，退步不扣分（用户要求）----------------------
        # 语义：``reward = max(0, progress - 本阶段已达的最大 progress)``。
        # 退步时 progress 低于峰值 → 增量非正 → 付 0；再转回来只会补到峰值为止，
        # 所以同一段角度不会重复付钱。
        #
        # 为什么不用 ``clamp(progress - prev, min=0)``：那样退回是免费的，
        # 反复"推进-退回"每次都能再拿一次，实测 200 步净转 2.88 rad 却刷到 16.3 分。
        # 峰值法把"已付过的角度"永久记账，等价于退步只给 0、且不可重刷。
        #
        # 峰值必须按**朝已锁方向**衡量（phase_progress 已乘 spin_sign 得到
        # directed_progress），否则反方向的进度也会被当成新峰值。
        terminated = env.reset_terminated | env.reset_time_outs
        # 终止步不支付：终止管理器在 ``swap_cycle`` 之前求值，那一步的 progress 与
        # 峰值来自不同时刻。
        # 方向固定为绕 spin 轴逆时针（directed_progress == phase_progress > 0）。
        # 只对超过本阶段峰值的正进度付费；顺时针（progress < 0）或退步付 0，且不推进峰值。
        new_peak: torch.Tensor = torch.clamp(progress - self.peak_progress, min=0.0)
        valid_peak: torch.Tensor = torch.where(
            terminated, torch.zeros_like(new_peak), new_peak
        )
        d: torch.Tensor = valid_peak
        self.peak_progress = torch.where(
            terminated,
            self.peak_progress,
            torch.maximum(self.peak_progress, progress),
        )
        self.prev_progress = torch.where(
            rebase, torch.zeros_like(progress), progress.clone()
        )
        self.prev_phase_num = self._cycle.phase_num.clone()
        if phase0_reward_per_rad > 0.0 or continuation_reward_per_rad > 0.0:
            corridor_w: torch.Tensor = getattr(
                self._cycle, "corridor_weight", torch.ones_like(valid_peak)
            )
            if phase0_reward_per_rad > 0.0:
                # 一阶段走廊门控冷启动：压过 half_grip 下原地抱球的 tactile 盆地，
                # 同时乘 corridor_weight 堵死"翻手腕/漂出掌心偷角度"的退化路径。
                first_phase: torch.Tensor = (
                    (self._cycle.phase_num == 0)
                    if continue_all_phases
                    else (self._cycle.phase_idx == 0)
                )
                d = d + torch.where(
                    first_phase,
                    valid_peak * phase0_reward_per_rad * corridor_w,
                    torch.zeros_like(d),
                )
            if continuation_reward_per_rad > 0.0:
                # 续转激励：默认只在 phase_idx == 1 生效；开启 continue_all_phases 后
                # 对所有 phase_num >= 1 持续生效，避免转满一圈（phase_num == 2）后掉回 phase0 档位。
                cont_phase: torch.Tensor = (
                    (self._cycle.phase_num >= 1)
                    if continue_all_phases
                    else (self._cycle.phase_idx == 1)
                )
                d = d + torch.where(
                    cont_phase,
                    valid_peak * continuation_reward_per_rad * corridor_w,
                    torch.zeros_like(d),
                )
        # reset / phase 完成都会重设 v_ref，新阶段从 0 起算峰值。
        self.peak_progress = torch.where(
            rebase, torch.zeros_like(self.peak_progress), self.peak_progress
        )
        return d


class PhaseStallPenalty:
    """停转惩罚：连续超过 ``grace_time_s`` 没有推进 ``directed_progress`` 时按步扣分。

    用于阻止策略在完成 1~2 个 half-turn 后把物体卡在掌心原地摆烂到 episode 超时。
    以下情况不累加停转计数：
    - 正在 gate 内 hold（``hold_count > 0``）；
    - 本步完成了 phase 或发生了 episode reset；
    - ``directed_progress`` 比本阶段历史最优多推进了至少 ``min_progress_rad``。
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        del cfg
        self.num_envs: int = env.num_envs
        self.device = env.device
        self.best_progress: torch.Tensor = torch.zeros(
            env.num_envs, device=env.device
        )
        self.prev_phase_num: torch.Tensor = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self.stall_steps: torch.Tensor = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self._cycle = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self.best_progress.zero_()
            self.prev_phase_num.zero_()
            self.stall_steps.zero_()
        elif len(env_ids) > 0:
            self.best_progress[env_ids] = 0.0
            self.prev_phase_num[env_ids] = 0
            self.stall_steps[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        grace_time_s: float = 2.0,
        min_progress_rad: float = 0.05,
        min_phase_num: int = 0,
    ) -> torch.Tensor:
        if self._cycle is None:
            self._cycle = env.reward_manager.get_term_cfg("swap_cycle").func
        progress: torch.Tensor = self._cycle.directed_progress
        flag = self._cycle.state.reset_flag
        reset: torch.Tensor = (
            flag
            if flag is not None
            else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        )
        completed: torch.Tensor = self._cycle.phase_num > self.prev_phase_num
        rebase: torch.Tensor = reset | completed
        terminated: torch.Tensor = env.reset_terminated | env.reset_time_outs

        advanced: torch.Tensor = (~rebase) & (
            progress > (self.best_progress + min_progress_rad)
        )
        holding: torch.Tensor = self._cycle.hold_count > 0
        zeros_i: torch.Tensor = torch.zeros_like(self.stall_steps)
        zeros_f: torch.Tensor = torch.zeros_like(progress)

        self.best_progress = torch.where(
            rebase,
            zeros_f,
            torch.where(advanced, progress, self.best_progress),
        )
        next_stall: torch.Tensor = torch.where(
            holding, self.stall_steps, self.stall_steps + 1
        )
        self.stall_steps = torch.where(
            rebase | advanced | terminated, zeros_i, next_stall
        )
        self.prev_phase_num = self._cycle.phase_num.clone()

        step_dt: float = float(getattr(env, "step_dt", 0.05))
        grace_steps: int = max(1, int(round(grace_time_s / step_dt)))
        active: torch.Tensor = (
            (self.stall_steps > grace_steps)
            & (self._cycle.phase_num >= min_phase_num)
            & (~terminated)
        )
        return active.float()


class CenterPosErrorPenalty:
    """``‖center_xy - init_center_xy‖`` 惩罚项（用负权重 pos_error_coef=-0.1）。

    与既有 ``pos_errorxy`` 口径一致：shaping 项惩罚掌心平面内的漂移。它是纯软惩罚，
    与 ``CycleSwapHoldReward`` 的硬门限（目标向量距离）互相独立。
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        del cfg
        self.num_envs = env.num_envs
        self.device = env.device
        self.init_center: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self.init_center = None
        elif len(env_ids) > 0 and self.init_center is not None:
            self.init_center[env_ids] = float("nan")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        object_names: tuple[str, ...] = ("object_1", "object_2"),
    ) -> torch.Tensor:
        curr_center = _get_objects_pos(env, object_names).mean(dim=1)  # [B, 3]
        if self.init_center is None:
            self.init_center = curr_center.clone()
        invalid = ~torch.isfinite(self.init_center[:, 0])
        if invalid.any():
            self.init_center = torch.where(
                invalid.unsqueeze(-1), curr_center, self.init_center
            )
        return torch.linalg.norm(curr_center[:, :2] - self.init_center[:, :2], dim=-1)


def fall_penalty_reward(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
    box: WorkspaceBox = DEFAULTS,
    post_phase_multiplier: float = 1.0,
) -> torch.Tensor:
    """越界掉落惩罚（0/1 指示）。

    当 ``post_phase_multiplier > 1.0`` 时，已完成至少 1 个 phase（``phase_num >= 1``）的
    环境掉落倍率放大，消除“拿完 Phase 1 立刻甩飞自杀以规避后续 stall 惩罚”的退化解，
    同时保持 Phase 0 冷启动探索期无惧（1×）。

    判界与终止项共用 ``evaluate_task_box``（palm 系 + task frame）。
    """
    report: BoxReport = evaluate_task_box(env, object_names, box)
    base: torch.Tensor = report.fell
    if float(post_phase_multiplier) > 1.0 and hasattr(env, "reward_manager"):
        try:
            cycle_term: object = env.reward_manager.get_term_cfg("swap_cycle").func
            phase_num: torch.Tensor | None = getattr(cycle_term, "phase_num", None)
            if phase_num is not None:
                mult: torch.Tensor = torch.where(
                    phase_num >= 1,
                    torch.full_like(base, float(post_phase_multiplier)),
                    torch.ones_like(base),
                )
                return base * mult
        except (KeyError, AttributeError):
            pass
    return base


def _box_report(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
) -> BoxReport:
    """本 step 的工作区盒判定，与终止/指标共用同一次计算（见 ``metrics._report``）。

    延迟 import：这里只需要"中点漂移到哪了"这一个量，放在模块级会形成环。
    合成测试环境无 ``termination_manager`` 时直接调用 ``evaluate_task_box``。
    """
    term_mgr: object | None = getattr(env, "termination_manager", None)
    if term_mgr is not None and hasattr(env, "common_step_counter"):
        from rotate_any_things.tasks.rotate_multi.mdp.metrics import _report

        return _report(env)
    return evaluate_task_box(env, object_names, DEFAULTS)


class CycleSwapHoldReward:
    """周期性的「交换后保持」任务：两球必须一圈圈持续转，一个阶段接一个阶段。

    每个 **phase（阶段）** = 两物体中心向量相对本阶段起点转过 pi（即两球交换位置），然后
    保持该姿态 `hold_duration_frames` 个控制步。完成后立即把参考向量重置为当前向量，所以
    唯一继续得分的方式就是继续转。交换判据是**角度**：
    ``abs(phase_progress) >= pi - swap_angle_tolerance``（弧度，默认 0.1 rad ≈ 5.7°），
    其中 ``phase_progress`` 是两球向量**在手掌系里**相对阶段参考的夹角，绕的轴固定为手掌
    系常量 ``SPIN_AXIS``（掌面法线）。腕关节因此不贡献任何进度：手翻过去、球跟着走，
    进度仍是 0（之前用的是逐 step 变化的掌面法线 + 环境系 pair 向量，滚腕能刷分）。

    旋转轴是硬约束：本 phase 内 ``axis_tilt = |v·A|/‖v‖`` 的最大值必须 <=
    ``axis_tilt_tolerance``（``0`` 表示不设门限），否则这一 phase 不算完成——把球对
    立起来、叠着滚过 π 不再能换到奖金。``palm_drift``（掌面法线相对 reset 的夹角，弧度）
    可以另设门限，保证世界系里那根轴也是同一根。

    只有当前两球向量贴近目标向量时才计交换：``‖v_curr - v_target‖ < target_distance_tolerance``
    （米，``v_target = -v_ref``，即目标向量距离判据）。这条同时约束
    "转够角度"和"两球仍握在一起、间距没被拉长"——球被撑开或整对滑走都会让弦长超出容差。
    本任务里 ``mid_preserve`` 的容差 ``0.005`` 配 ``penalty_scale=0.0``，即只记录不判定；
    这里不引入软惩罚，硬门限只有目标向量距离。

    每个 **period（周期）** = `phases_per_period` 个阶段，即两球整整转 2*pi（2 个阶段）。

    保持奖励是**增量且可撤销**的：hold 计数每加一帧，就按与里程碑相同的
    `gamma ** -(t - d1)` 参考（阶段 1 内为 1）支付
    `hold_progress_weight / (hold_duration_frames - 1)`；但如果在达到目标计数前离开紧带，
    整串已付奖励会被**收回**（负奖励）。达到目标时支付阶段奖金，而不是再付一个进度 tick。

    阶段奖金是**里程碑等现值**的：在第 ``S_k`` 步（从 episode 起点计）完成时
    支付 ``phase_bonus * gamma ** -(S_k - d1)``，其中 ``d1`` 是实测的阶段 1 时长。于是每次
    完成在 ``t=0`` 的现值都是 ``phase_bonus * gamma ** d1``：慢的阶段不会更不值钱，速度压力
    只来自在 episode 内塞进更多次完成。等时长的阶段会退化回旧的
    ``rate * duration * gamma ** -elapsed`` 形式。``scale`` 被 ``max_phase_scale`` 封顶；
    ``max_phase_scale <= 0`` 时按 episode 视界派生上限
    （``gamma ** -max_episode_length``），从而限制 critic 需要预测的最大范围。
    发布的因子由 critic 观测（``cycle_compensation_obs``）读取。
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        anchor_frac_cfg: float = (
            float((getattr(cfg, "params", None) or {}).get("curriculum_anchor_frac", 0.0))
            if cfg is not None
            else 0.0
        )
        self._curriculum_anchor_period: int = (
            max(2, int(round(1.0 / min(0.99, anchor_frac_cfg))))
            if anchor_frac_cfg > 0.0
            else 0
        )
        self.num_envs = env.num_envs
        self.device = env.device
        self.v_ref: torch.Tensor | None = None  # [B, 3] 阶段参考向量
        # 相对本阶段起点的有符号夹角，[-pi, pi]（手掌法线上的投影）。环形 shaping 读取它。
        self.phase_progress = torch.zeros(env.num_envs, device=env.device)
        # ‖v_curr - v_target‖（米）：本阶段的目标向量距离，硬门限与诊断都用它。
        self.target_distance = torch.zeros(env.num_envs, device=env.device)
        # 旋转方向固定为绕 spin 轴逆时针（phase_progress > 0）；spin 奖励付它的增量。
        self.directed_progress = torch.zeros(env.num_envs, device=env.device)
        self._palm_idx = _palm_body_index(env)
        # 旋转轴口径：轴固定为手掌系常量 SPIN_AXIS，所以只要 pair 向量在
        # 手掌系里，轴就不会逐 step 漂移；腕关节的贡献严格为 0。
        self.axis_tilt = torch.zeros(env.num_envs, device=env.device)
        self.axis_tilt_phase_max = torch.zeros(env.num_envs, device=env.device)
        self.palm_drift = torch.zeros(env.num_envs, device=env.device)
        self.n_ref: torch.Tensor | None = None  # [B, 3] reset 时的掌面法线（环境系）
        self.current_tilt_tolerance: float = float("inf")
        self.current_palm_tolerance: float = float("inf")
        # 小指背面逃逸：穿透深度（米）与本 phase 内的最大值。
        self.lf_behind = torch.zeros(env.num_envs, device=env.device)
        self.lf_behind_phase_max = torch.zeros(env.num_envs, device=env.device)
        # 中点整体漂出掌心：与终止项 ``center_fall`` 同一个量，本 phase 内取峰值。
        self.center_drift = torch.zeros(env.num_envs, device=env.device)
        self.center_drift_phase_max = torch.zeros(env.num_envs, device=env.device)
        self.current_center_tolerance: float = float("inf")
        self.current_lf_tolerance: float = float("inf")
        # hold 连续计数
        self.hold_count = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self.pending = torch.zeros(
            env.num_envs, device=env.device
        )  # 已发出但可撤销的支付
        self.step_cnt = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.t_prev = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.dur1 = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        # phase / period 记账
        self.phase_idx = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.period_idx = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self.phase_num = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.phase_total = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self.period_total = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        # 折扣补偿（scale 与 critic 观测共享；）
        self.state = cycle_reward_state(env)
        self.last_bonus = torch.zeros(env.num_envs, device=env.device)
        # 窄门自适应课程状态：从较宽门起步，攻克当前门后逐级缩窄到最终目标门限
        self.curriculum_level: int = 0
        self.stage_steps: int = 0
        self.ema_phases: float = 0.0
        self.stage_completions: torch.Tensor = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self.stage_ready_hits: int = 0
        self.stage_total_hits: int = 0
        self.anchor_ema_phases: float = 0.0
        self.anchor_stage_ready_hits: int = 0
        self.anchor_stage_total_hits: int = 0
        self._env: ManagerBasedRlEnv = env
        self.current_angle_tolerance: float = 0.05
        self.current_distance_tolerance: float = 0.01
        self.corridor_weight: torch.Tensor = torch.ones(
            env.num_envs, device=env.device
        )
        # 181° 支割线防护：本 phase 是否已逆时针越过 +pi/2，用于区分"逆时针略过 +pi"和"顺时针反走"。
        self.reached_half: torch.Tensor = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        idx = slice(None) if env_ids is None or isinstance(env_ids, slice) else env_ids
        if env_ids is None or isinstance(env_ids, slice):
            self.v_ref = None
            self.n_ref = None
        else:
            if self.v_ref is not None:
                self.v_ref[env_ids] = float("nan")
            if self.n_ref is not None:
                self.n_ref[env_ids] = float("nan")
            if len(env_ids) == 0:
                return
        self.hold_count[idx] = 0
        self.pending[idx] = 0.0
        self.phase_progress[idx] = 0.0
        self.directed_progress[idx] = 0.0
        self.target_distance[idx] = 0.0
        self.axis_tilt[idx] = 0.0
        self.axis_tilt_phase_max[idx] = 0.0
        self.palm_drift[idx] = 0.0
        self.lf_behind[idx] = 0.0
        self.lf_behind_phase_max[idx] = 0.0
        self.center_drift[idx] = 0.0
        self.center_drift_phase_max[idx] = 0.0
        self.corridor_weight[idx] = 1.0
        self.reached_half[idx] = False
        tf_state: object | None = getattr(self._env, "_task_frame_state", None)
        if tf_state is not None:
            task_frame_state(self._env).armed[idx] = True
        if (
            not isinstance(idx, slice)
            and len(idx) > 0
            and int(self.step_cnt[idx].max().item()) > 0
        ):
            batch_phases: float = float(self.phase_num[idx].float().mean().item())
            alpha: float = min(0.25, float(len(idx)) / 512.0)
            self.ema_phases = (
                batch_phases
                if self.ema_phases <= 0.0
                else (1.0 - alpha) * self.ema_phases + alpha * batch_phases
            )
            if self._curriculum_anchor_period > 0:
                anchor_sel: torch.Tensor = (
                    idx.to(torch.long) % self._curriculum_anchor_period
                ) == 0
                if bool(anchor_sel.any()):
                    anchor_idx: torch.Tensor = idx[anchor_sel]
                    anchor_batch: float = float(
                        self.phase_num[anchor_idx].float().mean().item()
                    )
                    anchor_alpha: float = min(0.25, float(len(anchor_idx)) / 128.0)
                    self.anchor_ema_phases = (
                        anchor_batch
                        if self.anchor_ema_phases <= 0.0
                        else (1.0 - anchor_alpha) * self.anchor_ema_phases
                        + anchor_alpha * anchor_batch
                    )
        self.step_cnt[idx] = 0
        self.t_prev[idx] = 0
        self.dur1[idx] = 0
        self.phase_idx[idx] = 0
        self.period_idx[idx] = 0
        self.phase_num[idx] = 0
        self.stage_completions[idx] = 0
        self.phase_total[idx] = 0
        self.period_total[idx] = 0
        self.state.scale[idx] = 1.0
        self.state.phase_idx[idx] = 0
        self.last_bonus[idx] = 0.0
        # Publish the reset for the shaping terms; ``__call__`` clears it at the end of the
        # step, so it survives exactly the one step that needs it.
        if self.state.reset_flag is not None:
            self.state.reset_flag[idx] = True

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        object_names: tuple[str, ...] = ("object_1", "object_2"),
        swap_angle_tolerance: float = 0.05,  # rad, final target tolerance
        spin_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),  # fallback only
        target_distance_tolerance: float = 0.01,  # m, final target ‖v_curr - v_target‖
        axis_tilt_tolerance: float = 0.0,  # 本 phase 内 max |v·A|/‖v‖ 的上限；0 = 不设门限
        init_axis_tilt_tolerance: float = 0.0,
        palm_drift_tolerance: float = 0.0,  # 掌面法线相对 reset 的夹角上限（rad）；0 = 不设
        init_palm_drift_tolerance: float = 0.0,
        lf_behind_tolerance: float = 0.02,  # 本 phase 内小球挤到小指背面的上限（米）；0 = 关
        init_lf_behind_tolerance: float = 0.0,  # 0 = 无课程，整段用 lf_behind_tolerance
        center_drift_tolerance: float = 0.022,  # 完成瞬间中点漂出掌心的上限（米）；0 = 关
        init_center_drift_tolerance: float = 0.026,  # 起点 = 终止悬崖，等于是"先不管"
        hold_duration_frames: int = 5,
        phases_per_period: int = 2,
        phase_bonus: float = 250.0,
        period_bonus: float = 0.0,
        hold_progress_weight: float = 20.0,
        gamma: float = 0.99,
        max_phase_scale: float = 0.0,
        use_curriculum: bool = False,
        init_swap_angle_tolerance: float = 0.0,
        init_target_distance_tolerance: float = 0.0,
        curriculum_stages: int = 5,
        curriculum_advance_phases: float = 0.8,
        curriculum_min_steps: int = 200,
        curriculum_anchor_frac: float = 0.0,
        curriculum_min_init_rand_level: float = 0.0,
        corridor_center_tol: float | None = None,
    ) -> torch.Tensor:
        assert len(object_names) >= 2, "swap_cycle requires a pair (>=2 objects)"

        B = env.num_envs
        zeros_i = torch.zeros(B, dtype=torch.int32, device=env.device)
        zeros_f = torch.zeros(B, device=env.device)
        self.step_cnt += 1
        if max_phase_scale <= 0.0:
            # 默认上限 = 视界能取到的最大因子；实际指数是
            # S_k - d1 <= max_episode_length - 1，所以这是一个安全上界。
            max_phase_scale = gamma ** -float(env.max_episode_length)
        self.state.max_scale = float(max_phase_scale)

        # 手掌系测量：物体位置投影到**当前**手掌系（每步现读，见
        # ``workspace_box.palm_frame_positions``）。旧实现在环境系里取 pair 向量、轴取
        # 逐 step 变化的掌面法线，两条通道都掺腕关节：腕一滚，v 与 axis 一起转，atan2
        # 照样吐出一份"进度"，而球相对手掌根本没动——那不是轴漂了十几度，而是"滚腕刷分"
        # 的整条通道。在手掌系里，旋转轴恒为 ``SPIN_AXIS``。
        pos = palm_frame_positions(env, object_names)  # [B, O, 3]，手掌系
        v = pair_vector(pos)  # [B, 3]，手掌系
        n_now = (
            _palm_normal(env, self._palm_idx)
            if self._palm_idx is not None
            else axis_of(spin_axis, env.num_envs, env.device)
        )

        if self.v_ref is None:
            self.v_ref = v.clone()
        else:
            invalid = ~torch.isfinite(self.v_ref[:, 0])
            if invalid.any():
                self.v_ref = torch.where(invalid.unsqueeze(-1), v, self.v_ref)

        # 掌面法线相对 reset 的漂移（环境系，弧度）。手掌系量角度时腕关节贡献已为 0，
        # 这一项只用来 ① 报告"手到底翻了多少" ② 可选门限，让世界系里那根轴也是同一根。
        if self.n_ref is None:
            self.n_ref = n_now.clone()
        else:
            invalid_n = ~torch.isfinite(self.n_ref[:, 0])
            if invalid_n.any():
                self.n_ref = torch.where(invalid_n.unsqueeze(-1), n_now, self.n_ref)
        cross_n = torch.cross(self.n_ref, n_now, dim=-1)
        self.palm_drift = torch.atan2(
            torch.linalg.norm(cross_n, dim=-1),
            (n_now * self.n_ref).sum(dim=-1).clamp(-1.0, 1.0),
        )

        # 朝本阶段目标（v = -v_ref）的进度：在垂直于旋转轴的平面上取有符号夹角，
        # [-pi, pi]。在完成重置之前计算，所以完成步仍能看到 ~pi；下一步 v_ref 就是当前
        # 姿态 -> 0。轴是手掌系常量，逐 step 不变（这就是"轴不漂"的全部含义）。
        eff_axis: tuple[float, float, float] = (
            SPIN_AXIS if self._palm_idx is not None else spin_axis
        )
        axis: torch.Tensor = axis_of(eff_axis, B, env.device)
        v_dir = _reject_axis(
            v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-9), axis
        )
        ref_dir = _reject_axis(
            self.v_ref
            / torch.linalg.norm(self.v_ref, dim=-1, keepdim=True).clamp(min=1e-9),
            axis,
        )
        cross = torch.cross(ref_dir, v_dir, dim=-1)
        self.phase_progress = torch.atan2(
            (cross * axis).sum(-1), (v_dir * ref_dir).sum(-1)
        )
        # 倾斜：pair 向量离开旋转平面的程度（sin 倾斜角，0 = 完全落在掌面里）。
        self.axis_tilt = (v * axis).sum(-1).abs() / torch.linalg.norm(v, dim=-1).clamp(
            min=1e-9
        )
        self.axis_tilt_phase_max = torch.maximum(
            self.axis_tilt_phase_max, self.axis_tilt
        )
        # 小指背面逃逸：本 phase 内的最大穿透深度（0 = 没跑到后面）。
        self.lf_behind = lf_behind_depth(env, object_names)
        self.lf_behind_phase_max = torch.maximum(
            self.lf_behind_phase_max, self.lf_behind
        )
        # 球对中点整体滑出掌心：与终止项同一个量（掌面内、垂直于旋转轴），本 phase 取峰值。
        # 没有这一项时"整对滑向指尖/手根"既不挨罚也不挡完成。
        self.center_drift = _box_report(env, object_names).center_drift
        self.center_drift_phase_max = torch.maximum(
            self.center_drift_phase_max, self.center_drift
        )

        # 旋转方向提前固定为绕 spin 轴（手掌外法线）逆时针（phase_progress > 0）。
        #
        # 交换判据同时看两件事：
        #   1) 角度：逆时针累计进度必须达到 π - 容差（弧度），与两球间距和手掌朝向无关。
        #   2) 目标向量距离：‖v_curr - v_target‖ < target_distance_tolerance（米）。
        #      目标向量距离判据；它把"两球被撑开/整对滑走"也挡在外面，
        #      而不再单独对掌心中点设门限（本任务 mid_preserve 只记录、penalty_scale=0）。
        # --- 窄门课程（从宽门逐级缩窄到最终严格门限）-------------------------------------
        enable_curriculum: bool = (
            bool(use_curriculum)
            and curriculum_stages > 1
            and (
                init_swap_angle_tolerance > swap_angle_tolerance
                or init_target_distance_tolerance > target_distance_tolerance
                or init_axis_tilt_tolerance > axis_tilt_tolerance
                or init_palm_drift_tolerance > palm_drift_tolerance
                or init_center_drift_tolerance > center_drift_tolerance
                or (
                    init_lf_behind_tolerance > lf_behind_tolerance
                    and float(lf_behind_tolerance) > 0.0
                )
            )
        )
        anchor_frac: float = max(0.0, min(0.99, float(curriculum_anchor_frac)))
        anchor_period: int = (
            max(2, int(round(1.0 / anchor_frac))) if anchor_frac > 0.0 else 0
        )
        self._curriculum_anchor_period = anchor_period
        use_anchor_gate: bool = (
            anchor_period > 0 and float(getattr(env, "_init_rand_level", 0.0)) > 0.0
        )
        init_rand_ready: bool = (
            float(curriculum_min_init_rand_level) <= 0.0
            or float(getattr(env, "_init_rand_level", 0.0))
            >= float(curriculum_min_init_rand_level) - 1e-6
        )
        frac: float = 1.0
        if enable_curriculum:
            if init_rand_ready:
                self.stage_steps += 1
            else:
                self.stage_steps = 0
                self.stage_ready_hits = 0
                self.stage_total_hits = 0
                self.anchor_stage_ready_hits = 0
                self.anchor_stage_total_hits = 0
            all_stage_mean: float = float(self.stage_completions.float().mean().item())
            live_phases: float = max(self.ema_phases, all_stage_mean)
            if use_anchor_gate:
                anchor_stage_slice: torch.Tensor = self.stage_completions[::anchor_period]
                anchor_stage_mean: float = (
                    float(anchor_stage_slice.float().mean().item())
                    if anchor_stage_slice.numel() > 0
                    else 0.0
                )
                live_phases = max(
                    live_phases, self.anchor_ema_phases, anchor_stage_mean
                )
            stage_frac: float = float(self.curriculum_level) / float(
                max(curriculum_stages - 2, 1)
            )
            req_phases: float = float(curriculum_advance_phases) + (
                0.75 * stage_frac if curriculum_advance_phases >= 1.0 else 0.0
            )
            ready_ratio: float = (
                float(self.stage_ready_hits) / float(self.stage_total_hits)
                if self.stage_total_hits > 0
                else 1.0
            )
            if use_anchor_gate and self.anchor_stage_total_hits >= 16:
                anchor_ready: float = float(self.anchor_stage_ready_hits) / float(
                    self.anchor_stage_total_hits
                )
                ready_ratio = max(ready_ratio, anchor_ready)
            min_ready: float = 0.55 if self.stage_steps >= 3 * curriculum_min_steps else 0.72
            if (
                init_rand_ready
                and self.curriculum_level < curriculum_stages - 1
                and self.stage_steps >= curriculum_min_steps
                and live_phases >= req_phases
                and ready_ratio >= min_ready
            ):
                self.curriculum_level += 1
                self.stage_steps = 0
                self.ema_phases = 0.0
                self.stage_completions.zero_()
                self.stage_ready_hits = 0
                self.stage_total_hits = 0
                self.anchor_ema_phases = 0.0
                self.anchor_stage_ready_hits = 0
                self.anchor_stage_total_hits = 0
            frac = float(self.curriculum_level) / float(curriculum_stages - 1)
        # Six gates share one curriculum frac; ``_tolerance_lerp`` treats final<=0 as off.
        eff_angle_tol: float = _tolerance_lerp(
            init_swap_angle_tolerance, swap_angle_tolerance, frac
        )
        eff_dist_tol: float = _tolerance_lerp(
            init_target_distance_tolerance, target_distance_tolerance, frac
        )
        eff_tilt_tol: float = _tolerance_lerp(
            init_axis_tilt_tolerance, axis_tilt_tolerance, frac
        )
        eff_palm_tol: float = _tolerance_lerp(
            init_palm_drift_tolerance, palm_drift_tolerance, frac
        )
        eff_center_tol: float = _tolerance_lerp(
            init_center_drift_tolerance, center_drift_tolerance, frac
        )
        lf_final: float = float(lf_behind_tolerance)
        lf_init: float = float(init_lf_behind_tolerance)
        if lf_final <= 0.0:
            eff_lf_tol: float = float("inf")
        elif lf_init > lf_final:
            eff_lf_tol = _tolerance_lerp(lf_init, lf_final, frac)
        else:
            eff_lf_tol = lf_final
        self.current_angle_tolerance = eff_angle_tol
        self.current_distance_tolerance = eff_dist_tol
        self.current_tilt_tolerance = eff_tilt_tol
        self.current_palm_tolerance = eff_palm_tol
        self.current_center_tolerance = eff_center_tol
        self.current_lf_tolerance = eff_lf_tol

        # 二阶段续转奖励与阶段完成质量的姿态走廊权重：
        # 1) stretch_w 直接以物理贴合球距 2.1R (5.51 cm) 为基准，到 2.72R (7.14 cm, 比 3R 掉落
        #    悬崖早 7.3 mm) 线性衰减到 0，防止二阶段撑开两球刷分 (fall_pair_dist)；
        # 2) tilt_w 读取决定完成生死的本阶段峰值 axis_tilt_phase_max，引导策略主动压平旋转平面。
        v_norm: torch.Tensor = torch.linalg.norm(v, dim=-1)
        rest_dist: float = 2.10 * float(BAODING_BALL_RADIUS)
        max_safe_dist: float = 2.72 * float(BAODING_BALL_RADIUS)
        pair_stretch: torch.Tensor = torch.clamp(v_norm - rest_dist, min=0.0)
        stretch_span: float = max(max_safe_dist - rest_dist, 1e-6)
        stretch_w: torch.Tensor = (
            torch.clamp(1.0 - pair_stretch / stretch_span, min=0.0, max=1.0)
            if eff_dist_tol < math.inf and eff_dist_tol > 0.0
            else torch.ones_like(zeros_f)
        )
        eff_corridor_center_tol: float = (
            min(eff_center_tol, float(corridor_center_tol))
            if corridor_center_tol is not None and float(corridor_center_tol) > 0.0
            else eff_center_tol
        )
        center_w: torch.Tensor = (
            torch.clamp(
                (eff_corridor_center_tol - self.center_drift)
                / (0.35 * eff_corridor_center_tol),
                min=0.0,
                max=1.0,
            )
            if eff_corridor_center_tol < math.inf and eff_corridor_center_tol > 0.0
            else torch.ones_like(zeros_f)
        )
        tilt_w: torch.Tensor = (
            torch.clamp(
                (eff_tilt_tol - self.axis_tilt_phase_max) / (0.35 * eff_tilt_tol),
                min=0.0,
                max=1.0,
            )
            if eff_tilt_tol < math.inf and eff_tilt_tol > 0.0
            else torch.ones_like(zeros_f)
        )
        palm_w: torch.Tensor = (
            torch.clamp(
                (eff_palm_tol - self.palm_drift) / (0.35 * eff_palm_tol),
                min=0.0,
                max=1.0,
            )
            if eff_palm_tol < math.inf and eff_palm_tol > 0.0
            else torch.ones_like(zeros_f)
        )
        lf_w: torch.Tensor = (
            (self.lf_behind <= self.current_lf_tolerance).float()
            if self.current_lf_tolerance < math.inf
            else torch.ones_like(zeros_f)
        )
        self.corridor_weight = (
            torch.minimum(
                torch.minimum(center_w, stretch_w),
                torch.minimum(tilt_w, palm_w),
            )
            * lf_w
        )

        v_target = -self.v_ref
        self.target_distance = torch.linalg.norm(v - v_target, dim=-1)
        # 逆时针有符号进度：顺时针旋转或反向摆动为负/回退，无法凑满 π。
        # 同时展开 181° 支割线：逆时针过 +pi/2 后若略微越过 +pi 导致 atan2 回卷到 (-pi, -pi/2)，
        # 按 +2*pi 展开回连续逆时针角，避免在 181° 处卡死等待 phase 翻转。
        self.reached_half = self.reached_half | (self.phase_progress >= 0.5 * math.pi)
        wrapped_past_pi: torch.Tensor = self.reached_half & (
            self.phase_progress < -0.5 * math.pi
        )
        unwrapped_ccw: torch.Tensor = torch.where(
            wrapped_past_pi,
            self.phase_progress + 2.0 * math.pi,
            self.phase_progress,
        )
        directed: torch.Tensor = torch.clamp(unwrapped_ccw, max=math.pi)
        angle_ok: torch.Tensor = self.reached_half & (
            (unwrapped_ccw - math.pi).abs() <= eff_angle_tol + 1e-6
        )
        self.directed_progress = directed
        swapped = (
            angle_ok
            & (self.target_distance < eff_dist_tol)
            # 旋转轴硬约束：本 phase 内一旦把球对抬离掌面超过门限，这次交换就不算数。
            & (self.axis_tilt_phase_max <= eff_tilt_tol)
        )
        if eff_palm_tol < math.inf:
            swapped = swapped & (self.palm_drift <= eff_palm_tol)
        # 小指背面整段不能用来换位：本 phase 内穿透深度超门限就不算完成。
        if self.current_lf_tolerance < math.inf:
            swapped = swapped & (self.lf_behind_phase_max <= self.current_lf_tolerance)
        # 整对滑走也不算完成：口径改成**完成瞬间**的漂移，而不是本 phase 内的
        # 峰值。峰值口径要求整段都待在 2 cm 内，比任务本身还苛刻（此前尾部
        # center_drift_phase_max 均值 27.3 mm，门限 20 mm -> completion 全被掐掉）。
        # 只留这道门，不再对漂移做塑形：漂移不扣分，但滑到 2.2 cm 就不给 phase 奖金。
        if eff_center_tol < math.inf:
            swapped = swapped & (self.center_drift <= eff_center_tol)

        # --- 本步的补偿参考（hold tick 与里程碑共用）-------------------------------
        # gamma ** -(t - d1)，其中 d1 是阶段 1 时长；阶段 1 内为 1（d1 未知）。
        # 在完成步 t == S_k 时它恰好等于里程碑因子 gamma ** -(S_k - d1)，所以同一个表达式
        # 同时服务 hold tick、奖金和 critic 观测。它每步实时更新，使 log(scale) 随已过步数
        # 线性增长。
        ref_scale = torch.where(
            self.phase_num > 0,
            torch.pow(1.0 / gamma, (self.step_cnt - self.dur1).float()),
            torch.ones_like(zeros_f),
        )
        ref_scale = torch.clamp(ref_scale, max=max_phase_scale)
        self.state.scale = ref_scale

        # --- hold 连续串：每加一帧付一个 tick，提前退出则收回 ----------------------------------
        frames = float(max(int(hold_duration_frames) - 1, 1))  # 目标帧数减去 1 个稳定帧
        unit = hold_progress_weight / frames * ref_scale
        nxt = self.hold_count + 1
        completed = swapped & (nxt >= hold_duration_frames)
        inc = swapped & (nxt < hold_duration_frames)
        claw = (~swapped) & (self.hold_count > 0) & ~completed

        paid = inc.float() * unit
        acc = self.pending + paid  # 本串已发出的所有 tick（含本帧）
        out = paid.clone()
        # 未达标就离开紧带会收回整串。完成时改为支付阶段奖金，而不是再付一个 tick：
        # tick 在发出时就已经付过了。
        out = torch.where(claw, -acc, out)
        self.pending = torch.where(claw | completed, zeros_f, acc)
        self.hold_count = torch.where(
            completed | claw, zeros_i, torch.where(swapped, nxt, zeros_i)
        )

        # --- 阶段奖金：每次完成等现值------------------------------------------
        # 完成步 ref_scale == gamma ** -(S_k - d1)，所以每次完成在 t=0 都值
        # phase_bonus * gamma ** d1；慢的阶段不会更不值钱。
        if enable_curriculum and bool(completed.any().item()):
            next_frac: float = float(min(self.curriculum_level + 1, curriculum_stages - 1)) / float(
                max(curriculum_stages - 1, 1)
            )
            next_angle_tol: float = _tolerance_lerp(
                init_swap_angle_tolerance, swap_angle_tolerance, next_frac
            )
            next_dist_tol: float = _tolerance_lerp(
                init_target_distance_tolerance, target_distance_tolerance, next_frac
            )
            next_tilt_tol: float = _tolerance_lerp(
                init_axis_tilt_tolerance, axis_tilt_tolerance, next_frac
            )
            next_palm_tol: float = _tolerance_lerp(
                init_palm_drift_tolerance, palm_drift_tolerance, next_frac
            )
            next_center_tol: float = _tolerance_lerp(
                init_center_drift_tolerance, center_drift_tolerance, next_frac
            )
            if lf_final <= 0.0:
                next_lf_tol: float = float("inf")
            elif lf_init > lf_final:
                next_lf_tol = _tolerance_lerp(lf_init, lf_final, next_frac)
            else:
                next_lf_tol = lf_final
            next_angle_ok: torch.Tensor = self.reached_half & (
                (unwrapped_ccw - math.pi).abs() <= next_angle_tol + 1e-6
            )
            next_ok: torch.Tensor = (
                completed
                & next_angle_ok
                & (self.target_distance < next_dist_tol)
                & (self.axis_tilt_phase_max <= next_tilt_tol)
                & (self.palm_drift <= next_palm_tol)
                & (self.center_drift <= next_center_tol)
                & (self.lf_behind_phase_max <= next_lf_tol)
            )
            self.stage_total_hits += int(completed.to(torch.int32).sum().item())
            self.stage_ready_hits += int(next_ok.to(torch.int32).sum().item())
            if anchor_period > 0:
                self.anchor_stage_total_hits += int(
                    completed[::anchor_period].to(torch.int32).sum().item()
                )
                self.anchor_stage_ready_hits += int(
                    next_ok[::anchor_period].to(torch.int32).sum().item()
                )

        pose_quality: torch.Tensor = (
            (0.75 + 0.25 * self.corridor_weight)
            if enable_curriculum
            else torch.ones_like(zeros_f)
        )
        dur = self.step_cnt - self.t_prev  # 本阶段花费的步数
        k = self.phase_num + 1  # 正在完成的阶段序号（从 1 开始）
        bonus = torch.where(
            completed,
            torch.full_like(zeros_f, float(phase_bonus)) * ref_scale * pose_quality,
            zeros_f,
        )
        self.last_bonus = torch.where(completed, bonus, zeros_f)

        # 记账：phase / period、各阶段时长
        adv_phase = self.phase_idx + 1
        period_completed = completed & (adv_phase >= phases_per_period)
        k1 = completed & (k == 1)
        self.dur1 = torch.where(k1, dur, self.dur1)
        self.t_prev = torch.where(completed, self.step_cnt, self.t_prev)
        self.phase_num = self.phase_num + completed.to(torch.int32)
        self.phase_idx = torch.where(
            completed, torch.where(period_completed, zeros_i, adv_phase), self.phase_idx
        )
        self.period_idx = torch.where(
            period_completed, self.period_idx + 1, self.period_idx
        )
        self.stage_completions = self.stage_completions + completed.to(torch.int32)
        self.phase_total = self.phase_total + completed.to(torch.int32)
        self.period_total = self.period_total + period_completed.to(torch.int32)
        self.v_ref = torch.where(completed.unsqueeze(-1), v, self.v_ref)
        # 新 phase 的倾斜基线从当前姿态起算（此刻若已超门限，本 phase 一开始就不合格，
        # 这正是"严格"的意思：不能靠先立起来再落回平面来凑 π）。
        self.axis_tilt_phase_max = torch.where(
            completed, self.axis_tilt, self.axis_tilt_phase_max
        )
        self.lf_behind_phase_max = torch.where(
            completed, self.lf_behind, self.lf_behind_phase_max
        )
        self.center_drift_phase_max = torch.where(
            completed, self.center_drift, self.center_drift_phase_max
        )
        self.reached_half = torch.where(
            completed,
            torch.zeros_like(self.reached_half),
            self.reached_half,
        )
        # 发布给 critic 的 ``phase`` 观测。写的是记账后的索引，所以下一步观测到的正是它
        # 这一次奖励调用开始时的阶段；一个周期完成后回到 0。
        self.state.phase_idx = self.phase_idx
        # The reset flag has now been consumed by every shaping term in this step.
        if self.state.reset_flag is not None:
            self.state.reset_flag.zero_()

        return out + bonus + (period_bonus * pose_quality) * period_completed.float()


class VirtualTactileDistanceReward:
    """各指近中两节（除指尖）中点虚拟点到最近球面的距离奖励。

    对五指各自取 ``0.5 * (proximal + middle)`` 作为虚拟点，并检查物体位于该指节的掌侧
    （手内包围侧，``local -y`` 方向）；按每个虚拟点到最近手内球面的距离计算
    ``clamp(0.1 / (4.0 * gap + 0.02), max=1.0)`` 并取均值。若球跑到手指背面则该点得 0 分。
    """

    _DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
        (".*ffproximal", ".*ffmiddle"),
        (".*mfproximal", ".*mfmiddle"),
        (".*rfproximal", ".*rfmiddle"),
        (".*lfproximal", ".*lfmiddle"),
        (".*thproximal", ".*thmiddle"),
    )

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        del cfg
        self._a_ids: list[int] | None = None
        self._b_ids: list[int] | None = None
        self._palm_id: int | None = None
        self._entity = None

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        object_names: tuple[str, ...] = ("object_1", "object_2"),
        entity_name: str = "robot",
        link_pairs: tuple[tuple[str, str], ...] = _DEFAULT_PAIRS,
        ball_radius: float = 0.02625,
    ) -> torch.Tensor:
        if self._a_ids is None or self._b_ids is None:
            robot = env.scene[entity_name]
            a_ids: list[int] = []
            b_ids: list[int] = []
            for pat_a, pat_b in link_pairs:
                ia, _ = robot.find_bodies(pat_a)
                ib, _ = robot.find_bodies(pat_b)
                if len(ia) != 1 or len(ib) != 1:
                    return torch.zeros(env.num_envs, device=env.device)
                a_ids.append(int(ia[0]))
                b_ids.append(int(ib[0]))
            palm_ids, _ = robot.find_bodies(".*palm")
            self._palm_id = int(palm_ids[0]) if len(palm_ids) == 1 else None
            self._entity = robot
            self._a_ids = a_ids
            self._b_ids = b_ids

        ball_pos: torch.Tensor = _get_objects_pos(env, object_names)  # [B, O, 3] (env-local)
        pos_w: torch.Tensor = self._entity.data.body_link_pos_w
        quat_w: torch.Tensor = self._entity.data.body_link_quat_w
        pos_a: torch.Tensor = to_env_frame(env, pos_w[:, self._a_ids])
        pos_b: torch.Tensor = to_env_frame(env, pos_w[:, self._b_ids])
        point_pos: torch.Tensor = 0.5 * (pos_a + pos_b)  # [B, P, 3]

        # 手内包围侧判定：link 局部 -y 指向掌内侧
        q_a: torch.Tensor = quat_w[:, self._a_ids]  # [B, P, 4]
        local_palmar: torch.Tensor = torch.zeros_like(point_pos)
        local_palmar[..., 1] = -1.0
        palmar_dir: torch.Tensor = quat_apply_wxyz(
            q_a.reshape(-1, 4), local_palmar.reshape(-1, 3)
        ).reshape_as(point_pos)  # [B, P, 3]

        diff: torch.Tensor = ball_pos.unsqueeze(2) - point_pos.unsqueeze(1)  # [B, O, P, 3]
        center_dist: torch.Tensor = torch.linalg.norm(diff, dim=-1)  # [B, O, P]
        surface_gap: torch.Tensor = (center_dist - ball_radius).clamp_min(0.0)
        inside_hand: torch.Tensor = (diff * palmar_dir.unsqueeze(1)).sum(dim=-1) > 0.0
        if self._palm_id is not None:
            palm_p: torch.Tensor = to_env_frame(env, pos_w[:, self._palm_id])
            palm_q: torch.Tensor = quat_w[:, self._palm_id]
            local_center: torch.Tensor = palm_p.new_tensor([0.0, -0.038, 0.075]).expand_as(palm_p)
            palm_center: torch.Tensor = palm_p + quat_apply_wxyz(palm_q, local_center)
            inward: torch.Tensor = palm_center.unsqueeze(1) - point_pos  # [B, P, 3]
            inside_hand = inside_hand & ((diff * inward.unsqueeze(1)).sum(dim=-1) > 0.0)

        masked_gap: torch.Tensor = torch.where(
            inside_hand, surface_gap, torch.full_like(surface_gap, 1e6)
        )
        nearest_gap: torch.Tensor = masked_gap.amin(dim=1)  # [B, P]
        any_inside: torch.Tensor = inside_hand.any(dim=1)  # [B, P]
        per_point: torch.Tensor = torch.where(
            any_inside,
            (0.1 / (4.0 * nearest_gap + 0.02)).clamp(max=1.0),
            torch.zeros_like(nearest_gap),
        )
        return per_point.mean(dim=-1)
