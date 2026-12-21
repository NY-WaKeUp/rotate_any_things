"""共享的周期状态，以及由它导出的 critic 观测。

``CycleSwapHoldReward`` 拥有逐 env 的周期记账：折扣补偿因子与当前阶段索引。critic 观测
（``cycle_compensation_obs``、``phase``）读取同一个对象而不是重新计算；状态放在这里而不是
``rewards.py`` 里，使两个管理器都能依赖它而无需互相 import。

观测管理器在奖励管理器*之前*构建（``ManagerBasedRlEnv.load_managers``），并且它会先调用
每个项各一次以确定观测尺寸。因此状态在 env 上惰性创建，这样无论构造顺序如何，两个管理器
都共享同一个实例。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class CycleRewardState:
    """``CycleSwapHoldReward`` 发布的逐 env 周期状态。

    ``scale`` 是实时因子 ``gamma ** -(t - d1)``（阶段 1 期间为 1.0，此时 ``d1`` 尚未确定）。
    ``max_scale`` 是它饱和到的上限，也就是观测用来归一化 ``log(scale)`` 的分母，因此上限
    只有一处事实来源。

    ``phase_idx`` 是 period 内的当前阶段（2 阶段周期下为 0 或 1；共 ``phases_per_period``
    个阶段 = 整圈 2*pi）。它在完成记账之后发布，因此观测读到的正好是下一次奖励调用将要起始
    的阶段，而一个已完成的 period 会回到 0。
    """

    scale: torch.Tensor  # [B] float32
    phase_idx: torch.Tensor  # [B] int32, 0..phases_per_period-1
    max_scale: float = 1.0
    # Set by ``CycleSwapHoldReward.reset`` for the envs that were reset this step, cleared by
    # the next ``__call__``. Shaping terms read it to rebase their own per-env state instead
    # of paying the post-reset first increment as if it were new progress.
    reset_flag: torch.Tensor | None = None


def cycle_reward_state(env: ManagerBasedRlEnv) -> CycleRewardState:
    """返回该 env 的周期状态，首次访问时创建。"""
    state = getattr(env, "_cycle_reward_state", None)
    if state is None:
        state = CycleRewardState(
            scale=torch.ones(env.num_envs, device=env.device),
            phase_idx=torch.zeros(
                env.num_envs, dtype=torch.int32, device=env.device
            ),
            reset_flag=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        )
        env._cycle_reward_state = state
    return state


def cycle_compensation_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """仅 critic 使用，[B, 2]：已用时间所占比例，以及对数形式的分数补偿因子。

    补偿后的奖励按 ``gamma ** -t`` 增长，因此 critic 必须预测的回报会随已用时间指数增长。
    ``log(scale)`` 对已用步数是线性的（在上限之前），这使 MLP 只需一个特征就能表示该增长。

    两列都界定在 [0, 1]：wrapper 会把观测截断到 ``[-clip_obs, clip_obs]``（5.0），所以原始
    步数（最大 600）或原始 scale（最大约 415）都会被削平到 5，从而不携带任何信息。
    """
    state = cycle_reward_state(env)
    steps = max(int(env.max_episode_length), 1)
    elapsed = torch.clamp(env.episode_length_buf.float() / steps, 0.0, 1.0)
    log_cap = math.log(max(state.max_scale, 1.0))
    if log_cap > 0.0:  # max_scale == 1 表示未启用补偿（gamma == 1）
        scale = torch.clamp(torch.log(state.scale.clamp(min=1.0)) / log_cap, 0.0, 1.0)
    else:
        scale = torch.zeros_like(state.scale)
    return torch.stack([elapsed, scale], dim=-1)


def phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    """仅 critic 使用，[B, 1]：env 处于 2 阶段周期的哪个阶段（0.0 或 1.0）。

    周期的目标位姿每个阶段交替一次（两球互换位置，然后再换回来），所以价值函数需要“处于
    周期的哪一半”这一个离散标志。原始索引本身就是该标志：``phase_idx`` 在第一个阶段为 0、
    第二个阶段为 1，一个已完成的 period 会把它重置为 0（``CycleRewardState``，由
    ``CycleSwapHoldReward`` 发布）。

    以 float 列返回，因为观测管理器拼接的是 float 张量；0.0/1.0 正是网络所消费的布尔值。
    观测管理器在奖励管理器*之前*运行，并在构造时调用每个项各一次以确定尺寸，因此惰性创建
    的状态从 0 开始。
    """
    state = cycle_reward_state(env)
    return state.phase_idx.to(torch.float32).unsqueeze(-1)
