"""本任务各奖励项中“两球对”几何量的唯一归属地。

有三个奖励项都需要从两球之间的向量派生同样的一组量：

- ``SpinAngleReward``            逐步 dθ 在 ``spin_axis`` 上的投影
- ``CycleSwapHoldReward``        对向量本身（与 ``v_ref`` 比较）
- ``RingLittleSpreadAfterSpin``  累计自旋角，以及 |cum| ≥ π/2 之后的一次性粘滞闸门

在本模块出现之前，``SpinAngleReward`` 与 ``RingLittleSpreadAfterSpin`` 各自持有一份 ``prev_pos``
张量并从其中重新推导 dθ，连重置约定也各写一遍：“把该环境的上一位置标记为 NaN，然后在下一步用
当前位置替换，使 dθ 从 0 开始”。该约定是不变量，而不是实现细节：绝不能让两个奖励项对“一步旋转”
的含义产生分歧。现在由 ``CumSpin`` 同时持有状态与该约定；调用方只需索取 dθ。

数值内核说明：``_normalize`` / ``_axis_angle_from_quat`` 逐字复制自
``mjlab.utils.lab_api.math``（BSD-3，Isaac Lab 血统），*仅仅* 是为了让本模块（及其测试）保持
torch-only：导入 ``mjlab`` 会拉起 warp-lang，其原生扩展在本机约三分之一的全新解释器上会发生
段错误。与真实 mjlab 内核的一致性由 ``tests/test_math_parity.py`` 断言。
"""

from __future__ import annotations

import torch


# ---------------------------------------------------------------- 数值内核（复制）
@torch.jit.script
def _normalize(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """把给定输入张量归一化为单位长度。（mjlab.utils.lab_api.math.normalize）"""
    return x / x.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)


@torch.jit.script
def _axis_angle_from_quat(quat: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """四元数 (w, x, y, z) -> 轴角向量。（mjlab.utils.lab_api.math.axis_angle_from_quat）

    参考：pytorch3d rotation_conversions.py (L526-L554)。
    """
    quat = quat * (1.0 - 2.0 * (quat[..., 0:1] < 0.0))
    mag = torch.linalg.norm(quat[..., 1:], dim=-1)
    half_angle = torch.atan2(mag, quat[..., 0])
    angle = 2.0 * half_angle
    sin_half_angles_over_angles = torch.where(
        angle.abs() > eps, torch.sin(half_angle) / angle, 0.5 - angle * angle / 48
    )
    return quat[..., 1:4] / sin_half_angles_over_angles.unsqueeze(-1)


def quat_from_two_vectors_wxyz(
    v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """把 ``v0`` 旋转到 ``v1`` 的最短弧 wxyz 四元数（含反平行情形）。"""
    v0_n = _normalize(v0, eps=eps)
    v1_n = _normalize(v1, eps=eps)
    dot = torch.clamp(torch.sum(v0_n * v1_n, dim=-1), -1.0, 1.0)
    cross = torch.cross(v0_n, v1_n, dim=-1)

    w = 1.0 + dot
    quat = torch.cat([w.unsqueeze(-1), cross], dim=-1)

    anti = dot < (-1.0 + 1e-6)
    if anti.any():
        use_x = torch.abs(v0_n[:, 0]) < 0.9
        ref = torch.where(
            use_x.unsqueeze(-1),
            torch.tensor([1.0, 0.0, 0.0], device=v0.device, dtype=v0.dtype).expand_as(v0_n),
            torch.tensor([0.0, 1.0, 0.0], device=v0.device, dtype=v0.dtype).expand_as(v0_n),
        )
        axis = _normalize(torch.cross(v0_n, ref, dim=-1), eps=eps)
        anti_quat = torch.cat([torch.zeros_like(w).unsqueeze(-1), axis], dim=-1)
        quat = torch.where(anti.unsqueeze(-1), anti_quat, quat)

    return _normalize(quat, eps=eps)


# ---------------------------------------------------------------- 几何
@torch.jit.script
def quat_apply_wxyz(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """把四元数 (w, x, y, z) 应用到向量上。（mjlab.utils.lab_api.math.quat_apply）

    Args:
        quat: 四元数，形状 ``(..., 4)``。
        vec: 向量，形状 ``(..., 3)``。

    Returns:
        旋转后的向量，形状 ``(..., 3)``。
    """
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def pair_vector(pos: torch.Tensor) -> torch.Tensor:
    """``pos`` 为 ``[B, O, 3]``（物体在环境局部坐标系中的位置）；返回 ``p1 - p0``。"""
    return pos[:, 1] - pos[:, 0]


def axis_of(
    spin_axis: tuple[float, float, float], num_envs: int, device: torch.device | str
) -> torch.Tensor:
    """单位自旋轴，展开为 ``[B, 3]``（这里是唯一对它做归一化的地方）。"""
    raw = torch.tensor(spin_axis, device=device, dtype=torch.float32).unsqueeze(0)
    return _normalize(raw.expand(num_envs, -1))


def step_delta(
    v_prev: torch.Tensor, v_curr: torch.Tensor, axis: torch.Tensor
) -> torch.Tensor:
    """关于 ``axis`` 的有符号逐步旋转角，从 ``v_prev`` 到 ``v_curr``（``[B]``）。

    这是两个向量在垂直于 ``axis`` 的平面上的投影夹角：
    ``atan2((v_prev × v_curr)·axis, v_prev·v_curr)``（先归一化）。与最短弧轴角
    （``θ·(n·axis)``）不同：轴角给的是完整三维旋转在轴上的分量，这里是投影后的
    平面扫过角；轴与旋转面法线一致时两者相等。``atan2`` 在 180° 处也有定义，
    不依赖“最短弧轴不唯一”的约定。
    """
    v0 = _normalize(v_prev)
    v1 = _normalize(v_curr)
    cross = torch.cross(v0, v1, dim=-1)
    return torch.atan2(
        torch.sum(cross * axis, dim=-1), torch.sum(v0 * v1, dim=-1)
    )


class CumSpin:
    """每个环境的双球自旋状态：上一向量、累计角度、粘滞闸门。

    重置约定（本模块存在的意义就是保护这条不变量）：重置会把该环境标记为“没有上一位置”，
    下一次 ``update`` 对该环境返回 dθ = 0，而不是从旧位姿产生一个虚假跳变。
    """

    def __init__(self, num_envs: int, device: torch.device | str):
        self.num_envs = num_envs
        self.device = device
        self.prev: torch.Tensor | None = None  # [B, O, 3]
        self.cum = torch.zeros(num_envs, device=device)
        self.gate_open = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._axis: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self.prev = None
            self.cum.zero_()
            self.gate_open.zero_()
            return
        if len(env_ids) == 0:
            return
        if self.prev is not None:
            self.prev[env_ids] = float("nan")
        self.cum[env_ids] = 0.0
        self.gate_open[env_ids] = False

    def update(
        self,
        pos: torch.Tensor,
        spin_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        gate_threshold: float | None = None,
        axis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推进一步；返回 dθ ``[B]``（没有上一位置的环境返回零）。

        ``axis`` 不为 None 时用逐环境、逐时刻的轴（[B,3]），例如手掌法线；否则用
        常量 ``spin_axis``（测试/无手场景）。
        """
        if axis is None:
            if self._axis is None:
                self._axis = axis_of(spin_axis, self.num_envs, self.device)
            axis = self._axis
        if self.prev is None:
            self.prev = pos.clone()
            dtheta = torch.zeros(self.num_envs, device=pos.device)
        else:
            invalid = ~torch.isfinite(self.prev[:, 0, 0])
            if invalid.any():
                self.prev = torch.where(invalid.view(-1, 1, 1), pos, self.prev)
            dtheta = step_delta(pair_vector(self.prev), pair_vector(pos), axis)
            self.cum = self.cum + dtheta
            self.prev = pos.clone()

        # 闸门在每一步都会评估，第一步也不例外（阈值为 0 时必须立即打开）——这正是两套旧实现的做法。
        if gate_threshold is not None:
            self.gate_open = self.gate_open | (torch.abs(self.cum) >= gate_threshold)
        return dtheta
