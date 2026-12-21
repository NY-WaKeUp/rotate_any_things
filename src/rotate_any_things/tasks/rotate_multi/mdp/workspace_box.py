"""掌心工作区：对"物体离开手掌"的唯一一份定义。

``objects_out_of_bounds``（终止）、``fall_penalty_reward``（塑形）和 metrics 的
``fall_*`` 都读这里，不各自重推一遍。

## 坐标系：palm 系

``pos`` 是**当前手掌系**坐标（`palm_frame_positions`）：

- ``x`` = 掌宽（四指展开方向，ff/mf/rf/lf 指根在 x = +.033/+.011/−.011/−.017）
- ``y`` = 掌面法线（朝球为负，掌面碰撞盒在 y = −0.0111）
- ``z`` = 指尖方向（掌面碰撞盒 z ∈ [−0.011, 0.087]）

以前这些界直接作用在环境系 x 上。环境 x 几乎正好是掌宽方向，所以"球沿掌面滑 6 mm"
会被判掉落，而"沿法线抬起 3.5 cm"不算。

## 判据结构：task frame 投影

越界判据不按逐轴的世界/局部界，而是把球心**相对初始两球中点**的偏移投影到一组任务轴上：

```
pair_axis  = 初始球对向量方向
spin_axis  = 自旋轴（掌面法线）
center_axis_error  = (Δc · spin_axis) spin_axis
center_plane_error = ‖Δc − center_axis_error‖
```

判据是：

1. 逐球偏移在 pair_axis 上的投影 ∈ ``[pair_lo, pair_hi]``
2. 逐球偏移在 spin_axis 上的投影 ∈ ``[spin_lo, spin_hi]``
3. ``center_plane_error < center_tolerance``：中点没有整体滑出掌心
4. ``|v · spin_axis| < R``：两球没有沿自旋轴错开（叠起来）
5. ``‖v‖ < 3R``：两球没有被撑开

本模块照此实现，轴取 palm 系常量（``PAIR_AXIS`` / ``SPIN_AXIS``），初始中点与
pair 轴方向由 ``capture_task_frame`` 在 reset 时记录。

## 阈值怎么来的

- ``pair`` 界：手掌网格半宽 42.11 mm（``palm.stl`` 跨度 84.2125 mm）再加一个球半径，
  使球可以压在掌缘/拇指上而不算掉落。
- ``spin`` 界：球贴面静止时球心在 ``face − r``；两侧各留 2R（5.25 cm），自旋轴
  行程量级 ±5 cm（``spin_axis ∈ [−0.055, +0.045]``）。
- ``center_tolerance = R``：掌心整体漂移容差一个球半径。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rotate_any_things.constants import BAODING_BALL_RADIUS

# 手掌网格 x 向宽度的一半：palm.stl bbox x = [-42.192295, +42.020195] mm -> 84.21249008 mm。
PALM_HALF_WIDTH: float = 0.042106245
# palm 碰撞盒 C_palm0：pos=(0.011, 0, 0.038), size=(0.032, 0.0111, 0.049)
PALM_FACE_LOCAL_Y: float = -0.0111
PALM_LOCAL_Z_MIN: float = -0.011
PALM_LOCAL_Z_MAX: float = 0.087

R = BAODING_BALL_RADIUS

# 任务轴（palm 系常量）。与 ``mdp/events.py`` 的静止位姿用同一套轴。
PAIR_AXIS = (1.0, 0.0, 0.0)  # 掌宽方向：两球左右分开
SPIN_AXIS = (0.0, -1.0, 0.0)  # 掌面法线，与 ``CycleSwapHoldReward`` 的自旋轴一致
FINGER_AXIS = (0.0, 0.0, 1.0)  # palm 系 +z：指向指尖（PALM_LOCAL_Z_MAX=0.087）


@dataclass(frozen=True)
class BoxReport:
    """逐 env 的判定，以及塑形奖励据以构建的各项成分。

    ``any_out`` 是各条件的并集；每个条件单独报告，因为训练指标要回答"掉出去是因为
    哪一个"，不在指标端重推一遍。
    """

    per_object: torch.Tensor  # [B, n_obj] bool：该物体在盒外
    any_out: torch.Tensor  # [B] bool：终止
    fell: torch.Tensor  # [B] float：有物体出界
    extra_x: torch.Tensor  # [B] float：有物体越出 pair 轴界
    extra_z_low: torch.Tensor  # [B] float：有物体沿自旋轴低于下界
    spin_low: torch.Tensor  # [B] bool：有物体沿自旋轴低于下界（掉落 / 陷进手掌）
    spin_high: torch.Tensor  # [B] bool：有物体沿自旋轴高于上界（被抬离手掌）
    x: torch.Tensor  # [B] bool：有物体越出 pair 轴界（掌宽方向）
    y_low: torch.Tensor  # [B] bool：中点朝手根侧漂出
    y_high: torch.Tensor  # [B] bool：中点朝指尖侧漂出
    pair_dist: torch.Tensor  # [B] bool：两球间距超限
    z_diff: torch.Tensor  # [B] bool：两球沿自旋轴错开超限
    center_drift: torch.Tensor  # [B] float：中点垂直于自旋轴的漂移（米）
    center_fall: torch.Tensor  # [B] bool：中点漂出 center_tolerance（无分项的终止）
    center_finger: torch.Tensor  # [B] float：中点沿手指轴的漂移（米，+z 指尖 / -z 手根）


@dataclass(frozen=True)
class WorkspaceBox:
    """两球必须待着的盒子，位于 **palm 系**、以初始中点为原点。"""

    # 逐球偏移在 pair 轴（掌宽方向）上的界：球心越过掌缘超过**半个半径**就算掉落。
    #
    # 掌面碰撞盒实测（palm 系）：C_palm0 x ∈ [-0.021, +0.043]、C_palm1 x ∈ [-0.043, -0.021]，
    # 合起来 x ∈ [-0.043, +0.043]。球心可到
    #   x ∈ [-(0.043 + R/2), +(0.043 + R/2)] = [-0.0561, +0.0561]
    # 静止中点 x = -0.0040，所以**相对中点**：
    #   lo = -0.0561 + 0.0040 = -0.0521,  hi = +0.0561 + 0.0040 = +0.0601
    #
    # 半个半径而不是一个半径：一个半径时球心可以跑到掌缘外 2.6 cm（球体大半悬空、
    # 仅靠一条边接触），物理上早就掉了。半个半径（1.3 cm，球心越过掌缘不到半个球）
    # 是"球还压在掌上"的合理上界。静止球偏移 ±0.0282，仍留 2.4 cm 余量。
    #
    # 既有方案的 [-0.0774, +0.0398] 不能直接套用：它的球对分离方向是 [0.07,-1.0,-0.04]
    # （≈掌面法线），不是掌宽，套到我们的轴上会跑出掌外。
    pair_lo: float = -0.0561
    pair_hi: float = 0.0561
    # 逐球偏移在 spin 轴（掌面法线）上的界：球必须**贴着掌面**。
    #
    # 贴面静止球心 y = face - R = -0.03735，两球静止中点 y = -0.03835，
    # 所以静止时 spin_pos ≈ 0。
    #
    # 带宽取 **一个球半径**（±R，52.5 mm 全长），容纳交接换位时球体轻微抬离掌面或滚动。
    #
    # 两端语义：
    #   +R：球面离掌面一个半径
    #   -R：球心比刚接触再深一个半径
    spin_lo: float = -R
    spin_hi: float = R
    # 中点垂直于自旋轴的漂移上限（掌心平面掉落容差 = R）。
    center_tolerance: float = R
    # 两球沿自旋轴的错开上限 = R。
    max_axial_separation: float = R
    # 两球间距上限 = 3R。
    max_pair_dist: float = 3.0 * R

    def evaluate(
        self,
        pos: torch.Tensor,
        center: torch.Tensor | None = None,
        pair_axis: torch.Tensor | None = None,
        spin_axis: torch.Tensor | None = None,
    ) -> BoxReport:
        """``pos``：[B, n_obj, 3] 的 palm 系物体位置。

        ``center``：[B, 3] 初始两球中点（palm 系）。给 None 时用 ``pos`` 自己的中点
        （合成测试 / 无状态场景）。
        ``pair_axis`` / ``spin_axis``：[B, 3] 或 None（用模块常量）。
        """
        B, n_obj, _ = pos.shape
        assert n_obj >= 2, "WorkspaceBox.evaluate requires a pair (>=2 objects)"
        dev = pos.device
        if center is None:
            center = pos.mean(dim=1)
        pa = _axis(pair_axis, PAIR_AXIS, B, dev)
        sa = _axis(spin_axis, SPIN_AXIS, B, dev)

        offset = pos - center.unsqueeze(1)  # [B, n_obj, 3]
        pair_pos = (offset * pa.unsqueeze(1)).sum(dim=-1)  # [B, n_obj]
        spin_pos = (offset * sa.unsqueeze(1)).sum(dim=-1)  # [B, n_obj]

        x_low = pair_pos < self.pair_lo
        x_high = pair_pos > self.pair_hi
        spin_low = spin_pos < self.spin_lo
        spin_high = spin_pos > self.spin_hi

        # 中点漂移：垂直于自旋轴的分量。
        center_delta = pos.mean(dim=1) - center  # [B, 3]
        center_axial = (center_delta * sa).sum(dim=-1, keepdim=True) * sa
        plane_delta = center_delta - center_axial
        center_drift = torch.linalg.norm(plane_delta, dim=-1)
        center_fall = center_drift > self.center_tolerance
        # 手指轴方向的漂移分量。plane 是 x–z 平面：x 由 y_low/y_high 覆盖，z 没有任何
        # 指标能看见，于是"球对整体滑向指尖/手根"和 center_fall 无法对账。
        center_finger = (plane_delta * _axis(None, FINGER_AXIS, B, dev)).sum(dim=-1)
        # 方向分量（供 metrics 区分"滑向指尖"与"滑向手根"）。
        y_low = (plane_delta * pa).sum(dim=-1) < -self.center_tolerance
        y_high = (plane_delta * pa).sum(dim=-1) > self.center_tolerance

        v = pos[:, 1] - pos[:, 0]
        pair_dist_over = torch.linalg.norm(v, dim=-1) > self.max_pair_dist
        axial_over = (v * sa).sum(dim=-1).abs() > self.max_axial_separation

        per_object = (
            x_low
            | x_high
            | spin_low
            | spin_high
            | pair_dist_over.unsqueeze(-1)
            | axial_over.unsqueeze(-1)
        )

        any_out = torch.any(per_object, dim=-1) | center_fall
        return BoxReport(
            per_object=per_object,
            any_out=any_out,
            fell=any_out.float(),
            extra_x=torch.any(x_low | x_high, dim=-1).float(),
            extra_z_low=torch.any(spin_low, dim=-1).float(),
            spin_low=torch.any(spin_low, dim=-1),
            spin_high=torch.any(spin_high, dim=-1),
            x=torch.any(x_low | x_high, dim=-1),
            y_low=y_low,
            y_high=y_high,
            pair_dist=pair_dist_over,
            z_diff=axial_over,
            center_drift=center_drift,
            center_fall=center_fall,
            center_finger=center_finger,
        )


def _axis(
    given: torch.Tensor | None, default: tuple[float, float, float], B: int, dev
) -> torch.Tensor:
    if given is not None:
        return given
    raw = torch.tensor(default, device=dev, dtype=torch.float32).unsqueeze(0)
    return raw.expand(B, -1)


DEFAULTS = WorkspaceBox()


# ---------------------------------------------------------------- 任务帧（reset 时记录）


@dataclass
class TaskFrameState:
    """逐 env 的初始中点与 pair 轴方向（都在 palm 系）。"""

    center: torch.Tensor  # [B, 3]
    pair_axis: torch.Tensor  # [B, 3]
    armed: torch.Tensor  # [B] bool：True 表示还没记录


def task_frame_state(env) -> TaskFrameState:
    state = getattr(env, "_task_frame_state", None)
    if state is None:
        B = int(env.num_envs)
        state = TaskFrameState(
            center=torch.zeros(B, 3, device=env.device),
            pair_axis=torch.zeros(B, 3, device=env.device),
            armed=torch.ones(B, dtype=torch.bool, device=env.device),
        )
        env._task_frame_state = state
    return state


def capture_task_frame(
    env, env_ids: torch.Tensor | slice | None = None, object_names: tuple[str, ...] = ()
) -> None:
    """记录本 env 的初始中点与 pair 轴方向（palm 系）。

    由 reset 事件在 ``reset_objects_on_palm`` **之后**调用，所以记录的是本 episode
    实际的静止抓握姿态，即本 episode 的初始帧基准。
    """
    if not object_names:
        object_names = ("object_1", "object_2")
    env.sim.forward()
    pos = palm_frame_positions(env, object_names)
    assert pos.shape[1] >= 2, "capture_task_frame requires a pair (>=2 objects)"
    center = pos.mean(dim=1)
    v = pos[:, 1] - pos[:, 0]
    pair_axis = v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-9)
    state = task_frame_state(env)
    idx = slice(None) if env_ids is None else env_ids
    if isinstance(env_ids, torch.Tensor) and len(env_ids) == 0:
        return
    state.center[idx] = center[idx]
    state.pair_axis[idx] = pair_axis[idx]
    state.armed[idx] = False


def task_frame(env, object_names: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ``(center, pair_axis)``；还没记录的 env 用当前姿态惰性捕获。"""
    state = task_frame_state(env)
    if state.armed.any():
        pos = palm_frame_positions(env, object_names)
        assert pos.shape[1] >= 2, "task_frame requires a pair (>=2 objects)"
        idx = state.armed
        v = pos[:, 1] - pos[:, 0]
        state.center[idx] = pos.mean(dim=1)[idx]
        state.pair_axis[idx] = (
            v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-9)
        )[idx]
        state.armed = torch.zeros_like(state.armed)
    return state.center, state.pair_axis


def lf_body_index(env, entity_name: str = "robot", body_pattern: str = ".*lfproximal") -> int | None:
    """``lfproximal`` 的 body 索引；缓存在 ``env`` 上，避免每步 ``find_bodies``。"""
    cache = getattr(env, "_lf_body_idx_cache", None)
    if cache is None:
        cache = {}
        env._lf_body_idx_cache = cache
    key: str = f"{entity_name}/{body_pattern}"
    if key not in cache:
        try:
            robot = env.scene[entity_name]
        except (KeyError, TypeError):
            cache[key] = None
            return None
        ids, _ = robot.find_bodies(body_pattern)
        cache[key] = int(ids[0]) if len(ids) == 1 else None
    return cache[key]


def lf_behind_depth(
    env,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
    entity_name: str = "robot",
    body_pattern: str = ".*lfproximal",
    z_min: float = -0.01,
    x_max: float = 0.035,
):
    """两球挤到小指近端指节**背面**的穿透深度（米），``[B]``。

    ``lfproximal`` 系：``+z`` 沿手指指向指尖，``-y`` 朝掌心侧，``+y`` 朝指背。取
    ``y > 0`` 且落在小指区域（``z > z_min`` 且 ``x < x_max``）的穿透量并逐物体求和；
    0 表示球没跑到小指后面。

    物体位置来自 ``object_positions``（**环境局部系**，见 mdp/utils.py），所以小指位置
    也必须先 ``to_env_frame``：``body_link_pos_w`` 是世界系，直接相减会让除 env 0 外的
    每个 env 整体平移（最多约 8 m），判定退化成 ``env_id`` 的函数。这是启用这条惩罚前
    必须修掉的 bug。
    """
    import torch

    from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import quat_apply_wxyz
    from rotate_any_things.tasks.rotate_multi.mdp.utils import (
        object_positions,
        to_env_frame,
    )

    idx = lf_body_index(env, entity_name, body_pattern)
    if idx is None:
        return torch.zeros(int(env.num_envs), device=env.device)
    pos = object_positions(env, object_names)  # [B, O, 3]
    robot = env.scene[entity_name]
    lf_p = to_env_frame(env, robot.data.body_link_pos_w[:, idx]).unsqueeze(1)  # [B,1,3]
    lf_q = robot.data.body_link_quat_w[:, idx]  # [B, 4] wxyz
    q_conj = (
        torch.cat([lf_q[:, :1], -lf_q[:, 1:]], dim=-1)
        .unsqueeze(1)
        .expand(-1, pos.shape[1], -1)
    )
    local = quat_apply_wxyz(q_conj, pos - lf_p)  # [B, O, 3]，小指系
    behind = torch.clamp(local[..., 1], min=0.0)
    in_zone = (local[..., 2] > z_min) & (local[..., 0] < x_max)
    return (behind * in_zone.float()).sum(dim=-1)


def evaluate_task_box(
    env, object_names: tuple[str, ...], box: WorkspaceBox | None = None
) -> BoxReport:
    """终止 / 塑形 / 诊断共用的唯一入口：palm 系投影 + 任务帧判界。"""
    box = box or DEFAULTS
    pos = palm_frame_positions(env, object_names)
    center, pair_axis = task_frame(env, object_names)
    return box.evaluate(pos, center=center, pair_axis=pair_axis)


# ---------------------------------------------------------------- 坐标投影


def palm_frame_positions(env, object_names: tuple[str, ...]) -> torch.Tensor:
    """物体位置投影到**当前手掌系**，``[B, O, 3]``。

    与 ``mdp/events.py`` 的静止位姿用同一套轴，所以 reset 后的球落在盒中央。

    手掌姿态逐 step 变化（腕关节），所以这里每步现读；没有机器人时（合成测试）退回
    环境局部系，等价于"palm 系 = env 系"。
    """
    from rotate_any_things.tasks.rotate_multi.mdp.utils import object_positions

    pos = object_positions(env, object_names)
    # mjlab 的 Scene 不是 dict，也没有 ``.get``：用 try/except 探测，否则这里会静默退回
    # env 系，palm 投影整个失效（此前因此每步都 terminate）。
    try:
        robot = env.scene["robot"]
    except (KeyError, TypeError):
        robot = None
    if robot is None:
        return pos
    ids, _ = robot.find_bodies(".*palm")
    if len(ids) != 1:
        raise ValueError(f"expected one robot0:palm body, got {ids}")

    palm_p = robot.data.body_link_pos_w[:, ids[0]].reshape(-1, 1, 3)  # [B,1,3]
    q = robot.data.body_link_quat_w[:, ids[0]].reshape(-1, 4)  # [B,4]
    origins = env.scene.env_origins
    while origins.dim() < palm_p.dim():
        origins = origins.unsqueeze(1)
    palm_p = palm_p - origins

    # palm 系位置 = R(q)^T (p - palm_p)，即用共轭四元数做正向旋转。
    v = pos - palm_p
    conj = torch.cat([q[:, :1], -q[:, 1:]], dim=-1).unsqueeze(1)  # [B,1,4]
    w = conj[..., :1]
    xyz = conj[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v)
    return v + w * t + torch.linalg.cross(xyz, t)
