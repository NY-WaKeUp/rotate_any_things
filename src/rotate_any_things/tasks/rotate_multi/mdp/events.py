"""重置 / 随机化事件。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp import dr as mdp_dr
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg as _SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_conjugate, quat_mul

from rotate_any_things.assets.shadow_hand import SHADOW_HAND_JOINT_NAMES
from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import quat_apply_wxyz

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg

# 屈曲关节：四指 MCP/PIP（J1/J2）+ 小指 DIP（LFJ4）。
_FLEXION_JOINT_RE = re.compile(
    r"^robot0:(?:FF|MF|RF|LF)J[12]$|^robot0:LFJ4$"
)
_ABDUCTION_JOINT_RE = re.compile(r"^robot0:(?:FF|MF|RF|LF)J3$")
_THUMB_JOINT_RE = re.compile(r"^robot0:THJ[0-4]$")


# 手掌碰撞盒（robot0:palm 的 C_palm0/C_palm1）朝球一侧的表面在 palm local y 的坐标。
PALM_FACE_LOCAL_Y: float = -0.0111
# 静止抓握位姿直接定义在 palm 系里（位姿相对手本体量出来，而不是从某个世界系
# 初值反投影）。
#
# 旧实现把世界系的 ``init_pos`` 逆变换到当前 palm 系后**把法向分量清零**。世界 x 在当前
# 手腕姿态下同时含 palm x 和 palm y 分量，清零后两球间距从 5.65 cm 缩到实测 4.48 cm，
# 即初始就互相嵌入 7.7 mm；再叠加每球各自 ±1 cm 的面内噪声，部分 env 的初始间距直接
# 越过 2.5R 的掉落阈值（512 env / 200 epoch 实测 78% episode 以 fall_pair_dist 结束）。
#
# palm local 轴：x = 四指展开方向（指根 ff/mf/rf/lf 在 x = .033/.011/-.011/-.017），
# z = 指尖方向（掌面碰撞盒 z ∈ [-0.011, 0.087]），y = 掌面法线。
PALM_REST_CENTER_X: float = 0.0  # 两球布局中心（palm 宽度中轴 x = 0）
PALM_REST_CENTER_Z: float = 0.080  # 掌面远端，球心在掌缘外 2.6 cm 半径的一半处
BALL_PAIR_GAP: float = 0.002  # 两球表面间隙：2R + 2 mm
BALL_PAIR_AXIS_NOISE: float = 0.001  # 每球沿 pair 轴（palm x）±1 mm，间距保持 [2R, 2R+4mm]
BALL_PLANE_NOISE: float = 0.00375  # 每球垂直 pair 轴（palm z）±3.75 mm（垂直面内均匀扰动）


def _sample_haar_so3_quat(
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample wxyz quaternions uniformly on SO(3) under the exact Haar measure."""
    q_raw: torch.Tensor = torch.randn((n, 4), device=device, dtype=dtype)
    q_unit: torch.Tensor = q_raw / torch.clamp(q_raw.norm(dim=-1, keepdim=True), min=1e-6)
    return q_unit


def _sample_yaw_tilt_so3_quat(
    n: int,
    tilt_level: float,
    device: torch.device,
    dtype: torch.dtype,
    min_cap_frac: float = 0.03,
) -> torch.Tensor:
    """Sample palm-frame wxyz delta quaternions: full 360° yaw around palm y + spherical-cap tilt.

    At ``tilt_level = 0.0``: full uniform yaw ``[-pi, pi]`` around the palm normal (y-axis)
    plus mild 3D tilt ``cos(theta) ~ U[1 - 2*min_cap_frac, 1]`` (~20 deg for ``min_cap_frac=0.03``),
    eliminating canonical-rot6d clock memorization from epoch 0 while keeping objects stably seated.
    At ``tilt_level = 1.0``: ``cos(theta) ~ U[-1, 1]``, which together with independent uniform
    yaw & tilt azimuth is mathematically exact Haar-uniform SO(3).
    """
    lvl: float = max(0.0, min(1.0, float(tilt_level)))
    cap0: float = max(0.0, min(1.0, float(min_cap_frac)))
    cap_frac: float = cap0 + (1.0 - cap0) * lvl

    # 1) Full 360 deg yaw around palm normal (palm local y-axis).
    half_yaw: torch.Tensor = (
        torch.rand((n,), device=device, dtype=dtype) * 2.0 - 1.0
    ) * (0.5 * torch.pi)
    q_yaw: torch.Tensor = torch.zeros((n, 4), device=device, dtype=dtype)
    q_yaw[:, 0] = torch.cos(half_yaw)
    q_yaw[:, 2] = torch.sin(half_yaw)

    # 2) Spherical-cap tilt around a uniform horizontal axis (cos phi, 0, sin phi) in palm plane.
    cos_theta: torch.Tensor = 1.0 - 2.0 * cap_frac * torch.rand(
        (n,), device=device, dtype=dtype
    )
    theta: torch.Tensor = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
    half_tilt: torch.Tensor = 0.5 * theta
    phi: torch.Tensor = (
        torch.rand((n,), device=device, dtype=dtype) * 2.0 - 1.0
    ) * torch.pi
    sin_ht: torch.Tensor = torch.sin(half_tilt)
    q_tilt: torch.Tensor = torch.zeros((n, 4), device=device, dtype=dtype)
    q_tilt[:, 0] = torch.cos(half_tilt)
    q_tilt[:, 1] = sin_ht * torch.cos(phi)
    q_tilt[:, 3] = sin_ht * torch.sin(phi)
    return quat_mul(q_tilt, q_yaw)


def _sample_scaled_so3_quat(
    n: int,
    level: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample wxyz quaternions with uniform axis on S^2 and uniform angle in [0, level * pi].

    Using a uniform angle cone (instead of Haar sin^2(theta/2) scaling) exposes the policy
    evenly to the full 0..180 deg continuum as ``level -> 1.0`` instead of piling samples at
    the upper boundary.
    """
    clamped_level: float = max(0.0, min(1.0, float(level)))
    if clamped_level <= 0.0:
        q_id: torch.Tensor = torch.zeros((n, 4), device=device, dtype=dtype)
        q_id[:, 0] = 1.0
        return q_id
    axis: torch.Tensor = torch.randn((n, 3), device=device, dtype=dtype)
    axis = axis / torch.clamp(axis.norm(dim=-1, keepdim=True), min=1e-6)
    half_angle: torch.Tensor = (
        torch.rand((n,), device=device, dtype=dtype) * (0.5 * torch.pi * clamped_level)
    )
    q_scaled: torch.Tensor = torch.cat(
        [
            torch.cos(half_angle).unsqueeze(-1),
            axis * torch.sin(half_angle).unsqueeze(-1),
        ],
        dim=-1,
    )
    return q_scaled


def _canonical_anchor_mask(
    env_ids: torch.Tensor, anchor_frac: float
) -> torch.Tensor:
    """Deterministic mask (True = keep canonical pose, False = apply init_rand_level).

    Uses ``env_ids`` modulo arithmetic so ``reset_joints_rest_noise`` and
    ``reset_objects_on_palm`` always select the exact same anchor environments.
    """
    frac: float = max(0.0, min(0.99, float(anchor_frac)))
    if frac <= 0.0:
        return torch.zeros(len(env_ids), dtype=torch.bool, device=env_ids.device)
    period: int = max(2, int(round(1.0 / frac)))
    return (env_ids.to(torch.long) % period) == 0


def reset_objects_on_palm(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
    clearance: float = 0.001,
    center_x: float = PALM_REST_CENTER_X,
    center_z: float = PALM_REST_CENTER_Z,
    pair_gap: float = BALL_PAIR_GAP,
    pair_axis_noise: float = BALL_PAIR_AXIS_NOISE,
    plane_noise: float = BALL_PLANE_NOISE,
    contact_radius: float = BAODING_BALL_RADIUS,
    extents: tuple[tuple[float, ...], ...] | None = None,
    support_vertices: tuple[tuple[tuple[float, float, float], ...], ...] | None = None,
    yaw_noise: float = 0.0,
    random_orientation: bool = False,
    scale_by_init_rand_level: bool = False,
    orient_scale_by_init_rand_level: bool | None = None,
    yaw_tilt_curriculum: bool = False,
    min_tilt_cap_frac: float = 0.03,
    default_orient_level: float = 0.0,
    canonical_anchor_frac: float = 0.0,
    pair_center_x_noise: float = 0.0,
    pair_center_z_noise: float = 0.0,
) -> None:
    """把物体按 palm 系静止位姿摆到当前掌面上，法向贴面、pair 轴沿掌宽。

    手掌姿态在 hand-joints reset 之后才更新，所以先 ``sim.forward()`` 刷新
    ``body_link_*``。位姿 = 掌面上方 ``contact_radius + clearance`` 处，pair 轴沿
    palm local x，两球表面相距 ``pair_gap``；噪声沿 pair 轴（只动 ±1 mm，保证两球
    不互相嵌入）和垂直 pair 轴的面内方向（±3.75 mm）。物体朝向保持默认单位四元数：
    非球 ``extents`` 为 ``(hx, hy, hz)`` 时，pair 间距用 ``hx``，法向贴面用 ``hz``
    （identity 朝向下 mesh z 对齐掌法线侧；只用 hy 会让 bottle 穿掌、pear 悬空）。
    """
    if len(env_ids) == 0:
        return
    if len(object_names) > 2:
        raise ValueError(
            "reset_objects_on_palm: at most two objects define the pair, got %s"
            % (object_names,)
        )
    env.sim.forward()
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(".*palm")
    if len(ids) != 1:
        raise ValueError("reset_objects_on_palm: expected one robot0:palm body, got %s" % ids)
    palm_p = robot.data.body_link_pos_w[env_ids, ids[0]]
    palm_q = robot.data.body_link_quat_w[env_ids, ids[0]]
    n = len(env_ids)

    base = torch.zeros(n, 3, device=env.device)
    base[:, 0] = center_x
    base[:, 1] = PALM_FACE_LOCAL_Y - (contact_radius + clearance)
    base[:, 2] = center_z
    center_scale: float = (
        max(0.0, min(1.0, float(getattr(env, "_init_rand_level", 0.0))))
        if scale_by_init_rand_level
        else 1.0
    )
    anchor_center: torch.Tensor = (
        _canonical_anchor_mask(env_ids, canonical_anchor_frac)
        if (
            scale_by_init_rand_level
            and canonical_anchor_frac > 0.0
            and 0.0 < center_scale < 1.0
        )
        else torch.zeros(n, dtype=torch.bool, device=env.device)
    )
    if center_scale > 0.0 and pair_center_x_noise > 0.0:
        dx_pair: torch.Tensor = (
            (torch.rand(n, device=env.device) * 2.0 - 1.0)
            * float(pair_center_x_noise)
            * center_scale
        )
        base[:, 0] = base[:, 0] + torch.where(anchor_center, torch.zeros_like(dx_pair), dx_pair)
    if center_scale > 0.0 and pair_center_z_noise > 0.0:
        dz_pair: torch.Tensor = (
            (torch.rand(n, device=env.device) * 2.0 - 1.0)
            * float(pair_center_z_noise)
            * center_scale
        )
        base[:, 2] = base[:, 2] + torch.where(anchor_center, torch.zeros_like(dz_pair), dz_pair)
    half_pair = contact_radius + 0.5 * pair_gap
    if extents is not None and len(extents) != len(object_names):
        raise ValueError(
            "reset_objects_on_palm: extents 必须与 object_names 等长, got %s vs %s"
            % (extents, object_names)
        )
    if support_vertices is not None and len(support_vertices) != len(object_names):
        raise ValueError(
            "reset_objects_on_palm: support_vertices 必须与 object_names 等长, got %s vs %s"
            % (len(support_vertices), len(object_names))
        )

    scale_orient: bool = (
        scale_by_init_rand_level
        if orient_scale_by_init_rand_level is None
        else bool(orient_scale_by_init_rand_level)
    )
    for index, name in enumerate(object_names):
        obj = env.scene[name]
        state = obj.data.default_root_state[env_ids].clone()  # env-local pos, wxyz quat
        loc = base.clone()
        if random_orientation:
            # 均匀随机 SO(3) 朝向（支持全程满 Haar SO(3)、角锥课程或“全程 360° 偏航 + 球冠倾角课程”），
            # 并用旋转后的精确 L1/L2 支撑半径贴掌面与隔开两物体，保证任意 3D 朝向下零穿掌、零互穿。
            if scale_orient:
                orient_level: float = max(
                    0.0,
                    min(
                        1.0,
                        float(getattr(env, "_init_rand_level", default_orient_level)),
                    ),
                )
                if yaw_tilt_curriculum:
                    q_upright_local: torch.Tensor = quat_mul(
                        quat_conjugate(palm_q), state[:, 3:7]
                    )
                    q_delta_local: torch.Tensor = _sample_yaw_tilt_so3_quat(
                        n,
                        orient_level,
                        env.device,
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
                            env.device,
                            state.dtype,
                            min_cap_frac=min_tilt_cap_frac,
                        )
                        q_delta_local = torch.where(anchor_yt, q_anchor_local, q_delta_local)
                    q_local: torch.Tensor = quat_mul(q_delta_local, q_upright_local)
                    q_world: torch.Tensor = quat_mul(palm_q, q_local)
                else:
                    q_delta: torch.Tensor = _sample_scaled_so3_quat(
                        n, orient_level, env.device, state.dtype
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
                q_local = _sample_haar_so3_quat(n, env.device, state.dtype)
                q_world = quat_mul(palm_q, q_local)
            rot_local: torch.Tensor = matrix_from_quat(q_local)  # [n, 3, 3]
            if support_vertices is not None:
                cache_key: str = f"_support_verts_{id(support_vertices)}"
                sv_list: list[torch.Tensor] | None = getattr(env, cache_key, None)
                if sv_list is None:
                    sv_list = [
                        torch.tensor(verts, device=env.device, dtype=rot_local.dtype)
                        for verts in support_vertices
                    ]
                    setattr(env, cache_key, sv_list)
                sv: torch.Tensor = sv_list[index]
                half_norm_t: torch.Tensor = (
                    (rot_local[:, 1, :] @ sv.T).max(dim=-1).values.clamp(min=0.0)
                )
                loc[:, 1] = PALM_FACE_LOCAL_Y - (half_norm_t + clearance)
                if len(object_names) == 2:
                    sign_r: float = -1.0 if index == 0 else 1.0
                    inward_dir: torch.Tensor = -sign_r * rot_local[:, 0, :]
                    half_pair_t: torch.Tensor = (
                        (inward_dir @ sv.T).max(dim=-1).values.clamp(min=0.0)
                    )
                    loc[:, 0] += sign_r * (half_pair_t + 0.5 * pair_gap)
            elif extents is not None:
                hx: float = float(extents[index][0])
                hy: float = float(extents[index][1])
                hz: float = float(extents[index][2]) if len(extents[index]) >= 3 else hy
                ext_vec: torch.Tensor = torch.tensor(
                    [hx, hy, hz], device=env.device, dtype=rot_local.dtype
                )
                # 法向在规范朝向/冷启动时保持 L2 贴合，满 SO(3) / yaw-tilt 3D 朝向时用精确 L1
                # 支撑半径消除任意倾斜棱角穿掌；pair 轴取 max(L2, 0.90*L1)。
                sq_ext: torch.Tensor = ext_vec * ext_vec
                l2_pair_t: torch.Tensor = torch.sqrt(
                    (rot_local[:, 0, :] ** 2 * sq_ext).sum(dim=-1)
                )
                l1_pair_t: torch.Tensor = (
                    rot_local[:, 0, :].abs() * ext_vec
                ).sum(dim=-1)
                half_pair_t: torch.Tensor = torch.maximum(l2_pair_t, 0.90 * l1_pair_t)
                l2_norm_t: torch.Tensor = torch.sqrt(
                    (rot_local[:, 1, :] ** 2 * sq_ext).sum(dim=-1)
                )
                l1_norm_t: torch.Tensor = (
                    rot_local[:, 1, :].abs() * ext_vec
                ).sum(dim=-1)
                if scale_orient and (not yaw_tilt_curriculum):
                    norm_blend: float = center_scale
                    blended_norm_t: torch.Tensor = l2_norm_t + norm_blend * (
                        l1_norm_t - l2_norm_t
                    )
                    half_norm_t: torch.Tensor = torch.where(
                        anchor_center, l2_norm_t, blended_norm_t
                    )
                else:
                    half_norm_t = l1_norm_t
                loc[:, 1] = PALM_FACE_LOCAL_Y - (half_norm_t + clearance)
                if len(object_names) == 2:
                    sign_r: float = -1.0 if index == 0 else 1.0
                    loc[:, 0] += sign_r * (half_pair_t + 0.5 * pair_gap)
            elif len(object_names) == 2:
                sign_r = -1.0 if index == 0 else 1.0
                loc[:, 0] += sign_r * half_pair
            state[:, 3:7] = q_world
        elif extents is not None:
            # Non-sphere: geom origin is bbox-centered. Identity object quat → seat with
            # hz along palm normal; hx along pair axis. When yaw_noise > 0, use max(hx, hy)
            # so rotated elongated meshes never interpenetrate at t=0.
            half_x: float = float(extents[index][0])
            half_y: float = float(extents[index][1])
            half_normal: float = (
                float(extents[index][2])
                if len(extents[index]) >= 3
                else half_y
            )
            loc[:, 1] = PALM_FACE_LOCAL_Y - (half_normal + clearance)
            if len(object_names) == 2:
                sign: float = -1.0 if index == 0 else 1.0
                pair_half: float = max(half_x, half_y) if yaw_noise > 0.0 else half_x
                loc[:, 0] += sign * (pair_half + 0.5 * pair_gap)
        elif len(object_names) == 2:
            sign = -1.0 if index == 0 else 1.0
            loc[:, 0] += sign * half_pair
        if pair_axis_noise > 0.0:
            loc[:, 0] += (torch.rand(n, device=env.device) * 2.0 - 1.0) * pair_axis_noise
        if plane_noise > 0.0:
            loc[:, 2] += (torch.rand(n, device=env.device) * 2.0 - 1.0) * plane_noise
        state[:, :3] = palm_p + quat_apply_wxyz(palm_q, loc)
        if not random_orientation and yaw_noise > 0.0:
            yaw: torch.Tensor = (torch.rand(n, device=env.device) * 2.0 - 1.0) * yaw_noise
            half_yaw: torch.Tensor = 0.5 * yaw
            state[:, 3] = torch.cos(half_yaw)
            state[:, 4] = 0.0
            state[:, 5] = 0.0
            state[:, 6] = torch.sin(half_yaw)
        state[:, 7:] = 0.0
        obj.write_root_state_to_sim(state, env_ids=env_ids)

    # 本 episode 的初始中点 / pair 轴必须在摆好球**之后**重新捕获。
    # workspace_box 的懒捕获只在第一次调用时生效（``armed``），不在这里重取的话，整个
    # 训练会一直拿第一帧的 center 当参考：此前实测整环境 reset 后仍有 1.8 mm
    # （p95 3.84 mm）的偏差，等于门限被系统性收紧。
    from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
        capture_task_frame,
    )

    capture_task_frame(env, env_ids=env_ids, object_names=object_names)


def reset_robot_base_to_env_origins(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg=None,
) -> None:
    """把机器人基座移到它自己所属 env 的原点（包括 fixed-base 机器人）。

    mjlab 在 ``env.scene.env_origins[env_id]`` 处生成每个环境，但只对 *free* body 施加
    该偏移，所以 fixed-base（mocap 包裹）机器人的基座若不显式重置，就会一直叠在世界
    原点。本任务里每个物体 *都会* 被偏移，因此跳过这一步重置后，在 512 env 网格中
    手会离物体约 1.5 m。

    这里刻意只重置 root pose：关节重置由后续的 ``reset_joints_by_offset`` 完成。
    """
    if len(env_ids) == 0:
        return
    name = "robot" if asset_cfg is None else asset_cfg.name
    robot: Entity = env.scene[name]
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    if robot.is_fixed_base:
        robot.write_mocap_pose_to_sim(state[:, :7], env_ids=env_ids)
    else:
        robot.write_root_state_to_sim(state, env_ids=env_ids)


def reset_joints_rest_noise(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    extension_noise: float = 0.15,
    flexion_noise: float = 0.0,
    abduction_noise: float = 0.0,
    thumb_noise: float = 0.0,
    scale_by_init_rand_level: bool = False,
    canonical_anchor_frac: float = 0.0,
    asset_cfg: SceneEntityCfg | None = None,
) -> None:
    """rest 基线上的结构化复位噪声。

    屈曲关节（各指 J1/J2、小指 J4）在 ``default_joint_pos``（即 init_state 写的
    rest 角）上叠加单侧、往张开方向的均匀扰动 ``U(-extension_noise, 0)``；
    外展 J3、拇指、腕部保持 rest 不加噪声。扰动后夹到软限位内。

    当 ``scale_by_init_rand_level=True`` 时，``flexion_noise`` / ``abduction_noise`` /
    ``thumb_noise`` 随 ``env._init_rand_level ∈ [0, 1]`` 线性缩放，冷启动阶段（level=0）
    保持纯 ``extension_noise`` 的规范复位，学会首圈后再平滑放开全手姿态随机化。
    """
    if len(env_ids) == 0:
        return
    name: str = "robot" if asset_cfg is None else asset_cfg.name
    asset: Entity = env.scene[name]
    joint_ids = (
        asset_cfg.joint_ids
        if asset_cfg is not None
        else list(range(len(asset.joint_names)))
    )
    if not isinstance(joint_ids, torch.Tensor):
        joint_ids = torch.tensor(joint_ids, device=env.device)

    default_pos = asset.data.default_joint_pos[env_ids].clone()
    soft_limits = asset.data.soft_joint_pos_limits[env_ids]
    n: int = len(env_ids)
    dev: torch.device = env.device

    noise_scale: float = (
        max(0.0, min(1.0, float(getattr(env, "_init_rand_level", 0.0))))
        if scale_by_init_rand_level
        else 1.0
    )
    eff_flexion: float = float(flexion_noise) * noise_scale
    eff_abduction: float = float(abduction_noise) * noise_scale
    eff_thumb: float = float(thumb_noise) * noise_scale
    env_scale: torch.Tensor = torch.ones(n, device=dev, dtype=default_pos.dtype)
    if (
        scale_by_init_rand_level
        and canonical_anchor_frac > 0.0
        and 0.0 < noise_scale < 1.0
    ):
        anchor_j: torch.Tensor = _canonical_anchor_mask(env_ids, canonical_anchor_frac)
        env_scale = torch.where(anchor_j, torch.zeros_like(env_scale), env_scale)

    joint_pos: torch.Tensor = default_pos.clone()
    for jid in joint_ids.tolist():
        jname: str = asset.joint_names[int(jid)]
        if _FLEXION_JOINT_RE.match(jname):
            jitter: torch.Tensor = -extension_noise * torch.rand(n, device=dev)
            if eff_flexion > 0.0:
                jitter = jitter + (torch.rand(n, device=dev) * 2.0 - 1.0) * eff_flexion * env_scale
            joint_pos[:, jid] = joint_pos[:, jid] + jitter
        elif eff_abduction > 0.0 and _ABDUCTION_JOINT_RE.match(jname):
            joint_pos[:, jid] = (
                joint_pos[:, jid]
                + (torch.rand(n, device=dev) * 2.0 - 1.0) * eff_abduction * env_scale
            )
        elif eff_thumb > 0.0 and _THUMB_JOINT_RE.match(jname):
            joint_pos[:, jid] = (
                joint_pos[:, jid]
                + (torch.rand(n, device=dev) * 2.0 - 1.0) * eff_thumb * env_scale
            )

    joint_pos = joint_pos.clamp(soft_limits[..., 0], soft_limits[..., 1])
    joint_vel: torch.Tensor = torch.zeros_like(joint_pos)
    asset.write_joint_state_to_sim(
        joint_pos[:, joint_ids],
        joint_vel[:, joint_ids],
        env_ids=env_ids,
        joint_ids=joint_ids,
    )


def init_rand_curriculum_step(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    min_gate_level: int = 0,
    advance_phases: float = 0.90,
    retreat_phases: float = 0.45,
    max_fall_rate: float = 1.0,
    step_delta: float = 0.05,
    max_level: float = 1.0,
    update_interval_steps: int = 200,
    anchor_advance_phases: float = 0.0,
    anchor_min_gate_level: int = 12,
    anchor_min_all_phases: float = 0.45,
) -> None:
    """渐进式初始化随机化课程控制器（配合 ``mode="reset"`` 使用）。

    根据 ``swap_cycle`` 的实时完成阶段数与掉落率 EMA 驱动 ``env._init_rand_level ∈ [0, max_level]``：
    - 冷启动阶段保持 ``0.0``（规范初始朝向与基础手部复位），保证策略迅速学会稳握并完成首半圈；
    - 当 ``gate >= min_gate_level``、``live_phases >= advance_phases`` 且 ``fall_ema <= max_fall_rate``
      时每次加 ``step_delta``，平滑放大物体 3D 朝向角幅度（``0° -> 180°`` 满 ``SO(3)``）与手指/拇指复位噪声；
    - 仅在门限未收窄阶段（``gate_level == 0``）若 ``live_phases < retreat_phases`` 则回退 ``step_delta``，
      避免阶段 2 收窄门限时（``ema_phases`` 重置为 0）反向回退 ``init_rand_level`` 而触发与 ``min_init_rand_level=1.0`` 的死锁。
    """
    cur_step: int = int(getattr(env, "common_step_counter", 0))
    fall_ema: float = float(getattr(env, "_init_rand_fall_ema", 0.0))
    if (
        cur_step > 0
        and env_ids is not None
        and len(env_ids) > 0
        and hasattr(env, "termination_manager")
    ):
        try:
            fell_term: torch.Tensor = env.termination_manager.get_term("objects_fell")
            batch_fall: float = float(fell_term[env_ids].float().mean().item())
            alpha: float = min(0.25, float(len(env_ids)) / 256.0)
            has_seen: bool = bool(getattr(env, "_init_rand_fall_seen", False))
            fall_ema = (
                batch_fall
                if not has_seen
                else (1.0 - alpha) * fall_ema + alpha * batch_fall
            )
            setattr(env, "_init_rand_fall_ema", fall_ema)
            setattr(env, "_init_rand_fall_seen", True)
        except (KeyError, AttributeError):
            pass

    last_upd_step: int = int(
        getattr(env, "_init_rand_last_step", -int(update_interval_steps))
    )
    cur_level: float = float(getattr(env, "_init_rand_level", 0.0))

    if cur_step - last_upd_step < int(update_interval_steps):
        setattr(env, "_init_rand_level", cur_level)
        return

    setattr(env, "_init_rand_last_step", cur_step)
    cycle: object = env.reward_manager.get_term_cfg("swap_cycle").func
    gate_level: int = int(getattr(cycle, "curriculum_level", 0))
    ema_phases: float = float(getattr(cycle, "ema_phases", 0.0))
    live_mean: float = float(getattr(cycle, "phase_total").float().mean().item())
    live_phases: float = max(ema_phases, live_mean)
    fall_ok: bool = float(max_fall_rate) >= 1.0 or fall_ema <= float(max_fall_rate)
    anchor_ema: float = float(getattr(cycle, "anchor_ema_phases", 0.0))
    anchor_ready: bool = (
        float(anchor_advance_phases) > 0.0
        and gate_level >= int(anchor_min_gate_level)
        and anchor_ema >= float(anchor_advance_phases)
        and live_phases >= float(anchor_min_all_phases)
    )

    if (
        gate_level >= int(min_gate_level)
        and (live_phases >= float(advance_phases) or anchor_ready)
        and fall_ok
    ):
        cur_level = min(float(max_level), cur_level + float(step_delta))
    elif cur_level > 0.0 and gate_level == 0 and live_phases < float(retreat_phases):
        cur_level = max(0.0, cur_level - float(step_delta))

    setattr(env, "_init_rand_level", cur_level)


@requires_model_fields(
    "geom_friction",
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    "actuator_gainprm",
    "actuator_biasprm",
    recompute=RecomputeLevel.none,
)
def baoding_adr_step(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    min_gate_level: int = 12,
    advance_phases: float = 2.2,
    retreat_phases: float = 1.2,
    step_delta: float = 0.05,
    max_level: float = 1.0,
    max_delay_substeps: int = 10,
    adr_update_interval_steps: int = 200,
    min_init_rand_level: float = 0.0,
) -> None:
    """自适应课程域随机化（ADR）控制器，配合 ``mode="reset"`` 实现严格 per-episode 重采样。

    逻辑：
    1) ``adr_level ∈ [0, max_level]`` 按固定控制步周期（``adr_update_interval_steps``）检查并更新：
       - ``gate >= min_gate_level`` 且 ``live_phases >= advance_phases`` → ``+step_delta``；
       - ``live_phases < retreat_phases`` → ``-step_delta``；
       并同步动作延迟上限 ``[0, round(max_delay_substeps * L)]``；
    2) 物理参数重采样**仅作用于本次 ``reset`` 的 ``env_ids``**（绝对不在 episode 中途跳变）：
       从默认 XML 物理参数按当前 ``L = adr_level`` 重新采样整手摩擦、双物体摩擦、
       ``pseudo_inertia``（质量/惯量/质心）、PD 增益与编码器零偏；外力冲击由
       ``RandomObjectImpulseADR`` 实时按 ``L`` 缩放。
    """
    if env_ids is None:
        ids: torch.Tensor = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        ids = env_ids.to(device=env.device, dtype=torch.int)
    if len(ids) == 0:
        return

    cur_step: int = int(getattr(env, "common_step_counter", 0))
    last_upd_step: int = int(getattr(env, "_baoding_adr_last_step", -adr_update_interval_steps))
    cur_level: float = float(getattr(env, "_baoding_adr_level", 0.0))

    if cur_step - last_upd_step >= int(adr_update_interval_steps):
        setattr(env, "_baoding_adr_last_step", cur_step)
        cycle: object = env.reward_manager.get_term_cfg("swap_cycle").func
        gate_level: int = int(getattr(cycle, "curriculum_level", 0))
        ema_phases: float = float(getattr(cycle, "ema_phases", 0.0))
        live_mean: float = float(getattr(cycle, "phase_total").float().mean().item())
        live_phases: float = max(ema_phases, live_mean)

        init_rand_lvl: float = float(getattr(env, "_init_rand_level", 0.0))
        init_rand_ready: bool = (
            float(min_init_rand_level) <= 0.0
            or init_rand_lvl >= float(min_init_rand_level) - 1e-6
        )

        if gate_level >= min_gate_level and live_phases >= advance_phases and init_rand_ready:
            cur_level = min(float(max_level), cur_level + float(step_delta))
        elif cur_level > 0.0 and live_phases < retreat_phases:
            cur_level = max(0.0, cur_level - float(step_delta))

        setattr(env, "_baoding_adr_level", cur_level)
        if hasattr(env, "action_manager"):
            act_term: object = env.action_manager.get_term("joint_pos")
            if hasattr(act_term, "set_delay_range"):
                hi_delay: int = int(round(max(0, int(max_delay_substeps)) * cur_level))
                act_term.set_delay_range(0, hi_delay, resample=False)

    if cur_level <= 0.0:
        return

    # Per-episode DR: only resample the resetting `ids`, never running episodes mid-flight.
    # Moderate ADR targets (half-tightened): fric 0.72~1.25x, mass 0.80~1.35x, COM +-1.5mm,
    # kp 0.90~1.10x, kd 0.88~1.15x, encoder_bias +-0.012 rad.
    fric_range: tuple[float, float] = (1.0 - 0.28 * cur_level, 1.0 + 0.25 * cur_level)
    alpha_range: tuple[float, float] = (-0.112 * cur_level, 0.150 * cur_level)
    com_range: tuple[float, float] = (-0.0015 * cur_level, 0.0015 * cur_level)
    kp_range: tuple[float, float] = (1.0 - 0.10 * cur_level, 1.0 + 0.10 * cur_level)
    kd_range: tuple[float, float] = (1.0 - 0.12 * cur_level, 1.0 + 0.15 * cur_level)
    bias_range: tuple[float, float] = (-0.012 * cur_level, 0.012 * cur_level)

    hand_cfg: _SceneEntityCfg = _SceneEntityCfg(
        "robot", geom_names=("robot0:C_.*",)
    )
    hand_cfg.resolve(env.scene)
    mdp_dr.geom_friction(
        env,
        ids,
        ranges=fric_range,
        asset_cfg=hand_cfg,
        operation="scale",
        axes=[0, 1, 2],
    )

    for obj_name in ("object_1", "object_2"):
        obj_geom_cfg: _SceneEntityCfg = _SceneEntityCfg(
            obj_name, geom_names=("object_geom",)
        )
        obj_geom_cfg.resolve(env.scene)
        mdp_dr.geom_friction(
            env,
            ids,
            ranges=fric_range,
            asset_cfg=obj_geom_cfg,
            operation="scale",
            axes=[0, 1, 2],
        )
        obj_body_cfg: _SceneEntityCfg = _SceneEntityCfg(
            obj_name, body_names=("object",)
        )
        obj_body_cfg.resolve(env.scene)
        mdp_dr.pseudo_inertia(
            env,
            ids,
            alpha_range=alpha_range,
            t_range=com_range,
            asset_cfg=obj_body_cfg,
        )

    act_cfg: _SceneEntityCfg = _SceneEntityCfg("robot", actuator_names=(".*",))
    act_cfg.resolve(env.scene)
    mdp_dr.pd_gains(
        env,
        ids,
        kp_range=kp_range,
        kd_range=kd_range,
        asset_cfg=act_cfg,
        operation="scale",
    )

    jnt_cfg: _SceneEntityCfg = _SceneEntityCfg(
        "robot", joint_names=SHADOW_HAND_JOINT_NAMES
    )
    jnt_cfg.resolve(env.scene)
    mdp_dr.encoder_bias(
        env,
        ids,
        bias_range=bias_range,
        asset_cfg=jnt_cfg,
    )
    # Recompute MuJoCo constants ONLY when cur_level > 0.0 actually mutated model fields
    # (skipping thousands of no-op set_const_0 Warp launches per epoch when adr_level == 0.0).
    if hasattr(env.sim, "recompute_constants"):
        env.sim.recompute_constants(RecomputeLevel.set_const)


class RandomObjectImpulseADR:
    """运行中随机外力冲击（质量自适应瞬态力+偏心扭矩），配合 ``mode="step"`` 与 ADR 使用。

    - 按各物体当前实际质量（兼容 ``pseudo_inertia`` 缩放与不同物体质量）乘以目标加速度
      ``accel_xy`` / ``accel_z``，施加持续 ``duration_s`` 的外力与随机偏心臂 ``lever_arm_m``
      产生的扭矩，避免瞬移速度穿透求解器报错，同时对 0.06 kg~0.37 kg 全物体自然等比例；
    - 仅在 warmup 结束后触发，且强度随 ``env._baoding_adr_level`` 线性缩放（``L=0`` 零开销）；
    - 每次触发按 40% / 40% / 20% 独立打击 ``object_1`` / ``object_2`` / 双物体，专门锤炼抗非对称扰动能力。
    """

    def __init__(self, cfg: object, env: ManagerBasedRlEnv) -> None:
        params: dict[str, object] = dict(getattr(cfg, "params", {}) or {})
        self._object_names: tuple[str, ...] = tuple(
            params.get("object_names", ("object_1", "object_2"))  # type: ignore[arg-type]
        )
        self._cooldown_s: tuple[float, float] = tuple(
            params.get("cooldown_s", (1.8, 3.5))  # type: ignore[arg-type]
        )
        self._num_envs: int = int(env.num_envs)
        self._device: torch.device = env.device
        self._step_dt: float = float(env.step_dt)

        warmup_steps: int = 8
        if hasattr(env, "action_manager"):
            try:
                act_term: object = env.action_manager.get_term("joint_pos")
                warmup_steps = int(getattr(act_term, "_warmup_steps", warmup_steps))
            except KeyError:
                pass
        self._warmup_steps: int = warmup_steps

        self._entities: list[Entity] = [env.scene[name] for name in self._object_names]
        self._global_body_ids: list[list[int]] = [
            list(ent.indexing.body_ids.tolist()) for ent in self._entities
        ]
        self._active: torch.Tensor = torch.zeros(
            self._num_envs, dtype=torch.bool, device=self._device
        )
        self._time_remaining: torch.Tensor = torch.zeros(
            self._num_envs, dtype=torch.float32, device=self._device
        )
        self._cooldown: torch.Tensor = self._sample_cooldown(self._num_envs)

    def _sample_cooldown(self, n: int) -> torch.Tensor:
        lo: float = float(self._cooldown_s[0])
        hi: float = float(self._cooldown_s[1])
        return torch.empty(n, dtype=torch.float32, device=self._device).uniform_(lo, hi)

    def _clear_wrenches(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            zeros: torch.Tensor = torch.zeros(
                (self._num_envs, 1, 3), dtype=torch.float32, device=self._device
            )
            for ent in self._entities:
                ent.write_external_wrench_to_sim(zeros, zeros)
            return
        if len(env_ids) == 0:
            return
        zeros_sub: torch.Tensor = torch.zeros(
            (len(env_ids), 1, 3), dtype=torch.float32, device=self._device
        )
        for ent in self._entities:
            ent.write_external_wrench_to_sim(zeros_sub, zeros_sub, env_ids=env_ids)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        object_names: tuple[str, ...] = ("object_1", "object_2"),
        accel_xy: float = 2.5,
        accel_z: float = 1.2,
        duration_s: tuple[float, float] = (0.05, 0.15),
        cooldown_s: tuple[float, float] = (1.8, 3.5),
        lever_arm_m: float = 0.005,
        fixed_level: float | None = None,
    ) -> None:
        del env_ids, object_names
        self._cooldown_s = cooldown_s
        level: float = (
            float(fixed_level)
            if fixed_level is not None
            else float(getattr(env, "_baoding_adr_level", 0.0))
        )

        # Expire active impulses (or clear immediately if ADR retreated to 0).
        if bool(self._active.any()):
            self._time_remaining[self._active] -= self._step_dt
            expired: torch.Tensor = (
                self._active.clone()
                if level <= 0.0
                else (self._active & (self._time_remaining <= 0.0))
            )
            if bool(expired.any()):
                exp_ids: torch.Tensor = expired.nonzero(as_tuple=False).squeeze(-1)
                self._clear_wrenches(exp_ids)
                self._active[exp_ids] = False
                self._time_remaining[exp_ids] = 0.0
                self._cooldown[exp_ids] = self._sample_cooldown(len(exp_ids))

        if level <= 0.0:
            return

        past_warmup: torch.Tensor = env.episode_length_buf >= self._warmup_steps
        can_tick: torch.Tensor = (~self._active) & past_warmup
        self._cooldown[can_tick] -= self._step_dt

        eligible: torch.Tensor = can_tick & (self._cooldown <= 0.0)
        if not bool(eligible.any()):
            return

        trig_ids: torch.Tensor = eligible.nonzero(as_tuple=False).squeeze(-1)
        n_t: int = len(trig_ids)
        choice: torch.Tensor = torch.rand(n_t, device=self._device)
        masks: list[torch.Tensor] = (
            [choice < 0.6, choice >= 0.4]
            if len(self._entities) == 2
            else [torch.ones(n_t, dtype=torch.bool, device=self._device)]
        )

        axy: float = float(accel_xy) * level
        az: float = float(accel_z) * level
        lever_max: float = float(lever_arm_m)
        body_mass_tbl: torch.Tensor = env.sim.model.body_mass

        for ent, global_bids, mask in zip(self._entities, self._global_body_ids, masks):
            if not bool(mask.any()):
                continue
            sub_ids: torch.Tensor = trig_ids[mask]
            n_s: int = len(sub_ids)
            mass_s: torch.Tensor = (
                body_mass_tbl[sub_ids][:, global_bids].unsqueeze(-1)
                if body_mass_tbl.shape[0] > 1
                else body_mass_tbl[0, global_bids].view(1, -1, 1).expand(n_s, -1, 1)
            )
            ax: torch.Tensor = (
                torch.rand((n_s, 1, 1), device=self._device) * 2.0 - 1.0
            ) * axy
            ay: torch.Tensor = (
                torch.rand((n_s, 1, 1), device=self._device) * 2.0 - 1.0
            ) * axy
            az_t: torch.Tensor = (
                torch.rand((n_s, 1, 1), device=self._device) * 2.0 - 1.0
            ) * az
            force: torch.Tensor = torch.cat([ax, ay, az_t], dim=-1) * mass_s
            lever: torch.Tensor = (
                torch.rand((n_s, 1, 3), device=self._device) * 2.0 - 1.0
            ) * lever_max
            torque: torch.Tensor = torch.cross(lever, force, dim=-1)
            ent.write_external_wrench_to_sim(force, torque, env_ids=sub_ids)

        dur_lo: float = float(duration_s[0])
        dur_hi: float = float(duration_s[1])
        self._time_remaining[trig_ids] = torch.empty(
            n_t, dtype=torch.float32, device=self._device
        ).uniform_(dur_lo, dur_hi)
        self._active[trig_ids] = True
        self._cooldown[trig_ids] = self._sample_cooldown(n_t)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            if bool(self._active.any()):
                self._clear_wrenches(None)
            self._active.fill_(False)
            self._time_remaining.zero_()
            self._cooldown = self._sample_cooldown(self._num_envs)
            return
        if len(env_ids) == 0:
            return
        if bool(self._active[env_ids].any()):
            act_sub: torch.Tensor = env_ids[self._active[env_ids]]
            self._clear_wrenches(act_sub)
        self._active[env_ids] = False
        self._time_remaining[env_ids] = 0.0
        self._cooldown[env_ids] = self._sample_cooldown(len(env_ids))
